import os
import json
import time
import asyncio
from pathlib import Path
from collections import deque
from urllib.parse import urlencode
from typing import Optional

try:
    import numpy as np
except ImportError:
    np = None

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel
import websockets
from google import genai
from google.genai import types
from dotenv import load_dotenv, set_key

try:
    import pyaudiowpatch as pyaudio
    HAS_WASAPI = True
except ImportError:
    pyaudio = None
    HAS_WASAPI = False

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(ENV_PATH)

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

app = FastAPI(title="Saydi Live Translator Clone")
gemini_client: Optional[genai.Client] = None


def init_gemini_client():
    global gemini_client
    if GEMINI_API_KEY and "your_gemini" not in GEMINI_API_KEY:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    else:
        gemini_client = None


init_gemini_client()


def is_key_configured(value: str, placeholder: str) -> bool:
    return bool(value and value.strip() and placeholder not in value)


def mask_key(value: str) -> str:
    if not value or len(value) < 8:
        return ""
    return f"{value[:4]}...{value[-4:]}"


class ConfigUpdate(BaseModel):
    deepgram_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None


def list_loopback_devices() -> list[dict]:
    if not HAS_WASAPI:
        return []
    devices = []
    p = pyaudio.PyAudio()
    try:
        wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
        default_name = default_speakers["name"]

        for loopback in p.get_loopback_device_info_generator():
            is_default = default_name in loopback["name"]
            devices.append({
                "index": loopback["index"],
                "name": loopback["name"],
                "channels": int(loopback["maxInputChannels"]),
                "sample_rate": int(loopback["defaultSampleRate"]),
                "is_default": is_default,
            })
    except Exception as e:
        print("Error listing WASAPI loopback devices:", e)
    finally:
        p.terminate()
    return devices


def resample_to_16k_mono_pcm(
    raw_bytes: bytes,
    src_rate: int,
    channels: int,
    target_rate: int = 16000
) -> tuple[bytes, float]:
    """Convert interleaved int16 PCM from system speaker to 16kHz mono int16 PCM + RMS level."""
    samples = np.frombuffer(raw_bytes, dtype=np.int16)
    if samples.size == 0:
        return b"", 0.0

    if channels > 1:
        usable = (samples.size // channels) * channels
        mono = samples[:usable].reshape(-1, channels).mean(axis=1)
    else:
        mono = samples.astype(np.float32)

    # Normalized RMS level [0.0, 1.0] for UI audio meter
    rms = float(np.sqrt(np.mean((mono / 32768.0) ** 2))) if mono.size > 0 else 0.0
    level = min(1.0, rms * 4.0)

    if src_rate != target_rate and mono.size > 1:
        out_len = max(1, int(round(mono.size * target_rate / src_rate)))
        x_old = np.linspace(0.0, 1.0, num=mono.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
        mono = np.interp(x_new, x_old, mono)

    pcm16 = np.clip(mono, -32768, 32767).astype(np.int16).tobytes()
    return pcm16, level


class SystemAudioCapturer:
    """Captures Windows system speaker audio via WASAPI Loopback without needing meeting links."""

    def __init__(self, loop: asyncio.AbstractEventLoop, device_index: Optional[int] = None):
        self.loop = loop
        self.device_index = device_index
        self.queue: asyncio.Queue[tuple[bytes, float]] = asyncio.Queue(maxsize=100)
        self._pa = None
        self._stream = None
        self.device_name = ""

    def start(self) -> str:
        if not HAS_WASAPI:
            raise RuntimeError("Thiếu thư viện pyaudiowpatch để thu âm thanh hệ thống Windows.")

        self._pa = pyaudio.PyAudio()
        try:
            target_device = None
            if self.device_index is not None:
                target_device = self._pa.get_device_info_by_index(self.device_index)
            else:
                wasapi_info = self._pa.get_host_api_info_by_type(pyaudio.paWASAPI)
                default_speakers = self._pa.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
                if not default_speakers.get("isLoopbackDevice", False):
                    for loopback in self._pa.get_loopback_device_info_generator():
                        if default_speakers["name"] in loopback["name"]:
                            target_device = loopback
                            break
                else:
                    target_device = default_speakers

                if target_device is None:
                    loopbacks = list(self._pa.get_loopback_device_info_generator())
                    if loopbacks:
                        target_device = loopbacks[0]

            if target_device is None:
                raise RuntimeError("Không tìm thấy thiết bị loa WASAPI Loopback nào trên Windows.")

            self.device_name = target_device["name"]
            channels = max(1, int(target_device["maxInputChannels"]))
            src_rate = int(target_device["defaultSampleRate"])
            frames_per_buffer = max(512, int(src_rate * 0.08))  # ~80ms chunks

            def callback(in_data, frame_count, time_info, status):
                pcm16, level = resample_to_16k_mono_pcm(in_data, src_rate, channels, 16000)
                if pcm16:
                    def _enqueue():
                        if self.queue.full():
                            try:
                                self.queue.get_nowait()
                            except asyncio.QueueEmpty:
                                pass
                        try:
                            self.queue.put_nowait((pcm16, level))
                        except asyncio.QueueFull:
                            pass

                    self.loop.call_soon_threadsafe(_enqueue)
                return (None, pyaudio.paContinue)

            self._stream = self._pa.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=src_rate,
                frames_per_buffer=frames_per_buffer,
                input=True,
                input_device_index=target_device["index"],
                stream_callback=callback,
            )
            self._stream.start_stream()
            return self.device_name
        except Exception:
            self.stop()
            raise

    def stop(self):
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None


def build_system_prompt(source_lang: str, target_lang: str, context: str, glossary: str) -> str:
    return f"""Bạn là phiên dịch viên cabin thời gian thực chuyên nghiệp (kiến trúc Saydi AI).
Nhiệm vụ: Dịch câu nói từ ngôn ngữ gốc ({source_lang}) sang ngôn ngữ đích ({target_lang}).

QUY TẮC BẮT BUỘC:
1. Chỉ trả về DUY NHẤT nội dung bản dịch, tuyệt đối không giải thích, không thêm dấu ngoặc kép hay lời dẫn.
2. Giữ nguyên văn phong, sắc thái tự nhiên của cuộc hội thoại thực tế.
3. Nếu đầu vào là tiếng lóng, từ đệm hoặc câu chưa hoàn chỉnh, hãy dịch mượt mà nhất có thể dựa trên lịch sử hội thoại.

NGỮ CẢNH CUỘC HỌP / CHỦ ĐỀ:
{context if context.strip() else "Hội thoại giao tiếp / công việc thông thường."}

TỪ ĐIỂN THUẬT NGỮ BẮT BUỘC (Ưu tiên sử dụng đúng các thuật ngữ này):
{glossary if glossary.strip() else "Không có thuật ngữ riêng."}
"""


async def translate_with_gemini(
    text: str,
    source_lang: str,
    target_lang: str,
    context: str,
    glossary: str,
    history: deque
) -> str:
    if not text.strip():
        return ""

    if not gemini_client or not is_key_configured(GEMINI_API_KEY, "your_gemini"):
        return "[Lỗi: Chưa cấu hình GEMINI_API_KEY trong Cài đặt hoặc file .env]"

    history_str = "\n".join(history) if history else "(Bắt đầu cuộc hội thoại)"
    user_prompt = f"""Lịch sử hội thoại gần nhất (để hiểu ngữ cảnh & đại từ):
{history_str}

Câu cần dịch ngay bây giờ:
{text}"""

    try:
        response = await gemini_client.aio.models.generate_content(
            model="gemini-2.5-flash",
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=build_system_prompt(source_lang, target_lang, context, glossary),
                temperature=0.2,
                max_output_tokens=512,
            ),
        )
        translated = response.text.strip()
        history.append(f"- Gốc: {text} -> Dịch: {translated}")
        return translated
    except Exception as e:
        return f"[Lỗi dịch Gemini: {str(e)}]"


@app.get("/health")
async def health_check():
    return {"status": "ok", "wasapi_supported": HAS_WASAPI}


@app.get("/")
async def get_index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/manifest.json")
async def get_manifest():
    return FileResponse(BASE_DIR / "manifest.json", media_type="application/manifest+json")


@app.get("/icon.svg")
async def get_icon():
    return FileResponse(BASE_DIR / "icon.svg", media_type="image/svg+xml")


@app.get("/api/audio-devices")
async def get_audio_devices():
    return {
        "wasapi_supported": HAS_WASAPI,
        "devices": list_loopback_devices(),
    }


@app.get("/api/config")
async def get_config():
    return {
        "deepgram_configured": is_key_configured(DEEPGRAM_API_KEY, "your_deepgram"),
        "deepgram_masked": mask_key(DEEPGRAM_API_KEY) if is_key_configured(DEEPGRAM_API_KEY, "your_deepgram") else "",
        "gemini_configured": is_key_configured(GEMINI_API_KEY, "your_gemini"),
        "gemini_masked": mask_key(GEMINI_API_KEY) if is_key_configured(GEMINI_API_KEY, "your_gemini") else "",
    }


@app.post("/api/config")
async def update_config(payload: ConfigUpdate):
    global DEEPGRAM_API_KEY, GEMINI_API_KEY

    if not ENV_PATH.exists():
        ENV_PATH.write_text("", encoding="utf-8")

    if payload.deepgram_api_key is not None and payload.deepgram_api_key.strip():
        DEEPGRAM_API_KEY = payload.deepgram_api_key.strip()
        set_key(str(ENV_PATH), "DEEPGRAM_API_KEY", DEEPGRAM_API_KEY)

    if payload.gemini_api_key is not None and payload.gemini_api_key.strip():
        GEMINI_API_KEY = payload.gemini_api_key.strip()
        set_key(str(ENV_PATH), "GEMINI_API_KEY", GEMINI_API_KEY)
        init_gemini_client()

    return await get_config()


@app.websocket("/ws/translate")
async def websocket_translate(client_ws: WebSocket):
    await client_ws.accept()

    try:
        init_raw = await client_ws.receive_text()
        config = json.loads(init_raw)
    except Exception:
        await client_ws.close()
        return

    if not is_key_configured(DEEPGRAM_API_KEY, "your_deepgram"):
        await client_ws.send_json({
            "type": "error",
            "message": "Chưa cấu hình DEEPGRAM_API_KEY. Hãy bấm nút 'Cài đặt API Key' ở góc phải trên để nhập key."
        })
        await client_ws.close()
        return

    audio_source = config.get("audio_source", "system")  # "system" | "mic" | "both"
    device_index = config.get("device_index", None)
    dg_lang = config.get("dg_lang", "vi")
    source_lang = config.get("source_lang", "Tiếng Việt")
    target_lang = config.get("target_lang", "Tiếng Anh")
    context_info = config.get("context", "")
    glossary_info = config.get("glossary", "")

    conversation_history = deque(maxlen=6)
    stop_event = asyncio.Event()
    ws_send_lock = asyncio.Lock()

    async def safe_send_json(payload: dict):
        async with ws_send_lock:
            try:
                await client_ws.send_json(payload)
            except Exception:
                pass

    dg_params = {
        "model": "nova-2",
        "language": dg_lang,
        "encoding": "linear16",
        "sample_rate": 16000,
        "channels": 1,
        "punctuate": "true",
        "interim_results": "true",
        "endpointing": 350,
        "vad_events": "true",
    }
    dg_url = f"wss://api.deepgram.com/v1/listen?{urlencode(dg_params)}"
    dg_headers = {"Authorization": f"Token {DEEPGRAM_API_KEY}"}

    async def receive_deepgram_loop(dg_ws, speaker_tag: str):
        try:
            async for msg in dg_ws:
                if stop_event.is_set():
                    break
                res = json.loads(msg)
                if res.get("type") != "Results":
                    continue

                alternatives = res.get("channel", {}).get("alternatives", [])
                if not alternatives:
                    continue

                transcript = alternatives[0].get("transcript", "").strip()
                is_final = res.get("is_final", False)

                if not transcript:
                    continue

                if not is_final:
                    await safe_send_json({
                        "type": "interim",
                        "speaker": speaker_tag,
                        "transcript": transcript,
                    })
                else:
                    await safe_send_json({
                        "type": "final_source",
                        "speaker": speaker_tag,
                        "transcript": transcript,
                    })

                    translated = await translate_with_gemini(
                        text=transcript,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        context=context_info,
                        glossary=glossary_info,
                        history=conversation_history,
                    )

                    await safe_send_json({
                        "type": "final_translation",
                        "speaker": speaker_tag,
                        "transcript": transcript,
                        "translation": translated,
                    })
        except Exception as e:
            if not stop_event.is_set():
                print(f"Deepgram receive error ({speaker_tag}):", e)

    async def keepalive_loop(dg_ws):
        try:
            while not stop_event.is_set():
                await asyncio.sleep(7)
                if stop_event.is_set():
                    break
                await dg_ws.send(json.dumps({"type": "KeepAlive"}))
        except Exception:
            pass

    capturer: Optional[SystemAudioCapturer] = None
    dg_system_ws = None
    dg_mic_ws = None

    try:
        use_system = audio_source in ("system", "both")
        use_mic = audio_source in ("mic", "both")

        if use_system:
            capturer = SystemAudioCapturer(asyncio.get_running_loop(), device_index=device_index)
            device_name = capturer.start()
            dg_system_ws = await websockets.connect(dg_url, additional_headers=dg_headers)
            await safe_send_json({
                "type": "status",
                "message": f"Đang nghe loa: {device_name}",
                "device_name": device_name,
            })

        if use_mic:
            dg_mic_ws = await websockets.connect(dg_url, additional_headers=dg_headers)

        async def client_message_loop():
            nonlocal context_info, glossary_info
            try:
                while not stop_event.is_set():
                    message = await client_ws.receive()
                    if message.get("type") == "websocket.disconnect":
                        break
                    if "bytes" in message and message["bytes"] and dg_mic_ws is not None:
                        await dg_mic_ws.send(message["bytes"])
                    elif "text" in message and message["text"]:
                        data = json.loads(message["text"])
                        if data.get("type") == "update_context":
                            context_info = data.get("context", context_info)
                            glossary_info = data.get("glossary", glossary_info)
                        elif data.get("type") == "stop":
                            break
            except WebSocketDisconnect:
                pass
            except Exception as e:
                print("Client WS receive error:", e)
            finally:
                stop_event.set()

        async def forward_system_audio_loop():
            last_level_sent = 0.0
            try:
                while not stop_event.is_set():
                    try:
                        pcm16, level = await asyncio.wait_for(capturer.queue.get(), timeout=0.2)
                    except asyncio.TimeoutError:
                        now = time.monotonic()
                        if now - last_level_sent > 0.25:
                            last_level_sent = now
                            await safe_send_json({"type": "level", "source": "system", "level": 0.0})
                        continue

                    if dg_system_ws is not None:
                        await dg_system_ws.send(pcm16)

                    now = time.monotonic()
                    if now - last_level_sent > 0.12:
                        last_level_sent = now
                        await safe_send_json({"type": "level", "source": "system", "level": round(level, 3)})
            except Exception as e:
                if not stop_event.is_set():
                    print("System audio forward error:", e)

        tasks = [asyncio.create_task(client_message_loop())]

        if dg_system_ws is not None:
            tasks.append(asyncio.create_task(forward_system_audio_loop()))
            tasks.append(asyncio.create_task(receive_deepgram_loop(dg_system_ws, "system")))
            tasks.append(asyncio.create_task(keepalive_loop(dg_system_ws)))

        if dg_mic_ws is not None:
            tasks.append(asyncio.create_task(receive_deepgram_loop(dg_mic_ws, "mic")))
            tasks.append(asyncio.create_task(keepalive_loop(dg_mic_ws)))

        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        stop_event.set()
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    except Exception as e:
        await safe_send_json({"type": "error", "message": f"Lỗi kết nối AI Engine: {str(e)}"})
    finally:
        stop_event.set()
        if capturer is not None:
            capturer.stop()
        for dg_ws in (dg_system_ws, dg_mic_ws):
            if dg_ws is not None:
                try:
                    await dg_ws.send(json.dumps({"type": "CloseStream"}))
                    await dg_ws.close()
                except Exception:
                    pass
        try:
            await client_ws.close()
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
