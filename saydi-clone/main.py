import os
import io
import json
import math
import time
import wave
import array
import base64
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
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODELS = list(dict.fromkeys([
    GEMINI_MODEL,
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
]))
LIVE_TRANSLATE_MODELS = [
    m.strip()
    for m in os.getenv(
        "GEMINI_LIVE_MODELS",
        "gemini-4-live-translate,gemini-3.5-live-translate-preview",
    ).split(",")
    if m.strip()
]

app = FastAPI(title="Kaka Live Translator")
gemini_client: Optional[genai.Client] = None
gemini_live_client: Optional[genai.Client] = None


async def generate_with_fallback(contents, config):
    last_err = None
    for model_name in GEMINI_FALLBACK_MODELS:
        try:
            return await gemini_client.aio.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except Exception as e:
            last_err = e
            err_str = str(e)
            if any(code in err_str for code in ("503", "404", "429", "UNAVAILABLE", "NOT_FOUND")):
                continue
            raise
    raise last_err


def init_gemini_client():
    global gemini_client, gemini_live_client
    if GEMINI_API_KEY and "your_gemini" not in GEMINI_API_KEY:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        gemini_live_client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options={"api_version": "v1beta"},
        )
    else:
        gemini_client = None
        gemini_live_client = None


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


def pcm16_rms(pcm_bytes: bytes) -> float:
    """Fast pure-Python RMS energy [0.0..1.0] for 16-bit little-endian PCM."""
    usable = (len(pcm_bytes) // 2) * 2
    if usable == 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm_bytes[:usable])
    if not samples:
        return 0.0
    sum_sq = sum(s * s for s in samples)
    return math.sqrt(sum_sq / len(samples)) / 32768.0


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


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
    if np is None:
        return raw_bytes, min(1.0, pcm16_rms(raw_bytes) * 4.0)

    samples = np.frombuffer(raw_bytes, dtype=np.int16)
    if samples.size == 0:
        return b"", 0.0

    if channels > 1:
        usable = (samples.size // channels) * channels
        mono = samples[:usable].reshape(-1, channels).mean(axis=1)
    else:
        mono = samples.astype(np.float32)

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


class VADSegmenter:
    """Segments continuous 16kHz mono int16 PCM into spoken utterances for Gemini Native Audio."""

    def __init__(
        self,
        speech_threshold: float = 0.010,
        silence_sec: float = 0.60,
        min_speech_sec: float = 0.35,
        max_utterance_sec: float = 6.0,
    ):
        self.speech_threshold = speech_threshold
        self.silence_sec = silence_sec
        self.min_speech_bytes = int(min_speech_sec * 32000)
        self.max_utterance_bytes = int(max_utterance_sec * 32000)
        self.pre_roll: deque[bytes] = deque(maxlen=4)
        self.buffer = bytearray()
        self.in_speech = False
        self.last_voice_time = 0.0

    def feed(self, pcm_bytes: bytes) -> tuple[Optional[bytes], bool]:
        """Returns (completed_utterance_pcm_or_None, speech_just_started)."""
        now = time.monotonic()
        rms = pcm16_rms(pcm_bytes)
        is_voice = rms >= self.speech_threshold
        just_started = False

        if is_voice:
            if not self.in_speech:
                self.in_speech = True
                just_started = True
                for chunk in self.pre_roll:
                    self.buffer.extend(chunk)
                self.pre_roll.clear()
            self.buffer.extend(pcm_bytes)
            self.last_voice_time = now
            if len(self.buffer) >= self.max_utterance_bytes:
                return self._flush(), just_started
        else:
            if self.in_speech:
                self.buffer.extend(pcm_bytes)
                if (now - self.last_voice_time) >= self.silence_sec:
                    return self._flush(), False
            else:
                self.pre_roll.append(pcm_bytes)

        return None, just_started

    def check_timeout(self) -> Optional[bytes]:
        """Flush pending speech if no new audio packets arrived for silence_sec."""
        if self.in_speech and (time.monotonic() - self.last_voice_time) >= self.silence_sec:
            return self._flush()
        return None

    def _flush(self) -> Optional[bytes]:
        data = bytes(self.buffer)
        self.buffer.clear()
        self.in_speech = False
        if len(data) >= self.min_speech_bytes:
            return data
        return None


def build_system_prompt(source_lang: str, target_lang: str, context: str, glossary: str) -> str:
    return f"""Bạn là phiên dịch viên cabin thời gian thực chuyên nghiệp.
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
        response = await generate_with_fallback(
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=build_system_prompt(source_lang, target_lang, context, glossary),
                temperature=0.2,
                max_output_tokens=1024,
            ),
        )
        translated = response.text.strip()
        history.append(f"- Gốc: {text} -> Dịch: {translated}")
        return translated
    except Exception as e:
        return f"[Lỗi dịch Gemini: {str(e)}]"


async def transcribe_and_translate_audio_with_gemini(
    pcm_bytes: bytes,
    source_lang: str,
    target_lang: str,
    context: str,
    glossary: str,
    history: deque,
) -> tuple[str, str]:
    """Single-shot native audio STT + context-aware translation using only GEMINI_API_KEY."""
    if not gemini_client or not is_key_configured(GEMINI_API_KEY, "your_gemini"):
        return "", "[Lỗi: Chưa cấu hình GEMINI_API_KEY]"

    wav_bytes = pcm16_to_wav_bytes(pcm_bytes, 16000)
    history_str = "\n".join(history) if history else "(Bắt đầu cuộc hội thoại)"

    prompt = f"""Bạn là phiên dịch viên cabin trực tiếp chuyên nghiệp.
Hãy nghe đoạn âm thanh đính kèm (ngôn ngữ gốc dự kiến: {source_lang}), sau đó chép lại chính xác lời nói gốc và dịch mượt mà sang {target_lang}.

NGỮ CẢNH CUỘC HỌP:
{context if context.strip() else "Hội thoại giao tiếp / công việc thông thường."}

TỪ ĐIỂN THUẬT NGỮ BẮT BUỘC:
{glossary if glossary.strip() else "Không có thuật ngữ riêng."}

LỊCH SỬ HỘI THOẠI GẦN NHẤT:
{history_str}

QUY TẮC:
- Trả về DUY NHẤT JSON hợp lệ có đúng 2 trường: {{"transcript": "...", "translation": "..."}}
- Nếu đoạn âm thanh chỉ có tiếng ồn, im lặng, nhạc nền hoặc không có lời nói rõ ràng, trả về: {{"transcript": "", "translation": ""}}
- Không thêm giải thích hay chú thích ngoài JSON."""

    try:
        audio_part = types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")
        response = await generate_with_fallback(
            contents=[audio_part, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
                max_output_tokens=1024,
            ),
        )
        raw = (response.text or "").strip()
        if raw.startswith("```"):
            raw = raw.strip("`").replace("json\n", "", 1).strip()
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            parsed = parsed[0] if parsed and isinstance(parsed[0], dict) else {}
        if not isinstance(parsed, dict):
            parsed = {}
        transcript = str(parsed.get("transcript", "")).strip()
        translation = str(parsed.get("translation", "")).strip()
        if transcript:
            history.append(f"- Gốc: {transcript} -> Dịch: {translation}")
        return transcript, translation
    except Exception as e:
        print("Gemini audio error:", e)
        return "", f"[Lỗi Gemini Audio: {str(e)}]"


def build_live_translate_instruction(target_lang: str, context: str, glossary: str) -> str:
    parts = [f"Translate live meeting speech naturally and accurately into {target_lang}."]
    if context.strip():
        parts.append(f"Meeting context: {context.strip()}")
    if glossary.strip():
        parts.append(f"Use this custom terminology glossary strictly:\n{glossary.strip()}")
    return "\n\n".join(parts)


async def open_live_translate_session(target_lang_code: str, target_lang: str, context: str, glossary: str):
    """Try configured Gemini Live Translate models in order and return (cm, session, model_name)."""
    if gemini_live_client is None:
        raise RuntimeError("Chưa khởi tạo Gemini Live Client.")

    instruction = build_live_translate_instruction(target_lang, context, glossary)
    live_config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=instruction,
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        translation_config=types.TranslationConfig(
            target_language_code=target_lang_code,
            echo_target_language=False,
        ),
    )

    last_err = None
    for model_name in LIVE_TRANSLATE_MODELS:
        cm = gemini_live_client.aio.live.connect(model=model_name, config=live_config)
        try:
            session = await cm.__aenter__()
            return cm, session, model_name
        except Exception as e:
            last_err = e
            print(f"Live Translate model '{model_name}' unavailable: {e}")
            try:
                await cm.__aexit__(None, None, None)
            except Exception:
                pass
    raise RuntimeError(f"Không thể kết nối Gemini Live Translate ({last_err})")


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


@app.get("/pcm-worklet.js")
async def get_pcm_worklet():
    return FileResponse(BASE_DIR / "pcm-worklet.js", media_type="application/javascript")


@app.get("/api/audio-devices")
async def get_audio_devices():
    return {
        "wasapi_supported": HAS_WASAPI,
        "devices": list_loopback_devices(),
    }


@app.get("/api/config")
async def get_config():
    dg_ok = is_key_configured(DEEPGRAM_API_KEY, "your_deepgram")
    gm_ok = is_key_configured(GEMINI_API_KEY, "your_gemini")
    return {
        "deepgram_configured": dg_ok,
        "deepgram_masked": mask_key(DEEPGRAM_API_KEY) if dg_ok else "",
        "gemini_configured": gm_ok,
        "gemini_masked": mask_key(GEMINI_API_KEY) if gm_ok else "",
        "stt_engine": "deepgram" if dg_ok else "gemini_live",
        "live_models": LIVE_TRANSLATE_MODELS,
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
        config = None
        while config is None:
            init_msg = await client_ws.receive()
            if init_msg.get("type") == "websocket.disconnect":
                return
            if "text" in init_msg and init_msg["text"]:
                config = json.loads(init_msg["text"])
    except Exception:
        await client_ws.close()
        return

    use_deepgram = is_key_configured(DEEPGRAM_API_KEY, "your_deepgram")
    has_gemini = is_key_configured(GEMINI_API_KEY, "your_gemini")

    if not has_gemini:
        await client_ws.send_json({
            "type": "error",
            "message": "Chưa cấu hình GEMINI_API_KEY. Hãy bấm nút '⚙️ API Key' để nhập Gemini API Key (miễn phí tại aistudio.google.com)."
        })
        await client_ws.close()
        return

    audio_source = config.get("audio_source", "system")  # "system" | "mic" | "both"
    device_index = config.get("device_index", None)
    dg_lang = config.get("dg_lang", "vi")
    target_lang_code = config.get("target_lang_code", "vi")
    source_lang = config.get("source_lang", "Tiếng Việt")
    target_lang = config.get("target_lang", "Tiếng Anh")
    context_info = config.get("context", "")
    glossary_info = config.get("glossary", "")
    play_gemini_audio = bool(config.get("play_gemini_audio", False))
    prefer_live = bool(config.get("prefer_live", True))

    conversation_history = deque(maxlen=6)
    stop_event = asyncio.Event()
    ws_send_lock = asyncio.Lock()

    async def safe_send_json(payload: dict):
        async with ws_send_lock:
            try:
                await client_ws.send_json(payload)
            except Exception:
                pass

    capturer: Optional[SystemAudioCapturer] = None
    dg_system_ws = None
    dg_mic_ws = None
    live_cms = []

    try:
        use_system = audio_source in ("system", "both")
        use_mic = audio_source in ("mic", "both")

        if use_system:
            capturer = SystemAudioCapturer(asyncio.get_running_loop(), device_index=device_index)
            device_name = capturer.start()
        else:
            device_name = ""

        # ==================== ENGINE 0: GEMINI LIVE TRANSLATE (REAL-TIME STREAMING) ====================
        live_active = False
        sys_live_session = None
        mic_live_session = None
        active_live_model = ""

        if not use_deepgram and prefer_live:
            try:
                if use_system:
                    cm, sys_live_session, active_live_model = await open_live_translate_session(
                        target_lang_code, target_lang, context_info, glossary_info
                    )
                    live_cms.append(cm)
                if use_mic:
                    cm, mic_live_session, active_live_model = await open_live_translate_session(
                        target_lang_code, target_lang, context_info, glossary_info
                    )
                    live_cms.append(cm)
                live_active = True
            except Exception as live_err:
                print("Falling back to Gemini Flash Lite VAD:", live_err)
                for cm in live_cms:
                    try:
                        await cm.__aexit__(None, None, None)
                    except Exception:
                        pass
                live_cms.clear()
                sys_live_session = None
                mic_live_session = None

        if live_active:
            short_model = active_live_model.replace("-preview", "")
            prefix = f"Loa: {device_name.replace(' [Loopback]', '')}" if use_system else "Micro"
            await safe_send_json({
                "type": "status",
                "message": f"{prefix} • {short_model}",
                "engine": "gemini_live",
                "model": active_live_model,
            })

            async def receive_live_loop(session, speaker_tag: str):
                try:
                    while not stop_event.is_set():
                        async for response in session.receive():
                            if stop_event.is_set():
                                break
                            sc = getattr(response, "server_content", None)
                            if not sc:
                                continue

                            in_tx = getattr(sc, "input_transcription", None)
                            if in_tx and getattr(in_tx, "text", None):
                                await safe_send_json({
                                    "type": "live_source_delta",
                                    "speaker": speaker_tag,
                                    "delta": in_tx.text,
                                })

                            out_tx = getattr(sc, "output_transcription", None)
                            if out_tx and getattr(out_tx, "text", None):
                                await safe_send_json({
                                    "type": "live_translation_delta",
                                    "speaker": speaker_tag,
                                    "delta": out_tx.text,
                                })

                            model_turn = getattr(sc, "model_turn", None)
                            if model_turn and getattr(model_turn, "parts", None) and play_gemini_audio:
                                for part in model_turn.parts:
                                    inline = getattr(part, "inline_data", None)
                                    if inline and getattr(inline, "data", None):
                                        raw_audio = inline.data
                                        b64_audio = raw_audio if isinstance(raw_audio, str) else base64.b64encode(raw_audio).decode("ascii")
                                        await safe_send_json({
                                            "type": "live_audio",
                                            "speaker": speaker_tag,
                                            "data": b64_audio,
                                            "sample_rate": 24000,
                                        })

                            if getattr(sc, "interrupted", False):
                                await safe_send_json({"type": "live_interrupted", "speaker": speaker_tag})

                            if getattr(sc, "turn_complete", False) or getattr(sc, "generation_complete", False):
                                await safe_send_json({"type": "live_turn_complete", "speaker": speaker_tag})
                except Exception as e:
                    if not stop_event.is_set():
                        print(f"Gemini Live receive error ({speaker_tag}):", e)
                        await safe_send_json({
                            "type": "error",
                            "message": f"Ngắt kết nối Gemini Live: {str(e)}"
                        })

            async def client_message_loop_live():
                nonlocal play_gemini_audio
                try:
                    while not stop_event.is_set():
                        message = await client_ws.receive()
                        if message.get("type") == "websocket.disconnect":
                            break
                        if "bytes" in message and message["bytes"] and mic_live_session is not None:
                            await mic_live_session.send_realtime_input(
                                audio=types.Blob(data=message["bytes"], mime_type="audio/pcm;rate=16000")
                            )
                        elif "text" in message and message["text"]:
                            data = json.loads(message["text"])
                            if data.get("type") == "set_audio_output":
                                play_gemini_audio = bool(data.get("enabled", False))
                            elif data.get("type") == "stop":
                                break
                except WebSocketDisconnect:
                    pass
                except Exception as e:
                    if not stop_event.is_set():
                        print("Client Live WS error:", e)
                finally:
                    stop_event.set()

            async def forward_system_audio_live():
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

                        if sys_live_session is not None:
                            await sys_live_session.send_realtime_input(
                                audio=types.Blob(data=pcm16, mime_type="audio/pcm;rate=16000")
                            )

                        now = time.monotonic()
                        if now - last_level_sent > 0.12:
                            last_level_sent = now
                            await safe_send_json({"type": "level", "source": "system", "level": round(level, 3)})
                except Exception as e:
                    if not stop_event.is_set():
                        print("System audio Live error:", e)

            tasks = [asyncio.create_task(client_message_loop_live())]
            if sys_live_session is not None:
                tasks.append(asyncio.create_task(forward_system_audio_live()))
                tasks.append(asyncio.create_task(receive_live_loop(sys_live_session, "system")))
            if mic_live_session is not None:
                tasks.append(asyncio.create_task(receive_live_loop(mic_live_session, "mic")))

        # ==================== ENGINE A: DEEPGRAM STREAMING + GEMINI ====================
        elif use_deepgram:
            prefix = f"Loa: {device_name.replace(' [Loopback]', '')}" if use_system else "Micro"
            await safe_send_json({"type": "status", "message": f"{prefix} • Deepgram + Gemini", "engine": "deepgram"})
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

            if use_system:
                dg_system_ws = await websockets.connect(dg_url, additional_headers=dg_headers)
            if use_mic:
                dg_mic_ws = await websockets.connect(dg_url, additional_headers=dg_headers)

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
                            await safe_send_json({"type": "interim", "speaker": speaker_tag, "transcript": transcript})
                        else:
                            await safe_send_json({"type": "final_source", "speaker": speaker_tag, "transcript": transcript})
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

            async def client_message_loop_dg():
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
                finally:
                    stop_event.set()

            async def forward_system_audio_dg():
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

            tasks = [asyncio.create_task(client_message_loop_dg())]
            if dg_system_ws is not None:
                tasks.append(asyncio.create_task(forward_system_audio_dg()))
                tasks.append(asyncio.create_task(receive_deepgram_loop(dg_system_ws, "system")))
                tasks.append(asyncio.create_task(keepalive_loop(dg_system_ws)))
            if dg_mic_ws is not None:
                tasks.append(asyncio.create_task(receive_deepgram_loop(dg_mic_ws, "mic")))
                tasks.append(asyncio.create_task(keepalive_loop(dg_mic_ws)))

        # ==================== ENGINE B: GEMINI FLASH LITE VAD FALLBACK ====================
        else:
            prefix = f"Loa: {device_name.replace(' [Loopback]', '')}" if use_system else "Micro"
            await safe_send_json({
                "type": "status",
                "message": f"{prefix} • {GEMINI_MODEL} (dự phòng)",
                "engine": "gemini_vad",
            })
            utterance_queue: asyncio.Queue[tuple[str, bytes]] = asyncio.Queue(maxsize=20)
            sys_vad = VADSegmenter()
            mic_vad = VADSegmenter()

            async def process_gemini_utterances():
                try:
                    while not stop_event.is_set():
                        speaker_tag, pcm_utterance = await utterance_queue.get()
                        if stop_event.is_set():
                            break
                        await safe_send_json({
                            "type": "interim",
                            "speaker": speaker_tag,
                            "transcript": "Gemini đang nghe & dịch...",
                        })
                        transcript, translation = await transcribe_and_translate_audio_with_gemini(
                            pcm_bytes=pcm_utterance,
                            source_lang=source_lang,
                            target_lang=target_lang,
                            context=context_info,
                            glossary=glossary_info,
                            history=conversation_history,
                        )
                        if transcript:
                            await safe_send_json({
                                "type": "final_source",
                                "speaker": speaker_tag,
                                "transcript": transcript,
                            })
                            await safe_send_json({
                                "type": "final_translation",
                                "speaker": speaker_tag,
                                "transcript": transcript,
                                "translation": translation,
                            })
                        elif translation.startswith("[Lỗi"):
                            await safe_send_json({
                                "type": "status",
                                "message": translation,
                            })
                            await safe_send_json({
                                "type": "interim",
                                "speaker": speaker_tag,
                                "transcript": translation,
                            })
                        else:
                            await safe_send_json({
                                "type": "interim",
                                "speaker": speaker_tag,
                                "transcript": "Đang lắng nghe...",
                            })
                except Exception as e:
                    if not stop_event.is_set():
                        print("Gemini utterance worker error:", e)

            async def enqueue_utterance(speaker_tag: str, pcm_data: bytes):
                if utterance_queue.full():
                    try:
                        utterance_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                await utterance_queue.put((speaker_tag, pcm_data))

            async def client_message_loop_gemini():
                nonlocal context_info, glossary_info
                try:
                    while not stop_event.is_set():
                        try:
                            message = await asyncio.wait_for(client_ws.receive(), timeout=0.35)
                        except asyncio.TimeoutError:
                            if use_mic:
                                timed_out = mic_vad.check_timeout()
                                if timed_out:
                                    await enqueue_utterance("mic", timed_out)
                            continue

                        if message.get("type") == "websocket.disconnect":
                            break
                        if "bytes" in message and message["bytes"] and use_mic:
                            utt, started = mic_vad.feed(message["bytes"])
                            if started:
                                await safe_send_json({"type": "interim", "speaker": "mic", "transcript": "Đang nghe..."})
                            if utt:
                                await enqueue_utterance("mic", utt)
                        elif "text" in message and message["text"]:
                            data = json.loads(message["text"])
                            if data.get("type") == "update_context":
                                context_info = data.get("context", context_info)
                                glossary_info = data.get("glossary", glossary_info)
                            elif data.get("type") == "stop":
                                break
                except WebSocketDisconnect:
                    pass
                finally:
                    stop_event.set()

            async def forward_system_audio_gemini():
                last_level_sent = 0.0
                try:
                    while not stop_event.is_set():
                        try:
                            pcm16, level = await asyncio.wait_for(capturer.queue.get(), timeout=0.25)
                        except asyncio.TimeoutError:
                            now = time.monotonic()
                            if now - last_level_sent > 0.25:
                                last_level_sent = now
                                await safe_send_json({"type": "level", "source": "system", "level": 0.0})
                            timed_out = sys_vad.check_timeout()
                            if timed_out:
                                await enqueue_utterance("system", timed_out)
                            continue

                        utt, started = sys_vad.feed(pcm16)
                        if started:
                            await safe_send_json({"type": "interim", "speaker": "system", "transcript": "Đang nghe cuộc họp..."})
                        if utt:
                            await enqueue_utterance("system", utt)

                        now = time.monotonic()
                        if now - last_level_sent > 0.12:
                            last_level_sent = now
                            await safe_send_json({"type": "level", "source": "system", "level": round(level, 3)})
                except Exception as e:
                    if not stop_event.is_set():
                        print("System audio Gemini error:", e)

            tasks = [
                asyncio.create_task(client_message_loop_gemini()),
                asyncio.create_task(process_gemini_utterances()),
            ]
            if use_system and capturer is not None:
                tasks.append(asyncio.create_task(forward_system_audio_gemini()))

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
        for cm in live_cms:
            try:
                await cm.__aexit__(None, None, None)
            except Exception:
                pass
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
