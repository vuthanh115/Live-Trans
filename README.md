# Saydi AI Clone — Live Meeting Translator

Ứng dụng web dịch trực tiếp cuộc họp thời gian thực sử dụng **FastAPI WebSocket** + **Deepgram Nova-2** + **Gemini 2.5 Flash**.

## Tính năng nổi bật
- **Không cần dán link Zoom/Meet/Teams**: Trên Windows, app bắt trực tiếp âm thanh loa hệ thống qua **WASAPI Loopback**.
- **3 chế độ nguồn âm thanh**: `🔊 Loa PC`, `🎧 2 chiều (Loa + Micro)`, và `🎙️ Micro`.
- **Tối ưu cho iPhone (iOS Safari + PWA)**: Tự động downsample 48kHz → 16kHz, hỗ trợ cài ra màn hình chính (*Add to Home Screen*), giữ sáng màn hình (*Wake Lock*).
- **AI Context Engine**: Nhồi ngữ cảnh cuộc họp và từ điển thuật ngữ chuyên ngành trực tiếp khi đang họp.

## 1. Chạy trên máy tính Windows (bắt loa hệ thống)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r saydi-clone/requirements.txt
.\.venv\Scripts\python.exe saydi-clone/main.py
```
Mở trình duyệt tại http://localhost:8000 → bấm **`⚙️ API Key`** để nhập `DEEPGRAM_API_KEY` và `GEMINI_API_KEY`.

## 2. Mở link HTTPS tạm thời để test Micro trên iPhone
```powershell
.\.venv\Scripts\cloudflared.exe tunnel --url http://localhost:8000
```
Mở link `https://xxxx.trycloudflare.com` trên Safari của iPhone.

## 3. Deploy lên Cloud (Render / Railway) để dùng trên iPhone mọi lúc
### Deploy lên Render (Miễn phí, tự có HTTPS)
1. Push repository này lên GitHub.
2. Vào https://dashboard.render.com → **New +** → **Blueprint** → chọn repo GitHub này (`render.yaml` đã cấu hình sẵn).
3. Nhập 2 biến môi trường `DEEPGRAM_API_KEY` và `GEMINI_API_KEY` → bấm **Apply**.
4. Mở link `https://<ten-app>.onrender.com` trên Safari iPhone → **Chia sẻ → Thêm vào Màn hình chính**.

### Deploy lên Railway
1. Push repo lên GitHub.
2. Vào https://railway.app → **New Project** → **Deploy from GitHub Repo** (`Dockerfile` và `railway.json` đã cấu hình sẵn).
3. Thêm biến môi trường `DEEPGRAM_API_KEY` và `GEMINI_API_KEY` trong tab **Variables** → tạo Public Domain HTTPS.
