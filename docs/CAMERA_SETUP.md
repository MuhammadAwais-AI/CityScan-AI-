# CityScan AI — Physical & Virtual Camera Setup Guide (`docs/CAMERA_SETUP.md`)

## Supported Camera Sources
1. **Virtual CCTV / Recorded Street Video (`simulated` / `video`):** Loop `.mp4`, `.avi`, `.mov`, or `.mkv` clips cleanly for hardware-free demonstrations.
2. **USB / Integrated Webcam (`webcam`):** Local device index `"0"`, `"1"`, etc.
3. **Live IP / RTSP CCTV (`rtsp`):** Authorized RTSP / ONVIF-backed IP cameras.

---

## 1. Testing Without a Physical Camera (Virtual CCTV Workflow)

1. Generate two test MP4 clips and run the two-virtual-camera MVP test:
   ```powershell
   .\.venv\Scripts\python.exe scripts\test_two_virtual_cameras.py --duration 3.0
   ```
2. Or configure a single virtual camera via `.env`:
   ```env
   CAMERA_ID=CAM_DEMO_001
   CAMERA_SOURCE_TYPE=video
   CAMERA_SOURCE=data/test_videos/city_test_1.mp4
   DEMO_MODE=true
   ```
3. Or upload any `.mp4`/`.avi` video directly in the dashboard under **Camera Management -> Upload Demo Video**. All virtual feeds display a **`SIMULATED`** pill and trigger a clear **DEMO MODE** banner so simulated data is never confused with physical CCTV.

---

## 2. Step-by-Step Physical RTSP & ONVIF Camera Connection

### Step A: Locate the Camera's RTSP URL
Most ONVIF-compatible IP cameras expose an H.264/H.265 sub-stream (prefer sub-streams like `640x480` at `5–15 FPS` for CPU-efficient monitoring):
- **Hikvision:** `rtsp://<user>:<password>@<ip>:554/Streaming/Channels/102` (main stream: `/101`)
- **Dahua / Amcrest:** `rtsp://<user>:<password>@<ip>:554/cam/realmonitor?channel=1&subtype=1`
- **Reolink:** `rtsp://<user>:<password>@<ip>:554/h264Preview_01_sub`
- **TP-Link Tapo / Generic ONVIF:** Enable ONVIF/RTSP account in camera mobile/web UI, or query the ONVIF `GetStreamUri` endpoint (`http://<ip>:80/onvif/media_service`), typically `rtsp://<user>:<password>@<ip>:554/stream2`.

### Step B: Protect Credentials (Mandatory)
1. Store passwords in `.env` (git-ignored), never in `cameras.json` or Git commits:
   ```env
   CAM_01_PASSWORD=YourCameraStreamPassword
   ```
2. Reference `${CAM_01_PASSWORD}` inside `cameras.json`:
   ```json
   [
     {
       "id": "CAM_STREET_01",
       "name": "Market Gate North",
       "source_type": "rtsp",
       "rtsp_url": "rtsp://admin:${CAM_01_PASSWORD}@192.168.1.50:554/Streaming/Channels/102",
       "location": "Ward 4 Market Gate",
       "camera_group": "ward-4",
       "sampling_interval_seconds": 5.0,
       "ingestion_backend": "auto",
       "is_active": true
     }
   ]
   ```
3. CityScan AI masks passwords (`rtsp://admin:***@...`) automatically in logs, API responses, and dashboard UIs (`app/security.py`).

### Step C: Ingestion Backends (`DEFAULT_INGESTION_BACKEND`)
- `opencv`: Built-in `cv2.VideoCapture` (`CAP_FFMPEG` + `CAP_PROP_BUFFERSIZE=1`). Default fallback with zero extra binaries.
- `ffmpeg`: Subprocess pipe downscaling FPS/resolution before frames enter Python RAM.
- `gstreamer`: `gst-launch-1.0` / `CAP_GSTREAMER` low-latency pipeline.
- `mediamtx`: Relays RTSP streams through MediaMTX (`MEDIAMTX_RTSP_BASE=rtsp://127.0.0.1:8554`) to prevent duplicate camera logins across workers. Generate starter YAML via `GET /api/ingestion/mediamtx-config`.

---

## 3. Troubleshooting Guide

| Symptom | Likely Cause | Fix |
|---|---|---|
| Timeout / `Connection failed` | Port `554` blocked or wrong subnet | Ping camera IP, verify TCP port `554` is reachable, keep `RTSP_TRANSPORT=tcp`. |
| Auth failure with `@` or `#` in password | Unescaped special character in RTSP URL | CityScan masks passwords with `rsplit("@", 1)`, but camera/FFmpeg URLs should URL-encode `@` as `%40` or create a dedicated alphanumeric RTSP viewer user. |
| High CPU usage per stream | Decoding 4K main stream continuously | Switch to camera sub-stream (`640x480`), keep `CAMERA_SAMPLING_INTERVAL_SECONDS=5.0`, or deploy `ffmpeg` + `mediamtx`. |
| Green / corrupt H.264 frames | UDP packet loss on Wi-Fi/WAN | Set `RTSP_TRANSPORT=tcp` (default in `.env.example`). |
| USB webcam fails to open | Wrong index or app lock | Set `source="0"` (or `"1"`), close Zoom/Teams/Browser webcam locks. |
