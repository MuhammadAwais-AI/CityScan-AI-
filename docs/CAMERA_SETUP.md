# CityScan AI — Camera Setup Guide (`docs/CAMERA_SETUP.md`)

## Supported Camera Sources
1. **Live RTSP CCTV (`rtsp`):** Authorized IP cameras (`rtsp://user:${CAM_01_PASS}@ip:554/stream1`).
2. **USB / Integrated Webcam (`webcam`):** Index `"0"`, `"1"`, etc.
3. **Uploaded / Prerecorded Street Video (`simulated`):** Clearly labeled `SIMULATED` for demonstrations.

## Protecting RTSP Credentials
- Store passwords in `.env` (for example `CAM_01_PASSWORD=...`) and reference `${CAM_01_PASSWORD}` in `cameras.json` (both git-ignored).
- Never embed raw passwords in committed files; CityScan AI automatically masks passwords (`***`) across API responses, logs, and dashboard tables.

## Ingestion Backends (`DEFAULT_INGESTION_BACKEND`)
- `opencv`: Built-in OpenCV `VideoCapture` (default CPU fallback).
- `ffmpeg`: External `ffmpeg` subprocess downscaling FPS and resolution prior to Python memory.
- `gstreamer`: `gst-launch-1.0` / `CAP_GSTREAMER` low-latency pipeline.
- `mediamtx`: Uses `MEDIAMTX_RTSP_BASE=rtsp://127.0.0.1:8554` to fan out RTSP streams without opening multiple camera sessions. Generate starter config via `GET /api/ingestion/mediamtx-config`.
