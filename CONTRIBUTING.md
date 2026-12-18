# Contributing to CityScan AI

Thank you for contributing to CityScan AI!

## Development Setup

1. Clone the repository and create a Python virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```
2. Copy the local development environment template:
   ```powershell
   Copy-Item configs\dev.env.example .env
   ```
3. Run the automated test suite before making changes:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

## Security & Privacy Rules (Strict)

- **Never commit** `.env`, `cameras.json`, RTSP passwords, SMTP credentials, API keys, `.db`/`.sqlite` databases, `.pt` model weights, or private evidence JPGs/videos.
- Use `app.security.mask_rtsp_url()` and `app.security.redact_credentials()` whenever logging or returning camera URLs.
- Keep `CORS_ALLOWED_ORIGINS` scoped to explicit origins rather than wildcard `*` in production configs.

## Engineering Standards

- Keep modules decoupled (`app/cv_engine/` for ingestion & inference, `app/services/` for orchestration, `app/database/` for persistence, `app/main.py` for REST transport).
- Never fabricate AI detections or claim accuracy/throughput without reproducible tests or benchmarks.
- Add or update tests in `tests/` for any new endpoint, database migration, ingestion backend, or service rule.
- Ensure all `pytest` tests pass cleanly before opening a pull request.
