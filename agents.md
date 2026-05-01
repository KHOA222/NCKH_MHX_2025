# Agents Guide (Tech_Project)

This file helps future agents navigate the repo quickly, avoid breaking assumptions, and pick the right entry points.

## Repository Overview
- **01_backend_server**: FastAPI backend for API, static files, and DB models.
- **02_web_streamlit**: Streamlit UI (map + report flow) talking to backend.
- **03_iot_edge_pi**: Raspberry Pi edge client (camera + ONNX inference + upload/buffer).
- **04_ai_lab_v1**: Dataset prep, augmentation, YOLO training, prediction scripts.
- **04_ai_lab_v2**: HRNet training/evaluation, metrics, and comparisons to YOLO.
- **06_documents**: Image data buckets (raw, validation, etc.).

## Primary Entry Points
- **Backend**: `01_backend_server/main.py`
  - Creates static folders, DB tables, and exposes `/api/*`.
- **Web UI**: `02_web_streamlit/app.py`
  - UI uses `BACKEND_URL = http://127.0.0.1:8000` by default.
- **Edge Pi**: `03_iot_edge_pi/main.py`
  - Uses `configs/settings.py` and `ai_inferences/models/yolo11n-pose.onnx`.

## How Modules Connect
1. Edge device captures images, runs ONNX pose inference, posts to backend.
2. Backend stores logs and serves images from `static/`.
3. Streamlit UI reads logs/images via backend API and renders them on the map.
4. AI labs are offline workflows for training/evaluation, not runtime services.

## Setup & Run (High-level)
> NOTE: Commands may need venv activation and OS-specific dependencies.

- **Backend**
  - Install: `pip install -r 01_backend_server/requirements.txt`
  - Run: `python -u 01_backend_server/main.py`

- **Web UI**
  - Install: `pip install -r 02_web_streamlit/requirements.txt`
  - Run: `streamlit run 02_web_streamlit/app.py`

- **Edge Pi**
  - Install: `pip install -r 03_iot_edge_pi/requirements`
  - Run: `python -u 03_iot_edge_pi/main.py`

- **AI Lab v2**
  - See `04_ai_lab_v2/README.md` for training/eval commands.

## Data & Paths
- Backend creates and serves static folders under `01_backend_server/static/`.
- Streamlit loads logos from absolute paths in `02_web_streamlit/logo/`.
- AI lab datasets live under `04_ai_lab_v1/*_dataset/` and `06_documents/`.
- Edge model path default: `03_iot_edge_pi/ai_inferences/models/yolo11n-pose.onnx`.

## Conventions & Notes
- Backend assumes local static directories exist and uses CORS wildcard.
- Streamlit expects backend on localhost; adjust `BACKEND_URL` if needed.
- Edge device code prints progress and buffers when offline.
- AI lab scripts are research utilities; avoid modifying without reproducing results.

## Common Agent Tasks
- **Bugfix backend API**: start at `01_backend_server/api/` and `database/`.
- **UI changes**: edit `02_web_streamlit/app.py` and keep map interactions intact.
- **Edge improvements**: update `03_iot_edge_pi/services/` and `configs/`.
- **Model work**: use `04_ai_lab_v1` for YOLO, `04_ai_lab_v2` for HRNet.

## Risks / Gotchas
- The Streamlit UI hard-codes absolute logo paths.
- The edge client assumes a local ONNX model file exists.
- Backend creates DB tables at import time; avoid side effects in tests.

## Questions to Clarify (Before Big Changes)
- Which module is in production: backend, UI, edge, or AI lab?
- Expected deployment environment (local dev, server, Pi)?
- Target dataset source and update cadence?

