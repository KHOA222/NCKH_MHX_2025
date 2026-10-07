# CXR Report Generation App

This Gradio app runs the local end-to-end chest X-ray report pipeline:

1. Phase 2 ConvNeXt classifier predicts 14 CheXpert-style labels.
2. Phase 3 PROFA extracts concept scores and region attention.
3. Phase 4 retrieval finds similar training reports.
4. Phi-3.5 QLoRA generates `FINDINGS` and `IMPRESSION`.

The app is a research demo only. It is not validated for clinical diagnosis or patient care.

## Artifacts

By default the app expects artifacts under:

```bash
/home/vu/PyCharmMiscProject/MIMIC/outputs
```

Override that location with:

```bash
export CXR_OUTPUTS_BASE=/path/to/outputs
```

Required files:

```text
phase2_outputs_v1/best_multiview_classifier_clean.pt
phase2_outputs_v1/phase2_metrics_and_thresholds.json
phase3_outputs_v1/phase3_profa_best.pt
phase4_outputs_v1/concept_emb_bioclinicalbert.pt
phase4_outputs_v1/retrieval_index_v1/train_vecs_norm_fp32.npy
phase4_outputs_v1/retrieval_index_v1/train_meta.parquet
phase4_llm/phi35_qlora_cxr/
```

## Setup

Use a CUDA-capable Python environment. The current LLM path uses bitsandbytes 4-bit inference and expects a CUDA GPU.

```bash
pip install -r requirements-cxr-app.txt
```

## Validate

Check local files and Python packages without loading the LLM:

```bash
python cxr_report_app.py --check
```

## Run

```bash
python cxr_report_app.py --host 0.0.0.0 --port 7860
```

Useful options:

```bash
python cxr_report_app.py --no-browser
python cxr_report_app.py --share
```

Environment overrides:

```bash
export CXR_HOST=127.0.0.1
export CXR_PORT=7861
export CXR_DEVICE=cuda
```

## Huong dan chay bang tieng Viet

Ung dung nay can cac file model/index da train san trong thu muc `outputs`. Mac dinh code dang doc tu:

```bash
/home/vu/PyCharmMiscProject/MIMIC/outputs
```

Neu ban giu dung cau truc hien tai thi khong can sua gi. Neu chuyen `outputs` sang cho khac, dat bien moi truong:

```bash
export CXR_OUTPUTS_BASE=/duong/dan/toi/outputs
```

### 1. Cai dependencies

Trong thu muc project:

```bash
cd /home/vu/PyCharmMiscProject/MIMIC
pip install -r requirements-cxr-app.txt
```

### 2. Kiem tra setup

Lenh nay chi kiem tra file artifact va package Python, chua load model LLM nang:

```bash
python cxr_report_app.py --check
```

Neu moi thu dung, ban se thay:

```text
[check] artifacts and Python dependencies are present
```

Neu thay canh bao:

```text
[check] warning: CUDA is not available; full Phi-3.5 QLoRA inference will not start.
```

thi may/session hien tai chua thay GPU CUDA. App can CUDA de load Phi-3.5 QLoRA voi bitsandbytes 4-bit.

### 3. Chay app

Khi CUDA kha dung:

```bash
CXR_DEVICE=cuda python cxr_report_app.py --host 0.0.0.0 --port 7860
```

Sau do mo trinh duyet:

```text
http://localhost:7860
```

Neu chay tren server tu xa, thay `localhost` bang IP cua server.

### 4. Chay khong tu dong mo browser

Huu ich khi chay tren server:

```bash
CXR_DEVICE=cuda python cxr_report_app.py --host 0.0.0.0 --port 7860 --no-browser
```

### 5. Doi port neu port 7860 da bi dung

```bash
CXR_DEVICE=cuda python cxr_report_app.py --host 0.0.0.0 --port 7861
```

### 6. Tao public Gradio link

Chi dung khi ban chap nhan public demo ra ngoai:

```bash
CXR_DEVICE=cuda python cxr_report_app.py --share
```

### 7. Chay nhanh khi LLM sinh report chua on

Neu Phi-3.5 QLoRA sinh report rac hoac bi quality check reject lien tuc, ban co the tam tat LLM de app tra fallback summary nhanh hon:

```bash
CXR_DEVICE=cuda CXR_LLM_ENABLED=0 python cxr_report_app.py --host 0.0.0.0 --port 7860
```

Fallback summary nay dua tren label probabilities va retrieved cases, khong phai report lam sang.

Mac dinh fallback chi dua cac label co xac suat tu `0.35` tro len vao impression. Doi nguong nay bang:

```bash
CXR_DEVICE=cuda CXR_REPORT_MIN_PROB=0.40 python cxr_report_app.py --host 0.0.0.0 --port 7860
```

### 8. Debug output LLM bi reject

Neu muon xem raw text ma LLM sinh ra truoc khi bi quality check reject:

```bash
CXR_DEVICE=cuda CXR_DEBUG_LLM=1 python cxr_report_app.py --host 0.0.0.0 --port 7860
```

Raw rejected output se in ra terminal voi prefix:

```text
[debug] rejected LLM output:
```

### 9. Kiem tra LoRA co bi hong khong

Neu raw LLM output la chuoi rac lap lai nhieu ngon ngu, hay so sanh 2 che do:

Chay voi LoRA adapter:

```bash
CXR_DEVICE=cuda CXR_DEBUG_LLM=1 CXR_USE_LORA=1 python cxr_report_app.py --host 0.0.0.0 --port 7860
```

Chay base Phi-3.5 khong gan LoRA:

```bash
CXR_DEVICE=cuda CXR_DEBUG_LLM=1 CXR_USE_LORA=0 python cxr_report_app.py --host 0.0.0.0 --port 7860
```

Neu base model sinh text binh thuong nhung LoRA sinh rac, adapter `phase4_llm/phi35_qlora_cxr` co kha nang train hong hoac khong tuong thich runtime hien tai. Khi do nen dung `CXR_LLM_ENABLED=0` cho demo nhanh, hoac retrain/kiem tra lai Phase 4 LLM.

Neu ca base model cung sinh rac, loi nam o runtime/tokenizer/model loading, can xem lai phien ban `transformers`, CUDA/bitsandbytes, hoac cache model Hugging Face.

Tren RTX 3080 nen dung `float16` cho LLM 4-bit. App da dat mac dinh la `float16`. Neu can thu dtype khac:

```bash
CXR_DEVICE=cuda CXR_LLM_DTYPE=float16 CXR_DEBUG_LLM=1 CXR_USE_LORA=0 python cxr_report_app.py --host 0.0.0.0 --port 7860
```

Chi thu `bfloat16` neu GPU/runtime ho tro tot:

```bash
CXR_DEVICE=cuda CXR_LLM_DTYPE=bfloat16 CXR_DEBUG_LLM=1 CXR_USE_LORA=0 python cxr_report_app.py --host 0.0.0.0 --port 7860
```

Neu base model van sinh rac voi 4-bit, thu tat bitsandbytes 4-bit de kiem tra quantization co phai nguyen nhan khong. Lenh nay can nhieu VRAM hon:

```bash
CXR_DEVICE=cuda CXR_LLM_DTYPE=float16 CXR_LOAD_IN_4BIT=0 CXR_DEBUG_LLM=1 CXR_USE_LORA=0 python cxr_report_app.py --host 0.0.0.0 --port 7860
```

Ket luan nhanh:

- `CXR_USE_LORA=0` + `CXR_LOAD_IN_4BIT=0` sinh binh thuong: loi nam o 4-bit/bitsandbytes.
- Base khong 4-bit van sinh rac: kiem tra lai Hugging Face cache, tokenizer/model version, hoac pin lai `transformers`.
- Base binh thuong nhung `CXR_USE_LORA=1` sinh rac: LoRA adapter co van de.

### Loi thuong gap

`Missing Python packages`

Chay lai:

```bash
pip install -r requirements-cxr-app.txt
```

`Missing required app artifacts`

Kiem tra thu muc `outputs` co du cac file checkpoint, retrieval index va LoRA adapter. Neu `outputs` nam o vi tri khac, dat lai:

```bash
export CXR_OUTPUTS_BASE=/duong/dan/toi/outputs
```

`CUDA is not available`

Kiem tra GPU:

```bash
python - <<'PY'
import torch
print(torch.cuda.is_available())
print(torch.cuda.device_count())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no cuda")
PY
```

Neu ket qua la `False`, can chay trong moi truong co NVIDIA driver/CUDA/PyTorch CUDA hoat dong.
