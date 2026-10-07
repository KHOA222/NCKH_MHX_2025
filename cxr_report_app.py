"""
CXR Report Generation — End-to-End Gradio App
Kết nối toàn bộ pipeline: Phase2 → Phase3 → Retrieval → Phi-3.5 QLoRA → Report

Cách chạy:
    pip install gradio
    python cxr_report_app.py

Yêu cầu:
    - Các checkpoint đã train xong (Phase 2, 3, 4 LLM)
    - File retrieval index đã build (Phase 4B)
    - Thư viện: torch, timm, transformers, peft, gradio, matplotlib
"""

import argparse
import importlib.util
import os, sys, json, gc, re, glob, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

# ═══════════════════════════════════════════════════════════════════
# 0. PATHS — chỉnh theo máy của bạn
# ═══════════════════════════════════════════════════════════════════
BASE         = os.getenv("CXR_OUTPUTS_BASE", "/home/vu/PyCharmMiscProject/MIMIC/outputs")
PHASE2_DIR   = f"{BASE}/phase2_outputs_v1"
PHASE3_DIR   = f"{BASE}/phase3_outputs_v1"
PHASE4_DIR   = f"{BASE}/phase4_outputs_v1"
PHASE4B_DIR  = f"{PHASE4_DIR}/retrieval_index_v1"
LLM_DIR      = f"{BASE}/phase4_llm"

PHASE2_CKPT  = f"{PHASE2_DIR}/best_multiview_classifier_clean.pt"
PHASE2_JSON  = f"{PHASE2_DIR}/phase2_metrics_and_thresholds.json"
PHASE3_CKPT  = f"{PHASE3_DIR}/phase3_profa_best.pt"
PHASE3_BANK  = f"{PHASE3_DIR}/phase3_concept_bank.json"
CONCEPT_EMB  = f"{PHASE4_DIR}/concept_emb_bioclinicalbert.pt"
TRAIN_VECS   = f"{PHASE4B_DIR}/train_vecs_norm_fp32.npy"
TRAIN_META   = f"{PHASE4B_DIR}/train_meta.parquet"
LORA_OUT     = os.getenv("CXR_LORA_OUT", f"{LLM_DIR}/phi35_qlora_cxr")
BASE_LLM     = os.getenv("CXR_BASE_LLM", "microsoft/Phi-3.5-mini-instruct")
DEFAULT_HOST = os.getenv("CXR_HOST", "0.0.0.0")
DEFAULT_PORT = int(os.getenv("CXR_PORT", "7860"))
LLM_ENABLED = os.getenv("CXR_LLM_ENABLED", "1").lower() not in {"0", "false", "no"}
USE_LORA = os.getenv("CXR_USE_LORA", "1").lower() not in {"0", "false", "no"}
LOAD_IN_4BIT = os.getenv("CXR_LOAD_IN_4BIT", "1").lower() not in {"0", "false", "no"}
REPORT_MIN_PROB = float(os.getenv("CXR_REPORT_MIN_PROB", "0.35"))
DEBUG_LLM = os.getenv("CXR_DEBUG_LLM", "0").lower() in {"1", "true", "yes"}

CHEX_LABELS = [
    "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion",
    "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax",
    "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices", "No Finding",
]
N_LABELS = len(CHEX_LABELS)

device = torch.device(os.getenv("CXR_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
print(f"[init] device = {device}")

# ═══════════════════════════════════════════════════════════════════
# 1. MODEL DEFINITIONS (copy từ notebook, giữ đúng arch)
# ═══════════════════════════════════════════════════════════════════
import timm

class MixMLPHead(nn.Module):
    def __init__(self, d_in, d_hidden=1024, n_labels=14, drop=0.1):
        super().__init__()
        self.res = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_in), nn.GELU(), nn.Dropout(drop))
        self.exp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(d_hidden, d_in), nn.Dropout(drop))
        self.fuse = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_in), nn.GELU(), nn.Dropout(drop))
        self.out = nn.Linear(d_in, n_labels)

    def forward(self, x):
        return self.out(self.fuse(x + self.res(x) + self.exp(x)))


class MultiViewClassifier(nn.Module):
    def __init__(self, backbone_name="convnext_tiny", n_labels=14):
        super().__init__()
        self.backbone  = timm.create_model(backbone_name, pretrained=False, num_classes=0)
        d = self.backbone.num_features
        self.view_score = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.head       = MixMLPHead(d, n_labels=n_labels)

    def forward(self, x_views, view_mask):
        B, V, C, H, W = x_views.shape
        imgs = x_views.view(B * V, C, H, W)
        feats = self.backbone(imgs).view(B, V, -1)
        sc = self.view_score(feats).squeeze(-1)
        sc = sc.masked_fill(~view_mask.bool(), -1e4)
        w  = torch.softmax(sc, dim=1).unsqueeze(-1)
        pooled = (feats * w).sum(dim=1)
        return self.head(pooled)


class PROFA(nn.Module):
    def __init__(self, backbone, c_back, d_model=512, k_regions=8, n_labels=14):
        super().__init__()
        self.backbone       = backbone
        self.proj_pix       = nn.Linear(c_back, d_model)
        self.region_queries = nn.Parameter(torch.randn(k_regions, d_model) * 0.02)
        self.region_attn    = nn.MultiheadAttention(d_model, num_heads=8, batch_first=True)
        self.proj_org       = nn.Linear(c_back, d_model)
        self.lab_head_org   = nn.Linear(d_model, n_labels)
        self.proj_concept   = nn.Linear(768, d_model, bias=False)

    def encode_tokens(self, x):
        feat = self.backbone(x)[0]
        B, C, h, w = feat.shape
        pix  = feat.permute(0,2,3,1).contiguous().view(B, h*w, C)
        pixD = self.proj_pix(pix)
        Q    = self.region_queries.unsqueeze(0).expand(B, -1, -1)
        reg, attn = self.region_attn(Q, pixD, pixD, need_weights=True)
        org  = feat.mean(dim=(2,3))
        orgD = self.proj_org(org)
        return orgD, reg, attn

    def concept_scores(self, reg_tok, concept_emb):
        cD   = F.normalize(self.proj_concept(concept_emb.to(reg_tok.device)), dim=-1)
        regN = F.normalize(reg_tok, dim=-1)
        return torch.einsum("bkd,nd->bkn", regN, cD)  # [B,K,N]

    def forward(self, x, concept_emb_bert):
        orgD, reg, attn = self.encode_tokens(x)
        log_org = self.lab_head_org(orgD)
        scores  = self.concept_scores(reg, concept_emb_bert)
        log_mil = scores[:, :, -N_LABELS:].max(dim=1).values * 10.0
        return {"log_org": log_org, "log_mil": log_mil, "reg_attn": attn, "reg": reg}


# ═══════════════════════════════════════════════════════════════════
# 2. LOAD ALL MODELS (explicit startup load, with clear checks)
# ═══════════════════════════════════════════════════════════════════
clf2 = None
profa = None
concept_emb_gpu = None
train_vecs = None
train_meta = None
thr_tuned = None
llm_tok = None
llm_model = None
_RESOURCES_LOADED = False


def llm_dtype():
    requested = os.getenv("CXR_LLM_DTYPE", "float16").lower()
    if requested in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if requested in {"fp16", "float16", "half"}:
        return torch.float16
    raise ValueError("CXR_LLM_DTYPE must be one of: float16, fp16, bfloat16, bf16")


def require_dependency(module_name, package_name=None):
    if importlib.util.find_spec(module_name) is None:
        pkg = package_name or module_name
        raise RuntimeError(
            f"Missing Python package '{pkg}'. Install dependencies with: "
            "pip install -r requirements-cxr-app.txt"
        )


def validate_artifacts():
    required = {
        "Phase 2 checkpoint": PHASE2_CKPT,
        "Phase 2 thresholds": PHASE2_JSON,
        "Phase 3 checkpoint": PHASE3_CKPT,
        "Concept embeddings": CONCEPT_EMB,
        "Retrieval vectors": TRAIN_VECS,
        "Retrieval metadata": TRAIN_META,
    }
    if LLM_ENABLED and USE_LORA:
        required["LoRA adapter"] = LORA_OUT
    missing = [f"{name}: {path}" for name, path in required.items() if not Path(path).exists()]
    if missing:
        joined = "\n  - ".join(missing)
        raise FileNotFoundError(f"Missing required app artifacts:\n  - {joined}")


def load_resources():
    global clf2, profa, concept_emb_gpu, train_vecs, train_meta, thr_tuned, llm_tok, llm_model
    global _RESOURCES_LOADED

    if _RESOURCES_LOADED:
        return

    validate_artifacts()
    dependencies = [
        ("pandas", "pandas"),
        ("transformers", "transformers"),
    ]
    if LLM_ENABLED and USE_LORA:
        dependencies.append(("peft", "peft"))
    if LLM_ENABLED and LOAD_IN_4BIT:
        dependencies.append(("bitsandbytes", "bitsandbytes"))
    for module_name, package_name in dependencies:
        require_dependency(module_name, package_name)

    if LLM_ENABLED and (device.type != "cuda" or not torch.cuda.is_available()):
        raise RuntimeError(
            "The Phi-3.5 QLoRA path is configured for bitsandbytes 4-bit CUDA inference. "
            "Run on a visible CUDA GPU and set CXR_DEVICE=cuda after installing a CUDA PyTorch stack, "
            "or launch with CXR_LLM_ENABLED=0 to use the non-LLM fallback report."
        )

    print("[load] Loading Phase 2 classifier...")
    _ck2 = torch.load(PHASE2_CKPT, map_location="cpu", weights_only=False)
    _backbone = _ck2.get("backbone", "convnext_tiny")
    clf2 = MultiViewClassifier(_backbone, n_labels=N_LABELS).to(device)
    clf2.load_state_dict(_ck2["model_state_dict"])
    clf2.eval()

    with open(PHASE2_JSON) as f:
        _p2info = json.load(f)
    thr_tuned = np.array([_p2info["thr_tuned"][l] for l in CHEX_LABELS], dtype=np.float32)
    print(f"  clf2 loaded | thr sample: {thr_tuned[:3]}")

    print("[load] Loading Phase 3 PROFA...")
    _ck3 = torch.load(PHASE3_CKPT, map_location="cpu", weights_only=False)
    _bb3 = timm.create_model(
        _ck3.get("backbone_name", "convnext_tiny"),
        pretrained=False,
        features_only=True,
        out_indices=(_ck3.get("out_index", 3),),
    )
    _c_back = _bb3.feature_info.channels()[0]
    profa = PROFA(
        _bb3,
        _c_back,
        d_model=int(_ck3.get("d_model", 512)),
        k_regions=int(_ck3.get("k_regions", 8)),
        n_labels=N_LABELS,
    ).to(device)
    profa.load_state_dict(_ck3["model_state_dict"])
    profa.eval()
    print("  PROFA loaded")

    print("[load] Loading concept embeddings...")
    concept_emb_gpu = torch.load(CONCEPT_EMB, map_location=device).float()
    print(f"  concept_emb shape: {concept_emb_gpu.shape}")

    print("[load] Loading retrieval index...")
    import pandas as pd

    train_vecs = np.load(TRAIN_VECS, mmap_mode="r")
    train_meta = pd.read_parquet(TRAIN_META)
    expected_dim = N_LABELS + int(concept_emb_gpu.shape[0])
    if train_vecs.shape[1] != expected_dim:
        raise ValueError(
            f"Retrieval vector dim mismatch: index has {train_vecs.shape[1]}, "
            f"but query will have {expected_dim}."
        )
    if len(train_meta) != train_vecs.shape[0]:
        raise ValueError(
            f"Retrieval metadata row mismatch: meta has {len(train_meta)}, "
            f"vectors have {train_vecs.shape[0]}."
        )
    print(f"  index: {train_vecs.shape}, meta: {train_meta.shape}")

    if not LLM_ENABLED:
        _RESOURCES_LOADED = True
        print("[load] LLM disabled via CXR_LLM_ENABLED=0; using fallback report generation")
        return

    llm_label = f"{BASE_LLM}" + (" + LoRA" if USE_LORA else "")
    print(f"[load] Loading LLM: {llm_label} (this can take ~30s)...")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if LOAD_IN_4BIT:
        from transformers import BitsAndBytesConfig
    if USE_LORA:
        from peft import PeftModel

    dtype = llm_dtype()
    print(f"  LLM dtype: {dtype}")
    model_kwargs = {
        "device_map": {"": 0},
        "trust_remote_code": True,
        "dtype": dtype,
    }
    if "phi" in BASE_LLM.lower():
        model_kwargs["attn_implementation"] = "eager"
    if LOAD_IN_4BIT:
        _bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["quantization_config"] = _bnb
    else:
        print("  4-bit quantization disabled via CXR_LOAD_IN_4BIT=0")

    tok_source = LORA_OUT if USE_LORA else BASE_LLM
    print(f"  tokenizer source: {tok_source}")
    llm_tok = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=True)
    _base_m = AutoModelForCausalLM.from_pretrained(BASE_LLM, **model_kwargs)
    _base_m.config.use_cache = False
    if USE_LORA:
        llm_model = PeftModel.from_pretrained(_base_m, LORA_OUT)
    else:
        print("  LoRA disabled via CXR_USE_LORA=0; using base LLM only")
        llm_model = _base_m
    llm_model.config.use_cache = False
    llm_model.eval()
    _RESOURCES_LOADED = True
    print(f"  LLM loaded: {llm_label}")

# ═══════════════════════════════════════════════════════════════════
# 3. IMAGE TRANSFORM
# ═══════════════════════════════════════════════════════════════════
tfm_eval = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ═══════════════════════════════════════════════════════════════════
# 4. CORE INFERENCE PIPELINE
# ═══════════════════════════════════════════════════════════════════

def step1_classify(pil_img):
    """Phase 2+3: phân loại bệnh lý và concept scoring."""
    load_resources()
    x = tfm_eval(pil_img).unsqueeze(0).to(device)

    # Phase 2
    dummy = torch.zeros_like(x)
    x_mv  = torch.stack([x, dummy], dim=1)
    vm    = torch.tensor([[1.0, 0.0]], device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type=="cuda"):
        logits2 = clf2(x_mv, vm)
        p14 = torch.sigmoid(logits2).squeeze(0).float().cpu().numpy()

    # Phase 3
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type=="cuda"):
        orgD, reg_tok, attn = profa.encode_tokens(x)
        scores = profa.concept_scores(reg_tok, concept_emb_gpu)  # [1,K,N]
        concept_max = scores[0].max(dim=0).values.float().cpu().numpy()  # [N]

    return p14, concept_max, attn


def step2_retrieve(p14, concept_max, k=5):
    """Phase 4B: cosine retrieval top-K."""
    load_resources()
    q45 = np.concatenate([p14.astype(np.float32), concept_max.astype(np.float32)])
    q45 = q45 / (np.linalg.norm(q45) + 1e-12)

    # Block cosine sim
    BLOCK = 8192
    N = train_vecs.shape[0]
    best_idx, best_sc = [], []
    for s in range(0, N, BLOCK):
        block = train_vecs[s:s+BLOCK].astype(np.float32)
        sc    = block @ q45
        top   = np.argsort(-sc)[:k]
        best_idx.extend((s + top).tolist())
        best_sc.extend(sc[top].tolist())

    order = np.argsort(-np.array(best_sc))[:k]
    idx   = [best_idx[o] for o in order]
    sims  = [best_sc[o]  for o in order]

    neighbors = train_meta.iloc[idx].copy().reset_index(drop=True)
    neighbors["sim"] = sims
    return neighbors


def clean_report_text(text, limit=900):
    text = "" if text is None else str(text)
    text = text.replace("\\n", " ").replace("\\t", " ")
    for sep in ("', '", '", "', "'] ['", '"] ["'):
        if sep in text:
            text = text.split(sep, 1)[0]
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip(" '\"[],")
    text = re.sub(r"^(findings|impression)\s*:\s*", "", text, flags=re.I).strip()
    text = re.sub(r"\s*['\"],?\s*$", "", text).strip()
    return text[:limit].strip()


def is_noisy_retrieval_snippet(text):
    lowered = clean_report_text(text, limit=500).lower()
    if not lowered:
        return True
    noisy_terms = [
        "notification:",
        "telephone",
        "discussed with",
        "m.d.",
        "discovery of the findings",
    ]
    if any(term in lowered for term in noisy_terms):
        return True
    if lowered.count("___") >= 1:
        return True
    tokens = re.findall(r"[a-z]{3,}", lowered)
    return len(tokens) < 4


def retrieved_snippets(neighbors, max_items=3, limit_each=220):
    snippets = []
    for _, row in neighbors.head(max(max_items * 3, max_items)).iterrows():
        impression = clean_report_text(row.get("impression", ""), limit=limit_each)
        findings = clean_report_text(row.get("findings", ""), limit=limit_each)
        text = impression or findings
        if not text or is_noisy_retrieval_snippet(text):
            continue
        if text.count("findings:") + text.count("impression:") > 1:
            text = re.split(r"\b(?:findings|impression)\s*:", text, flags=re.I)[0].strip()
        text = text[:limit_each].strip(" .;,:")
        if text and text.lower() not in {s.lower() for s in snippets}:
            snippets.append(text)
        if len(snippets) >= max_items:
            break
    return snippets


def degenerate_report_reason(text):
    if not text or len(text.strip()) < 20:
        return "too_short"
    lowered = text.lower()
    if "findings" not in lowered and "impression" not in lowered:
        return "missing_required_sections"
    chars = [c for c in text if not c.isspace()]
    if chars:
        ascii_ratio = sum(1 for c in chars if ord(c) < 128) / len(chars)
        if ascii_ratio < 0.92:
            return f"low_ascii_ratio:{ascii_ratio:.3f}"
    tokens = re.findall(r"[A-Za-z]{3,}", lowered)
    if len(tokens) >= 40:
        unique_ratio = len(set(tokens)) / len(tokens)
        if unique_ratio < 0.35:
            return f"low_unique_ratio:{unique_ratio:.3f}"
    return ""


def is_degenerate_report(text):
    return bool(degenerate_report_reason(text))


def fallback_report(p14, neighbors):
    threshold_pairs = [(CHEX_LABELS[i], float(p14[i])) for i, p in enumerate(p14) if p > thr_tuned[i]]
    report_pairs = [(name, prob) for name, prob in threshold_pairs if prob >= REPORT_MIN_PROB]
    low_conf_pairs = [(name, prob) for name, prob in threshold_pairs if prob < REPORT_MIN_PROB]
    report_text = ", ".join(f"{name} ({prob:.2f})" for name, prob in report_pairs)
    low_conf_text = ", ".join(f"{name} ({prob:.2f})" for name, prob in low_conf_pairs)
    snippets = retrieved_snippets(neighbors, max_items=2, limit_each=180)
    retrieval_text = " ".join(f"Retrieved case {i + 1}: {txt}." for i, txt in enumerate(snippets))

    findings_parts = []
    if report_text:
        findings_parts.append(f"Model-positive patterns above display threshold: {report_text}.")
    elif threshold_pairs:
        findings_parts.append("Only low-confidence threshold-positive model patterns were detected.")
    else:
        findings_parts.append("No model-positive abnormality exceeded tuned thresholds.")
    if low_conf_text:
        findings_parts.append(f"Lower-confidence positives: {low_conf_text}.")
    if retrieval_text:
        findings_parts.append(retrieval_text)
    else:
        findings_parts.append("No clean retrieved evidence snippet was available.")

    impression = (
        "Higher-confidence model-positive findings: " + ", ".join(name for name, _ in report_pairs) + "."
        if report_pairs
        else "No high-confidence model-positive abnormality."
    )
    return (
        "FINDINGS: " + " ".join(findings_parts) + "\n\n"
        "IMPRESSION: " + impression + "\n\n"
        "Note: Research summary generated from model predictions and retrieved reference cases; not validated for clinical use."
    )


def step3_generate(p14, neighbors):
    """Phase 4 LLM: sinh report bằng Phi-3.5 QLoRA."""
    load_resources()
    if not LLM_ENABLED:
        return fallback_report(p14, neighbors)
    SYSTEM = (
        "You are an expert radiologist. Given predicted pathology findings and "
        "retrieved clinical evidence, write a concise radiology report with "
        "FINDINGS and IMPRESSION sections."
    )
    pos_labels  = [CHEX_LABELS[i] for i, p in enumerate(p14) if p > thr_tuned[i]]
    label_str   = ", ".join(pos_labels) if pos_labels else "No significant findings"
    snippets = retrieved_snippets(neighbors, max_items=3, limit_each=220)
    evidence = "\n".join(f"- {snippet}" for snippet in snippets) or "No reliable retrieved evidence."
    instruction = (
        f"Predicted pathologies: {label_str}\n"
        f"Retrieved evidence: {evidence}\n\n"
        "Write only two sections: FINDINGS and IMPRESSION. Do not add unrelated text."
    )

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": instruction},
    ]
    prompt = llm_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = llm_tok(prompt, return_tensors="pt", add_special_tokens=False).to(llm_model.device)
    end_token_id = llm_tok.convert_tokens_to_ids("<|end|>")
    eos_token_ids = [llm_tok.eos_token_id]
    if isinstance(end_token_id, int) and end_token_id >= 0:
        eos_token_ids.append(end_token_id)
    with torch.no_grad():
        out = llm_model.generate(
            **inputs, max_new_tokens=180,
            do_sample=False,
            use_cache=False,
            repetition_penalty=1.08,
            no_repeat_ngram_size=5,
            eos_token_id=eos_token_ids,
            pad_token_id=llm_tok.eos_token_id,
        )
    report = llm_tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    report = re.sub(r"<\|.*?\|>", "", report).strip()
    reject_reason = degenerate_report_reason(report)
    if reject_reason:
        if DEBUG_LLM:
            print("[debug] LLM reject reason:", reject_reason)
            print("[debug] LLM prompt:", prompt[:2000])
            print("[debug] rejected LLM output:", report[:2000])
        return fallback_report(p14, neighbors)
    return report


def generate_heatmap(pil_img, attn):
    """Tạo GradCAM-style attention heatmap từ region attention."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    from PIL import Image as PILImage
    import io

    attn_np = attn[0].mean(dim=0).float().cpu().numpy()  # [HW]
    h = w = int(attn_np.shape[0] ** 0.5)
    attn_map = attn_np[:h*w].reshape(h, w)
    attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)

    # Resize to original
    attn_pil = PILImage.fromarray((attn_map * 255).astype(np.uint8)).resize(
        pil_img.size, PILImage.BILINEAR
    )
    attn_np2 = np.array(attn_pil) / 255.0
    overlay  = np.array(pil_img.convert("RGB")).astype(np.float32) / 255.0
    heatmap  = cm.jet(attn_np2)[:, :, :3]
    blended  = 0.55 * overlay + 0.45 * heatmap

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor="#0f1117")
    for ax, img_data, title in zip(
        axes,
        [overlay, np.clip(blended, 0, 1)],
        ["Original X-Ray", "Region Attention Heatmap"]
    ):
        ax.imshow(img_data, cmap="gray" if img_data.ndim == 2 else None)
        ax.set_title(title, color="white", fontsize=11, pad=8)
        ax.axis("off")
        ax.set_facecolor("#0f1117")
    fig.tight_layout(pad=1.0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="#0f1117")
    plt.close(fig)
    buf.seek(0)
    return PILImage.open(buf)


# ═══════════════════════════════════════════════════════════════════
# 5. GRADIO INFERENCE FUNCTION
# ═══════════════════════════════════════════════════════════════════

def run_inference(image, top_k):
    """Hàm chính được Gradio gọi."""
    if image is None:
        return "⚠️ Vui lòng upload ảnh X-quang.", "", "", None

    t0 = time.time()
    pil_img = Image.fromarray(image).convert("RGB") if not isinstance(image, Image.Image) else image

    try:
        # Step 1 — Phân loại
        p14, concept_max, attn = step1_classify(pil_img)
        t1 = time.time()

        # Format label output
        label_rows = []
        for i, (lab, prob) in enumerate(zip(CHEX_LABELS, p14)):
            flag = "✅" if prob >= thr_tuned[i] else "⬜"
            bar  = "█" * int(prob * 20) + "░" * (20 - int(prob * 20))
            label_rows.append(f"{flag} {lab:<35} {bar} {prob:.3f}")
        label_output = "\n".join(label_rows)

        # Step 2 — Retrieval
        neighbors = step2_retrieve(p14, concept_max, k=int(top_k))
        t2 = time.time()

        retrieved_info = "**Top retrieved cases:**\n"
        for i, row in neighbors.head(3).iterrows():
            retrieved_info += f"\n`Case {i+1}` (sim={row['sim']:.3f}):\n"
            retrieved_info += f"> {str(row.get('impression', ''))[:200]}...\n"

        # Step 3 — LLM generation
        report = step3_generate(p14, neighbors)
        t3 = time.time()

        # Heatmap
        heatmap_img = generate_heatmap(pil_img, attn)

        timing = f"\n\n---\n⏱ Classify: {t1-t0:.1f}s | Retrieve: {t2-t1:.1f}s | Generate: {t3-t2:.1f}s | Total: {t3-t0:.1f}s"
        return label_output, retrieved_info, report + timing, heatmap_img
    except Exception as exc:
        msg = f"Runtime error: {type(exc).__name__}: {exc}"
        return msg, "", msg, None


# ═══════════════════════════════════════════════════════════════════
# 6. GRADIO UI
# ═══════════════════════════════════════════════════════════════════
CUSTOM_CSS = """
body, .gradio-container {
    background: #ffffff !important;
    color: #1a1a1a !important;
}

textarea, .gr-text-input {
    background: #f8f9fa !important;
    color: #1a1a1a !important;
    border-color: #d1d5db !important;
    font-size: 13px !important;
}

#header {
    text-align: center;
    padding: 24px 0 12px;
    background: #f0f4ff;
    border-bottom: 2px solid #2563eb;
    margin-bottom: 16px;
}
#header h1 {
    font-size: 2rem;
    font-weight: 800;
    color: #1d4ed8;
    margin: 0;
}
#header p {
    color: #6b7280;
    font-size: 0.82rem;
    margin: 6px 0 0;
    letter-spacing: 0.06em;
}

.pipeline-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.08em;
    margin: 2px;
}

.notice {
    color: #374151;
    font-size: 11px;
    line-height: 1.6;
    border: 1px solid #d1d5db;
    padding: 10px 12px;
    background: #f9fafb;
    border-radius: 6px;
}
"""


def build_demo():
    require_dependency("gradio", "gradio")
    import gradio as gr

    with gr.Blocks(title="CXR Report Generation") as demo:
        gr.HTML("""
        <div id="header">
            <h1>⚕ CXR Report Generation</h1>
            <p>PHASE 2 · PHASE 3 · RETRIEVAL · PHI-3.5 QLoRA · END-TO-END PIPELINE</p>
            <div style="margin-top:10px">
                <span class="pipeline-badge" style="background:#dcfce7;color:#166534;border:1px solid #16a34a">ConvNeXt Classifier</span>
                <span class="pipeline-badge" style="background:#dbeafe;color:#1e40af;border:1px solid #2563eb">PROFA Concepts</span>
                <span class="pipeline-badge" style="background:#f3e8ff;color:#6b21a8;border:1px solid #9333ea">Dense Retrieval</span>
                <span class="pipeline-badge" style="background:#fef3c7;color:#92400e;border:1px solid #d97706">Phi-3.5 QLoRA</span>
            </div>
        </div>
        """)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📂 Input")
                image_input = gr.Image(
                    label="Upload Chest X-Ray (JPEG/PNG)",
                    type="pil",
                    height=320,
                    image_mode="RGB",
                )
                top_k = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=5,
                    step=1,
                    label="Top-K retrieved cases",
                )
                run_btn = gr.Button("▶  Generate Report", variant="primary", size="lg")

                gr.HTML("""
                <div class="notice">
                Research demo only. Outputs are generated by experimental models and are not
                validated for clinical diagnosis or patient care.
                </div>
                """)

            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.Tab("📋 Generated Report"):
                        report_out = gr.Textbox(
                            label="Full Report (FINDINGS + IMPRESSION)",
                            lines=14,
                            max_lines=20,
                            buttons=["copy"],
                        )

                    with gr.Tab("🏷 Label Predictions"):
                        label_out = gr.Textbox(
                            label="14 CheXpert Labels (Phase 2)",
                            lines=16,
                            max_lines=16,
                            buttons=["copy"],
                        )

                    with gr.Tab("🔍 Retrieved Evidence"):
                        retrieved_out = gr.Markdown(
                            label="Top-K retrieved cases from MIMIC-CXR",
                        )

                    with gr.Tab("🧠 Attention Heatmap"):
                        heatmap_out = gr.Image(
                            label="Region Attention (PROFA Phase 3)",
                            type="pil",
                            height=360,
                        )

        run_btn.click(
            fn=run_inference,
            inputs=[image_input, top_k],
            outputs=[label_out, retrieved_out, report_out, heatmap_out],
            show_progress="full",
        )

        gr.HTML("""
        <div style="text-align:center;padding:16px;color:#6b7280;font-size:10px;border-top:1px solid #e5e7eb;margin-top:20px">
            CXR Report Generation Pipeline · MIMIC-CXR · RTX 3080 10GB
            · Phase2: ConvNeXt-Tiny · Phase3: PROFA · Phase4: Phi-3.5-mini QLoRA
        </div>
        """)

    return demo


def parse_args():
    parser = argparse.ArgumentParser(description="Run the CXR report generation Gradio app.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind host.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port.")
    parser.add_argument("--share", action="store_true", help="Create a Gradio public link.")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser window.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate local artifacts and core dependencies without loading the LLM.",
    )
    return parser.parse_args()


def check_setup():
    validate_artifacts()
    dependencies = [
        ("numpy", "numpy"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("timm", "timm"),
        ("pandas", "pandas"),
        ("pyarrow", "pyarrow"),
        ("matplotlib", "matplotlib"),
        ("transformers", "transformers"),
        ("peft", "peft"),
        ("bitsandbytes", "bitsandbytes"),
        ("gradio", "gradio"),
    ]
    missing = [package_name for module_name, package_name in dependencies if importlib.util.find_spec(module_name) is None]
    if missing:
        raise RuntimeError(
            "Missing Python packages: "
            + ", ".join(missing)
            + "\nInstall dependencies with: pip install -r requirements-cxr-app.txt"
        )
    print("[check] artifacts and Python dependencies are present")
    print(f"[check] device={device}, cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("[check] warning: CUDA is not available; full Phi-3.5 QLoRA inference will not start.")


# ═══════════════════════════════════════════════════════════════════
# 7. LAUNCH
# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    args = parse_args()
    try:
        if args.check:
            check_setup()
        else:
            load_resources()
            demo = build_demo()
            demo.launch(
                server_name=args.host,
                server_port=args.port,
                share=args.share,
                inbrowser=not args.no_browser,
                css=CUSTOM_CSS,
            )
    except Exception as exc:
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
