# %% [markdown]
# # CXR Report Generation - App Artifact Pipeline
# 
# Notebook này đã được sắp xếp lại để chạy tuần tự và tạo đúng artifact mà `cxr_report_app.py` cần.
# 
# Output chính:
# - `outputs/phase2_outputs_v1/best_multiview_classifier_clean.pt`
# - `outputs/phase2_outputs_v1/phase2_metrics_and_thresholds.json`
# - `outputs/phase3_outputs_v1/phase3_profa_best.pt`
# - `outputs/phase3_outputs_v1/phase3_concept_bank.json`
# - `outputs/phase4_outputs_v1/concept_emb_bioclinicalbert.pt`
# - `outputs/phase4_outputs_v1/retrieval_index_v1/train_vecs_norm_fp32.npy`
# - `outputs/phase4_outputs_v1/retrieval_index_v1/train_meta.parquet`
# - `outputs/phase4_llm/phi35_qlora_cxr/`
# 
# Chạy từ trên xuống dưới. Nếu chỉ muốn kiểm tra artifact đã có, có thể chạy tới cell validation/evaluation cuối.
# %%
# ============================================================
# LOCAL CONFIG — chạy trên local thay vì Kaggle
# Chỉ cần sửa LOCAL_BASE nếu project ở chỗ khác
# ============================================================
import os, sys
import torch
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
from pathlib import Path

LOCAL_BASE = "/home/vu/PyCharmMiscProject/MIMIC"
LOCAL_WORK = "/home/vu/PyCharmMiscProject/MIMIC/outputs"

# Override tất cả Kaggle paths
os.environ["KAGGLE_WORKING"] = LOCAL_WORK
_PATH_MAP = {
    "/home/vu/PyCharmMiscProject/MIMIC/outputs": LOCAL_WORK,
    "/kaggle/input/chest-xrays-indiana-university": "/home/vu/PyCharmMiscProject/MIMIC/chest-xrays-indiana-university",
}

# Monkey-patch builtins.open không cần thiết — chỉ cần tạo thư mục output
for d in [
    f"{LOCAL_WORK}/phase1_outputs_v2",
    f"{LOCAL_WORK}/phase2_outputs_v1",
    f"{LOCAL_WORK}/phase3_outputs_v1",
    f"{LOCAL_WORK}/phase4_outputs_v1",
]:
    Path(d).mkdir(parents=True, exist_ok=True)

# Shorthand variables — các cell sau dùng trực tiếp
PHASE1_DIR = f"{LOCAL_WORK}/phase1_outputs_v2"
PHASE2_DIR = f"{LOCAL_WORK}/phase2_outputs_v1"
PHASE3_DIR = f"{LOCAL_WORK}/phase3_outputs_v1"
PHASE4_DIR = f"{LOCAL_WORK}/phase4_outputs_v1"
OUT_DIR    = PHASE1_DIR

# IU dataset (optional — bỏ qua nếu chưa có)
IU_BASE        = "/home/vu/PyCharmMiscProject/MIMIC/chest-xrays-indiana-university"
IU_REPORTS_CSV = f"{IU_BASE}/indiana_reports.csv"
IU_PROJ_CSV    = f"{IU_BASE}/indiana_projections.csv"

# MIMIC paths (đã đúng trong cell 5, nhưng define lại ở đây cho chắc)
MIMIC_BASE      = f"{LOCAL_BASE}/mimic-cxr/01_raw_data/official_data_iccv_final"
MIMIC_TRAIN_CSV = f"{LOCAL_BASE}/mimic-cxr/01_raw_data/mimic_cxr_aug_train.csv"
MIMIC_VAL_CSV   = f"{LOCAL_BASE}/mimic-cxr/01_raw_data/mimic_cxr_aug_validate.csv"

# RTX 3080 10GB — giới hạn batch size để tránh OOM
BATCH_SIZE_TRAIN = 16   # giảm xuống 8 nếu OOM
BATCH_SIZE_INFER = 32

RUN_LABEL_IU = True

print(f"✓ Local mode: {LOCAL_WORK}")
print(f"✓ GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"✓ VRAM: {round(torch.cuda.get_device_properties(0).total_memory/1e9,1)} GB" if torch.cuda.is_available() else "")
print(f"✓ IU dataset: {'found' if RUN_LABEL_IU else 'not found — skipped'}")


# %%
# ============================================================
# NOTEBOOK UTILS — progress, plots, and cleanup
# ============================================================
from pathlib import Path
import gc, json, os, math
os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

try:
    import matplotlib.pyplot as plt
except Exception as _plot_exc:
    plt = None
    print('matplotlib unavailable:', _plot_exc)

REPORT_PLOT_DIR = Path('/home/vu/PyCharmMiscProject/MIMIC/outputs/report_plots')
REPORT_PLOT_DIR.mkdir(parents=True, exist_ok=True)


def _safe_name(name: str) -> str:
    return ''.join(c if c.isalnum() or c in '-_.' else '_' for c in str(name))


def save_plot(name: str, phase: str = 'common'):
    if plt is None:
        return None
    out_dir = REPORT_PLOT_DIR / phase
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'{_safe_name(name)}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches='tight')
    print('Saved plot:', path)
    return path


def show_or_close(show: bool = True):
    if plt is None:
        return
    backend = str(plt.get_backend()).lower()
    if show and 'agg' not in backend:
        plt.show()
    else:
        plt.close()


def cleanup_gpu(*names):
    g = globals()
    removed = []
    for name in names:
        if name in g:
            try:
                del g[name]
                removed.append(name)
            except Exception:
                pass
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
            free, total = torch.cuda.mem_get_info()
            print(f'GPU free after cleanup: {free/1e9:.2f}/{total/1e9:.2f} GB')
    except Exception:
        pass
    if removed:
        print('Released:', ', '.join(removed))


def hist_series(values, title, xlabel, filename, phase, bins=40):
    if plt is None:
        return None
    vals = pd.Series(values).replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if vals.empty:
        print('Skip plot, no values:', title)
        return None
    plt.figure(figsize=(7, 4))
    vmin, vmax = float(vals.min()), float(vals.max())
    if len(vals) < 2 or not np.isfinite(vmin) or not np.isfinite(vmax):
        plot_bins = 1
    elif np.isclose(vmin, vmax):
        pad = max(abs(vmin) * 1e-3, 1e-6)
        plot_bins = np.linspace(vmin - pad, vmax + pad, 6)
    else:
        plot_bins = min(bins, max(5, int(np.sqrt(len(vals)))))
    plt.hist(vals, bins=plot_bins, alpha=0.85)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel('Count')
    path = save_plot(filename, phase)
    show_or_close()
    return path


def barh_series(series, title, xlabel, filename, phase, top_n=30):
    if plt is None:
        return None
    s = pd.Series(series).dropna().sort_values(ascending=True).tail(top_n)
    if s.empty:
        print('Skip plot, no values:', title)
        return None
    plt.figure(figsize=(9, max(4, 0.28 * len(s))))
    plt.barh(s.index.astype(str), s.values)
    plt.title(title)
    plt.xlabel(xlabel)
    path = save_plot(filename, phase)
    show_or_close()
    return path

print('Notebook utility helpers ready. Plot dir:', REPORT_PLOT_DIR)


# %%
!pip -q install -U timm transformers huggingface_hub pyarrow tqdm

# %%
import warnings

warnings.filterwarnings("ignore")

import logging
logging.getLogger("nltk").setLevel(logging.ERROR)
logging.getLogger("bllipparser").setLevel(logging.ERROR)

# %%
import os

os.environ['PYTHONWARNINGS'] = 'ignore'

# %%
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("Tokenizer parallelism disabled. The warning should be gone now.")

# %% [markdown]
# ## Phase 1 - Data Preparation And CheXbert Labeling
# %%
import os, re, ast, glob, math, json, random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

import timm
from torch.utils.data import Dataset, DataLoader

from transformers import BertModel, AutoTokenizer
from huggingface_hub import hf_hub_download

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# -------------------------
# Kaggle dataset paths (edit only if yours differs)
# -------------------------
MIMIC_BASE = "/home/vu/PyCharmMiscProject/MIMIC/mimic-cxr/01_raw_data/official_data_iccv_final"
MIMIC_TRAIN_CSV = "/home/vu/PyCharmMiscProject/MIMIC/mimic-cxr/01_raw_data/mimic_cxr_aug_train.csv"
MIMIC_VAL_CSV   = "/home/vu/PyCharmMiscProject/MIMIC/mimic-cxr/01_raw_data/mimic_cxr_aug_validate.csv"

# Paths set by local config cell (cell 0) — do not override
# IU_BASE, IU_REPORTS_CSV, IU_PROJ_CSV, OUT_DIR already defined above
IU_IMAGES_DIR = None  # auto-detect below
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

# -------------------------
# Run toggles
# -------------------------
RUN_LABEL_MIMIC = True
RUN_LABEL_IU = RUN_LABEL_IU  # controlled by local config (False if IU dataset not found)
RUN_SMOKE_TRAIN_IMAGE_CLASSIFIER = True

# Speed toggles (set None to run full)
LIMIT_MIMIC_TRAIN = None   # e.g. 5000 for quick debug, None for full
LIMIT_MIMIC_VAL   = None   # e.g. 200, None for full

# Smoke train config
SMOKE_TRAIN_N = 12000
SMOKE_VAL_N = 500
SMOKE_EPOCHS = 2

print("OUT_DIR:", OUT_DIR)

# %%
def parse_list_field(x):
    """Parse stringified python list from CSV. Returns list[str]."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    if isinstance(x, list):
        return x
    s = str(x).strip()
    if s in ("", "[]", "nan", "None"):
        return []
    try:
        v = ast.literal_eval(s)
        return v if isinstance(v, list) else []
    except Exception:
        return []

def first_existing_path(rel_list, base_dir):
    """Return first existing joined path for rel paths in rel_list, else None."""
    for rel in rel_list:
        if rel is None:
            continue
        rel = str(rel).strip()
        if rel == "":
            continue
        p = os.path.join(base_dir, rel)
        if os.path.exists(p):
            return p
    return None

def build_best_paths_mimic(df, base_dir):
    """
    Builds:
      - best_frontal_path: prefer PA then AP (first existing)
      - best_lateral_path: from Lateral list (first existing)
    """
    best_frontal = []
    best_lat = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="building paths (mimic)"):
        pa_list = parse_list_field(row.get("PA", None))
        ap_list = parse_list_field(row.get("AP", None))
        lat_list = parse_list_field(row.get("Lateral", None))

        p_front = first_existing_path(pa_list, base_dir)
        if p_front is None:
            p_front = first_existing_path(ap_list, base_dir)

        p_lat = first_existing_path(lat_list, base_dir)
        best_frontal.append(p_front)
        best_lat.append(p_lat)

    df = df.copy()
    df["best_frontal_path"] = best_frontal
    df["best_lateral_path"] = best_lat
    return df

def autodetect_iu_images_dir(iu_base):
    # common Kaggle layouts
    candidates = [
        f"{iu_base}/images",
        f"{iu_base}/Images",
        f"{iu_base}/images/images",
        f"{iu_base}/images/images_normalized",
    ]
    for c in candidates:
        if os.path.isdir(c) and len(os.listdir(c)) > 10:
            return c
    # fallback: find a directory that contains many .png
    hits = glob.glob(f"{iu_base}/**/*.png", recursive=True)
    if hits:
        return str(Path(hits[0]).parent)
    return None

# %%
print("Loading MIMIC CSVs...")
df_mimic_train = pd.read_csv(MIMIC_TRAIN_CSV)
df_mimic_val   = pd.read_csv(MIMIC_VAL_CSV)

print("MIMIC train rows:", len(df_mimic_train), "val rows:", len(df_mimic_val))

if LIMIT_MIMIC_TRAIN is not None:
    df_mimic_train = df_mimic_train.sample(LIMIT_MIMIC_TRAIN, random_state=SEED).reset_index(drop=True)
if LIMIT_MIMIC_VAL is not None:
    df_mimic_val = df_mimic_val.sample(LIMIT_MIMIC_VAL, random_state=SEED).reset_index(drop=True)

df_mimic_train = build_best_paths_mimic(df_mimic_train, MIMIC_BASE)
df_mimic_val   = build_best_paths_mimic(df_mimic_val, MIMIC_BASE)

print("Train with frontal image:", df_mimic_train["best_frontal_path"].notna().mean())
print("Val with frontal image:", df_mimic_val["best_frontal_path"].notna().mean())

# keep text column name consistent
TEXT_COL = "text" if "text" in df_mimic_train.columns else "text_augment"
print("Using text column:", TEXT_COL)

# %%
CHEX_LABELS = [
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
    "No Finding",
]

def _extract_state_dict(ckpt_obj):
    if isinstance(ckpt_obj, dict):
        for k in ["state_dict", "model_state_dict", "model_state", "model"]:
            if k in ckpt_obj and isinstance(ckpt_obj[k], dict):
                return ckpt_obj[k]
    return ckpt_obj

def _strip_module_prefix(sd):
    out = {}
    for k, v in sd.items():
        out[k[len("module."):]] = v if k.startswith("module.") else v
    # above line doesn't rewrite keys if no prefix; fix properly:
    out = {}
    for k, v in sd.items():
        if k.startswith("module."):
            out[k[len("module."):]] = v
        else:
            out[k] = v
    return out

def _infer_head_dims(sd, n_heads=14):
    dims = []
    for i in range(n_heads):
        wkey = f"linear_heads.{i}.weight"
        if wkey not in sd:
            raise KeyError(f"Missing {wkey} in checkpoint. Head keys not found.")
        dims.append(sd[wkey].shape[0])
    return dims

class CheXbertFromCheckpoint(nn.Module):
    def __init__(self, head_dims, base_bert="bert-base-uncased"):
        super().__init__()
        self.bert = BertModel.from_pretrained(base_bert)
        hid = self.bert.config.hidden_size
        self.linear_heads = nn.ModuleList([nn.Linear(hid, d) for d in head_dims])

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        cls = out.last_hidden_state[:, 0, :]  # CLS embedding [B,H]
        return [head(cls) for head in self.linear_heads]  # list of [B, d_i]

print("Downloading CheXbert checkpoint (HF cache)... (Kaggle internet ON)")
chexbert_ckpt_path = hf_hub_download(repo_id="StanfordAIMI/RRG_scorers", filename="chexbert.pth")
print("chexbert_ckpt_path:", chexbert_ckpt_path)

ckpt = torch.load(chexbert_ckpt_path, map_location="cpu")
sd = _strip_module_prefix(_extract_state_dict(ckpt))
head_dims = _infer_head_dims(sd, n_heads=14)
print("Inferred head_dims:", head_dims)

chexbert = CheXbertFromCheckpoint(head_dims=head_dims).to(device).eval()

# STRICT load (this must NOT mismatch)
try:
    chexbert.load_state_dict(sd, strict=True)
    print("CheXbert STRICT load OK ✅")
except Exception as e:
    print("CheXbert STRICT load FAILED ❌")
    raise

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# %%
@torch.no_grad()
def chexbert_predict_classids(texts, max_len=256):
    toks = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt"
    ).to(device)

    logits_list = chexbert(**toks)  # list length 14
    # class id per head
    class_ids = []
    for lg in logits_list:
        class_ids.append(lg.argmax(dim=-1).detach().cpu().numpy())  # [B]
    return np.stack(class_ids, axis=1)  # [B,14]

def classid_to_chex_value(cid):
    # CheXbert convention: 0=blank, 1=positive, 2=negative, 3=uncertain
    if cid == 0:  return np.nan
    if cid == 1:  return 1.0
    if cid == 2:  return 0.0
    if cid == 3:  return -1.0
    return np.nan

def decode_row(vals):
    # vals: [14] of np.nan/1/0/-1
    out = {}
    for i, name in enumerate(CHEX_LABELS):
        out[name] = vals[i]
    return out

tests = [
    "No acute cardiopulmonary abnormality.",
    "There is a large right pneumothorax.",
    "No pneumothorax is seen.",
    "Cannot exclude a small pleural effusion."
]

cids = chexbert_predict_classids(tests)
print("CheXbert class-ids shape:", cids.shape)

vals = np.vectorize(classid_to_chex_value)(cids)
for t, v in zip(tests, vals):
    print("\nTEXT:", t)
    # print a few key labels for sanity
    for k in ["No Finding", "Pneumothorax", "Pleural Effusion", "Consolidation", "Pneumonia"]:
        print(f"  {k:18s} -> {decode_row(v)[k]}")


# %%
@torch.no_grad()
def label_df_chexbert(df: pd.DataFrame, text_col: str, batch_size=32, max_len=256):
    texts = df[text_col].fillna("").astype(str).tolist()
    all_vals = []

    for i in tqdm(range(0, len(texts), batch_size), desc="CheXbert labeling"):
        chunk = texts[i:i+batch_size]
        cids = chexbert_predict_classids(chunk, max_len=max_len)  # [b,14]
        vals = np.vectorize(classid_to_chex_value)(cids)          # [b,14]
        all_vals.append(vals)

    all_vals = np.concatenate(all_vals, axis=0)  # [N,14]
    out = df.copy()
    for j, name in enumerate(CHEX_LABELS):
        out[name] = all_vals[:, j]
    return out

def prevalence_pos_or_uncertain(df):
    # pos_or_uncertain: count (==1 or ==-1)
    prev = {}
    for name in CHEX_LABELS:
        x = df[name].to_numpy()
        prev[name] = float(np.nanmean((x == 1.0) | (x == -1.0)))
    return prev


# %%
# ------------------------
# MIMIC labeling
# ------------------------
if RUN_LABEL_MIMIC:
    df_train_lab = df_mimic_train.copy()
    df_val_lab   = df_mimic_val.copy()

    # label only rows with text (still ok if empty, but keep consistent)
    df_train_lab = label_df_chexbert(df_train_lab, TEXT_COL, batch_size=32, max_len=256)
    df_val_lab   = label_df_chexbert(df_val_lab, TEXT_COL, batch_size=32, max_len=256)

    train_out = f"{OUT_DIR}/mimic_train_chexbert.parquet"
    val_out   = f"{OUT_DIR}/mimic_val_chexbert.parquet"
    df_train_lab.to_parquet(train_out, index=False)
    df_val_lab.to_parquet(val_out, index=False)

    print("Saved:")
    print(" ", train_out)
    print(" ", val_out)

    print("\nLabel prevalence (pos_or_uncertain) on TRAIN:")
    prev = prevalence_pos_or_uncertain(df_train_lab)
    for k, v in prev.items():
        print(f"{k:28s} prevalence={v:.4f}")

# ------------------------
# IU labeling
# ------------------------
if RUN_LABEL_IU:
    IU_IMAGES_DIR = autodetect_iu_images_dir(IU_BASE)
    print("IU_IMAGES_DIR:", IU_IMAGES_DIR)

    df_iu_rep = pd.read_csv(IU_REPORTS_CSV)
    df_iu_proj = pd.read_csv(IU_PROJ_CSV)

    # Build best frontal/lateral per uid using projections
    # projection: "Frontal"/"Lateral"
    front_map = {}
    lat_map = {}
    for uid, g in df_iu_proj.groupby("uid"):
        g = g.copy()
        fr = g[g["projection"].str.lower() == "frontal"]["filename"].tolist()
        la = g[g["projection"].str.lower() == "lateral"]["filename"].tolist()
        front_map[uid] = fr
        lat_map[uid] = la

    best_front = []
    best_lat = []
    for _, row in tqdm(df_iu_rep.iterrows(), total=len(df_iu_rep), desc="building paths (iu)"):
        uid = row["uid"]
        fr_list = front_map.get(uid, [])
        la_list = lat_map.get(uid, [])
        p_front = first_existing_path(fr_list, IU_IMAGES_DIR)
        p_lat   = first_existing_path(la_list, IU_IMAGES_DIR)
        best_front.append(p_front)
        best_lat.append(p_lat)

    df_iu_rep["best_frontal_path"] = best_front
    df_iu_rep["best_lateral_path"] = best_lat

    # Build text: Findings + Impression (and optionally indication)
    def safe_str(x):
        return "" if (x is None or (isinstance(x, float) and np.isnan(x))) else str(x)

    iu_text = []
    for _, r in df_iu_rep.iterrows():
        ind = safe_str(r.get("indication", ""))
        fin = safe_str(r.get("findings", ""))
        imp = safe_str(r.get("impression", ""))
        # keep a stable structure (helps labeler)
        t = f"Indication: {ind}\nFindings: {fin}\nImpression: {imp}"
        iu_text.append(t)
    df_iu_rep["full_text"] = iu_text

    df_iu_lab = label_df_chexbert(df_iu_rep, "full_text", batch_size=64, max_len=256)

    iu_out = f"{OUT_DIR}/iu_chexbert.parquet"
    df_iu_lab.to_parquet(iu_out, index=False)
    print("Saved:", iu_out)

print("\nDONE labeling. Files now in:", OUT_DIR)
print(os.listdir(OUT_DIR))


# %%
def make_binary_targets(df: pd.DataFrame, policy="pos_or_uncertain"):
    # returns y (N,14) in {0,1}
    arr = df[CHEX_LABELS].to_numpy()
    if policy == "pos_or_uncertain":
        y = ((arr == 1.0) | (arr == -1.0)).astype(np.float32)
    elif policy == "pos_only":
        y = (arr == 1.0).astype(np.float32)
    else:
        raise ValueError("policy must be pos_or_uncertain or pos_only")
    # NaNs produce False in comparisons; fine.
    return y

def build_transforms(img_size=224):
    import torchvision.transforms as T
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
    ])

class MIMICCheXDataset(Dataset):
    def __init__(self, df: pd.DataFrame, y: np.ndarray, transform):
        self.df = df.reset_index(drop=True)
        self.y = torch.from_numpy(y).float()
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        p = self.df.loc[idx, "best_frontal_path"]
        img = Image.open(p).convert("RGB")
        img = self.transform(img)
        return img, self.y[idx]

class MixMLPHead(nn.Module):
    def __init__(self, d_in: int, d_hidden: int = 1024, n_labels: int = 14, drop: float = 0.1):
        super().__init__()
        self.res = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_in),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.exp = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_hidden, d_in),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_in),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.out = nn.Linear(d_in, n_labels)

    def forward(self, x):
        x2 = x + self.res(x) + self.exp(x)
        x2 = self.fuse(x2)
        return self.out(x2)

class FrozenBackboneClassifier(nn.Module):
    def __init__(self, backbone_name="resnet50", n_labels=14):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0, global_pool="avg")
        d = self.backbone.num_features
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.head = MixMLPHead(d_in=d, d_hidden=1024, n_labels=n_labels)

    def forward(self, x):
        feat = self.backbone(x)
        return self.head(feat)

def multilabel_f1(y_true: np.ndarray, y_prob: np.ndarray, thr=0.5):
    y_pred = (y_prob >= thr).astype(np.int32)
    eps = 1e-9

    tp = (y_true * y_pred).sum()
    fp = ((1 - y_true) * y_pred).sum()
    fn = (y_true * (1 - y_pred)).sum()
    p = tp / (tp + fp + eps)
    r = tp / (tp + fn + eps)
    f1_micro = 2 * p * r / (p + r + eps)

    f1s = []
    for k in range(y_true.shape[1]):
        yt = y_true[:, k]
        yp = y_pred[:, k]
        tp = (yt * yp).sum()
        fp = ((1 - yt) * yp).sum()
        fn = (yt * (1 - yp)).sum()
        p = tp / (tp + fp + eps)
        r = tp / (tp + fn + eps)
        f1s.append(2 * p * r / (p + r + eps))
    f1_macro = float(np.mean(f1s))
    return {"f1_micro": float(f1_micro), "f1_macro": float(f1_macro)}

def run_smoke_train(df_train_lab: pd.DataFrame, df_val_lab: pd.DataFrame):
    # Filter must-have image path
    df_train_lab = df_train_lab[df_train_lab["best_frontal_path"].notna()].reset_index(drop=True)
    df_val_lab   = df_val_lab[df_val_lab["best_frontal_path"].notna()].reset_index(drop=True)

    df_tr = df_train_lab.sample(min(SMOKE_TRAIN_N, len(df_train_lab)), random_state=SEED).reset_index(drop=True)
    df_va = df_val_lab.sample(min(SMOKE_VAL_N, len(df_val_lab)), random_state=SEED).reset_index(drop=True)

    y_tr = make_binary_targets(df_tr, policy="pos_or_uncertain")
    y_va = make_binary_targets(df_va, policy="pos_or_uncertain")

    tfm = build_transforms(224)
    ds_tr = MIMICCheXDataset(df_tr, y_tr, tfm)
    ds_va = MIMICCheXDataset(df_va, y_va, tfm)

    dl_tr = DataLoader(ds_tr, batch_size=32, shuffle=True, num_workers=0, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    model = FrozenBackboneClassifier("resnet50", n_labels=14).to(device)
    opt = torch.optim.AdamW(model.head.parameters(), lr=2e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())
    loss_fn = nn.BCEWithLogitsLoss()

    best_macro = -1.0
    best_path = f"{OUT_DIR}/smoke_classifier_best.pt"

    for epoch in range(1, SMOKE_EPOCHS + 1):
        model.train()
        tr_losses = []
        for x, y in tqdm(dl_tr, desc=f"train epoch {epoch}"):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits = model(x)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_losses.append(loss.item())

        model.eval()
        probs = []
        ys = []
        with torch.no_grad():
            for x, y in tqdm(dl_va, desc=f"eval epoch {epoch}"):
                x = x.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    logits = model(x)
                    p = torch.sigmoid(logits).float().cpu().numpy()
                probs.append(p)
                ys.append(y.numpy())

        probs = np.concatenate(probs, axis=0)
        ys = np.concatenate(ys, axis=0)
        m = multilabel_f1(ys, probs, thr=0.5)

        print(f"\nEpoch {epoch}: train_loss={np.mean(tr_losses):.4f}  val_f1_micro={m['f1_micro']:.4f}  val_f1_macro={m['f1_macro']:.4f}")

        if m["f1_macro"] > best_macro:
            best_macro = m["f1_macro"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": m}, best_path)

    print("\nSaved best smoke classifier:", best_path)
    ck = torch.load(best_path, map_location="cpu")
    print("Best epoch:", ck["epoch"], "metrics:", ck["metrics"])

# Load labeled data from disk (ensures we're using the new v2 labels)
df_train_lab = pd.read_parquet(f"{OUT_DIR}/mimic_train_chexbert.parquet")
df_val_lab   = pd.read_parquet(f"{OUT_DIR}/mimic_val_chexbert.parquet")

if RUN_SMOKE_TRAIN_IMAGE_CLASSIFIER and RUN_LABEL_MIMIC:
    run_smoke_train(df_train_lab, df_val_lab)

print("\nDONE. Phase-1 artifacts in:", OUT_DIR)
print("Files:", os.listdir(OUT_DIR))


# %%
# ============================================================
# PHASE 1 PLOTS — data coverage and CheXbert labels
# ============================================================
phase = 'phase1'
if plt is None:
    print('matplotlib unavailable, skip Phase 1 plots')
else:
    # Dataset sizes
    sizes = {}
    for name in ['df_mimic_train', 'df_mimic_val', 'df_iu']:
        if name in globals():
            try:
                sizes[name] = len(globals()[name])
            except Exception:
                pass
    if sizes:
        plt.figure(figsize=(6, 4))
        plt.bar(list(sizes.keys()), list(sizes.values()))
        plt.title('Phase 1 - Dataset Rows')
        plt.ylabel('Rows')
        save_plot('dataset_rows', phase)
        show_or_close()

    # Frontal/lateral image availability
    rows = []
    for df_name in ['df_mimic_train', 'df_mimic_val']:
        if df_name in globals():
            df = globals()[df_name]
            for col in ['best_frontal_path', 'best_lateral_path']:
                if col in df.columns:
                    rows.append({'split': df_name, 'view': col, 'available_frac': float(df[col].notna().mean())})
    if rows:
        cov = pd.DataFrame(rows)
        pivot = cov.pivot(index='split', columns='view', values='available_frac')
        pivot.plot(kind='bar', figsize=(7, 4))
        plt.title('Phase 1 - Image View Availability')
        plt.ylabel('Fraction')
        plt.ylim(0, 1)
        save_plot('image_view_availability', phase)
        show_or_close()

    # CheXbert prevalence if labels exist
    for df_name in ['df_mimic_train', 'df_mimic_val', 'df_all', 'df_holdout']:
        if df_name in globals() and 'CHEX_LABELS' in globals():
            df = globals()[df_name]
            cols = [c for c in CHEX_LABELS if c in df.columns]
            if cols:
                prevalence = ((df[cols] == 1.0) | (df[cols] == -1.0)).mean().sort_values()
                barh_series(prevalence, f'Phase 1 - Positive/Uncertain Prevalence ({df_name})', 'Fraction', f'chexbert_prevalence_{df_name}', phase)
                missing = df[cols].isna().mean().sort_values()
                barh_series(missing, f'Phase 1 - Missing Label Fraction ({df_name})', 'Fraction', f'chexbert_missing_{df_name}', phase)
                break


# %% [markdown]
# ## Phase 2 - Multi-view ConvNeXt Classifier
# %%
import os, math, json, random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from tqdm.auto import tqdm

import timm
from timm.data import resolve_data_config, create_transform
from sklearn.metrics import roc_auc_score, average_precision_score

# %%
# -----------------------
# Config
# -----------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

PHASE1_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase1_outputs_v2"   # <- change if your Phase-1 OUT_DIR differs
PHASE2_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase2_outputs_v1"
Path(PHASE2_DIR).mkdir(parents=True, exist_ok=True)
print("PHASE1_DIR:", PHASE1_DIR)
print("PHASE2_DIR:", PHASE2_DIR)

# Labels (CheXpert 14) - keep this order consistent everywhere
CHEX_LABELS = [
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
    "No Finding",
]
N_LABELS = len(CHEX_LABELS)

# Training knobs (T4-friendly)
BACKBONE_NAME = "convnext_tiny"   # good default
IMG_SIZE = 224

BATCH_SIZE = 64
NUM_WORKERS = 4

EPOCHS = 6
WARMUP_EPOCHS = 1  # head-only
LR_HEAD = 2e-3
LR_BACKBONE = 2e-5
WEIGHT_DECAY = 1e-4

# for speed / debugging
TRAIN_FRAC = 1.0      # set 0.3 if you want quick test
VAL_FRAC = 0.08       # subject-wise val split fraction from train parquet

AMP = True


# %%
train_pq = os.path.join(PHASE1_DIR, "mimic_train_chexbert.parquet")
holdout_pq = os.path.join(PHASE1_DIR, "mimic_val_chexbert.parquet")  # Kaggle validate.csv labeling output

assert os.path.exists(train_pq), f"Missing: {train_pq}"
assert os.path.exists(holdout_pq), f"Missing: {holdout_pq}"

df_all = pd.read_parquet(train_pq)
df_holdout = pd.read_parquet(holdout_pq)

print("Loaded df_all:", df_all.shape, "df_holdout:", df_holdout.shape)

# Ensure required columns exist
need_cols = ["subject_id", "best_frontal_path"] + CHEX_LABELS
for c in need_cols:
    assert c in df_all.columns, f"Missing column in df_all: {c}"
for c in ["best_frontal_path"] + CHEX_LABELS:
    assert c in df_holdout.columns, f"Missing column in df_holdout: {c}"

# optional lateral
if "best_lateral_path" not in df_all.columns:
    df_all["best_lateral_path"] = None
if "best_lateral_path" not in df_holdout.columns:
    df_holdout["best_lateral_path"] = None

# Filter rows with existing frontal files
def file_exists(p):
    return isinstance(p, str) and len(p) > 0 and os.path.exists(p)

df_all = df_all[df_all["best_frontal_path"].apply(file_exists)].reset_index(drop=True)
df_holdout = df_holdout[df_holdout["best_frontal_path"].apply(file_exists)].reset_index(drop=True)

print("After frontal-exists filter:")
print(" df_all:", df_all.shape, " df_holdout:", df_holdout.shape)

# Optional speed subsample (subject-safe later)
if TRAIN_FRAC < 1.0:
    # sample subjects not rows (better)
    subs = df_all[["subject_id"]].drop_duplicates()
    subs = subs.sample(frac=TRAIN_FRAC, random_state=SEED)
    df_all = df_all[df_all["subject_id"].isin(set(subs["subject_id"]))].reset_index(drop=True)
    print("After TRAIN_FRAC subject subsample:", df_all.shape)


# %%
# -----------------------
# Subject-wise split to avoid leakage
# -----------------------
subj = df_all[["subject_id"]].drop_duplicates().reset_index(drop=True)
subj = subj.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

n_val_subj = int(len(subj) * VAL_FRAC)
val_subj = set(subj.iloc[:n_val_subj]["subject_id"])
tr_subj = set(subj.iloc[n_val_subj:]["subject_id"])

df_tr = df_all[df_all["subject_id"].isin(tr_subj)].reset_index(drop=True)
df_va = df_all[df_all["subject_id"].isin(val_subj)].reset_index(drop=True)

print("Split:")
print(" df_tr:", df_tr.shape, " df_va:", df_va.shape)

# -----------------------
# Build y + mask
# policy: pos_or_uncertain => 1 if value in {1, -1}, 0 if 0, ignore if NaN
# -----------------------
def make_targets_and_mask(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    y = np.zeros((len(df), N_LABELS), dtype=np.float32)
    m = np.zeros((len(df), N_LABELS), dtype=np.float32)
    for j, lab in enumerate(CHEX_LABELS):
        v = df[lab].values
        is_valid = ~pd.isna(v)
        m[:, j] = is_valid.astype(np.float32)
        # positive if 1 or -1
        y[:, j] = ((v == 1) | (v == -1)).astype(np.float32)
    return y, m

y_tr, m_tr = make_targets_and_mask(df_tr)
y_va, m_va = make_targets_and_mask(df_va)
y_ho, m_ho = make_targets_and_mask(df_holdout)

# pos_weight per label: neg/pos computed only on valid entries
eps = 1e-6
pos = (y_tr * m_tr).sum(axis=0)
neg = ((1.0 - y_tr) * m_tr).sum(axis=0)
pos_weight = neg / (pos + eps)
pos_weight_t = torch.tensor(pos_weight, dtype=torch.float32, device=device)

print("pos_weight (first 5):", pos_weight[:5])
print("Valid counts per label (train):", m_tr.sum(axis=0).astype(int))


# %%
class MIMICMultiViewDataset(Dataset):
    """
    Returns:
      x_views: [V=2, C, H, W]
      view_mask: [V] (1 if view exists else 0)
      y: [14]
      y_mask: [14] (valid label or not)
    """
    def __init__(self, df: pd.DataFrame, y: np.ndarray, y_mask: np.ndarray, tfm):
        self.df = df.reset_index(drop=True)
        self.y = torch.from_numpy(y).float()
        self.y_mask = torch.from_numpy(y_mask).float()
        self.tfm = tfm

    def __len__(self):
        return len(self.df)

    def _load_img(self, path: Optional[str]) -> Optional[torch.Tensor]:
        if not (isinstance(path, str) and len(path) > 0 and os.path.exists(path)):
            return None
        img = Image.open(path).convert("RGB")
        return self.tfm(img)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        p_fr = row["best_frontal_path"]
        p_la = row.get("best_lateral_path", None)

        x_fr = self._load_img(p_fr)
        x_la = self._load_img(p_la)

        views = []
        mask = []

        # Frontal always present (we filtered), but keep robust
        if x_fr is None:
            x_fr = torch.zeros(3, IMG_SIZE, IMG_SIZE)
            mask.append(0.0)
        else:
            mask.append(1.0)
        views.append(x_fr)

        if x_la is None:
            x_la = torch.zeros(3, IMG_SIZE, IMG_SIZE)
            mask.append(0.0)
        else:
            mask.append(1.0)
        views.append(x_la)

        x_views = torch.stack(views, dim=0)      # [2, C, H, W]
        view_mask = torch.tensor(mask).float()   # [2]

        return x_views, view_mask, self.y[idx], self.y_mask[idx]


# timm transforms (proper normalize for chosen backbone)
tmp_model = timm.create_model(BACKBONE_NAME, pretrained=True)
data_cfg = resolve_data_config({}, model=tmp_model)
data_cfg["input_size"] = (3, IMG_SIZE, IMG_SIZE)
tfm_train = create_transform(**data_cfg, is_training=True)
tfm_eval  = create_transform(**data_cfg, is_training=False)
del tmp_model

ds_tr = MIMICMultiViewDataset(df_tr, y_tr, m_tr, tfm_train)
ds_va = MIMICMultiViewDataset(df_va, y_va, m_va, tfm_eval)
ds_ho = MIMICMultiViewDataset(df_holdout, y_ho, m_ho, tfm_eval)

dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=True, drop_last=True, persistent_workers=NUM_WORKERS>0, prefetch_factor=2 if NUM_WORKERS>0 else None)
dl_va = DataLoader(ds_va, batch_size=BATCH_SIZE*2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=NUM_WORKERS>0, prefetch_factor=2 if NUM_WORKERS>0 else None)
dl_ho = DataLoader(ds_ho, batch_size=BATCH_SIZE*2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=NUM_WORKERS>0, prefetch_factor=2 if NUM_WORKERS>0 else None)

print("Dataloaders ready:", len(ds_tr), len(ds_va), len(ds_ho))


# %%
class MixMLPHead(nn.Module):
    """
    MIX-MLP spirit: residual path + expansion path + fusion.
    """
    def __init__(self, d_in: int, d_hidden: int = 1024, n_labels: int = 14, drop: float = 0.1):
        super().__init__()
        self.res = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_in),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.exp = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_hidden, d_in),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_in),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.out = nn.Linear(d_in, n_labels)

    def forward(self, x):
        x2 = x + self.res(x) + self.exp(x)
        x2 = self.fuse(x2)
        return self.out(x2)


class MultiViewClassifier(nn.Module):
    """
    x_views: [B, V=2, C, H, W]
    view_mask: [B, V] where 1 means view exists else 0
    """
    def __init__(self, backbone_name: str, n_labels: int = 14):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0, global_pool="avg")
        d = self.backbone.num_features

        # View attention (learn weights across views)
        self.view_score = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 1)
        )

        self.head = MixMLPHead(d_in=d, d_hidden=1024, n_labels=n_labels, drop=0.1)

    def forward(self, x_views, view_mask):
        B, V, C, H, W = x_views.shape
        x = x_views.view(B * V, C, H, W)
        feat = self.backbone(x)             # [B*V, D]
        D = feat.shape[-1]
        feat = feat.view(B, V, D)           # [B, V, D]

        scores = self.view_score(feat).squeeze(-1)  # [B, V]
        # mask missing views => -inf
        scores = scores.masked_fill(view_mask <= 0, float("-inf"))

        attn = torch.softmax(scores, dim=1)         # [B, V]
        attn = torch.nan_to_num(attn, nan=0.0)      # if all -inf, softmax -> nan
        fused = (attn.unsqueeze(-1) * feat).sum(dim=1)  # [B, D]

        logits = self.head(fused)                   # [B, 14]
        return logits


model = MultiViewClassifier(BACKBONE_NAME, n_labels=N_LABELS).to(device)
print("Model ready. Backbone:", BACKBONE_NAME, "feat_dim:", model.backbone.num_features)

# %%
def freeze_backbone(m: MultiViewClassifier):
    for p in m.backbone.parameters():
        p.requires_grad = False

def unfreeze_convnext_last_stage(m: MultiViewClassifier):
    """
    For convnext_* in timm: backbone has stages[0..3].
    Unfreeze stages[3] + final norm/head-like parts if present.
    """
    b = m.backbone
    # freeze everything first (safe)
    for p in b.parameters():
        p.requires_grad = False

    # Unfreeze last stage if present
    if hasattr(b, "stages") and len(b.stages) >= 4:
        for p in b.stages[3].parameters():
            p.requires_grad = True

    # Unfreeze final norm if present
    if hasattr(b, "norm"):
        for p in b.norm.parameters():
            p.requires_grad = True


def masked_bce_with_logits(logits, y, y_mask, pos_weight_vec):
    """
    logits,y,y_mask: [B,14]
    y_mask=1 where label exists else 0
    pos_weight_vec: [14]
    """
    loss = F.binary_cross_entropy_with_logits(
        logits, y, reduction="none", pos_weight=pos_weight_vec
    )  # [B,14]
    loss = loss * y_mask
    denom = y_mask.sum().clamp_min(1.0)
    return loss.sum() / denom

# %%
@torch.no_grad()
def predict_probs(model, dl):
    model.eval()
    all_p, all_y, all_m = [], [], []
    for x_views, view_mask, y, y_mask in tqdm(dl, desc="predict", leave=False):
        x_views = x_views.to(device, non_blocking=True)
        view_mask = view_mask.to(device, non_blocking=True)
        y = y.numpy()
        y_mask = y_mask.numpy()
        with torch.cuda.amp.autocast(enabled=AMP and device.type == "cuda"):
            logits = model(x_views, view_mask)
            p = torch.sigmoid(logits).float().cpu().numpy()
        all_p.append(p)
        all_y.append(y)
        all_m.append(y_mask)
    return np.concatenate(all_p, 0), np.concatenate(all_y, 0), np.concatenate(all_m, 0)


def f1_micro_macro(y_true, y_prob, y_mask, thr_vec):
    """
    y_true,y_prob,y_mask: [N,14]
    thr_vec: [14]
    """
    y_pred = (y_prob >= thr_vec.reshape(1, -1)).astype(np.int32)

    # ignore invalid labels using mask by zeroing them out in counts
    eps = 1e-9
    yt = y_true * y_mask
    yp = y_pred * y_mask

    # micro
    tp = (yt * yp).sum()
    fp = ((1 - yt) * yp).sum()
    fn = (yt * (1 - yp)).sum()
    p = tp / (tp + fp + eps)
    r = tp / (tp + fn + eps)
    f1_micro = 2 * p * r / (p + r + eps)

    # macro
    f1s = []
    for k in range(yt.shape[1]):
        valid = y_mask[:, k] > 0
        if valid.sum() == 0:
            f1s.append(0.0); continue
        yt_k = y_true[valid, k]
        yp_k = y_pred[valid, k]
        tp = (yt_k * yp_k).sum()
        fp = ((1 - yt_k) * yp_k).sum()
        fn = (yt_k * (1 - yp_k)).sum()
        p = tp / (tp + fp + eps)
        r = tp / (tp + fn + eps)
        f1s.append(float(2 * p * r / (p + r + eps)))
    return float(f1_micro), float(np.mean(f1s))


def auc_ap_per_label(y_true, y_prob, y_mask):
    aucs, aps = [], []
    for k in range(y_true.shape[1]):
        valid = y_mask[:, k] > 0
        if valid.sum() < 10:
            aucs.append(np.nan); aps.append(np.nan); continue
        yt = y_true[valid, k]
        yp = y_prob[valid, k]
        # If only one class present, AUROC undefined
        if len(np.unique(yt)) < 2:
            aucs.append(np.nan)
        else:
            aucs.append(roc_auc_score(yt, yp))
        aps.append(average_precision_score(yt, yp))
    return np.array(aucs), np.array(aps)


def tune_thresholds(y_true, y_prob, y_mask, grid=None):
    if grid is None:
        grid = np.linspace(0.05, 0.95, 19)  # 0.05 steps
    thr = np.zeros((y_true.shape[1],), dtype=np.float32)
    for k in range(y_true.shape[1]):
        valid = y_mask[:, k] > 0
        if valid.sum() < 10:
            thr[k] = 0.5
            continue
        yt = y_true[valid, k]
        yp = y_prob[valid, k]
        if len(np.unique(yt)) < 2:
            thr[k] = 0.5
            continue
        best_f1 = -1.0
        best_t = 0.5
        for t in grid:
            ypred = (yp >= t).astype(np.int32)
            tp = (yt * ypred).sum()
            fp = ((1 - yt) * ypred).sum()
            fn = (yt * (1 - ypred)).sum()
            f1 = (2 * tp) / (2 * tp + fp + fn + 1e-9)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thr[k] = best_t
    return thr

# %%
def make_optimizer(model: MultiViewClassifier, lr_head, lr_backbone):
    head_params = list(model.head.parameters()) + list(model.view_score.parameters())
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]

    params = [
        {"params": head_params, "lr": lr_head},
    ]
    if len(backbone_params) > 0:
        params.append({"params": backbone_params, "lr": lr_backbone})

    opt = torch.optim.AdamW(params, weight_decay=WEIGHT_DECAY)
    return opt


best_path = os.path.join(PHASE2_DIR, "best_multiview_classifier.pt")
best_score = -1.0

scaler = torch.amp.GradScaler('cuda', enabled=(AMP and device.type == "cuda"))

# ---- Stage 1: warmup (head-only)
freeze_backbone(model)
for p in model.head.parameters(): p.requires_grad = True
for p in model.view_score.parameters(): p.requires_grad = True

opt = make_optimizer(model, lr_head=LR_HEAD, lr_backbone=LR_BACKBONE)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, EPOCHS))

for epoch in range(1, EPOCHS + 1):
    # switch unfreezing at epoch = WARMUP_EPOCHS+1
    if epoch == WARMUP_EPOCHS + 1:
        if BACKBONE_NAME.startswith("convnext"):
            unfreeze_convnext_last_stage(model)
        else:
            # fallback: unfreeze everything (you can specialize later)
            for p in model.backbone.parameters():
                p.requires_grad = True
        opt = make_optimizer(model, lr_head=LR_HEAD * 0.5, lr_backbone=LR_BACKBONE)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, EPOCHS - epoch + 1))
        print(f"\n[Epoch {epoch}] Unfroze backbone last stage (or full backbone fallback)")

    model.train()
    losses = []

    for x_views, view_mask, y, y_mask in tqdm(dl_tr, desc=f"train epoch {epoch}"):
        x_views = x_views.to(device, non_blocking=True)
        view_mask = view_mask.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        y_mask = y_mask.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=AMP and device.type == "cuda"):
            logits = model(x_views, view_mask)
            loss = masked_bce_with_logits(logits, y, y_mask, pos_weight_t)

        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        losses.append(loss.item())

    sched.step()

    # ---- Eval on val split
    p_va, yt_va, m_va2 = predict_probs(model, dl_va)

    # fixed threshold baseline
    thr_05 = np.full((N_LABELS,), 0.5, dtype=np.float32)
    f1mi_05, f1ma_05 = f1_micro_macro(yt_va, p_va, m_va2, thr_05)

    # tune thresholds
    thr_tuned = tune_thresholds(yt_va, p_va, m_va2)
    f1mi_t, f1ma_t = f1_micro_macro(yt_va, p_va, m_va2, thr_tuned)

    aucs, aps = auc_ap_per_label(yt_va, p_va, m_va2)
    mean_ap = np.nanmean(aps)

    print(f"\nEpoch {epoch} | train_loss={np.mean(losses):.4f}")
    print(f"  Val F1 @0.5    : micro={f1mi_05:.4f} macro={f1ma_05:.4f}")
    print(f"  Val F1 tuned   : micro={f1mi_t:.4f} macro={f1ma_t:.4f}")
    print(f"  Val mean AP    : {mean_ap:.4f}")

    # Choose a checkpoint criterion
    score = f1ma_t  # macro tuned is a good "balanced" selector
    if score > best_score:
        best_score = score
        torch.save({
            "model": model.state_dict(),
            "epoch": epoch,
            "best_score": best_score,
            "thr_tuned": thr_tuned,
            "backbone": BACKBONE_NAME,
            "img_size": IMG_SIZE,
            "metrics_val": {
                "f1_micro_05": f1mi_05,
                "f1_macro_05": f1ma_05,
                "f1_micro_tuned": f1mi_t,
                "f1_macro_tuned": f1ma_t,
                "mean_ap": float(mean_ap),
            }
        }, best_path)
        print("  ✅ Saved best checkpoint:", best_path)

print("\nTraining done. Best score:", best_score)

# %%
import numpy as np
import json, os
import torch

if torch.cuda.is_available():
    torch.cuda.empty_cache()

best_path = os.path.join(PHASE2_DIR, "best_multiview_classifier.pt")
assert os.path.exists(best_path), f"Missing checkpoint: {best_path}"
print("Loading:", best_path)

ck = torch.load(best_path, map_location="cpu", weights_only=False)

# Rebuild model exactly (in case you restarted kernel)
model = MultiViewClassifier(BACKBONE_NAME, n_labels=N_LABELS).to(device)
model.load_state_dict(ck["model"])

thr = np.array(ck["thr_tuned"], dtype=np.float32)  # ensure numpy
print("Loaded best epoch:", ck["epoch"], "best_score:", ck["best_score"])
print("Threshold sample:", thr[:5])

# Evaluate on internal VAL
p_va, yt_va, m_va2 = predict_probs(model, dl_va)
f1mi_v, f1ma_v = f1_micro_macro(yt_va, p_va, m_va2, thr)
aucs_v, aps_v = auc_ap_per_label(yt_va, p_va, m_va2)
mean_ap_v = float(np.nanmean(aps_v))

print("\n=== Internal VAL (subject split) ===")
print("F1 tuned:", {"micro": f1mi_v, "macro": f1ma_v, "meanAP": mean_ap_v})

# Evaluate on HOLDOUT (Phase-1 mimic_val parquet)
p_ho, yt_ho2, m_ho2 = predict_probs(model, dl_ho)
f1mi_h, f1ma_h = f1_micro_macro(yt_ho2, p_ho, m_ho2, thr)
aucs_h, aps_h = auc_ap_per_label(yt_ho2, p_ho, m_ho2)
mean_ap_h = float(np.nanmean(aps_h))

print("\n=== HOLDOUT (Phase-1 mimic_val parquet) ===")
print("F1 tuned:", {"micro": f1mi_h, "macro": f1ma_h, "meanAP": mean_ap_h})

# Save JSON (portable, no pickle)
out_json = os.path.join(PHASE2_DIR, "phase2_metrics_and_thresholds.json")
payload = {
    "best_epoch": int(ck["epoch"]),
    "best_score": float(ck["best_score"]),
    "backbone": ck.get("backbone", BACKBONE_NAME),
    "img_size": int(ck.get("img_size", IMG_SIZE)),
    "thr_tuned": {CHEX_LABELS[i]: float(thr[i]) for i in range(N_LABELS)},
    "val_metrics_recomputed": {
        "f1_micro_tuned": float(f1mi_v),
        "f1_macro_tuned": float(f1ma_v),
        "mean_ap": float(mean_ap_v),
    },
    "holdout_metrics": {
        "f1_micro_tuned": float(f1mi_h),
        "f1_macro_tuned": float(f1ma_h),
        "mean_ap": float(mean_ap_h),
    },
}
with open(out_json, "w") as f:
    json.dump(payload, f, indent=2)
print("\nSaved:", out_json)


# state_dict only + thresholds as plain list
clean_ckpt = os.path.join(PHASE2_DIR, "best_multiview_classifier_clean.pt")
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "epoch": int(ck["epoch"]),
        "best_score": float(ck["best_score"]),
        "thr_tuned_list": [float(x) for x in thr.tolist()],  # plain python
        "backbone": ck.get("backbone", BACKBONE_NAME),
        "img_size": int(ck.get("img_size", IMG_SIZE)),
    },
    clean_ckpt
)
print("Saved clean checkpoint:", clean_ckpt)
print("Artifacts:", os.listdir(PHASE2_DIR))

# Free Phase-2 GPU memory now that checkpoints/metrics are saved.
import gc
for _name in ["model", "clf2", "opt", "sched", "scaler", "dl_tr", "dl_va"]:
    if _name in globals():
        del globals()[_name]
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

# %%
# ============================================================
# PHASE 2 PLOTS — classifier metrics and thresholds
# ============================================================
phase = 'phase2'
if plt is None:
    print('matplotlib unavailable, skip Phase 2 plots')
else:
    # Thresholds from loaded checkpoint or JSON
    if 'thr' in globals() and 'CHEX_LABELS' in globals():
        thr_s = pd.Series(np.asarray(thr).reshape(-1)[:len(CHEX_LABELS)], index=CHEX_LABELS).sort_values()
        barh_series(thr_s, 'Phase 2 - Tuned Thresholds by Label', 'Threshold', 'tuned_thresholds', phase)

    # Per-label AP/AUC if available
    for arr_name, title, fname in [
        ('aps_h', 'Phase 2 - Holdout Average Precision by Label', 'holdout_average_precision'),
        ('aucs_h', 'Phase 2 - Holdout AUROC by Label', 'holdout_auroc'),
        ('aps_v', 'Phase 2 - Internal Val Average Precision by Label', 'val_average_precision'),
        ('aucs_v', 'Phase 2 - Internal Val AUROC by Label', 'val_auroc'),
    ]:
        if arr_name in globals() and 'CHEX_LABELS' in globals():
            vals = np.asarray(globals()[arr_name], dtype=float).reshape(-1)[:len(CHEX_LABELS)]
            barh_series(pd.Series(vals, index=CHEX_LABELS), title, 'Score', fname, phase)

    # Summary bars if metrics exist
    summary = {}
    for name in ['f1mi_v', 'f1ma_v', 'mean_ap_v', 'f1mi_h', 'f1ma_h', 'mean_ap_h']:
        if name in globals():
            summary[name] = float(globals()[name])
    if summary:
        plt.figure(figsize=(8, 4))
        plt.bar(summary.keys(), summary.values())
        plt.title('Phase 2 - Recomputed Metrics')
        plt.ylim(0, 1)
        plt.xticks(rotation=25, ha='right')
        save_plot('phase2_metric_summary', phase)
        show_or_close()

cleanup_gpu('model')


# %% [markdown]
# ## Phase 3 - PROFA Concept Grounding Model
# %%
import os, json, math, random, re
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import timm
from transformers import AutoTokenizer, AutoModel

from tqdm.auto import tqdm

# -----------------------
# Repro Setup
# -----------------------
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# -----------------------
# Paths
# -----------------------
PHASE1_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase1_outputs_v2"
PHASE2_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase2_outputs_v1"
PHASE3_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase3_outputs_v1"
os.makedirs(PHASE3_DIR, exist_ok=True)
print("PHASE3_DIR:", PHASE3_DIR)

# -----------------------
# Load Data
# -----------------------
train_pq = os.path.join(PHASE1_DIR, "mimic_train_chexbert.parquet")
assert os.path.exists(train_pq), f"Missing {train_pq}"
df_all = pd.read_parquet(train_pq)
print("Loaded raw df:", df_all.shape)

# CheXpert Labels
CHEX_LABELS = [
    "Enlarged Cardiomediastinum","Cardiomegaly","Lung Opacity","Lung Lesion","Edema",
    "Consolidation","Pneumonia","Atelectasis","Pneumothorax","Pleural Effusion",
    "Pleural Other","Fracture","Support Devices","No Finding"
]
N_LABELS = len(CHEX_LABELS)

# Filter: Keep only rows with a valid frontal path
assert "best_frontal_path" in df_all.columns, "Need best_frontal_path column."
df_all = df_all[df_all["best_frontal_path"].apply(lambda p: isinstance(p, str) and os.path.exists(p))].reset_index(drop=True)
print("After frontal filter:", df_all.shape)

# -----------------------
# Dynamic Column Resolution (The Fix)
# -----------------------
def _norm(s: str) -> str:
    """Normalize string to lowercase alphanumeric for fuzzy matching."""
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())

def resolve_label_columns(df: pd.DataFrame, labels):
    """
    Returns mapping: {label_name: df_column_name}
    Tries exact, prefixed (chex_, label_), underscored, and normalized matches.
    """
    cols = list(df.columns)

    # Build normalized lookup for existing columns
    norm_to_cols = {}
    for c in cols:
        norm_to_cols.setdefault(_norm(c), []).append(c)

    def candidates(lab):
        base = lab
        base_us = lab.lower().replace(" ", "_")
        base_n = _norm(lab)

        # Priority list of column name patterns
        return [
            base,
            f"chex_{base}",
            f"chexbert_{base}",
            f"label_{base}",
            base_us,
            f"chex_{base_us}",
            f"chexbert_{base_us}",
            f"label_{base_us}",
            base_n,
            f"chex{base_n}",
            f"chexbert{base_n}",
            f"label{base_n}",
        ]

    mapping = {}
    missing = []
    
    print("\n--- Resolving Label Columns ---")
    for lab in labels:
        found = None

        # 1) Try specific candidate patterns
        for cand in candidates(lab):
            if cand in df.columns:
                found = cand
                break

        # 2) Fallback: Normalized fuzzy match
        if found is None:
            target = _norm(lab)
            if target in norm_to_cols:
                # If multiple, pick shortest (usually cleanest)
                found = sorted(norm_to_cols[target], key=len)[0]
            else:
                # Super fallback: check if target is a substring of a normalized column
                hits = [c for c in cols if target in _norm(c)]
                if len(hits) > 0:
                    found = sorted(hits, key=len)[0]

        if found is None:
            missing.append(lab)
            print(f"  {lab:28s} -> MISSING")
        else:
            mapping[lab] = found
            print(f"  {lab:28s} -> {found}")

    if missing:
        print(f"\n❌ Failed to find columns for: {missing}")
        print("Available columns:", df.columns.tolist())
        raise AssertionError("Could not resolve all label columns.")
    
    return mapping

# Resolve columns now
LABEL_COL_MAP = resolve_label_columns(df_all, CHEX_LABELS)

# -----------------------
# Build Targets
# -----------------------
def make_binary_targets_from_df(df, label_col_map, policy="pos_or_uncertain"):
    """
    Reads mapped columns. 
    policy="pos_or_uncertain": 1.0 & -1.0 -> 1.0 (Positive)
                                0.0 -> 0.0 (Negative)
                                NaN -> Masked (0.0 in Y, 0.0 in Mask)
    """
    Y = np.zeros((len(df), N_LABELS), dtype=np.float32)
    mask = np.ones((len(df), N_LABELS), dtype=np.float32)

    for j, lab in enumerate(CHEX_LABELS):
        col = label_col_map[lab]
        # Coerce to numeric (handle strings/objects safely)
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float32)

        # Identify NaNs
        is_nan = np.isnan(v)
        mask[is_nan, j] = 0.0
        
        # Temp array for logic to avoid warnings on NaNs
        v_clean = np.copy(v)
        v_clean[is_nan] = 0.0

        if policy == "pos_or_uncertain":
            # Treat 1 (pos) and -1 (uncertain) as Positive
            Y[:, j] = ((v_clean == 1.0) | (v_clean == -1.0)).astype(np.float32)
        elif policy == "positive_only":
            # Only 1 is Positive, -1 is Negative
            Y[:, j] = (v_clean == 1.0).astype(np.float32)
        else:
            raise ValueError(f"Unknown policy: {policy}")

    return Y, mask

# Create targets
Y, Ymask = make_binary_targets_from_df(df_all, LABEL_COL_MAP, policy="pos_or_uncertain")
print(f"\nCreated Targets. Y: {Y.shape}, Mask: {Ymask.shape}")
print("Positives per label:", Y.sum(axis=0).astype(int))

# -----------------------
# Subject-wise Split
# -----------------------
assert "subject_id" in df_all.columns
subj = df_all["subject_id"].astype(str).to_numpy()
uniq_subj = np.unique(subj)

rng = np.random.RandomState(SEED)
rng.shuffle(uniq_subj)

# 8% Validation
n_val = int(0.08 * len(uniq_subj))
val_subj = set(uniq_subj[:n_val])

# Boolean mask for rows belonging to validation subjects
is_val = np.array([s in val_subj for s in subj], dtype=bool)

df_tr = df_all[~is_val].reset_index(drop=True)
df_va = df_all[is_val].reset_index(drop=True)

Y_tr = Y[~is_val]
Y_va = Y[is_val]
M_tr = Ymask[~is_val]
M_va = Ymask[is_val]

print("-" * 30)
print(f"Train set: {df_tr.shape[0]} images")
print(f"Val set:   {df_va.shape[0]} images")
print("-" * 30)

# %%
# -----------------------
# Concept Bank
# -----------------------
ANATOMY_TERMS = [
    "lung", "left lung", "right lung", "upper lobe", "lower lobe", "middle lobe",
    "pleura", "costophrenic angle", "diaphragm", "heart", "cardiomediastinal silhouette",
    "mediastinum", "aorta", "hilum", "rib", "spine", "clavicle"
]

PATHOLOGY_TERMS = [lab.lower() for lab in CHEX_LABELS]  # 14 labels

# Each concept is a natural language prompt (helps text encoder)
concept_texts = []
concept_types = []
for t in ANATOMY_TERMS:
    concept_texts.append(f"anatomy: {t}")
    concept_types.append("anatomy")
for t in PATHOLOGY_TERMS:
    concept_texts.append(f"finding: {t}")
    concept_types.append("pathology")

N_CONCEPTS = len(concept_texts)
print("N_CONCEPTS:", N_CONCEPTS)

concept_bank_path = os.path.join(PHASE3_DIR, "phase3_concept_bank.json")
with open(concept_bank_path, "w") as f:
    json.dump({"concept_texts": concept_texts, "concept_types": concept_types}, f, indent=2)
print("Saved concept bank:", concept_bank_path)

# -----------------------
# Text encoder (BioClinicalBERT)
# -----------------------
TXT_MODEL = "emilyalsentzer/Bio_ClinicalBERT"
tok = AutoTokenizer.from_pretrained(TXT_MODEL)
txt_encoder = AutoModel.from_pretrained(TXT_MODEL).to(device)
txt_encoder.eval()

@torch.no_grad()
def encode_concepts(texts, batch_size=32):
    embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        x = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=32).to(device)
        out = txt_encoder(**x).last_hidden_state[:, 0]  # CLS
        out = F.normalize(out, dim=-1)
        embs.append(out.detach().cpu())
    return torch.cat(embs, dim=0)  # [N_CONCEPTS, 768]

concept_emb_bert = encode_concepts(concept_texts)  # CPU tensor
print("concept_emb_bert:", concept_emb_bert.shape)

# %%
import torchvision.transforms as T

IMG_SIZE = 224
K_REGIONS = 8          # region tokens
D_MODEL = 512          # projection dim for concept alignment
LR = 2e-4
EPOCHS = 3
BATCH = 32

tfm = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

class CXRDataset(Dataset):
    def __init__(self, df, Y, M, transform):
        self.df = df.reset_index(drop=True)
        self.Y = torch.from_numpy(Y).float()
        self.M = torch.from_numpy(M).float()
        self.transform = transform

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        p = self.df.loc[idx, "best_frontal_path"]
        img = Image.open(p).convert("RGB")
        img = self.transform(img)
        return img, self.Y[idx], self.M[idx]

def dl(df, Y, M, shuffle):
    ds = CXRDataset(df, Y, M, tfm)
    return DataLoader(ds, batch_size=BATCH, shuffle=shuffle, num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2)

dl_tr = dl(df_tr, Y_tr, M_tr, shuffle=True)
dl_va = dl(df_va, Y_va, M_va, shuffle=False)
print("DL:", len(df_tr), len(df_va))

# ---- Backbone that exposes feature map
BACKBONE = "convnext_tiny"
backbone = timm.create_model(BACKBONE, pretrained=True, features_only=True, out_indices=(3,))  # last stage
# convnext_tiny last stage typically C=768, H=W=7 (for 224)
C_BACK = backbone.feature_info.channels()[0]
print("Backbone feat C:", C_BACK)

class PROFA(nn.Module):
    def __init__(self, backbone, c_back, d_model=512, k_regions=8, n_labels=14):
        super().__init__()
        self.backbone = backbone

        # project pixel tokens to D
        self.proj_pix = nn.Linear(c_back, d_model)

        # region tokens: learnable queries
        self.region_queries = nn.Parameter(torch.randn(k_regions, d_model) * 0.02)
        self.region_attn = nn.MultiheadAttention(d_model, num_heads=8, batch_first=True)

        # organ token (global)
        self.proj_org = nn.Linear(c_back, d_model)

        # label classifier heads (global + MIL from regions)
        self.lab_head_org = nn.Linear(d_model, n_labels)

        # concept projection (BERT(768)->D_MODEL), trainable
        self.proj_concept = nn.Linear(768, d_model, bias=False)

    def forward(self, x, concept_emb_bert):
        # x: [B,3,H,W]
        feat = self.backbone(x)[0]         # [B,C,h,w]
        B, C, h, w = feat.shape

        # pixel tokens
        pix = feat.permute(0,2,3,1).contiguous().view(B, h*w, C)  # [B,HW,C]
        pixD = self.proj_pix(pix)                                 # [B,HW,D]

        # region tokens via attention pooling
        Q = self.region_queries.unsqueeze(0).expand(B, -1, -1)     # [B,K,D]
        reg, reg_attn = self.region_attn(Q, pixD, pixD, need_weights=True)  # reg:[B,K,D], attn:[B,K,HW]

        # organ token
        org = feat.mean(dim=(2,3))                                 # [B,C]
        orgD = self.proj_org(org)                                  # [B,D]

        # concept embeddings projected
        cB = concept_emb_bert.to(x.device)                          # [N,768] (cpu->gpu)
        cD = F.normalize(self.proj_concept(cB), dim=-1)             # [N,D]

        # For label supervision: use only the 14 pathology concepts (at the end of the list)
        # concept order: anatomy first, then pathology
        n_anat = len(ANATOMY_TERMS)
        c_path = cD[n_anat:, :]                                     # [14,D]

        # logits from organ
        log_org = self.lab_head_org(orgD)                           # [B,14]

        # MIL logits from regions: max_k dot(reg, concept[label])
        regN = F.normalize(reg, dim=-1)                             # [B,K,D]
        # [B,K,14] = reg dot c_path^T
        log_reg = torch.einsum("bkd,ld->bkl", regN, c_path) * 10.0  # scale for stable BCE
        log_mil = log_reg.max(dim=1).values                         # [B,14]

        return {
            "feat_map": feat,
            "pixD": pixD,
            "reg": reg,
            "reg_attn": reg_attn,
            "orgD": orgD,
            "log_org": log_org,
            "log_mil": log_mil,
            "c_path": c_path
        }

model = PROFA(backbone, C_BACK, d_model=D_MODEL, k_regions=K_REGIONS, n_labels=N_LABELS).to(device)

# Initialize backbone from Phase-2 clean checkpoint (optional but recommended)
clean_ckpt = os.path.join(PHASE2_DIR, "best_multiview_classifier_clean.pt")
if os.path.exists(clean_ckpt):
    ck = torch.load(clean_ckpt, map_location="cpu", weights_only=True)
    sd = ck["model_state_dict"]
    # Try to load matching backbone weights if your Phase-2 model named it "backbone."
    # If keys don’t match, we just skip safely.
    load_keys = {k.replace("backbone.", ""): v for k,v in sd.items() if k.startswith("backbone.")}
    missing, unexpected = model.backbone.load_state_dict(load_keys, strict=False)
    print("Backbone init from Phase-2:", "missing", len(missing), "unexpected", len(unexpected))
else:
    print("No Phase-2 clean checkpoint found; using ImageNet pretrained backbone only.")

# Trainable: projection + region queries + heads + concept projector (keep backbone frozen first)
for p in model.backbone.parameters(): 
    p.requires_grad = False

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=1e-4)
scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())

def masked_bce_with_logits(logits, targets, mask):
    # logits/targets/mask: [B,14]
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    loss = loss * mask
    return loss.sum() / (mask.sum() + 1e-8)

@torch.no_grad()
def eval_f1(model, dl, concept_emb_bert, thr=0.5):
    model.eval()
    ps, ys, ms = [], [], []
    for x,y,m in dl:
        x = x.to(device)
        out = model(x, concept_emb_bert)
        p = torch.sigmoid(out["log_mil"]).float().cpu().numpy()
        ps.append(p); ys.append(y.numpy()); ms.append(m.numpy())
    p = np.concatenate(ps,0); y = np.concatenate(ys,0); m = np.concatenate(ms,0)
    # compute micro/macro on valid labels only
    yhat = (p >= thr).astype(np.int32)
    eps = 1e-9

    # micro
    tp = ((y*yhat)*m).sum()
    fp = (((1-y)*yhat)*m).sum()
    fn = ((y*(1-yhat))*m).sum()
    prec = tp/(tp+fp+eps); rec = tp/(tp+fn+eps)
    f1_micro = 2*prec*rec/(prec+rec+eps)

    # macro
    f1s = []
    for j in range(y.shape[1]):
        mj = m[:,j]
        if mj.sum() < 5: 
            continue
        yt, yp = y[:,j], yhat[:,j]
        tp = ((yt*yp)*mj).sum()
        fp = (((1-yt)*yp)*mj).sum()
        fn = ((yt*(1-yp))*mj).sum()
        prec = tp/(tp+fp+eps); rec = tp/(tp+fn+eps)
        f1s.append(2*prec*rec/(prec+rec+eps))
    f1_macro = float(np.mean(f1s)) if len(f1s) else 0.0
    return float(f1_micro), float(f1_macro)


# %%
best = -1.0
best_path = os.path.join(PHASE3_DIR, "phase3_profa_best.pt")

for epoch in range(1, EPOCHS+1):
    model.train()
    losses = []

    # Unfreeze backbone last epoch for refinement
    if epoch == 2:
        for p in model.backbone.parameters():
            p.requires_grad = True
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR*0.5, weight_decay=1e-4)
        print("[Epoch 2] Unfroze backbone")

    for x,y,m in tqdm(dl_tr, desc=f"train epoch {epoch}"):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        m = m.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            out = model(x, concept_emb_bert)

            # Global diagnosis loss
            loss_org = masked_bce_with_logits(out["log_org"], y, m)
            # Region MIL diagnosis loss
            loss_mil = masked_bce_with_logits(out["log_mil"], y, m)

            # Small regularizer: encourage region attention to not be totally uniform
            # (entropy penalty)
            attn = out["reg_attn"]  # [B,K,HW]
            attn = attn.clamp(min=1e-6)
            ent = -(attn * attn.log()).sum(dim=-1).mean()  # mean over B,K
            loss_ent = 1e-3 * ent

            loss = 0.5*loss_org + 0.5*loss_mil + loss_ent

        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())

    f1mi, f1ma = eval_f1(model, dl_va, concept_emb_bert, thr=0.5)
    score = f1ma
    print(f"\nEpoch {epoch} | loss={np.mean(losses):.4f} | Val F1@0.5 micro={f1mi:.4f} macro={f1ma:.4f}")

    if score > best:
        best = score
        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "best_score": float(best),
            "backbone": BACKBONE,
            "img_size": IMG_SIZE,
            "k_regions": K_REGIONS,
            "d_model": D_MODEL,
        }, best_path)
        print("✅ Saved:", best_path)

print("\nPhase-3 done. Best macro F1@0.5:", best)
print("Artifacts:", os.listdir(PHASE3_DIR))

# Free Phase-3 GPU memory after saving the checkpoint.
import gc
for _name in ["model", "backbone", "txt_encoder", "tok", "concept_emb_bert", "dl_tr", "dl_va", "opt", "scaler"]:
    if _name in globals():
        del globals()[_name]
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


# %%
import os, math
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torchvision.transforms as T
import timm
from PIL import Image
from transformers import AutoTokenizer, AutoModel


def _ensure_phase3_attention_resources():
    """Load Phase-3 PROFA + concept embeddings if previous cleanup removed them."""
    global phase3_model, concept_emb_bert, tfm

    if 'device' not in globals():
        globals()['device'] = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if 'tfm' not in globals():
        globals()['tfm'] = T.Compose([
            T.Resize((IMG_SIZE, IMG_SIZE)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    if 'concept_emb_bert' not in globals():
        concept_cache = Path(PHASE4_DIR) / 'concept_emb_bioclinicalbert.pt' if 'PHASE4_DIR' in globals() else None
        if concept_cache is not None and concept_cache.exists():
            concept_emb_bert = torch.load(concept_cache, map_location='cpu').float()
            print('Loaded concept embeddings from:', concept_cache)
        else:
            if 'concept_texts' not in globals():
                globals()['concept_texts'] = [f'anatomy: {x}' for x in ANATOMY_TERMS] + [f'finding: {x}' for x in PATHOLOGY_TERMS]
            txt_model = globals().get('TXT_MODEL', 'emilyalsentzer/Bio_ClinicalBERT')
            tok_local = AutoTokenizer.from_pretrained(txt_model)
            txt_encoder_local = AutoModel.from_pretrained(txt_model).to(device)
            txt_encoder_local.eval()
            embs = []
            with torch.no_grad():
                for i in range(0, len(concept_texts), 32):
                    batch = concept_texts[i:i+32]
                    enc = tok_local(batch, padding=True, truncation=True, max_length=64, return_tensors='pt').to(device)
                    out = txt_encoder_local(**enc).last_hidden_state[:, 0, :]
                    out = torch.nn.functional.normalize(out, dim=-1).cpu()
                    embs.append(out)
            concept_emb_bert = torch.cat(embs, dim=0)
            del txt_encoder_local, tok_local
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print('Re-encoded concept embeddings:', tuple(concept_emb_bert.shape))

    if 'phase3_model' not in globals():
        ckpt_path = Path(PHASE3_DIR) / 'phase3_profa_best.pt'
        if not ckpt_path.exists():
            raise FileNotFoundError(f'Missing Phase-3 checkpoint: {ckpt_path}. Run Phase 3 training cell first.')
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        backbone_name = ck.get('backbone', globals().get('BACKBONE', 'convnext_tiny'))
        img_size = int(ck.get('img_size', globals().get('IMG_SIZE', 224)))
        globals()['IMG_SIZE'] = img_size
        globals()['K_REGIONS'] = int(ck.get('k_regions', globals().get('K_REGIONS', 8)))
        d_model = int(ck.get('d_model', globals().get('D_MODEL', 512)))

        backbone_local = timm.create_model(backbone_name, pretrained=False, features_only=True, out_indices=(3,))
        c_back = backbone_local.feature_info.channels()[0]
        phase3_model = PROFA(backbone_local, c_back, d_model=d_model, k_regions=K_REGIONS, n_labels=N_LABELS).to(device)
        phase3_model.load_state_dict(ck['model_state_dict'])
        phase3_model.eval()
        print('Loaded Phase-3 PROFA checkpoint:', ckpt_path)

    return phase3_model, concept_emb_bert, tfm


@torch.no_grad()
def show_attention(phase3_model=None, df=None, idx=0, region_id=0):
    phase3_model, concept_emb, image_tfm = _ensure_phase3_attention_resources()
    phase3_model.eval()

    if df is None:
        if 'df_va' in globals():
            df = df_va
        elif 'df_tr' in globals():
            df = df_tr
        else:
            raise NameError('No df provided and neither df_va nor df_tr exists. Run Phase 3 data split cells first.')

    idx = int(idx)
    idx = max(0, min(idx, len(df) - 1))
    p = df.iloc[idx]['best_frontal_path']
    img0 = Image.open(p).convert('RGB')
    x = image_tfm(img0).unsqueeze(0).to(device)
    out = phase3_model(x, concept_emb)
    attn = out['reg_attn'][0, int(region_id) % out['reg_attn'].shape[1]]
    feat = out.get('feat_map')
    if feat is not None:
        _, _, h, w = feat.shape
    else:
        side = int(math.sqrt(attn.numel()))
        h = w = side
    attn_map = attn[:h*w].view(h, w).float().cpu().numpy()
    attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.title('CXR')
    plt.imshow(img0, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title(f'Region token attention (K={K_REGIONS}) region={region_id}')
    plt.imshow(img0.resize((IMG_SIZE, IMG_SIZE)), cmap='gray')
    attn_resized = torch.tensor(attn_map).unsqueeze(0).unsqueeze(0)
    attn_resized = torch.nn.functional.interpolate(attn_resized, size=(IMG_SIZE, IMG_SIZE), mode='bilinear', align_corners=False)[0, 0].numpy()
    plt.imshow(attn_resized, alpha=0.5)
    plt.axis('off')
    plt.show()


# Visualize a few random validation samples. This now works even if Phase-3 cleanup removed `model`.
for rid in [0, 1, 2]:
    show_attention(df=df_va, idx=np.random.randint(0, len(df_va)), region_id=rid)

# %%
import os, json, re, math
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

PHASE2_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase2_outputs_v1"
PHASE3_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase3_outputs_v1"
PHASE4_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1"
os.makedirs(PHASE4_DIR, exist_ok=True)

PHASE2_JSON = os.path.join(PHASE2_DIR, "phase2_metrics_and_thresholds.json")
PHASE3_CKPT = os.path.join(PHASE3_DIR, "phase3_profa_best.pt")
CONCEPT_BANK_PATH = os.path.join(PHASE3_DIR, "phase3_concept_bank.json")

with open(PHASE2_JSON, "r") as f:
    phase2_meta = json.load(f)

thr = np.array([phase2_meta["thr_tuned"][k] for k in phase2_meta["thr_tuned"].keys()], dtype=np.float32)
print("Loaded tuned thresholds shape:", thr.shape)


# %%
# ============================================================
# PHASE 3 PLOTS — concept grounding and PROFA training
# ============================================================
phase = 'phase3'


def _phase3_hist(values, title, xlabel, filename, bins=40):
    """Histogram helper local to this cell, robust for constant/tiny-range values."""
    if plt is None:
        return None
    vals = pd.Series(values).replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if vals.empty:
        print('Skip plot, no values:', title)
        return None

    vmin, vmax = float(vals.min()), float(vals.max())
    plt.figure(figsize=(7, 4))
    if len(vals) < 2 or not np.isfinite(vmin) or not np.isfinite(vmax):
        plot_bins = 1
    elif np.isclose(vmin, vmax, rtol=1e-5, atol=1e-8):
        pad = max(abs(vmin) * 1e-3, 1e-6)
        plot_bins = np.linspace(vmin - pad, vmax + pad, 6)
    else:
        plot_bins = min(bins, max(5, int(np.sqrt(len(vals)))))

    try:
        plt.hist(vals.to_numpy(dtype=float), bins=plot_bins, alpha=0.85)
    except Exception as exc:
        # Last-resort fallback for pathological floating ranges.
        print(f'Histogram fallback for {title}:', exc)
        plt.close()
        plt.figure(figsize=(7, 4))
        rounded = vals.round(6).value_counts().sort_index()
        plt.bar(rounded.index.astype(str), rounded.values, alpha=0.85)
        plt.xticks(rotation=30, ha='right')

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel('Count')
    path = save_plot(filename, phase)
    show_or_close()
    return path


if plt is None:
    print('matplotlib unavailable, skip Phase 3 plots')
else:
    # Concept counts / embedding norms
    if 'concept_texts' in globals():
        lengths = [len(str(x).split()) for x in concept_texts]
        _phase3_hist(lengths, 'Phase 3 - Concept Text Lengths', 'Words', 'concept_text_lengths')

    if 'concept_emb_bert' in globals():
        try:
            emb = concept_emb_bert.detach().cpu().numpy() if hasattr(concept_emb_bert, 'detach') else np.asarray(concept_emb_bert)
            norms = np.linalg.norm(emb, axis=1)
            _phase3_hist(norms, 'Phase 3 - Concept Embedding Norms', 'L2 norm', 'concept_embedding_norms')
        except Exception as exc:
            print('Skip concept embedding norm plot:', exc)

    # Evidence / concept max distributions
    for df_name in ['df_out', 'df_ev']:
        if df_name in globals():
            df = globals()[df_name]
            for col in ['concept_max_json', 'concept_scores']:
                if col in df.columns:
                    vals = []
                    for x in tqdm(df[col].head(5000), desc=f'Collecting {col} for plot'):
                        try:
                            arr = json.loads(x) if isinstance(x, str) else x
                            vals.extend(list(np.asarray(arr, dtype=float).reshape(-1)))
                        except Exception:
                            pass
                    if vals:
                        _phase3_hist(vals, f'Phase 3 - {col} Distribution', 'Score', f'{df_name}_{col}_distribution')
                    break

# %% [markdown]
# ## Phase 4A - Load App Models And Build Concept Embeddings
# %%
SECTION_HEADERS = [
    "history", "indication", "reason for exam", "reason for study", "clinical history",
    "findings", "impression", "comparison", "technique"
]

def _clean_text(t: str) -> str:
    if not isinstance(t, str):
        return ""
    t = t.replace("\r", "\n")
    t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()

def parse_mimic_report(text: str):
    """
    Returns dict with indication/findings/impression.
    If missing, fills with empty string.
    """
    t = _clean_text(text).lower()
    # Normalize headers like "FINDINGS:" etc.
    t = re.sub(r"([a-z ]+)\s*:\s*", lambda m: m.group(1).strip()+": ", t)

    # simple section splitting by known headers
    # We'll find all header positions then slice.
    positions = []
    for h in SECTION_HEADERS:
        m = re.search(rf"\b{re.escape(h)}\s*:\s*", t)
        if m:
            positions.append((m.start(), h))
    positions.sort()

    out = {"indication": "", "findings": "", "impression": ""}
    if not positions:
        # fallback: treat whole as findings
        out["findings"] = _clean_text(text)
        return out

    # add end sentinel
    spans = []
    for i, (pos, h) in enumerate(positions):
        end = positions[i+1][0] if i+1 < len(positions) else len(t)
        spans.append((h, pos, end))

    # extract raw substrings
    for (h, s, e) in spans:
        # skip header token itself
        m = re.search(r":\s*", t[s:e])
        if not m:
            continue
        content = t[s:e][m.end():].strip()
        if h in ["history", "clinical history", "reason for exam", "reason for study", "indication"]:
            if not out["indication"]:
                out["indication"] = content
        elif h == "findings":
            out["findings"] = content
        elif h == "impression":
            out["impression"] = content

    # fallback fill
    if not out["findings"] and out["impression"]:
        out["findings"] = ""
    if not out["impression"] and out["findings"]:
        out["impression"] = ""
    return {k: _clean_text(v) for k, v in out.items()}


# %%
import json

CONCEPT_BANK_PATH = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase3_outputs_v1/phase3_concept_bank.json"

with open(CONCEPT_BANK_PATH, "r") as f:
    cb = json.load(f)

CONCEPTS = cb["concept_texts"]             # 31 strings like "anatomy: lung"
CONCEPT_TYPES = cb["concept_types"]        # 31 strings like "anatomy"

# Optional: prompts = concepts (or you can customize prompts later)
CONCEPT_PROMPTS = CONCEPTS

print("N_CONCEPTS:", len(CONCEPTS))
print("Sample:", list(zip(CONCEPTS[:5], CONCEPT_TYPES[:5])))

# %%
import os, json
import numpy as np
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

PHASE1_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase1_outputs_v2"
PHASE2_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase2_outputs_v1"
PHASE3_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase3_outputs_v1"
PHASE4_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1"
os.makedirs(PHASE4_DIR, exist_ok=True)

PHASE2_CKPT = os.path.join(PHASE2_DIR, "best_multiview_classifier_clean.pt")
PHASE2_JSON  = os.path.join(PHASE2_DIR, "phase2_metrics_and_thresholds.json")

PHASE3_CKPT  = os.path.join(PHASE3_DIR, "phase3_profa_best.pt")
PHASE3_BANK  = os.path.join(PHASE3_DIR, "phase3_concept_bank.json")

for p in [PHASE2_CKPT, PHASE2_JSON, PHASE3_CKPT, PHASE3_BANK]:
    assert os.path.exists(p), f"Missing: {p}"

print("PHASE2_CKPT:", PHASE2_CKPT)
print("PHASE3_CKPT:", PHASE3_CKPT)
print("PHASE3_BANK:", PHASE3_BANK)

# %%
import timm

# ---- load phase2 metrics json (for thresholds in CHEX_LABELS order) ----
with open(PHASE2_JSON, "r") as f:
    phase2_info = json.load(f)

# phase2_info["thr_tuned"] is a dict label->threshold (saved by your Phase-2 cell)
thr_tuned = np.array([phase2_info["thr_tuned"][lab] for lab in CHEX_LABELS], dtype=np.float32)
print("thr_tuned sample:", thr_tuned[:5])

# ---- load phase2 clean checkpoint ----
ck2 = torch.load(PHASE2_CKPT, map_location="cpu", weights_only=False)

# your clean ckpt stores weights here:
sd2 = ck2["model_state_dict"]
backbone2 = ck2.get("backbone", "convnext_tiny")
img_size2 = int(ck2.get("img_size", 224))

# IMPORTANT: set pretrained=False to avoid timm trying to download weights;
# we load your trained weights anyway.
clf2 = MultiViewClassifier(backbone_name=backbone2, n_labels=N_LABELS)
missing, unexpected = clf2.load_state_dict(sd2, strict=True)
# strict=True should load cleanly; if it errors in some sessions, change to strict=False and print.
clf2 = clf2.to(device).eval()

print("Loaded Phase-2 classifier ✅")
print("  backbone:", backbone2, "img_size:", img_size2)

# %%
with open(PHASE3_BANK, "r") as f:
    concept_bank = json.load(f)

# Correct keys in YOUR file:
CONCEPT_TEXTS = concept_bank["concept_texts"]     # list[str], len=31
CONCEPT_TYPES = concept_bank["concept_types"]     # list[str], len=31

print("N_CONCEPTS:", len(CONCEPT_TEXTS))
print("Sample concepts:", CONCEPT_TEXTS[:5])
print("Sample types:", CONCEPT_TYPES[:5])

# %%
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

TXT_ENCODER_NAME = "emilyalsentzer/Bio_ClinicalBERT"
CONCEPT_EMB_CACHE = os.path.join(PHASE4_DIR, "concept_emb_bioclinicalbert.pt")

def embed_concepts_bioclinicalbert(concept_texts, device, max_len=64, bs=32):
    tok = AutoTokenizer.from_pretrained(TXT_ENCODER_NAME)
    enc = AutoModel.from_pretrained(TXT_ENCODER_NAME).to(device).eval()

    embs = []
    with torch.no_grad():
        for i in range(0, len(concept_texts), bs):
            batch = concept_texts[i:i+bs]
            x = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            out = enc(**x).last_hidden_state  # [B, T, H]
            mask = x["attention_mask"].unsqueeze(-1).float()  # [B, T, 1]
            pooled = (out * mask).sum(dim=1) / (mask.sum(dim=1).clamp_min(1.0))  # mean pool
            pooled = F.normalize(pooled, dim=-1)
            embs.append(pooled.detach().cpu())
    return torch.cat(embs, dim=0)  # [N, H]

if os.path.exists(CONCEPT_EMB_CACHE):
    concept_emb = torch.load(CONCEPT_EMB_CACHE, map_location="cpu")
    print("Loaded cached concept_emb:", CONCEPT_EMB_CACHE, concept_emb.shape)
else:
    concept_emb = embed_concepts_bioclinicalbert(CONCEPT_TEXTS, device=device, max_len=64, bs=32)
    torch.save(concept_emb, CONCEPT_EMB_CACHE)
    print("Saved concept_emb:", CONCEPT_EMB_CACHE, concept_emb.shape)

# Keep a GPU copy for fast inference
concept_emb_gpu = concept_emb.to(device).float()

# %%
import timm

ck3 = torch.load(PHASE3_CKPT, map_location="cpu", weights_only=False)
sd3 = ck3["model_state_dict"]

# These were saved in your Phase-3 ckpt:
backbone3_name = ck3.get("backbone_name", "convnext_tiny")
out_index      = int(ck3.get("out_index", 3))
k_regions      = int(ck3.get("k_regions", 8))
d_model        = int(ck3.get("d_model", 512))

# PROFA expects a features_only backbone that returns a feature map list
backbone3 = timm.create_model(
    backbone3_name,
    pretrained=False,              # don't download
    features_only=True,
    out_indices=(out_index,),
)

c_back = backbone3.feature_info.channels()[-1]

profa = PROFA(
    backbone=backbone3,
    c_back=c_back,
    d_model=d_model,
    k_regions=k_regions,
    n_labels=N_LABELS,
).to(device).eval()

# This should match your training definition (same notebook), so strict=True should work
profa.load_state_dict(sd3, strict=True)

print("Loaded Phase-3 PROFA ✅")
print("  backbone:", backbone3_name, "out_index:", out_index, "c_back:", c_back, "d_model:", d_model, "k_regions:", k_regions)


# %%
def run_one_image_force_two_views(img_path, thr=None):
    """Run Phase-2 classifier + Phase-3 PROFA concept signal on one image."""
    required = ['clf2', 'profa', 'concept_emb_gpu', 'tfm_eval', 'thr_tuned']
    missing = [name for name in required if name not in globals()]
    if missing:
        raise NameError(
            'Missing runtime objects: ' + ', '.join(missing) +
            '. Run the Phase 4A model-loading cells before this test cell.'
        )

    if thr is None:
        thr = thr_tuned
    thr = np.asarray(thr, dtype=np.float32)

    run_device = torch.device(device) if isinstance(device, str) else device
    img = Image.open(img_path).convert('RGB')
    x = tfm_eval(img).unsqueeze(0).to(run_device)

    # Phase 2: force two identical views so the app-style multiview classifier can run on one image.
    x_mv = torch.stack([x, x], dim=1)
    view_mask = torch.ones((1, 2), device=run_device, dtype=torch.bool)

    with torch.no_grad(), torch.amp.autocast('cuda', enabled=(run_device.type == 'cuda')):
        logits2 = clf2(x_mv, view_mask)
        p2 = torch.sigmoid(logits2).squeeze(0).float().cpu().numpy()

        output_dict = profa(x, concept_emb_gpu)
        if 'log_mil' in output_dict:
            logits3 = output_dict['log_mil']
        elif 'reg' in output_dict and hasattr(profa, 'concept_scores'):
            # App-style PROFA exposes region tokens + concept_scores instead of log_mil.
            scores = profa.concept_scores(output_dict['reg'], concept_emb_gpu)
            logits3 = scores[:, :, -N_LABELS:].max(dim=1).values * 10.0
        else:
            raise KeyError(f"Cannot derive Phase-3 logits from PROFA output keys: {list(output_dict.keys())}")
        p3 = torch.sigmoid(logits3).squeeze(0).float().cpu().numpy()

    pred2 = [CHEX_LABELS[i] for i in range(N_LABELS) if p2[i] >= thr[i]]
    pred3 = [CHEX_LABELS[i] for i in range(N_LABELS) if p3[i] >= 0.5]
    topk = np.argsort(-p3)[:10]
    top_concepts = [(CHEX_LABELS[i], float(p3[i])) for i in topk]

    return {
        'image_path': img_path,
        'phase2_pred_labels_tuned': pred2,
        'phase3_pred_labels@0.5': pred3,
        'top_concepts': top_concepts,
    }


# Test with a local MIMIC image — change path as needed.
import glob as _glob
_test_imgs = _glob.glob('/home/vu/PyCharmMiscProject/MIMIC/mimic-cxr/01_raw_data/official_data_iccv_final/files/**/*.jpg', recursive=True)
if _test_imgs:
    print(run_one_image_force_two_views(_test_imgs[0]))
else:
    print('No test image found — provide a path manually')

# %% [markdown]
# ## Phase 4B - Evidence Cache And Retrieval Index
# %%
import os, json
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from PIL import Image
import torch

def _to_py(x):
    """Convert numpy/torch scalars/arrays to pure python types."""
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.ndarray,)):
        return x.tolist()
    if torch.is_tensor(x):
        return x.detach().cpu().numpy().tolist()
    return x

def dumps_json(obj) -> str:
    return json.dumps(obj, default=_to_py, ensure_ascii=False)

def load_rgb(path):
    return Image.open(path).convert("RGB")

def img_transform(img, size=224):
    import torchvision.transforms as T
    tfm = T.Compose([T.Resize((size, size)), T.ToTensor()])
    return tfm(img)


# %%
import torch.nn.functional as F
import types

# ---- If you already patched these methods, you can skip this whole cell ----
# But keeping it here makes Phase-4 reproducible.
def encode_tokens(self, x):
    feat = self.backbone(x)[0]         # [B, C, h, w]
    B, C, h, w = feat.shape

    pix = feat.permute(0,2,3,1).contiguous().view(B, h*w, C)
    pixD = self.proj_pix(pix)          # [B, HW, D]

    Q = self.region_queries.unsqueeze(0).expand(B, -1, -1)
    reg, _ = self.region_attn(Q, pixD, pixD, need_weights=False) # [B, K, D]

    org = feat.mean(dim=(2,3))
    orgD = self.proj_org(org)          # [B, D]
    return pixD, reg, orgD

def concept_scores(self, region_tok):
    cB = concept_emb_bert.to(region_tok.device)          # [N, 768]
    cD = F.normalize(self.proj_concept(cB), dim=-1)      # [N, D]
    regN = F.normalize(region_tok, dim=-1)               # [B, K, D]
    scores = torch.einsum("bkd,nd->bkn", regN, cD)       # [B, K, N]
    return scores

# Attach if missing
if not hasattr(profa, "encode_tokens"):
    profa.encode_tokens = types.MethodType(encode_tokens, profa)
if not hasattr(profa, "concept_scores"):
    profa.concept_scores = types.MethodType(concept_scores, profa)

print("✅ PROFA has encode_tokens + concept_scores")

@torch.no_grad()
def extract_one(frontal_path: str, img_size=224, topk_per_region=3):
    # ---- Load frontal ----
    img_tensor = img_transform(load_rgb(frontal_path), size=img_size)  # [3,H,W]
    C, H, W = img_tensor.shape

    # ---- Phase-2 expects [B,2,C,H,W] + view_mask [B,2] ----
    dummy_lateral = torch.zeros(C, H, W)
    x_views = torch.stack([img_tensor, dummy_lateral], dim=0).unsqueeze(0).to(device)  # [1,2,3,H,W]
    view_mask = torch.tensor([[1.0, 0.0]], device=device)  # frontal present, lateral missing

    logits2 = clf2(x_views, view_mask)   # [1,14]
    p2 = torch.sigmoid(logits2).squeeze(0).float().cpu().numpy()  # [14]
    yhat2 = (p2 >= thr).astype(np.int32)                           # [14]

    # ---- Phase-3 expects [B,C,H,W] ----
    img_batch = img_tensor.unsqueeze(0).to(device)  # [1,3,H,W]
    _, region_tok, _ = profa.encode_tokens(img_batch)              # region_tok [1,K,D]
    S = profa.concept_scores(region_tok)[0].float().cpu().numpy()  # [K,N_CONCEPTS]

    # concept_max: [N_CONCEPTS] (use this for retrieval)
    concept_max = S.max(axis=0)

    # region_top_concepts: list[K] of topk tuples (interpretability only)
    region_top = []
    for k in range(S.shape[0]):
        idx = np.argsort(-S[k])[:topk_per_region]
        region_top.append([(CONCEPTS[i], float(S[k, i])) for i in idx])

    return {
        "label_probs": [float(v) for v in p2],
        "label_pred":  [int(v) for v in yhat2],
        "concept_max": [float(v) for v in concept_max],
        "region_top_concepts": region_top
    }


# %%
PHASE4_DIR = PHASE3_DIR.replace("phase3_outputs_v1", "phase4_outputs_v1") if "PHASE4_DIR" not in globals() else PHASE4_DIR
os.makedirs(PHASE4_DIR, exist_ok=True)
print("PHASE4_DIR:", PHASE4_DIR)

CACHE_BATCH = 64
part_prefix = "mimic_train_evidence_part"

def _existing_parts():
    files = [f for f in os.listdir(PHASE4_DIR) if f.startswith(part_prefix) and f.endswith(".parquet")]
    return sorted(files)

start_i = 0
files = _existing_parts()
if files:
    last = files[-1]
    num = "".join([c for c in last if c.isdigit()])
    if num:
        start_i = int(num)
print("Resuming from i =", start_i, "out of", len(df_tr))

# ── Batch inference Dataset ───────────────────────────────────────────────────
import torchvision.transforms as _T4
_tfm4 = _T4.Compose([
    _T4.Resize((224, 224)),
    _T4.ToTensor(),
    _T4.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

class _EvidenceDS(Dataset):
    def __init__(self, df, start):
        self.df = df.iloc[start:].reset_index(drop=True)
        self.start = start
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        path = self.df.loc[idx, "best_frontal_path"]
        try:
            img = Image.open(path).convert("RGB")
            return _tfm4(img), self.start + idx, 1
        except:
            return torch.zeros(3, 224, 224), self.start + idx, 0

ev_ds = _EvidenceDS(df_tr, start_i)
ev_dl = DataLoader(ev_ds, batch_size=CACHE_BATCH, num_workers=4,
                   pin_memory=True, persistent_workers=True, prefetch_factor=2)

@torch.no_grad()
def _extract_batch(imgs, valid):
    imgs = imgs.to(device, non_blocking=True)
    # Phase 2
    dummy = torch.zeros_like(imgs)
    x_mv = torch.stack([imgs, dummy], dim=1)
    vm   = torch.stack([valid.to(device), torch.zeros_like(valid).to(device)], dim=1).bool()
    with torch.amp.autocast("cuda"):
        logits2 = clf2(x_mv, vm)
    p2 = torch.sigmoid(logits2).float().cpu().numpy()
    # Phase 3
    _, reg_tok, _ = profa.encode_tokens(imgs)
    S = profa.concept_scores(reg_tok).float().cpu().numpy()  # [B, 31]
    return p2, S.max(axis=1)  # p2: [B,14], cmax: [B,31]

rows = []
for imgs, idxs, valid in tqdm(ev_dl, desc="phase4A batch"):
    p2_batch, cmax_batch = _extract_batch(imgs, valid.float())
    for b, i in enumerate(idxs.tolist()):
        r   = df_tr.iloc[i]
        sec = parse_mimic_report(r["text"])
        rows.append({
            "row_idx":    int(i),
            "subject_id": int(r["subject_id"]),
            "path":       r["best_frontal_path"],
            "indication": sec.get("indication", "") if sec else "",
            "findings":   sec.get("findings",   "") if sec else "",
            "impression": sec.get("impression", "") if sec else "",
            "label_probs_json": dumps_json(p2_batch[b].tolist()),
            "label_pred_json":  dumps_json((p2_batch[b] > 0.5).tolist()),
            "concept_max_json": dumps_json(cmax_batch[b].tolist()),
            "region_top_json":  "[]",
        })
        if len(rows) % 500 == 0 and len(rows) > 0:
            tmp = pd.DataFrame(rows)
            out_path = os.path.join(PHASE4_DIR, f"{part_prefix}{start_i + len(rows):06d}.parquet")
            tmp.to_parquet(out_path, index=False)
            rows = []

if rows:
    tmp = pd.DataFrame(rows)
    out_path = os.path.join(PHASE4_DIR, f"{part_prefix}{len(df_tr):06d}.parquet")
    tmp.to_parquet(out_path, index=False)

print("✅ Phase4A cache written into:", PHASE4_DIR)
print("Files:", _existing_parts()[:5], "... total:", len(_existing_parts()))


# %%
import glob

def read_phase4_parts(phase4_dir):
    paths = sorted(glob.glob(os.path.join(phase4_dir, f"{part_prefix}*.parquet")))
    dfs = [pd.read_parquet(p) for p in paths]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

df_ev = read_phase4_parts(PHASE4_DIR)
print("Loaded evidence df:", df_ev.shape)
print(df_ev.head(2))

# Example decode
ex = df_ev.iloc[0]
label_probs = json.loads(ex["label_probs_json"]) if ex["label_probs_json"] else None
concept_max = json.loads(ex["concept_max_json"]) if ex["concept_max_json"] else None
region_top  = json.loads(ex["region_top_json"])  if ex["region_top_json"]  else None
print("Decoded:", type(label_probs), type(concept_max), type(region_top))

# %%
import os, glob, json
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

PHASE4_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1"
PHASE4B_DIR = os.path.join(PHASE4_DIR, "retrieval_index_v1")
os.makedirs(PHASE4B_DIR, exist_ok=True)

print("PHASE4_DIR:", PHASE4_DIR)
print("PHASE4B_DIR:", PHASE4B_DIR)

# ----------------------------
# Helpers
# ----------------------------
def _ensure_list(x):
    """Evidence columns may be stored as list or JSON string; normalize."""
    if isinstance(x, list):
        return x
    if x is None:
        return []
    if isinstance(x, str):
        x = x.strip()
        if x == "":
            return []
        return json.loads(x)
    # pyarrow / numpy object fallback
    try:
        return list(x)
    except Exception:
        return []

def _stack_col(df, col, expected_len, dtype=np.float32):
    arrs = []
    bad = 0
    for v in tqdm(df[col].tolist(), desc=f"stack {col}"):
        lst = _ensure_list(v)
        if len(lst) != expected_len:
            bad += 1
            # pad / truncate to be safe
            if len(lst) < expected_len:
                lst = lst + [0.0] * (expected_len - len(lst))
            else:
                lst = lst[:expected_len]
        arrs.append(np.asarray(lst, dtype=dtype))
    if bad:
        print(f"[WARN] {col}: fixed length mismatch for {bad} rows")
    return np.stack(arrs, axis=0)

# ----------------------------
# Load all evidence parts
# ----------------------------
parts = sorted(glob.glob(os.path.join(PHASE4_DIR, "mimic_train_evidence_part*.parquet")))
assert len(parts) > 0, "No Phase4A evidence parts found."

use_cols = [
    "row_idx", "subject_id", "path",
    "indication", "findings", "impression",
    "label_probs_json", "label_pred_json",
    "concept_max_json",
    # region_top_json is optional and large; keep out for retrieval index
]
dfs = []
for p in tqdm(parts, desc="Loading evidence parts"):
    dfs.append(pd.read_parquet(p, columns=[c for c in use_cols if c in pd.read_parquet(p).columns]))
df_ev = pd.concat(dfs, ignore_index=True)

df_ev = df_ev.sort_values("row_idx").reset_index(drop=True)
print("Loaded evidence df:", df_ev.shape)
print(df_ev.head(2)[["row_idx","subject_id","path"]])

# ----------------------------
# Build retrieval vectors: concat([phase2_probs(14), concept_max(31)]) => 45 dims
# ----------------------------
P = _stack_col(df_ev, "label_probs_json", expected_len=14, dtype=np.float32)
C = _stack_col(df_ev, "concept_max_json", expected_len=31, dtype=np.float32)
X = np.concatenate([P, C], axis=1).astype(np.float32)  # (N,45)

# L2 normalize for cosine retrieval
X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

print("X:", X.shape, "X_norm:", X_norm.shape, "dtype:", X_norm.dtype)

# Save index arrays
vec_path = os.path.join(PHASE4B_DIR, "train_vecs_norm_fp32.npy")
meta_path = os.path.join(PHASE4B_DIR, "train_meta.parquet")

np.save(vec_path, X_norm)

# Save lightweight meta
meta = df_ev[["row_idx","subject_id","path","indication","findings","impression"]].copy()
meta.to_parquet(meta_path, index=False)

print("✅ Saved retrieval index:")
print("  vecs:", vec_path)
print("  meta:", meta_path)
print("  N:", len(meta), "D:", X_norm.shape[1])


# %%
import numpy as np
import pandas as pd

vec_path = os.path.join(PHASE4B_DIR, "train_vecs_norm_fp32.npy")
meta_path = os.path.join(PHASE4B_DIR, "train_meta.parquet")

train_vecs = np.load(vec_path, mmap_mode="r")     # (N,45) normalized
train_meta = pd.read_parquet(meta_path)           # N rows

print("train_vecs:", train_vecs.shape, train_vecs.dtype)
print("train_meta:", train_meta.shape)

def l2norm(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32, copy=False)
    return v / (np.linalg.norm(v) + 1e-12)

def retrieve_topk(query_vec_45: np.ndarray, k: int = 5, block: int = 8192):
    """
    Cosine retrieval on normalized vectors.
    query_vec_45: shape (45,) or (1,45)
    """
    q = query_vec_45.reshape(-1).astype(np.float32)
    q = l2norm(q)

    N = train_vecs.shape[0]
    best_scores = np.full((k,), -1e9, dtype=np.float32)
    best_idx = np.full((k,), -1, dtype=np.int64)

    for s in range(0, N, block):
        e = min(N, s + block)
        sims = train_vecs[s:e] @ q  # (block,)
        if len(sims) <= k:
            local_top = np.arange(len(sims))
        else:
            local_top = np.argpartition(sims, -k)[-k:]

        cand_scores = sims[local_top]
        cand_idx = local_top + s

        # merge with running topk
        all_scores = np.concatenate([best_scores, cand_scores])
        all_idx = np.concatenate([best_idx, cand_idx])

        sel = np.argpartition(all_scores, -k)[-k:]
        best_scores = all_scores[sel]
        best_idx = all_idx[sel]

    order = np.argsort(-best_scores)
    best_scores = best_scores[order]
    best_idx = best_idx[order]
    return best_idx, best_scores

# quick self-test: retrieve for first training vector
idx, sc = retrieve_topk(train_vecs[0], k=5)
print("Top-5 indices:", idx)
print("Top-5 scores:", sc)
print(train_meta.iloc[idx][["row_idx","subject_id"]].head())


# %%
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np

# IMPORTANT: use the same img_size used in Phase-2/3 training
IMG_SIZE = 224

def load_rgb(path):
    return Image.open(path).convert("RGB")

import torchvision.transforms as _T
_tfm_cached = _T.Compose([
    _T.Resize((224, 224)),
    _T.ToTensor(),
    _T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
def img_transform(img, size=224):
    return _tfm_cached(img)

@torch.no_grad()
def query_vec_from_image(path: str):
    """
    Returns:
      q45: np.ndarray (45,) = concat([phase2_probs(14), concept_max(31)]) then L2 normalized outside if needed
      p14: (14,) probs
      concept_max31: (31,) max-over-regions scores
    """
    img = img_transform(load_rgb(path), size=IMG_SIZE)  # [3,H,W]

    # ---- Phase-2 expects [B,2,C,H,W] + view_mask ----
    C, H, W = img.shape
    dummy_lateral = torch.zeros(C, H, W)
    x_views = torch.stack([img, dummy_lateral], dim=0).unsqueeze(0).to(device)  # [1,2,3,H,W]
    view_mask = torch.tensor([[1.0, 0.0]], device=device)                       # [1,2]

    with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
        logits2 = clf2(x_views, view_mask)               # [1,14]
        p14 = torch.sigmoid(logits2).squeeze(0).float().cpu().numpy()

    # ---- Phase-3 expects [B,C,H,W] ----
    x = img.unsqueeze(0).to(device)                      # [1,3,H,W]
    with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
        # Use your profa.encode_tokens and profa.concept_scores (as you patched)
        _, region_tok, _ = profa.encode_tokens(x)        # region_tok: [1,K,D]
        scores = profa.concept_scores(region_tok)[0]     # [K, N_CONCEPTS]
        concept_max31 = scores.max(dim=0).values.float().cpu().numpy()  # [31]

    q45 = np.concatenate([p14.astype(np.float32), concept_max31.astype(np.float32)], axis=0)
    return q45, p14, concept_max31

# Demo on one image (replace with any known path)
demo_path = train_meta.iloc[0]["path"]
q45, p14, c31 = query_vec_from_image(demo_path)
print("q45:", q45.shape, "p14:", p14.shape, "c31:", c31.shape)


# %%
def generate_by_retrieval(query_path: str, k: int = 5):
    q45, p14, c31 = query_vec_from_image(query_path)
    q45n = q45 / (np.linalg.norm(q45) + 1e-12)

    idx, sc = retrieve_topk(q45n, k=k)
    neighbors = train_meta.iloc[idx].copy()
    neighbors["sim"] = sc

    # Option-B v0: take top-1 report as generated
    top1 = neighbors.iloc[0]
    gen = {
        "query_path": query_path,
        "retrieved_row_idx": int(top1["row_idx"]),
        "retrieved_subject_id": int(top1["subject_id"]),
        "sim": float(top1["sim"]),
        "generated_findings": str(top1["findings"]),
        "generated_impression": str(top1["impression"]),
        "phase2_probs": p14.tolist(),
        "concept_max": c31.tolist(),
    }
    return gen, neighbors

# Demo
gen, neighbors = generate_by_retrieval(demo_path, k=5)
print("Generated impression (top1):\n", gen["generated_impression"][:600], "...\n")
print(neighbors[["row_idx","subject_id","sim"]].head(5))


# %% [markdown]
# ## Phase 4C - RAG Report Generation Baselines
# %%
import pandas as pd
import os, json
from tqdm.auto import tqdm

PHASE1_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase1_outputs_v2"
holdout_path = os.path.join(PHASE1_DIR, "mimic_val_chexbert.parquet")
df_holdout = pd.read_parquet(holdout_path)
print("Loaded holdout:", df_holdout.shape)

# Try to locate the image path column robustly
path_col = None
for c in ["best_frontal_path", "path", "frontal_path"]:
    if c in df_holdout.columns:
        path_col = c
        break
assert path_col is not None, f"Couldn't find image path column in holdout. Columns: {df_holdout.columns.tolist()}"

# Filter existing files (safety)
df_holdout = df_holdout[df_holdout[path_col].notna()].copy()
df_holdout = df_holdout[df_holdout[path_col].apply(lambda p: os.path.exists(p))].reset_index(drop=True)
print("Holdout with existing images:", df_holdout.shape, "path_col:", path_col)

out_rows = []
OUT_PARQUET = os.path.join(PHASE4_DIR, "holdout_generated_v0.parquet")

for i in tqdm(range(len(df_holdout)), desc="Holdout retrieval-gen"):
    pth = df_holdout.loc[i, path_col]
    try:
        gen, neigh = generate_by_retrieval(pth, k=5)
        out_rows.append({
            "i": i,
            "path": gen["query_path"],
            "sim": gen["sim"],
            "retrieved_row_idx": gen["retrieved_row_idx"],
            "retrieved_subject_id": gen["retrieved_subject_id"],
            "generated_findings": gen["generated_findings"],
            "generated_impression": gen["generated_impression"],
            "phase2_probs_json": json.dumps(gen["phase2_probs"]),
            "concept_max_json": json.dumps(gen["concept_max"]),
            "retrieved_topk_json": json.dumps(
                neigh[["row_idx","subject_id","sim"]].to_dict(orient="records")
            )
        })
    except Exception as e:
        out_rows.append({"i": i, "path": pth, "error": str(e)})

df_out = pd.DataFrame(out_rows)
df_out.to_parquet(OUT_PARQUET, index=False)
print("✅ Saved:", OUT_PARQUET)
print(df_out.head(3))


# %%
import os, glob, json
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

PHASE4_DIR  = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1"
PHASE4B_DIR = os.path.join(PHASE4_DIR, "retrieval_index_v1")

HOLDOUT_V0 = os.path.join(PHASE4_DIR, "holdout_generated_v0.parquet")

# Load all train evidence parts (they include impression + label_pred_json etc.)
part_paths = sorted(glob.glob(os.path.join(PHASE4_DIR, "mimic_train_evidence_part*.parquet")))
assert len(part_paths) > 0, "No train evidence parts found."

df_train = []
for p in tqdm(part_paths, desc="load train evidence"):
    df_train.append(pd.read_parquet(p))
df_train = pd.concat(df_train, ignore_index=True)

df_ho = pd.read_parquet(HOLDOUT_V0)

print("df_train:", df_train.shape, "cols:", list(df_train.columns))
print("df_ho   :", df_ho.shape, "cols:", list(df_ho.columns))


# %%
def jloads(x):
    if isinstance(x, (list, dict)):
        return x
    if x is None:
        return None
    return json.loads(x)

# train
P_tr = np.vstack(df_train["label_probs_json"].map(jloads).to_list()).astype(np.float32)  # [N,14]
C_tr = np.vstack(df_train["concept_max_json"].map(jloads).to_list()).astype(np.float32)  # [N,31]
X_tr = np.concatenate([P_tr, C_tr], axis=1).astype(np.float32)  # [N,45]

Ypred_tr = np.vstack(df_train["label_pred_json"].map(jloads).to_list()).astype(np.int32) # [N,14]

# holdout queries
P_ho = np.vstack(df_ho["phase2_probs_json"].map(jloads).to_list()).astype(np.float32)    # [M,14]
C_ho = np.vstack(df_ho["concept_max_json"].map(jloads).to_list()).astype(np.float32)     # [M,31]
X_ho = np.concatenate([P_ho, C_ho], axis=1).astype(np.float32)  # [M,45]

print("X_tr:", X_tr.shape, "X_ho:", X_ho.shape)


# %%
eps = 1e-6
mu  = X_tr.mean(axis=0, keepdims=True)
std = X_tr.std(axis=0, keepdims=True) + eps

Xtr_z = (X_tr - mu) / std
Xho_z = (X_ho - mu) / std

# L2 normalize
Xtr_n = Xtr_z / (np.linalg.norm(Xtr_z, axis=1, keepdims=True) + eps)
Xho_n = Xho_z / (np.linalg.norm(Xho_z, axis=1, keepdims=True) + eps)

# quick sanity: similarity spread vs collapse
sims_diag = np.sum(Xho_n * Xho_n, axis=1)  # should be ~1
print("query self-sim mean:", float(sims_diag.mean()))
print("train vec norm mean:", float(np.linalg.norm(Xtr_n, axis=1).mean()))


# %%
# You should have CHEX_LABELS and thr from Phase-2 in memory.
# If not, load thr from phase2_metrics_and_thresholds.json:
PHASE2_JSON = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase2_outputs_v1/phase2_metrics_and_thresholds.json"
if "thr" not in globals():
    import json
    with open(PHASE2_JSON, "r") as f:
        d = json.load(f)
    # keep in label order used earlier
    thr = np.array([d["thr_tuned"][lab] for lab in CHEX_LABELS], dtype=np.float32)
    print("Loaded thr from JSON. Sample:", thr[:5])

Ypred_ho = (P_ho >= thr[None, :]).astype(np.int32)  # [M,14]

def jaccard(a01, b01):
    inter = np.logical_and(a01==1, b01==1).sum()
    uni   = np.logical_or(a01==1,  b01==1).sum()
    return float(inter / (uni + 1e-9))

TOPK = 50
ALPHA = 0.75  # cosine weight
BETA  = 0.25  # jaccard weight

rows = []
for i in tqdm(range(Xho_n.shape[0]), desc="phase4D reranked retrieval"):
    q = Xho_n[i]                                  # [45]
    sims = Xtr_n @ q                               # [N]
    idx = np.argpartition(-sims, TOPK)[:TOPK]
    idx = idx[np.argsort(-sims[idx])]              # sort topk

    # rerank inside TOPK using label overlap
    best = None
    best_score = -1e9
    yq = Ypred_ho[i]

    for j in idx:
        jac = jaccard(yq, Ypred_tr[j])
        score = ALPHA * float(sims[j]) + BETA * jac
        if score > best_score:
            best_score = score
            best = j

    r = df_train.iloc[int(best)]
    # choose what to "generate" (still baseline: copy)
    gen_imp = r["impression"] if "impression" in r else ""
    gen_fnd = r["findings"] if "findings" in r else ""

    # keep a small topk trace for debugging
    topk_trace = [{"row_idx": int(df_train.iloc[int(j)]["row_idx"]),
                   "subject_id": int(df_train.iloc[int(j)]["subject_id"]),
                   "sim": float(sims[int(j)])} for j in idx[:10]]

    rows.append({
        "i": int(df_ho.iloc[i]["i"]) if "i" in df_ho.columns else int(i),
        "path": df_ho.iloc[i]["path"],
        "sim_rerank": float(best_score),
        "retrieved_row_idx": int(r["row_idx"]),
        "retrieved_subject_id": int(r["subject_id"]),
        "generated_findings": str(gen_fnd),
        "generated_impression": str(gen_imp),
        "phase2_probs_json": json.dumps(P_ho[i].tolist()),
        "concept_max_json": json.dumps(C_ho[i].tolist()),
        "retrieved_topk_json": json.dumps(topk_trace),
    })

df_v1 = pd.DataFrame(rows)
OUT_V1 = os.path.join(PHASE4_DIR, "holdout_generated_v1.parquet")
df_v1.to_parquet(OUT_V1, index=False)
print("✅ Saved:", OUT_V1, "shape:", df_v1.shape)
print(df_v1.head(2))


# %%
GEN_PATH = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1/holdout_generated_v1.parquet"
print("Now evaluate:", GEN_PATH)


# %%
import json
import numpy as np
import pandas as pd

GEN_PATH = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1/holdout_generated_v1.parquet"
df_v1 = pd.read_parquet(GEN_PATH)

def jloads(x):
    if isinstance(x, (list, dict)): return x
    return json.loads(x)

topk = df_v1["retrieved_topk_json"].map(jloads).tolist()

top1 = np.array([t[0]["sim"] if len(t) else np.nan for t in topk], dtype=np.float32)
top5 = np.array([t[4]["sim"] if len(t) > 4 else np.nan for t in topk], dtype=np.float32)
gap15 = top1 - top5

def pct(a):
    a = a[~np.isnan(a)]
    return {p: float(np.percentile(a, p)) for p in [0,1,5,10,25,50,75,90,95,99,100]}

print("Top1 cosine(sim) percentiles:", pct(top1))
print("Top1-Top5 gap percentiles  :", pct(gap15))
print("sim_rerank percentiles     :", pct(df_v1['sim_rerank'].to_numpy(np.float32)))


# %%
import re

PHASE1_VAL = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase1_outputs_v2/mimic_val_chexbert.parquet"
df_gt = pd.read_parquet(PHASE1_VAL)

# We join using holdout "path" == df_gt["best_frontal_path"]
path_col_gt = "best_frontal_path" if "best_frontal_path" in df_gt.columns else "path"
assert path_col_gt in df_gt.columns, f"GT parquet missing path column. Has: {df_gt.columns}"

def extract_impression(txt: str) -> str:
    if txt is None or (isinstance(txt, float) and np.isnan(txt)):
        return ""
    t = str(txt)
    # normalize spacing
    t = re.sub(r"\s+", " ", t).strip()
    lo = t.lower()
    # try to grab impression section
    m = re.search(r"(impression:)(.*)$", lo, flags=re.IGNORECASE)
    if m:
        start = m.start(2)
        return t[start:].strip()
    # fallback: whole text (CheXbert will still work but noisier)
    return t

# merge
df_eval = df_v1.merge(
    df_gt[[path_col_gt, "text"]].rename(columns={path_col_gt: "path"}),
    on="path",
    how="left",
)

print("df_eval:", df_eval.shape, "missing GT text:", float(df_eval["text"].isna().mean()))

df_eval["gt_impression"]  = df_eval["text"].apply(extract_impression)
df_eval["gen_impression"] = df_eval["generated_impression"].apply(extract_impression)

print("Empty gen_impression %:", float((df_eval["gen_impression"].str.len() == 0).mean()))
print("Empty gt_impression % :", float((df_eval["gt_impression"].str.len() == 0).mean()))

df_eval[["path","gt_impression","gen_impression"]].head(2)


# %%
import numpy as np

assert "label_df_chexbert" in globals(), "CheXbert labeler not found in globals. Tell me and I’ll give the loader cell."

# label a subset first (fast sanity)
_ = label_df_chexbert(pd.DataFrame({"text": df_eval["gt_impression"].iloc[:8].tolist()}), text_col="text")
print("CheXbert labeler sanity OK ✅")

# full label
df_gt_lab  = label_df_chexbert(pd.DataFrame({"text": df_eval["gt_impression"].tolist()}),  text_col="text")
df_gen_lab = label_df_chexbert(pd.DataFrame({"text": df_eval["gen_impression"].tolist()}), text_col="text")

# Extract matrices in CHEX_LABELS order
Ygt  = np.vstack([df_gt_lab[lab].to_numpy()  for lab in CHEX_LABELS]).T.astype(np.float32)   # [N,14]
Ygen = np.vstack([df_gen_lab[lab].to_numpy() for lab in CHEX_LABELS]).T.astype(np.float32)  # [N,14]

# Mention-level evaluation: evaluate only where GT is known (not NaN).
mask = ~np.isnan(Ygt)                          # [N,14]
gt_pos  = ((Ygt == 1) | (Ygt == -1))           # pos or uncertain
gen_pos = ((Ygen == 1) | (Ygen == -1))         # treat NaN as not-mentioned => False

eps = 1e-9

# micro
tp = np.logical_and(gen_pos, gt_pos) & mask
fp = np.logical_and(gen_pos, ~gt_pos) & mask
fn = np.logical_and(~gen_pos, gt_pos) & mask

TP = tp.sum()
FP = fp.sum()
FN = fn.sum()
prec = TP / (TP + FP + eps)
rec  = TP / (TP + FN + eps)
f1_micro = 2 * prec * rec / (prec + rec + eps)

# macro per label
f1s = []
per_label = {}
for j, lab in enumerate(CHEX_LABELS):
    mj = mask[:, j]
    if mj.sum() == 0:
        per_label[lab] = np.nan
        continue
    tpj = (np.logical_and(gen_pos[:, j],  gt_pos[:, j]) & mj).sum()
    fpj = (np.logical_and(gen_pos[:, j], ~gt_pos[:, j]) & mj).sum()
    fnj = (np.logical_and(~gen_pos[:, j], gt_pos[:, j]) & mj).sum()
    pj = tpj / (tpj + fpj + eps)
    rj = tpj / (tpj + fnj + eps)
    f1j = 2 * pj * rj / (pj + rj + eps)
    per_label[lab] = float(f1j)
    f1s.append(f1j)

f1_macro = float(np.nanmean(f1s))
gt_known_frac = float(mask.mean())

print("\n=== Phase-4D HOLDOUT CheXbert Agreement (Impression-only) ===")
print("N:", len(df_eval), "GT-known label fraction:", gt_known_frac)
print("F1 micro:", float(f1_micro))
print("F1 macro:", float(f1_macro))

# show worst/best
pairs = [(lab, per_label[lab]) for lab in CHEX_LABELS]
pairs = [(a,b) for a,b in pairs if not (b is None or (isinstance(b,float) and np.isnan(b)))]
pairs_sorted = sorted(pairs, key=lambda x: x[1])

print("\nWorst 5 labels by F1:")
for lab, v in pairs_sorted[:5]:
    print(f"  {lab:28s} F1={v}")

print("\nBest 5 labels by F1:")
for lab, v in pairs_sorted[-5:][::-1]:
    print(f"  {lab:28s} F1={v}")


# %%
import os, json, re
import numpy as np
import pandas as pd

PHASE4_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1"
TRAIN_PARTS_GLOB = os.path.join(PHASE4_DIR, "mimic_train_evidence_part*.parquet")
HOLDOUT_V1 = os.path.join(PHASE4_DIR, "holdout_generated_v1.parquet")
HOLDOUT_V2 = os.path.join(PHASE4_DIR, "holdout_generated_v2.parquet")

def jloads(x):
    if isinstance(x, (list, dict)): return x
    return json.loads(x)

# ---- load train evidence (from parts) ----
parts = sorted([p for p in glob.glob(TRAIN_PARTS_GLOB)])
assert len(parts) > 0, "No train evidence parts found."

df_train = pd.concat([pd.read_parquet(p) for p in parts], axis=0, ignore_index=True)
print("df_train:", df_train.shape, "cols:", list(df_train.columns))

# decode cached json columns for fast access via dicts
df_train["label_pred"]  = df_train["label_pred_json"].map(jloads)
df_train["label_probs"] = df_train["label_probs_json"].map(jloads)

# index by row_idx for O(1) lookups
train_impr = dict(zip(df_train["row_idx"].astype(int), df_train["impression"].astype(str)))
train_pred = dict(zip(df_train["row_idx"].astype(int), df_train["label_pred"]))
train_prob = dict(zip(df_train["row_idx"].astype(int), df_train["label_probs"]))

# ---- load holdout v1 ----
df_v1 = pd.read_parquet(HOLDOUT_V1)
df_v1["phase2_probs"]   = df_v1["phase2_probs_json"].map(jloads)
df_v1["concept_max"]    = df_v1["concept_max_json"].map(jloads)
df_v1["retrieved_topk"] = df_v1["retrieved_topk_json"].map(jloads)
print("df_v1:", df_v1.shape, "cols:", list(df_v1.columns))


# %%
# --- sentence utils ---
_bad_line = re.compile(r"(discussed with dr|discussed w/|called to|communicated to|phone|pagers?|at \d{1,2}:\d{2}|am\b|pm\b)", re.I)

def clean_text(t: str) -> str:
    t = str(t)
    t = t.replace("\\n", " ").replace("\n", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return t

def split_sentences(t: str):
    t = clean_text(t)
    # conservative splitting
    raw = re.split(r"[.;]+", t)
    out = []
    for s in raw:
        s = s.strip(" -,:")
        if len(s) < 8: 
            continue
        if _bad_line.search(s):
            continue
        out.append(s)
    return out

# --- label mention patterns (tuneable) ---
LABEL_PATTERNS = {
    "Pneumothorax": [
        r"\bpneumothorax\b", r"\bptx\b"
    ],
    "Pleural Other": [
        r"\bpleural\b.*\b(thickening|plaque|plaques|scarring|fibrosis|calcif|calcification)\b",
        r"\bpleural\b.*\bapical cap\b",
    ],
    "Enlarged Cardiomediastinum": [
        r"\bcardiomediastinal\b.*\benlarg", r"\benlarg(ed)?\b.*\bcardiomediastinal\b",
        r"\bmediastin(al|um)\b.*\benlarg", r"\bcardiac silhouette\b.*\benlarg"
    ],
    "Consolidation": [
        r"\bconsolidation\b", r"\bairspace\b.*\bopacity\b", r"\blower lobe\b.*\bopacity\b"
    ],
    "Lung Lesion": [
        r"\bnodule\b", r"\bmass\b", r"\blesion\b", r"\bspiculated\b"
    ],
    # also useful helpers
    "Pleural Effusion": [r"\beffusion\b", r"\bpleural effusion\b"],
    "Atelectasis": [r"\batelectasis\b", r"\bsubsegmental\b.*\batelectasis\b"],
    "Lung Opacity": [r"\bopacity\b", r"\binfiltrate\b", r"\bairspace\b"],
    "Edema": [r"\bedema\b", r"\bvascular congestion\b"],
    "Cardiomegaly": [r"\bcardiomegaly\b", r"\benlarged heart\b"],
    "Fracture": [r"\bfracture\b", r"\brib fracture\b"],
    "Support Devices": [r"\bendotracheal\b", r"\bng tube\b", r"\bcentral line\b", r"\bpicc\b", r"\bchest tube\b"],
    "No Finding": [r"\bno acute\b", r"\bno acute cardiopulmonary\b", r"\bno acute process\b", r"\bclear\b"],
}

def sentence_mentions_label(sent: str, label: str) -> bool:
    pats = LABEL_PATTERNS.get(label, [])
    for p in pats:
        if re.search(p, sent, flags=re.I):
            return True
    return False

# --- target label selection: tuned thresholds + margins for hard labels ---
# thr is your tuned thresholds array [14] (already loaded in your notebook earlier)
thr_map = {CHEX_LABELS[i]: float(thr[i]) for i in range(len(CHEX_LABELS))}

MARGIN = {lab: 0.0 for lab in CHEX_LABELS}
MARGIN["Pneumothorax"] = 0.20
MARGIN["Pleural Other"] = 0.15
MARGIN["Lung Lesion"] = 0.10
MARGIN["Consolidation"] = 0.10
MARGIN["Enlarged Cardiomediastinum"] = 0.10

def pick_target_labels(p14):
    # p14 list length 14
    targets = []
    for i, lab in enumerate(CHEX_LABELS):
        if float(p14[i]) >= (thr_map[lab] - MARGIN.get(lab, 0.0)):
            targets.append(lab)
    # Avoid "No Finding" when any other positive exists
    if "No Finding" in targets and len(targets) > 1:
        targets = [t for t in targets if t != "No Finding"]
    return targets


# %%
def candidate_score(sim, q_probs, cand_row_idx, targets):
    # candidate label overlap + prob alignment
    cand_pred = train_pred.get(cand_row_idx, None)
    cand_prob = train_prob.get(cand_row_idx, None)

    overlap = 0.0
    if cand_pred is not None:
        cand_set = {CHEX_LABELS[i] for i,v in enumerate(cand_pred) if int(v)==1}
        if len(targets) > 0:
            overlap = len(cand_set.intersection(set(targets))) / max(1, len(set(targets)))

    align = 0.0
    if cand_prob is not None:
        # dot product alignment (both are 14-d)
        qp = np.asarray(q_probs, dtype=np.float32)
        cp = np.asarray(cand_prob, dtype=np.float32)
        align = float(np.dot(qp, cp) / (np.linalg.norm(qp)+1e-9) / (np.linalg.norm(cp)+1e-9))

    # weights (tuneable)
    return float(sim) * (0.55 + 0.30*overlap + 0.15*align)

def generate_impression_v2(q_probs, retrieved_topk, topK=40, max_sents=5):
    targets = pick_target_labels(q_probs)

    # score candidates
    cands = []
    for item in retrieved_topk[:topK]:
        ridx = int(item["row_idx"])
        sim  = float(item["sim"])
        sc   = candidate_score(sim, q_probs, ridx, targets)
        cands.append((sc, ridx, sim))
    cands.sort(reverse=True, key=lambda x: x[0])

    # if no targets, return clean no-finding style from best candidate or a default
    if len(targets) == 0:
        if len(cands):
            base = train_impr.get(cands[0][1], "")
            # keep only first sentence-ish
            ss = split_sentences(base)
            if len(ss):
                return ss[0].strip() + "."
        return "No acute cardiopulmonary abnormality."

    # collect sentences from top candidates
    pool = []
    for sc, ridx, sim in cands[:min(12, len(cands))]:
        imp = train_impr.get(ridx, "")
        for s in split_sentences(imp):
            pool.append((sc, ridx, s))

    # pick one strong sentence per target label
    chosen = []
    used = set()

    # prioritize your worst labels first (then others)
    priority = ["Pneumothorax","Pleural Other","Enlarged Cardiomediastinum","Consolidation","Lung Lesion"]
    order = [l for l in priority if l in targets] + [l for l in targets if l not in priority]

    for lab in order:
        best = None
        for sc, ridx, s in pool:
            key = s.lower()
            if key in used: 
                continue
            if sentence_mentions_label(s, lab):
                best = (sc, s)
                break
        if best is not None:
            used.add(best[1].lower())
            chosen.append(best[1].strip())

    # if still too short, add 1-2 high-score general sentences that don't contradict
    if len(chosen) < 2:
        for sc, ridx, s in pool:
            if len(chosen) >= 2:
                break
            key = s.lower()
            if key in used:
                continue
            # avoid strong negations if we have positives
            if re.search(r"\bno\b.*\b(pneumothorax|effusion|consolidation|edema)\b", s, re.I):
                continue
            used.add(key)
            chosen.append(s.strip())

    # cap length
    chosen = chosen[:max_sents]

    # final cleanup: remove leading "impression:" if present
    out = []
    for s in chosen:
        s = re.sub(r"^\s*impression:\s*", "", s, flags=re.I).strip()
        if not s.endswith("."):
            s += "."
        out.append(s)

    # if nothing selected (edge case)
    if len(out) == 0:
        return "Findings noted consistent with predicted abnormalities."
    return " ".join(out)

# run v2 generation for holdout
rows = []
for _, r in df_v1.iterrows():
    q_probs = r["phase2_probs"]
    topk    = r["retrieved_topk"]
    gen2    = generate_impression_v2(q_probs, topk, topK=40, max_sents=5)

    rows.append({
        **{k: r[k] for k in df_v1.columns},   # keep everything from v1
        "generated_impression_v2": gen2,
    })

df_v2 = pd.DataFrame(rows)
df_v2.to_parquet(HOLDOUT_V2, index=False)
print("✅ Saved:", HOLDOUT_V2, "shape:", df_v2.shape)
df_v2[["sim_rerank","generated_impression","generated_impression_v2"]].head(3)


# %%
# Extract matrices in CHEX_LABELS order
Ygt  = np.vstack([df_gt_lab[lab].to_numpy()  for lab in CHEX_LABELS]).T.astype(np.float32)   # [N,14]
Ygen = np.vstack([df_gen_lab[lab].to_numpy() for lab in CHEX_LABELS]).T.astype(np.float32)  # [N,14]

# Mention-level evaluation: evaluate only where GT is known (not NaN).
mask = ~np.isnan(Ygt)                          # [N,14]
gt_pos  = ((Ygt == 1) | (Ygt == -1))           # pos or uncertain
gen_pos = ((Ygen == 1) | (Ygen == -1))         # treat NaN as not-mentioned => False

eps = 1e-9

# micro
tp = np.logical_and(gen_pos, gt_pos) & mask
fp = np.logical_and(gen_pos, ~gt_pos) & mask
fn = np.logical_and(~gen_pos, gt_pos) & mask

TP = tp.sum()
FP = fp.sum()
FN = fn.sum()
prec = TP / (TP + FP + eps)
rec  = TP / (TP + FN + eps)
f1_micro = 2 * prec * rec / (prec + rec + eps)

# macro per label
f1s = []
per_label = {}
for j, lab in enumerate(CHEX_LABELS):
    mj = mask[:, j]
    if mj.sum() == 0:
        per_label[lab] = np.nan
        continue
    tpj = (np.logical_and(gen_pos[:, j],  gt_pos[:, j]) & mj).sum()
    fpj = (np.logical_and(gen_pos[:, j], ~gt_pos[:, j]) & mj).sum()
    fnj = (np.logical_and(~gen_pos[:, j], gt_pos[:, j]) & mj).sum()
    pj = tpj / (tpj + fpj + eps)
    rj = tpj / (tpj + fnj + eps)
    f1j = 2 * pj * rj / (pj + rj + eps)
    per_label[lab] = float(f1j)
    f1s.append(f1j)

f1_macro = float(np.nanmean(f1s))
gt_known_frac = float(mask.mean())

print("\n=== Phase-4D HOLDOUT CheXbert Agreement (Impression-only) ===")
print("N:", len(df_eval), "GT-known label fraction:", gt_known_frac)
print("F1 micro:", float(f1_micro))
print("F1 macro:", float(f1_macro))

# show worst/best
pairs = [(lab, per_label[lab]) for lab in CHEX_LABELS]
pairs = [(a,b) for a,b in pairs if not (b is None or (isinstance(b,float) and np.isnan(b)))]
pairs_sorted = sorted(pairs, key=lambda x: x[1])

print("\nWorst 5 labels by F1:")
for lab, v in pairs_sorted[:5]:
    print(f"  {lab:28s} F1={v}")

print("\nBest 5 labels by F1:")
for lab, v in pairs_sorted[-5:][::-1]:
    print(f"  {lab:28s} F1={v}")


# %%
import os, re, json
import numpy as np
import pandas as pd

PHASE4_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1"
HOLDOUT_V3 = os.path.join(PHASE4_DIR, "holdout_generated_v3.parquet")

def jloads(x):
    if isinstance(x, (list, dict)): return x
    return json.loads(x)

# --- Make fast lookup from train row_idx -> impression text
train_impr = dict(zip(df_train["row_idx"].astype(int), df_train["impression"].astype(str)))

# -------- Text cleaning helpers --------
_bad_line = re.compile(r"(discussed with dr|discussed w/|called to|communicated to|phone|pager|at \d{1,2}:\d{2}\s*(a\.m|p\.m)?|am\b|pm\b)", re.I)

def clean_text(t: str) -> str:
    t = str(t)
    t = t.replace("\\n", " ").replace("\n", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return t

def take_impression_only(t: str) -> str:
    t = clean_text(t)
    # if the string contains "impression:", keep the last impression chunk
    m = re.findall(r"impression:\s*(.*)", t, flags=re.I)
    if m:
        t = m[-1]
    # strip leading junk quotes/commas
    t = t.strip(" '\"[],")
    return t

def split_sentences(t: str):
    t = take_impression_only(t)
    raw = re.split(r"[.;]+", t)
    out = []
    for s in raw:
        s = s.strip(" -,:")
        if len(s) < 8: 
            continue
        if _bad_line.search(s):
            continue
        out.append(s)
    return out

# -------- Label patterns + polarity --------
LABEL_PATS = {
    "Pneumothorax":   [r"\bpneumothorax\b", r"\bptx\b"],
    "Pleural Other":  [r"\bpleural\b.*\b(thickening|plaque|plaques|scarring|fibrosis|calcif|calcification)\b",
                       r"\bapical cap\b"],
    "Fracture":       [r"\bfracture(s)?\b", r"\brib fracture(s)?\b"],
    "Support Devices":[r"\bendotracheal\b", r"\bet tube\b", r"\btracheostomy\b", r"\bng tube\b",
                       r"\bcentral line\b", r"\bpicc\b", r"\bchest tube\b", r"\bcatheter\b", r"\bpacing\b"],
    "Consolidation":  [r"\bconsolidation\b", r"\bairspace\b.*\bopacity\b"],
    "Lung Lesion":    [r"\bnodule\b", r"\bmass\b", r"\blesion\b"],
}

NEG_WORDS = re.compile(r"\b(no|not|without|absent|negative for|free of|no evidence of|cannot exclude)\b", re.I)

def find_label_span(sent: str, label: str):
    for p in LABEL_PATS.get(label, []):
        m = re.search(p, sent, flags=re.I)
        if m:
            return m.start(), m.end()
    return None

def is_negated(sent: str, span, window_chars=40):
    # simple heuristic: negation word appears shortly before match
    s0 = max(0, span[0] - window_chars)
    ctx = sent[s0:span[0]]
    return bool(NEG_WORDS.search(ctx))

def mentions_affirmative(sent: str, label: str) -> bool:
    sp = find_label_span(sent, label)
    if not sp:
        return False
    return not is_negated(sent, sp)

def mentions_any(sent: str, label: str) -> bool:
    return find_label_span(sent, label) is not None

# ---- thresholds / target labels ----
thr_map = {CHEX_LABELS[i]: float(thr[i]) for i in range(len(CHEX_LABELS))}

MARGIN = {lab: 0.0 for lab in CHEX_LABELS}
MARGIN["Pneumothorax"] = 0.25
MARGIN["Pleural Other"] = 0.15
MARGIN["Lung Lesion"] = 0.12
MARGIN["Consolidation"] = 0.12

def pick_target_labels(p14):
    targets = []
    for i, lab in enumerate(CHEX_LABELS):
        if float(p14[i]) >= (thr_map[lab] - MARGIN.get(lab, 0.0)):
            targets.append(lab)
    if "No Finding" in targets and len(targets) > 1:
        targets = [t for t in targets if t != "No Finding"]
    return targets

PRIORITY = ["Pneumothorax","Support Devices","Fracture","Pleural Other","Consolidation","Lung Lesion"]

def best_affirm_sentence_from_topk(retrieved_topk, label, topK=60):
    # search topK candidates for best affirmative sentence
    for item in retrieved_topk[:topK]:
        ridx = int(item["row_idx"])
        imp = train_impr.get(ridx, "")
        for s in split_sentences(imp):
            if mentions_affirmative(s, label):
                return s.strip()
    return None

def generate_impression_v3(q_probs, retrieved_topk, top1_row_idx=None, max_sents=5):
    targets = pick_target_labels(q_probs)
    # base: top1 impression (keep what already worked)
    base = ""
    if top1_row_idx is not None:
        base = train_impr.get(int(top1_row_idx), "")
    base_sents = split_sentences(base)

    # take first 2 base sentences to keep stable
    chosen = base_sents[:2].copy()

    # patch missing priority positives
    for lab in PRIORITY:
        if lab not in targets:
            continue
        already = any(mentions_affirmative(s, lab) for s in chosen)
        if already:
            continue
        s_add = best_affirm_sentence_from_topk(retrieved_topk, lab, topK=60)
        if s_add:
            chosen.append(s_add)

    # optional: if PTX is NOT a target but base contains affirmative PTX, drop it (rare but harmful)
    if "Pneumothorax" not in targets:
        chosen = [s for s in chosen if not mentions_affirmative(s, "Pneumothorax")]

    # cap
    chosen = chosen[:max_sents]

    # finalize
    out = []
    for s in chosen:
        s = re.sub(r"^\s*impression:\s*", "", s, flags=re.I).strip()
        if not s.endswith("."):
            s += "."
        out.append(s)
    if len(out) == 0:
        return "No acute cardiopulmonary abnormality."
    return " ".join(out)

# -------- Build v3 for holdout --------
rows = []
for _, r in df_v1.iterrows():
    q_probs = r["phase2_probs"] if "phase2_probs" in r else jloads(r["phase2_probs_json"])
    topk    = r["retrieved_topk"] if "retrieved_topk" in r else jloads(r["retrieved_topk_json"])
    top1_idx = int(topk[0]["row_idx"]) if len(topk) else None

    gen3 = generate_impression_v3(q_probs, topk, top1_row_idx=top1_idx, max_sents=5)

    rows.append({
        **{k: r[k] for k in df_v1.columns},
        "generated_impression_v3": gen3
    })

df_v3 = pd.DataFrame(rows)
df_v3.to_parquet(HOLDOUT_V3, index=False)
print("✅ Saved:", HOLDOUT_V3, "shape:", df_v3.shape)
df_v3[["sim_rerank","generated_impression","generated_impression_v3"]].head(3)


# %%
df_eval = df_v3.merge(
    df_gt[[path_col_gt, "text"]].rename(columns={path_col_gt: "path"}),
    on="path", how="left"
)

df_eval["gt_impression"]  = df_eval["text"].apply(extract_impression)
df_eval["gen_impression"] = df_eval["generated_impression_v3"].apply(extract_impression)

df_gt_lab  = label_df_chexbert(pd.DataFrame({"text": df_eval["gt_impression"].tolist()}),  text_col="text")
df_gen_lab = label_df_chexbert(pd.DataFrame({"text": df_eval["gen_impression"].tolist()}), text_col="text")

# Extract matrices in CHEX_LABELS order
Ygt  = np.vstack([df_gt_lab[lab].to_numpy()  for lab in CHEX_LABELS]).T.astype(np.float32)   # [N,14]
Ygen = np.vstack([df_gen_lab[lab].to_numpy() for lab in CHEX_LABELS]).T.astype(np.float32)  # [N,14]

# Mention-level evaluation: evaluate only where GT is known (not NaN).
mask = ~np.isnan(Ygt)                          # [N,14]
gt_pos  = ((Ygt == 1) | (Ygt == -1))           # pos or uncertain
gen_pos = ((Ygen == 1) | (Ygen == -1))         # treat NaN as not-mentioned => False

eps = 1e-9

# micro
tp = np.logical_and(gen_pos, gt_pos) & mask
fp = np.logical_and(gen_pos, ~gt_pos) & mask
fn = np.logical_and(~gen_pos, gt_pos) & mask

TP = tp.sum()
FP = fp.sum()
FN = fn.sum()
prec = TP / (TP + FP + eps)
rec  = TP / (TP + FN + eps)
f1_micro = 2 * prec * rec / (prec + rec + eps)

# macro per label
f1s = []
per_label = {}
for j, lab in enumerate(CHEX_LABELS):
    mj = mask[:, j]
    if mj.sum() == 0:
        per_label[lab] = np.nan
        continue
    tpj = (np.logical_and(gen_pos[:, j],  gt_pos[:, j]) & mj).sum()
    fpj = (np.logical_and(gen_pos[:, j], ~gt_pos[:, j]) & mj).sum()
    fnj = (np.logical_and(~gen_pos[:, j], gt_pos[:, j]) & mj).sum()
    pj = tpj / (tpj + fpj + eps)
    rj = tpj / (tpj + fnj + eps)
    f1j = 2 * pj * rj / (pj + rj + eps)
    per_label[lab] = float(f1j)
    f1s.append(f1j)

f1_macro = float(np.nanmean(f1s))
gt_known_frac = float(mask.mean())

print("\n=== Phase-4D HOLDOUT CheXbert Agreement (Impression-only) ===")
print("N:", len(df_eval), "GT-known label fraction:", gt_known_frac)
print("F1 micro:", float(f1_micro))
print("F1 macro:", float(f1_macro))

# show worst/best
pairs = [(lab, per_label[lab]) for lab in CHEX_LABELS]
pairs = [(a,b) for a,b in pairs if not (b is None or (isinstance(b,float) and np.isnan(b)))]
pairs_sorted = sorted(pairs, key=lambda x: x[1])

print("\nWorst 5 labels by F1:")
for lab, v in pairs_sorted[:5]:
    print(f"  {lab:28s} F1={v}")

print("\nBest 5 labels by F1:")
for lab, v in pairs_sorted[-5:][::-1]:
    print(f"  {lab:28s} F1={v}")


# %%
import os, json, re
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

PHASE4_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1"

# Inputs from your Phase-4D run:
HOLDOUT_V1_PATH = os.path.join(PHASE4_DIR, "holdout_generated_v1.parquet")  # has retrieved_topk_json etc
TRAIN_EVIDENCE_GLOB = os.path.join(PHASE4_DIR, "mimic_train_evidence_part*.parquet")

OUT_V4_PATH = os.path.join(PHASE4_DIR, "holdout_generated_v4.parquet")

assert os.path.exists(HOLDOUT_V1_PATH), "Missing holdout_generated_v1.parquet"
assert "label_df_chexbert" in globals(), "label_df_chexbert must exist from your CheXbert block"
assert "CHEX_LABELS" in globals() and len(CHEX_LABELS) == 14, "CHEX_LABELS must be defined (14 labels)"
assert "thr" in globals() and len(thr) == 14, "thr (Phase-2 tuned thresholds) must be defined"

# -----------------------------
# Helpers
# -----------------------------
def _ensure_list(x):
    if isinstance(x, list):
        return x
    if isinstance(x, str):
        try:
            return json.loads(x)
        except Exception:
            return []
    return []

def clean_impression(txt: str) -> str:
    """Best-effort cleanup for MIMIC weird concatenations."""
    if txt is None:
        return ""
    t = str(txt).replace("\n", " ").strip()

    # If multiple "impression:" occur, keep the LAST one
    parts = re.split(r"(?i)\bimpression:\b", t)
    if len(parts) > 1:
        t = parts[-1].strip()

    # If "findings:" appears after, cut it off (we only want impression-like text)
    t2 = re.split(r"(?i)\bfindings:\b", t)[0].strip()
    if len(t2) >= 5:
        t = t2

    # Remove common quote/list artifacts
    t = t.replace("']","").replace("['","").replace("', '", " ").replace('"', "").strip()
    # collapse spaces
    t = re.sub(r"\s+", " ", t).strip()
    return t

def chexbert_to_binary(df_lab: pd.DataFrame, policy="pos_or_uncertain"):
    """
    df_lab has 14 CheXbert label columns in CHEX_LABELS with values in {1,0,-1,nan}.
    Returns:
      Y:   int32 [N,14]
      M: float32 [N,14]  (1 if known, 0 if nan)
    """
    N = len(df_lab)
    Y = np.zeros((N, len(CHEX_LABELS)), dtype=np.int32)
    M = np.zeros_like(Y, dtype=np.float32)
    for j, lab in enumerate(CHEX_LABELS):
        v = df_lab[lab].to_numpy()
        known = ~pd.isna(v)
        M[:, j] = known.astype(np.float32)
        if policy == "pos_or_uncertain":
            y = ((v == 1) | (v == -1)).astype(np.int32)
        elif policy == "pos_only":
            y = (v == 1).astype(np.int32)
        else:
            raise ValueError("policy must be pos_or_uncertain or pos_only")
        y[~known] = 0
        Y[:, j] = y
    return Y, M

def f1_micro_pair(y_true, y_pred, mask):
    """micro F1 for single pair vectors (shape [14]) with mask (shape [14])."""
    m = (mask > 0.5)
    if m.sum() == 0:
        return 0.0
    yt = y_true[m].astype(np.int32)
    yp = y_pred[m].astype(np.int32)
    tp = np.sum((yt == 1) & (yp == 1))
    fp = np.sum((yt == 0) & (yp == 1))
    fn = np.sum((yt == 1) & (yp == 0))
    eps = 1e-9
    p = tp / (tp + fp + eps)
    r = tp / (tp + fn + eps)
    return float(2 * p * r / (p + r + eps))

# -----------------------------
# Load train evidence + holdout v1
# -----------------------------
parts = sorted([p for p in glob.glob(TRAIN_EVIDENCE_GLOB)])
assert len(parts) > 0, "No train evidence parts found"
df_train = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
df_train["impression_clean"] = df_train["impression"].map(clean_impression)
df_train = df_train.drop_duplicates("row_idx").reset_index(drop=True)

train_imp = df_train.set_index("row_idx")["impression_clean"].to_dict()

df_v1 = pd.read_parquet(HOLDOUT_V1_PATH)
# ensure parsed
if "retrieved_topk" not in df_v1.columns:
    df_v1["retrieved_topk"] = df_v1["retrieved_topk_json"].map(_ensure_list)
if "phase2_probs" not in df_v1.columns:
    df_v1["phase2_probs"] = df_v1["phase2_probs_json"].map(_ensure_list)

NQ = len(df_v1)
print("Loaded holdout v1:", df_v1.shape)

# Phase2 targets from probs + tuned thresholds
P2 = np.array(df_v1["phase2_probs"].tolist(), dtype=np.float32)  # [N,14]
thr_arr = np.array(thr, dtype=np.float32).reshape(1, -1)
Y2 = (P2 >= thr_arr).astype(np.int32)  # [N,14]

# -----------------------------
# Build candidate list from top-K retrieved impressions
# -----------------------------
TOPK = 10  # try 10 first; 20 later if you want
cand_rows = []
for qi in range(NQ):
    topk = df_v1.loc[qi, "retrieved_topk"]
    topk = topk[:TOPK] if isinstance(topk, list) else []
    for rank, d in enumerate(topk):
        ridx = int(d.get("row_idx", -1))
        sim = float(d.get("sim_rerank", d.get("sim", 1.0 / (rank + 1))))
        txt = train_imp.get(ridx, "")
        if txt and len(txt) >= 5:
            cand_rows.append({"qi": qi, "rank": rank, "row_idx": ridx, "sim": sim, "text": txt})

df_cand = pd.DataFrame(cand_rows)
print("Candidates:", df_cand.shape, "avg per query:", df_cand.shape[0] / max(NQ,1))

# -----------------------------
# CheXbert label all candidate texts (batched)
# -----------------------------
df_cand_lab = label_df_chexbert(df_cand.copy(), text_col="text", batch_size=32)
Yc, Mc = chexbert_to_binary(df_cand_lab, policy="pos_or_uncertain")  # [Nc,14], [Nc,14]

# -----------------------------
# Score candidates and pick best per query
# -----------------------------
no_find_idx = CHEX_LABELS.index("No Finding") if "No Finding" in CHEX_LABELS else None
ptx_idx = CHEX_LABELS.index("Pneumothorax") if "Pneumothorax" in CHEX_LABELS else None

scores = np.zeros(len(df_cand_lab), dtype=np.float32)

for i in range(len(df_cand_lab)):
    qi = int(df_cand_lab.loc[i, "qi"])
    sim = float(df_cand_lab.loc[i, "sim"])
    f1c = f1_micro_pair(Y2[qi], Yc[i], Mc[i])

    # small penalties to avoid "No Finding" when other positives predicted
    penalty = 0.0
    if no_find_idx is not None:
        if (Yc[i, no_find_idx] == 1) and (Y2[qi].sum() >= 2):
            penalty += 0.05

    # encourage PTX if Phase2 says PTX
    if ptx_idx is not None:
        if Y2[qi, ptx_idx] == 1 and Yc[i, ptx_idx] == 0 and Mc[i, ptx_idx] > 0.5:
            penalty += 0.03
        if Y2[qi, ptx_idx] == 1 and Yc[i, ptx_idx] == 1:
            penalty -= 0.02  # small bonus

    # final score (tune weights if needed)
    scores[i] = 0.65 * f1c + 0.35 * sim - penalty

df_cand_lab["score"] = scores

best_idx = df_cand_lab.groupby("qi")["score"].idxmax()
df_best = df_cand_lab.loc[best_idx].sort_values("qi").reset_index(drop=True)

# attach chosen text
gen_v4 = df_v1.copy()
gen_v4["generated_impression_v4"] = df_best["text"].tolist()
gen_v4["chosen_row_idx_v4"] = df_best["row_idx"].astype(int).tolist()
gen_v4["chosen_sim_v4"] = df_best["sim"].astype(float).tolist()
gen_v4["chosen_score_v4"] = df_best["score"].astype(float).tolist()

gen_v4.to_parquet(OUT_V4_PATH, index=False)
print("✅ Saved:", OUT_V4_PATH, "shape:", gen_v4.shape)
print(gen_v4[["sim_rerank", "chosen_sim_v4", "chosen_row_idx_v4"]].head(3))


# %%
import os
import pandas as pd

PHASE1_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase1_outputs_v2"
PHASE4_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1"
V4_PATH = os.path.join(PHASE4_DIR, "holdout_generated_v4.parquet")
GT_PATH = os.path.join(PHASE1_DIR, "mimic_val_chexbert.parquet")
assert os.path.exists(V4_PATH), f"Missing: {V4_PATH}. Did Phase-4E run and save it?"
assert os.path.exists(GT_PATH), f"Missing: {GT_PATH}. Run Phase 1 labeling first."

# Load v4 generations
df_gen_v4 = pd.read_parquet(V4_PATH)
print("df_gen_v4:", df_gen_v4.shape, "cols:", list(df_gen_v4.columns))

# Load GT holdout robustly instead of relying on df_val still being in memory.
if 'df_val' in globals() and isinstance(df_val, pd.DataFrame) and 'text' in df_val.columns:
    df_gt_v4 = df_val.copy()
    print('Using existing df_val from memory:', df_gt_v4.shape)
else:
    df_gt_v4 = pd.read_parquet(GT_PATH)
    print('Loaded GT from:', GT_PATH, df_gt_v4.shape)

path_col = next((c for c in ['best_frontal_path', 'path', 'frontal_path'] if c in df_gt_v4.columns), None)
if path_col is None:
    raise KeyError(f"No path column found in GT. Columns: {list(df_gt_v4.columns)}")
if 'text' not in df_gt_v4.columns:
    raise KeyError(f"GT table has no 'text' column. Columns: {list(df_gt_v4.columns)}")

# Build df_eval with GT + gen.
df_eval = df_gen_v4.merge(
    df_gt_v4[[path_col, 'text']].drop_duplicates(path_col),
    left_on='path',
    right_on=path_col,
    how='left',
)

print("GT path_col:", path_col)
print("df_eval:", df_eval.shape)
print("Missing GT text:", df_eval["text"].isna().mean())
print("Has generated_impression_v4:", "generated_impression_v4" in df_eval.columns)

# %%
import os, json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PHASE1_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase1_outputs_v2"
PHASE2_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase2_outputs_v1"
PHASE4_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1"

V1_PATH = os.path.join(PHASE4_DIR, "holdout_generated_v1.parquet")   # candidate pools live here
OUT_V5  = os.path.join(PHASE4_DIR, "holdout_generated_v5.parquet")

TRAIN_EVID_PARTS_GLOB = os.path.join(PHASE4_DIR, "mimic_train_evidence_part*.parquet")
TRAIN_CHEX_PATH = os.path.join(PHASE1_DIR, "mimic_train_chexbert.parquet")
PHASE2_METRICS = os.path.join(PHASE2_DIR, "phase2_metrics_and_thresholds.json")

assert os.path.exists(V1_PATH), V1_PATH
assert os.path.exists(TRAIN_CHEX_PATH), TRAIN_CHEX_PATH
assert os.path.exists(PHASE2_METRICS), PHASE2_METRICS

# -----------------------
# helpers
# -----------------------
def jloads_maybe(x):
    if isinstance(x, (list, dict)):
        return x
    if isinstance(x, str):
        x = x.strip()
        if not x:
            return None
        return json.loads(x)
    return None

def bin_pos_or_uncertain(v):
    # v can be float/np.nan, or -1/0/1
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return 1 if (v == 1 or v == -1) else 0

def f1_on_mask(y_true01, y_pred01, mask01):
    # all arrays shape [14], mask01 in {0,1}
    eps = 1e-9
    yt = y_true01.astype(np.int32)
    yp = y_pred01.astype(np.int32)
    m  = mask01.astype(np.int32)

    tp = np.sum((yt == 1) & (yp == 1) & (m == 1))
    fp = np.sum((yt == 0) & (yp == 1) & (m == 1))
    fn = np.sum((yt == 1) & (yp == 0) & (m == 1))
    p = tp / (tp + fp + eps)
    r = tp / (tp + fn + eps)
    return float(2*p*r / (p + r + eps))

# -----------------------
# load thresholds (Phase-2 tuned)
# -----------------------
with open(PHASE2_METRICS, "r") as f:
    met = json.load(f)
thr = np.array([met["thr_tuned"][lab] for lab in CHEX_LABELS], dtype=np.float32)
print("thr_tuned sample:", thr[:5])

# -----------------------
# load train evidence (to fetch impressions by row_idx)
# -----------------------
parts = sorted([p for p in glob.glob(TRAIN_EVID_PARTS_GLOB)])
assert len(parts) > 0, "No train evidence parts found."
df_train = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
df_train = df_train.sort_values("row_idx").reset_index(drop=True)
print("df_train:", df_train.shape, "cols:", list(df_train.columns))

# -----------------------
# load train CheXbert labels (Phase-1) *only the needed columns*
# -----------------------
pf = pq.ParquetFile(TRAIN_CHEX_PATH)
all_cols = [n for n in pf.schema.names]

# path col
path_col = "best_frontal_path" if "best_frontal_path" in all_cols else None
assert path_col is not None, f"Couldn't find best_frontal_path in {TRAIN_CHEX_PATH}"

# label cols can be either CHEX_LABELS names or chex_{label}
label_cols = []
if all(lab in all_cols for lab in CHEX_LABELS):
    label_cols = CHEX_LABELS[:]   # exact names
elif all(("chex_"+lab) in all_cols for lab in CHEX_LABELS):
    label_cols = ["chex_"+lab for lab in CHEX_LABELS]
else:
    raise RuntimeError("Train chex label columns not found in expected naming. Inspect columns!")

df_train_chex = pd.read_parquet(TRAIN_CHEX_PATH, columns=[path_col] + label_cols)
df_train_chex = df_train_chex.rename(columns={path_col: "path"})
print("df_train_chex:", df_train_chex.shape, "label_cols[0:3]:", label_cols[:3])

# merge onto df_train evidence
df_train = df_train.merge(df_train_chex, on="path", how="left")
print("after merge df_train:", df_train.shape)

# Build dict: row_idx -> (y_vec, mask_vec) — safe against partial Phase4A cache
Ycand_dict = {}
Mcand_dict = {}
for _, row in df_train.iterrows():
    ridx = int(row["row_idx"])
    y = np.zeros(len(CHEX_LABELS), dtype=np.int32)
    m = np.zeros(len(CHEX_LABELS), dtype=np.int32)
    for j, lab in enumerate(CHEX_LABELS):
        col = lab if lab in df_train.columns else ("chex_"+lab)
        b = bin_pos_or_uncertain(row.get(col))
        if b is not None:
            y[j] = b
            m[j] = 1
    Ycand_dict[ridx] = y
    Mcand_dict[ridx] = m
print(f"Ycand_dict built: {len(Ycand_dict)} entries")

# -----------------------
# load holdout v1 (has candidate pools)
# -----------------------
df_ho = pd.read_parquet(V1_PATH)
print("df_ho(v1):", df_ho.shape, "cols:", list(df_ho.columns))

# parse topk + probs
if "retrieved_topk" not in df_ho.columns:
    df_ho["retrieved_topk"] = df_ho["retrieved_topk_json"].apply(jloads_maybe)
if "phase2_probs" not in df_ho.columns:
    df_ho["phase2_probs"] = df_ho["phase2_probs_json"].apply(jloads_maybe)

# -----------------------
# label-aware rerank
# score = sim_rerank + beta * labelF1(query_pred, candidate_chex)
# -----------------------
BETA = 0.25   # start here; we’ll tune later
print("Using BETA =", BETA)

chosen_idx = []
chosen_sim = []
chosen_lf1 = []
gen_v5 = []

for _, r in df_ho.iterrows():
    p14 = np.array(r["phase2_probs"], dtype=np.float32)  # [14]
    yq  = (p14 >= thr).astype(np.int32)                  # [14]

    cands = r["retrieved_topk"]                          # list of dicts with row_idx, sim
    best = None
    for c in cands:
        ridx = int(c["row_idx"])
        sim  = float(c.get("sim", c.get("sim_rerank", c.get("sim_cos", 0.0))))

        lf1 = f1_on_mask(Ycand_dict[ridx], yq, Mcand_dict[ridx]) if ridx in Ycand_dict else 0.0
        score = sim + BETA * lf1

        if (best is None) or (score > best["score"]):
            best = {"row_idx": ridx, "sim": sim, "lf1": lf1, "score": score}

    ridx = best["row_idx"]
    chosen_idx.append(ridx)
    chosen_sim.append(best["sim"])
    chosen_lf1.append(best["lf1"])
    row_ev = df_train[df_train["row_idx"] == ridx]
    gen_v5.append(row_ev.iloc[0]["impression"] if len(row_ev) else "")

df_ho["chosen_row_idx_v5"] = chosen_idx
df_ho["chosen_sim_v5"]     = chosen_sim
df_ho["chosen_lf1_v5"]     = chosen_lf1
df_ho["generated_impression_v5"] = gen_v5

df_ho.to_parquet(OUT_V5, index=False)
print("✅ Saved:", OUT_V5, "shape:", df_ho.shape)
print(df_ho[["sim_rerank","chosen_sim_v5","chosen_lf1_v5"]].head(3))


# %%
import os, json
import numpy as np
import pandas as pd

PHASE1_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase1_outputs_v2"
PHASE4_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1"

V5_PATH = os.path.join(PHASE4_DIR, "holdout_generated_v5.parquet")
HOLDOUT_P1 = os.path.join(PHASE1_DIR, "mimic_val_chexbert.parquet")

assert os.path.exists(V5_PATH), V5_PATH
assert os.path.exists(HOLDOUT_P1), HOLDOUT_P1

df_gen = pd.read_parquet(V5_PATH)
df_ho  = pd.read_parquet(HOLDOUT_P1)

# resolve path column on holdout parquet
path_col = None
for c in ["best_frontal_path", "path", "best_path"]:
    if c in df_ho.columns:
        path_col = c
        break
assert path_col is not None, f"Could not find a path column in holdout parquet. cols={list(df_ho.columns)[:50]}"

# merge
df_eval = df_gen.merge(df_ho[[path_col, "text"]], left_on="path", right_on=path_col, how="left")
print("df_gen:", df_gen.shape, "df_ho:", df_ho.shape, "df_eval:", df_eval.shape)
print("Missing GT text:", float(df_eval["text"].isna().mean()))

# --- impression extraction ---
def extract_impression(txt: str) -> str:
    if txt is None or (isinstance(txt, float) and np.isnan(txt)):
        return ""
    s = str(txt).strip()
    if not s:
        return ""
    s_low = s.lower()

    # common formats: "impression: ....", or list-like strings with "'impression: ..."
    if "impression:" in s_low:
        i = s_low.rfind("impression:")
        out = s[i + len("impression:"):].strip()
        return out

    # fallback: if findings/impression are glued, take the last 1-2 sentences
    # (keeps evaluation stable even for messy strings)
    parts = [p.strip() for p in s.replace("\n", " ").split(".") if p.strip()]
    if len(parts) == 0:
        return s
    if len(parts) == 1:
        return parts[0]
    return ". ".join(parts[-2:]) + "."

# pick which gen column to evaluate
GEN_COL = "generated_impression_v5"
assert GEN_COL in df_eval.columns, f"Missing {GEN_COL}. cols={list(df_eval.columns)}"

df_eval["gt_impression"]  = df_eval["text"].apply(extract_impression)
df_eval["gen_impression"] = df_eval[GEN_COL].apply(extract_impression)

print("Empty gen_impression %:", float((df_eval["gen_impression"].str.strip()=="").mean()))
print("Empty gt_impression % :", float((df_eval["gt_impression"].str.strip()=="").mean()))
print(df_eval[["path","gt_impression","gen_impression"]].head(2))

# --- CheXbert labeler must already exist: label_df_chexbert ---
assert "label_df_chexbert" in globals(), "label_df_chexbert not found. Re-run your CheXbert setup cell."

df_gt_lab  = label_df_chexbert(pd.DataFrame({"text": df_eval["gt_impression"].tolist()}),  text_col="text")
df_gen_lab = label_df_chexbert(pd.DataFrame({"text": df_eval["gen_impression"].tolist()}), text_col="text")

# Extract matrices in CHEX_LABELS order
Ygt  = np.vstack([df_gt_lab[lab].to_numpy()  for lab in CHEX_LABELS]).T.astype(np.float32)   # [N,14]
Ygen = np.vstack([df_gen_lab[lab].to_numpy() for lab in CHEX_LABELS]).T.astype(np.float32)  # [N,14]

mask = ~np.isnan(Ygt)                          # [N,14]
gt_pos  = ((Ygt == 1) | (Ygt == -1))           # pos or uncertain
gen_pos = ((Ygen == 1) | (Ygen == -1))         # treat NaN as not-mentioned

eps = 1e-9

tp = (gen_pos & gt_pos & mask).sum()
fp = (gen_pos & (~gt_pos) & mask).sum()
fn = ((~gen_pos) & gt_pos & mask).sum()

prec = tp / (tp + fp + eps)
rec  = tp / (tp + fn + eps)
f1_micro = 2 * prec * rec / (prec + rec + eps)

per_label = {}
f1s = []
for j, lab in enumerate(CHEX_LABELS):
    mj = mask[:, j]
    if mj.sum() == 0:
        per_label[lab] = np.nan
        continue
    tpj = (gen_pos[:, j] & gt_pos[:, j] & mj).sum()
    fpj = (gen_pos[:, j] & (~gt_pos[:, j]) & mj).sum()
    fnj = ((~gen_pos[:, j]) & gt_pos[:, j] & mj).sum()
    pj = tpj / (tpj + fpj + eps)
    rj = tpj / (tpj + fnj + eps)
    f1j = 2 * pj * rj / (pj + rj + eps)
    per_label[lab] = float(f1j)
    f1s.append(f1j)

f1_macro = float(np.nanmean(f1s))
gt_known_frac = float(mask.mean())

print("\n=== Phase-4F HOLDOUT CheXbert Agreement (Impression-only) ===")
print("N:", len(df_eval), "GT-known label fraction:", gt_known_frac)
print("F1 micro:", float(f1_micro))
print("F1 macro:", float(f1_macro))

pairs = [(lab, per_label[lab]) for lab in CHEX_LABELS]
pairs = [(a,b) for a,b in pairs if not (b is None or (isinstance(b,float) and np.isnan(b)))]
pairs_sorted = sorted(pairs, key=lambda x: x[1])

print("\nWorst 5 labels by F1:")
for lab, v in pairs_sorted[:5]:
    print(f"  {lab:28s} F1={v}")

print("\nBest 5 labels by F1:")
for lab, v in pairs_sorted[-5:][::-1]:
    print(f"  {lab:28s} F1={v}")

# save artifacts
out_json = os.path.join(PHASE4_DIR, "phase4_v5_holdout_eval_chexbert.json")
with open(out_json, "w") as f:
    json.dump({
        "gen_col": GEN_COL,
        "N": int(len(df_eval)),
        "gt_known_frac": float(gt_known_frac),
        "f1_micro": float(f1_micro),
        "f1_macro": float(f1_macro),
        "per_label_f1": per_label,
    }, f, indent=2)

out_csv = os.path.join(PHASE4_DIR, "phase4_v5_holdout_eval_samples.csv")
df_eval[["path","sim_rerank","chosen_sim_v5","chosen_lf1_v5","gt_impression","gen_impression"]].to_csv(out_csv, index=False)

print("\nSaved:", out_json)
print("Saved:", out_csv)


# %%
import re, ast
import numpy as np
import pandas as pd

def _maybe_unwrap_list_string(s: str) -> str:
    """
    Some MIMIC text fields look like "['findings: ...', 'impression: ...']".
    This tries to parse that safely and join into one string.
    """
    ss = s.strip()
    if len(ss) >= 2 and ss[0] == "[" and ss[-1] == "]":
        try:
            obj = ast.literal_eval(ss)
            if isinstance(obj, (list, tuple)):
                return " ".join([str(x) for x in obj])
        except Exception:
            pass
    return s

def clean_report_text(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    s = str(x)

    # unwrap list-string if present
    s = _maybe_unwrap_list_string(s)

    # remove common bracket/quote junk around the whole string
    s = s.strip()
    # kill standalone garbage like "']" or "['"
    if s in {"']", "['", "[]", "''", '""'}:
        return ""

    # aggressively strip outer quotes/brackets if they wrap the whole string
    s = s.strip(" \n\t\r")
    s = s.strip("[]")
    s = s.strip(" '\"")

    # collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s

def extract_impression_strict(x) -> str:
    s = clean_report_text(x)
    if not s:
        return ""

    # case-insensitive "impression:" capture to end
    m = re.search(r"(impression\s*:)(.*)$", s, flags=re.IGNORECASE | re.DOTALL)
    if m:
        out = m.group(2).strip()

        # sometimes text continues with junk like "', 'findings:" after impression; cut if needed
        # (rare but happens in joined list strings)
        cut = re.search(r"(\bfindings\s*:|\bindication\s*:|\bcomparison\s*:)", out, flags=re.IGNORECASE)
        if cut:
            out = out[:cut.start()].strip()

        out = clean_report_text(out)
        return out

    # fallback: if no explicit impression tag, keep last 2 sentences-ish
    s2 = s.replace("\n", " ")
    parts = [p.strip() for p in re.split(r"[.]+", s2) if p.strip()]
    if len(parts) == 0:
        return s
    if len(parts) == 1:
        return parts[0]
    return (parts[-2] + ". " + parts[-1] + ".").strip()


# %%
import os, json
import numpy as np
import pandas as pd

PHASE1_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase1_outputs_v2"
PHASE4_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1"

V5_PATH = os.path.join(PHASE4_DIR, "holdout_generated_v5.parquet")
HOLDOUT_P1 = os.path.join(PHASE1_DIR, "mimic_val_chexbert.parquet")

df_gen = pd.read_parquet(V5_PATH)
df_ho  = pd.read_parquet(HOLDOUT_P1)

# resolve path col
path_col = None
for c in ["best_frontal_path", "path", "best_path"]:
    if c in df_ho.columns:
        path_col = c
        break
assert path_col is not None, f"holdout path col not found. cols={list(df_ho.columns)[:40]}"

df_eval = df_gen.merge(df_ho[[path_col, "text"]], left_on="path", right_on=path_col, how="left")
print("df_eval:", df_eval.shape, "Missing GT text:", float(df_eval["text"].isna().mean()))

GEN_COL = "generated_impression_v5"
assert GEN_COL in df_eval.columns, f"Missing {GEN_COL}. cols={list(df_eval.columns)}"

df_eval["gt_impression"]  = df_eval["text"].apply(extract_impression_strict)
df_eval["gen_impression"] = df_eval[GEN_COL].apply(extract_impression_strict)

print("Empty gen_impression %:", float((df_eval["gen_impression"].str.strip()=="").mean()))
print("Empty gt_impression % :", float((df_eval["gt_impression"].str.strip()=="").mean()))
print(df_eval[["gt_impression","gen_impression"]].head(3))

assert "label_df_chexbert" in globals(), "label_df_chexbert not found. Re-run CheXbert setup cell."

df_gt_lab  = label_df_chexbert(pd.DataFrame({"text": df_eval["gt_impression"].tolist()}),  text_col="text")
df_gen_lab = label_df_chexbert(pd.DataFrame({"text": df_eval["gen_impression"].tolist()}), text_col="text")

Ygt  = np.vstack([df_gt_lab[lab].to_numpy()  for lab in CHEX_LABELS]).T.astype(np.float32)
Ygen = np.vstack([df_gen_lab[lab].to_numpy() for lab in CHEX_LABELS]).T.astype(np.float32)

mask = ~np.isnan(Ygt)
gt_pos  = ((Ygt == 1) | (Ygt == -1))
gen_pos = ((Ygen == 1) | (Ygen == -1))
eps = 1e-9

TP = (gen_pos & gt_pos & mask).sum()
FP = (gen_pos & (~gt_pos) & mask).sum()
FN = ((~gen_pos) & gt_pos & mask).sum()
prec = TP / (TP + FP + eps)
rec  = TP / (TP + FN + eps)
f1_micro = 2 * prec * rec / (prec + rec + eps)

per_label = {}
f1s = []
for j, lab in enumerate(CHEX_LABELS):
    mj = mask[:, j]
    if mj.sum() == 0:
        per_label[lab] = np.nan
        continue
    tpj = (gen_pos[:, j] & gt_pos[:, j] & mj).sum()
    fpj = (gen_pos[:, j] & (~gt_pos[:, j]) & mj).sum()
    fnj = ((~gen_pos[:, j]) & gt_pos[:, j] & mj).sum()
    pj = tpj / (tpj + fpj + eps)
    rj = tpj / (tpj + fnj + eps)
    f1j = 2 * pj * rj / (pj + rj + eps)
    per_label[lab] = float(f1j)
    f1s.append(f1j)

f1_macro = float(np.nanmean(f1s))
gt_known_frac = float(mask.mean())

print("\n=== v5 HOLDOUT CheXbert Agreement (Impression-only, FIXED EXTRACTOR) ===")
print("N:", len(df_eval), "GT-known label fraction:", gt_known_frac)
print("F1 micro:", float(f1_micro))
print("F1 macro:", float(f1_macro))

pairs = [(lab, per_label[lab]) for lab in CHEX_LABELS]
pairs = [(a,b) for a,b in pairs if not (b is None or (isinstance(b,float) and np.isnan(b)))]
pairs_sorted = sorted(pairs, key=lambda x: x[1])

print("\nWorst 5 labels by F1:")
for lab, v in pairs_sorted[:5]:
    print(f"  {lab:28s} F1={v}")

print("\nBest 5 labels by F1:")
for lab, v in pairs_sorted[-5:][::-1]:
    print(f"  {lab:28s} F1={v}")


# %%
import re, ast
import numpy as np
import pandas as pd

def _unwrap_list_string(s: str) -> str:
    ss = str(s).strip()
    if len(ss) >= 2 and ss[0] == "[" and ss[-1] == "]":
        try:
            obj = ast.literal_eval(ss)
            if isinstance(obj, (list, tuple)):
                return " ".join([str(x) for x in obj])
        except Exception:
            pass
    return str(s)

def normalize_text(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    s = _unwrap_list_string(x)
    s = s.replace("\x00", " ")
    s = re.sub(r"\s+", " ", s).strip()
    # kill pure junk
    if s in {"']", "['", "[]", "''", '""'}:
        return ""
    return s.strip(" '\"")

def extract_sections(text: str):
    """
    Extract indication/findings/impression from a (possibly messy) MIMIC text string.
    Works even if tags are missing: returns best-effort.
    """
    s = normalize_text(text)
    if not s:
        return {"indication":"", "findings":"", "impression":""}

    # standardize separators
    s2 = s.replace(" .", ".").replace(" ,", ",")
    low = s2.lower()

    def grab(tag):
        m = re.search(rf"\b{tag}\s*:\s*", low)
        return m.start() if m else None

    idx_f = grab("findings")
    idx_i = grab("impression")
    idx_in = grab("indication")

    # helper to slice from tag start to next tag
    def slice_from(tag_idx, next_idxs):
        if tag_idx is None: return ""
        start = tag_idx
        ends = [x for x in next_idxs if x is not None and x > start]
        end = min(ends) if ends else len(s2)
        out = s2[start:end]
        out = re.sub(r"^\s*\w+\s*:\s*", "", out, flags=re.IGNORECASE).strip()
        return normalize_text(out)

    indication = slice_from(idx_in, [idx_f, idx_i])
    findings   = slice_from(idx_f,  [idx_i])
    impression = slice_from(idx_i,  [])

    return {"indication": indication, "findings": findings, "impression": impression, "raw": s2}

def make_eval_text(text, mode="report"):
    """
    mode='impression' -> impression, fallback to findings, else raw
    mode='report'     -> findings + impression (best), fallback raw
    """
    sec = extract_sections(text)
    imp = sec["impression"]
    fin = sec["findings"]
    raw = sec.get("raw","")

    if mode == "impression":
        if imp: return imp
        if fin: return fin
        return raw

    # mode == report
    if fin and imp: return (fin + " " + imp).strip()
    if imp: return imp
    if fin: return fin
    return raw


# %%
import numpy as np
import pandas as pd

def eval_generated_parquet(gen_path, gen_col, holdout_p1_path, mode="report"):
    df_gen = pd.read_parquet(gen_path)
    df_ho  = pd.read_parquet(holdout_p1_path)

    # pick holdout path col
    path_col = None
    for c in ["best_frontal_path", "path", "best_path"]:
        if c in df_ho.columns:
            path_col = c; break
    assert path_col is not None, f"Holdout path col not found in {df_ho.columns}"

    df_eval = df_gen.merge(df_ho[[path_col, "text"]], left_on="path", right_on=path_col, how="left")
    assert gen_col in df_eval.columns, f"Missing {gen_col} in gen df columns: {list(df_eval.columns)}"

    df_eval["gt_text_eval"]  = df_eval["text"].apply(lambda x: make_eval_text(x, mode=mode))
    df_eval["gen_text_eval"] = df_eval[gen_col].apply(lambda x: make_eval_text(x, mode=mode))

    empty_gt = float((df_eval["gt_text_eval"].str.strip()=="").mean())
    empty_ge = float((df_eval["gen_text_eval"].str.strip()=="").mean())
    print("df_eval:", df_eval.shape, "empty_gt:", empty_gt, "empty_gen:", empty_ge, "mode:", mode)

    # requires label_df_chexbert + CHEX_LABELS in globals
    df_gt_lab  = label_df_chexbert(pd.DataFrame({"text": df_eval["gt_text_eval"].tolist()}),  text_col="text")
    df_gen_lab = label_df_chexbert(pd.DataFrame({"text": df_eval["gen_text_eval"].tolist()}), text_col="text")

    Ygt  = np.vstack([df_gt_lab[lab].to_numpy()  for lab in CHEX_LABELS]).T.astype(np.float32)
    Ygen = np.vstack([df_gen_lab[lab].to_numpy() for lab in CHEX_LABELS]).T.astype(np.float32)

    mask = ~np.isnan(Ygt)
    gt_pos  = ((Ygt == 1) | (Ygt == -1))
    gen_pos = ((Ygen == 1) | (Ygen == -1))
    eps = 1e-9

    TP = (gen_pos & gt_pos & mask).sum()
    FP = (gen_pos & (~gt_pos) & mask).sum()
    FN = ((~gen_pos) & gt_pos & mask).sum()
    prec = TP / (TP + FP + eps)
    rec  = TP / (TP + FN + eps)
    f1_micro = 2 * prec * rec / (prec + rec + eps)

    per_label = {}
    f1s = []
    for j, lab in enumerate(CHEX_LABELS):
        mj = mask[:, j]
        if mj.sum() == 0:
            per_label[lab] = np.nan
            continue
        tpj = (gen_pos[:, j] & gt_pos[:, j] & mj).sum()
        fpj = (gen_pos[:, j] & (~gt_pos[:, j]) & mj).sum()
        fnj = ((~gen_pos[:, j]) & gt_pos[:, j] & mj).sum()
        pj = tpj / (tpj + fpj + eps)
        rj = tpj / (tpj + fnj + eps)
        f1j = 2 * pj * rj / (pj + rj + eps)
        per_label[lab] = float(f1j)
        f1s.append(f1j)

    f1_macro = float(np.nanmean(f1s))
    gt_known_frac = float(mask.mean())

    print("\n=== CheXbert Agreement ===")
    print("GT-known label fraction:", gt_known_frac)
    print("F1 micro:", float(f1_micro))
    print("F1 macro:", float(f1_macro))

    pairs = [(lab, per_label[lab]) for lab in CHEX_LABELS]
    pairs = [(a,b) for a,b in pairs if not (isinstance(b,float) and np.isnan(b))]
    pairs_sorted = sorted(pairs, key=lambda x: x[1])

    print("\nWorst 5 labels by F1:")
    for lab, v in pairs_sorted[:5]:
        print(f"  {lab:28s} F1={v}")

    print("\nBest 5 labels by F1:")
    for lab, v in pairs_sorted[-5:][::-1]:
        print(f"  {lab:28s} F1={v}")

    return {"f1_micro": float(f1_micro), "f1_macro": float(f1_macro), "gt_known_frac": gt_known_frac}


# %%
PHASE1_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase1_outputs_v2"
HOLDOUT_P1 = f"{PHASE1_DIR}/mimic_val_chexbert.parquet"

PHASE4_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1"

# v4 example
eval_generated_parquet(
    gen_path=f"{PHASE4_DIR}/holdout_generated_v4.parquet",
    gen_col="generated_impression_v4",
    holdout_p1_path=HOLDOUT_P1,
    mode="report"   # << IMPORTANT
)

# v5 example (use your actual column name inside that parquet)
eval_generated_parquet(
    gen_path=f"{PHASE4_DIR}/holdout_generated_v5.parquet",
    gen_col="generated_impression_v5",
    holdout_p1_path=HOLDOUT_P1,
    mode="report"
)


# %%
def is_bad_text(s: str) -> bool:
    s = normalize_text(s)
    if not s: 
        return True
    # common junk patterns you already saw
    if s in {"']", "['", "[]"}:
        return True
    if len(s) < 20:  # too short for a report section
        return True
    return False

def safe_generation(gen_findings, gen_impression, fallback_findings, fallback_impression):
    gf = normalize_text(gen_findings)
    gi = normalize_text(gen_impression)
    if is_bad_text(gf): gf = normalize_text(fallback_findings)
    if is_bad_text(gi): gi = normalize_text(fallback_impression)
    return gf, gi


# %%
FOCUS_LABELS = ["Pneumothorax", "Fracture"]
FOCUS_IDX = [CHEX_LABELS.index(l) for l in FOCUS_LABELS]

def label_bonus(query_p14, cand_y14, thr_tuned, w=0.15):
    """
    query_p14: (14,) probabilities from phase2
    cand_y14:  (14,) chexbert labels for candidate report in {-1,0,1,nan}
    """
    bonus = 0.0
    for j in FOCUS_IDX:
        qpos = (query_p14[j] >= thr_tuned[j])
        if not qpos:
            continue
        cy = cand_y14[j]
        # candidate label positive OR uncertain => reward
        if cy == 1 or cy == -1:
            bonus += 1.0
    return w * bonus

# Release the heavy Phase-4 GPU objects before Phase 5 starts.
import gc
for _name in ["clf2", "profa", "model", "backbone3", "backbone", "concept_emb", "concept_emb_gpu", "txt_encoder", "tok"]:
    if _name in globals():
        del globals()[_name]
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


# %% [markdown]
# ## Phase 5 - LLM Fine-tuning, Generation, And Baseline Evaluation
# %%
import importlib
import bert_score.utils as bsu

# Reset to the original module implementation, then patch once safely.
bsu = importlib.reload(bsu)
_orig_sent_encode = bsu.sent_encode

def _patched_sent_encode(tokenizer, sent):
    old = getattr(tokenizer, "model_max_length", None)
    try:
        if old is not None:
            tokenizer.model_max_length = 512
        return _orig_sent_encode(tokenizer, sent)
    finally:
        if old is not None:
            tokenizer.model_max_length = old

bsu.sent_encode = _patched_sent_encode

print("✅ bert_score.utils.sent_encode đã được patch")

# %%
# Packages đã cài sẵn trong venv "Python (MIMIC CXR)"
# Nếu thiếu, chạy trong terminal:
# /home/vu/PyCharmMiscProject/MIMIC/mimic-cxr/.venv/bin/python -m pip install \
#     bert-score rouge-score nltk peft bitsandbytes accelerate datasets "trl>=0.8.0"
import bert_score, rouge_score, peft, bitsandbytes, trl
print("✓ All Phase 5 + LLM packages ready")


# %%
## PHASE 5 — Evaluation Đa Metric
# Chạy sau khi đã có holdout_generated_v*.parquet từ Phase 4

import os, json, re
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

# ── 1. BERTScore với ClinicalBERT ────────────────────────────────────────────
from bert_score import score as bert_score_fn
import importlib
import bert_score.utils as _bsu

# Monkey-patch: fix OverflowError khi model_max_length quá lớn
_orig_get_tok = _bsu.get_tokenizer
def _patched_get_tok(model_type, use_fast=False):
    tok = _orig_get_tok(model_type, use_fast)
    if tok.model_max_length > 100000:
        tok.model_max_length = 512
    return tok
_bsu.get_tokenizer = _patched_get_tok

def compute_bertscore(hyps, refs, model_type="emilyalsentzer/Bio_ClinicalBERT", batch_size=32):
    # select device dynamically so function works on CPU-only machines as well
    device = "cuda" if torch.cuda.is_available() else "cpu"
    P, R, F = bert_score_fn(
        [str(h) for h in hyps], [str(r) for r in refs],
        model_type=model_type,
        num_layers=9,
        lang="en",
        batch_size=batch_size,
        device=device,
        verbose=False,
    )
    return {"bertscore_P": float(P.mean()), "bertscore_R": float(R.mean()), "bertscore_F1": float(F.mean())}

# ── 2. ROUGE-L + BLEU (baseline reference) ───────────────────────────────────
from rouge_score import rouge_scorer as rouge_lib
import nltk
# Ensure standard punkt tokenizer is available (punkt_tab is not standard)
nltk.download("punkt", quiet=True)

def compute_rouge_bleu(hyps, refs):
    scorer = rouge_lib.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1, r2, rl = [], [], []
    bleu_scores = []
    for h, r in tqdm(zip(hyps, refs), total=len(hyps), desc="ROUGE/BLEU"):
        s = scorer.score(r, h)
        r1.append(s["rouge1"].fmeasure)
        r2.append(s["rouge2"].fmeasure)
        rl.append(s["rougeL"].fmeasure)
        # sentence BLEU
        ref_toks = nltk.word_tokenize(r.lower())
        hyp_toks = nltk.word_tokenize(h.lower())
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        bleu_scores.append(sentence_bleu([ref_toks], hyp_toks,
                                         smoothing_function=SmoothingFunction().method1))
    return {
        "rouge1": float(np.mean(r1)),
        "rouge2": float(np.mean(r2)),
        "rougeL": float(np.mean(rl)),
        "bleu":   float(np.mean(bleu_scores)),
    }

# ── 3. Hallucination Rate (faithfulness) ─────────────────────────────────────
def _extract_noun_phrases(text: str) -> set:
    """Simple token-level medical term extraction (no scispacy needed)."""
    # Keep multi-word medical terms via bigrams + unigrams
    tokens = re.findall(r"[a-z]+", text.lower())
    unigrams = set(tokens)
    bigrams  = {f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens)-1)}
    # Filter stopwords
    stops = {"the","a","an","is","are","was","were","in","on","at","of","and","or",
             "with","no","not","there","this","that","for","to","be","has","have",
             "been","as","by","from","it","its","which","also","may","can","will"}
    return (unigrams | bigrams) - stops

def hallucination_rate(generated_list, retrieved_evidence_list):
    """
    % of content tokens in generated report NOT supported by retrieved evidence.
    Lower = more faithful.
    """
    rates = []
    for gen, evidence in zip(generated_list, retrieved_evidence_list):
        gen_terms = _extract_noun_phrases(gen)
        ev_terms  = _extract_noun_phrases(evidence)
        if not gen_terms:
            rates.append(0.0)
            continue
        unsupported = gen_terms - ev_terms
        rates.append(len(unsupported) / len(gen_terms))
    return float(np.mean(rates))

# ── Master evaluation function ────────────────────────────────────────────────
def evaluate_phase5(gen_parquet, gen_col, holdout_parquet,
                    evidence_col=None, save_json=None):
    """
    gen_parquet    : path to generated parquet (Phase 4 output)
    gen_col        : column name of generated text
    holdout_parquet: Phase 1 val parquet with ground-truth "text"
    evidence_col   : column with retrieved evidence (for hallucination rate)
    """
    df_gen = pd.read_parquet(gen_parquet)
    df_ho  = pd.read_parquet(holdout_parquet)

    path_col = next(c for c in ["best_frontal_path","path","frontal_path"] if c in df_ho.columns)
    df = df_gen.merge(df_ho[[path_col,"text"]], left_on="path", right_on=path_col, how="inner")

    hyps = df[gen_col].fillna("").astype(str).tolist()
    refs = df["text"].fillna("").astype(str).tolist()

    # Filter empty
    valid = [(h, r) for h, r in zip(hyps, refs) if h.strip() and r.strip()]
    if len(valid) == 0:
        print("No valid hypothesis/reference pairs found — skipping evaluation.")
        return {}
    hyps, refs = zip(*valid)
    print(f"Evaluating {len(hyps)} samples...")

    results = {}

    print("Computing BERTScore (ClinicalBERT)...")
    results.update(compute_bertscore(list(hyps), list(refs)))

    print("Computing ROUGE / BLEU...")
    results.update(compute_rouge_bleu(list(hyps), list(refs)))

    if evidence_col and evidence_col in df.columns:
        print("Computing Hallucination Rate...")
        evidence = df[evidence_col].fillna("").astype(str).tolist()
        evidence = [e for (h,r), e in zip(valid, evidence)]
        results["hallucination_rate"] = hallucination_rate(list(hyps), evidence)

    print("\n=== PHASE 5 RESULTS ===")
    for k, v in results.items():
        print(f"  {k:25s}: {v:.4f}")

    if save_json:
        with open(save_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved → {save_json}")

    return results

# ── Run ───────────────────────────────────────────────────────────────────────
PHASE4_DIR  = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1"
PHASE1_DIR  = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase1_outputs_v2"
HOLDOUT_P1  = f"{PHASE1_DIR}/mimic_val_chexbert.parquet"

# Chọn file generated mới nhất
import glob as _glob
gen_files = sorted(_glob.glob(f"{PHASE4_DIR}/holdout_generated_v*.parquet"))
if gen_files:
    latest = gen_files[-1]
    # Detect gen column name
    _df_tmp = pd.read_parquet(latest)
    gen_col = next((c for c in _df_tmp.columns if "generated" in c.lower()), None)
    evidence_col = next((c for c in _df_tmp.columns if "evidence" in c.lower() or "retrieved" in c.lower()), None)
    print(f"Using: {latest}")
    print(f"gen_col={gen_col}, evidence_col={evidence_col}")

    phase5_results = evaluate_phase5(
        gen_parquet=latest,
        gen_col=gen_col,
        holdout_parquet=HOLDOUT_P1,
        evidence_col=evidence_col,
        save_json=f"{PHASE4_DIR}/phase5_metrics.json",
    )
else:
    print("No generated parquet found. Run Phase 4 first.")


# %%
## PHASE 4 (NEW) — Fine-tune Clinical LLM với QLoRA
# Model: Phi-3.5-Vision (4.2B) — phù hợp RTX 3080 10GB với 4-bit quantization

import os, json, re
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm

PHASE1_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase1_outputs_v2"
PHASE4_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1"
LLM_DIR    = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_llm"
Path(LLM_DIR).mkdir(parents=True, exist_ok=True)

CHEX_LABELS = [
    "Enlarged Cardiomediastinum","Cardiomegaly","Lung Opacity","Lung Lesion",
    "Edema","Consolidation","Pneumonia","Atelectasis","Pneumothorax",
    "Pleural Effusion","Pleural Other","Fracture","Support Devices","No Finding",
]

SYSTEM_PROMPT = (
    "You are an expert radiologist. Given predicted pathology findings and "
    "retrieved clinical evidence, write a concise radiology report with "
    "FINDINGS and IMPRESSION sections."
)

def _parse_section(text, section):
    """Extract findings or impression from MIMIC report text."""
    pattern = rf"{section}[:\s]+(.*?)(?=findings:|impression:|$)"
    m = re.search(pattern, str(text), re.I | re.S)
    return m.group(1).strip() if m else str(text).strip()

def build_instruction_dataset(train_parquet, evidence_parquet=None, max_samples=50000):
    """
    Format MIMIC training data as instruction/output pairs for QLoRA.
    Input:  label_probs (14,) + retrieved evidence text
    Output: findings + impression
    """
    df = pd.read_parquet(train_parquet)
    if max_samples:
        df = df.sample(min(max_samples, len(df)), random_state=42).reset_index(drop=True)

    # Load evidence if available
    ev_map = {}
    if evidence_parquet and os.path.exists(evidence_parquet):
        df_ev = pd.read_parquet(evidence_parquet)
        path_col = next((c for c in ["path","best_frontal_path"] if c in df_ev.columns), None)
        if path_col:
            ev_map = dict(zip(df_ev[path_col], df_ev.get("retrieved_findings", df_ev.get("findings", ""))))

    records = []
    path_col = next((c for c in ["best_frontal_path","path"] if c in df.columns), None)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Building dataset"):
        # Label string
        label_probs = row.get("label_probs_json", None)
        if label_probs is None:
            label_probs = [row.get(l, 0.0) for l in CHEX_LABELS]
        elif isinstance(label_probs, str):
            label_probs = json.loads(label_probs)

        pos_labels = [CHEX_LABELS[i] for i, p in enumerate(label_probs) if p > 0.5]
        label_str  = ", ".join(pos_labels) if pos_labels else "No significant findings"

        # Retrieved evidence
        path = row.get(path_col, "") if path_col else ""
        evidence = ev_map.get(path, "")
        if not evidence:
            evidence = _parse_section(row.get("text",""), "findings")[:300]

        # Ground truth
        gt_text = str(row.get("text",""))
        findings   = _parse_section(gt_text, "findings")
        impression = _parse_section(gt_text, "impression")
        if not findings and not impression:
            continue

        instruction = (
            f"Predicted pathologies: {label_str}\n"
            f"Retrieved evidence: {evidence[:400]}"
        )
        output = f"FINDINGS: {findings}\n\nIMPRESSION: {impression}"

        records.append({"instruction": instruction, "output": output})

    print(f"Built {len(records)} instruction samples")
    return records

# Build dataset
train_pq = f"{PHASE1_DIR}/mimic_train_chexbert.parquet"
ev_pq    = f"{PHASE4_DIR}/mimic_train_evidence_part000500.parquet"  # Phase 4A output

if os.path.exists(train_pq):
    records = build_instruction_dataset(train_pq, ev_pq, max_samples=5000)  # smoke test — tăng lên 50000 sau khi verify
    out_path = f"{LLM_DIR}/instruction_dataset.json"
    with open(out_path, "w") as f:
        json.dump(records, f, ensure_ascii=False)
    print(f"Saved → {out_path}")
else:
    print(f"Missing {train_pq} — run Phase 1 first")


# %% [markdown]
# ## Phase 4 LLM - Clean Instruction Dataset For Phi-3.5 QLoRA
# %%
# ============================================================
# PHASE 4 LLM DATA CLEANING — clean instruction_dataset before Phi QLoRA
# ============================================================
import ast, json, os, re
from pathlib import Path

LLM_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_llm"
RAW_INSTRUCTION_PATH = Path(LLM_DIR) / "instruction_dataset.json"
PHI_CLEAN_INSTRUCTION_PATH = Path(LLM_DIR) / "instruction_dataset_phi_clean.json"
PHI_CLEAN_STATS_PATH = Path(LLM_DIR) / "instruction_dataset_phi_clean_stats.json"


def unwrap_maybe_list_string(value):
    """Handle report text accidentally stored as stringified Python lists."""
    text = "" if value is None else str(value).strip()
    if not text:
        return ""
    if (text.startswith("[") and text.endswith("]")) or ("', '" in text) or ('", "' in text):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return " ".join(str(x) for x in parsed if str(x).strip())
        except Exception:
            pass
    return text


def clean_llm_text(value):
    text = unwrap_maybe_list_string(value)
    text = text.replace("\\n", " ").replace("\\t", " ")
    text = re.sub(r"_{2,}", " ", text)
    text = re.sub(r"\s*['\"],?\s*$", "", text)
    text = re.sub(r"\s+", " ", text).strip(" '\"[],")
    return text.strip()


def extract_report_sections(output):
    text = clean_llm_text(output)
    findings = ""
    impression = ""
    m = re.search(r"\bfindings\s*:\s*(.*?)(?=\bimpression\s*:|$)", text, flags=re.I | re.S)
    if m:
        findings = clean_llm_text(m.group(1))
    m = re.search(r"\bimpression\s*:\s*(.*)$", text, flags=re.I | re.S)
    if m:
        impression = clean_llm_text(m.group(1))
    if not findings and not impression:
        impression = text
    return findings, impression


def looks_noisy_for_phi(text):
    lowered = clean_llm_text(text).lower()
    if not lowered or len(lowered.split()) < 4:
        return True
    noisy_terms = ["notification:", "telephone", "discussed with", "m.d.", "___"]
    return any(term in lowered for term in noisy_terms)


def clean_phi_instruction_records(records):
    cleaned = []
    stats = {
        "source_records": len(records),
        "kept": 0,
        "drop_empty": 0,
        "drop_noisy": 0,
        "drop_duplicate": 0,
        "fixed_trailing_artifacts": 0,
    }
    seen = set()
    for rec in records:
        raw_instruction = rec.get("instruction", "")
        raw_output = rec.get("output", "")
        if ("', '" in str(raw_output)) or ("']" in str(raw_output)) or ("['" in str(raw_output)):
            stats["fixed_trailing_artifacts"] += 1

        instruction = clean_llm_text(raw_instruction)
        findings, impression = extract_report_sections(raw_output)
        if not findings and not impression:
            stats["drop_empty"] += 1
            continue
        if looks_noisy_for_phi(findings) and looks_noisy_for_phi(impression):
            stats["drop_noisy"] += 1
            continue

        output = f"FINDINGS: {findings}\n\nIMPRESSION: {impression}".strip()
        key = (instruction.lower(), output.lower())
        if key in seen:
            stats["drop_duplicate"] += 1
            continue
        seen.add(key)
        cleaned.append({"instruction": instruction, "output": output})

    stats["kept"] = len(cleaned)
    return cleaned, stats


assert RAW_INSTRUCTION_PATH.exists(), f"Missing raw instruction dataset: {RAW_INSTRUCTION_PATH}. Run previous LLM dataset build cell first."
raw_records = json.loads(RAW_INSTRUCTION_PATH.read_text())
clean_records, clean_stats = clean_phi_instruction_records(raw_records)
PHI_CLEAN_INSTRUCTION_PATH.write_text(json.dumps(clean_records, ensure_ascii=False, indent=2))
PHI_CLEAN_STATS_PATH.write_text(json.dumps(clean_stats, indent=2))

print("Raw instruction dataset:", RAW_INSTRUCTION_PATH)
print("Clean Phi dataset:", PHI_CLEAN_INSTRUCTION_PATH)
print("Clean stats:", clean_stats)
print("Kept ratio:", f"{clean_stats['kept'] / max(clean_stats['source_records'], 1):.1%}")
if clean_records:
    print("\nSample clean record:")
    print(json.dumps(clean_records[0], ensure_ascii=False, indent=2)[:1200])

# %%
## PHASE 4 LLM — QLoRA Fine-tuning (Phi-3.5-Mini-Instruct, text-only)
# RTX 3080 10GB: 4-bit + LoRA rank 16 → ~7GB VRAM

import os, json, torch
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BitsAndBytesConfig, TrainingArguments, EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from trl import SFTTrainer

LLM_DIR   = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_llm"
MODEL_NAME = "microsoft/Phi-3.5-mini-instruct"   # 3.8B, fits 10GB 4-bit
LORA_OUT   = f"{LLM_DIR}/phi35_qlora_cxr_lr1e4_steps1000"  # separate trial; does not overwrite 600-step adapter

# Debug-first training knobs. Keep max_steps small until Phi generation smoke-test passes.
PHI_SMOKE_MAX_STEPS = 1000    # trial branch after 600-step checkpoint
PHI_BATCH_SIZE = 1            # safer on RTX 3080 10GB
PHI_GRAD_ACCUM = 4            # effective batch = 4 for smoke/debug
PHI_USE_GRADIENT_CHECKPOINTING = False  # keep off; previous run hung with checkpointing
PHI_LEARNING_RATE = 1e-4       # lower LR for longer 1000-step trial
PHI_EARLY_STOPPING_PATIENCE = 6
PHI_EARLY_STOPPING_THRESHOLD = 1e-3

# ── Load cleaned dataset ──────────────────────────────────────────────────────
clean_dataset_path = Path(LLM_DIR) / "instruction_dataset_phi_clean.json"
raw_dataset_path = Path(LLM_DIR) / "instruction_dataset.json"
dataset_path = clean_dataset_path if clean_dataset_path.exists() else raw_dataset_path
print("Loading instruction dataset:", dataset_path)
with open(dataset_path) as f:
    records = json.load(f)

SYSTEM_PROMPT = (
    "You are an expert radiologist. Given predicted pathology findings and "
    "retrieved clinical evidence, write a concise radiology report with "
    "FINDINGS and IMPRESSION sections."
)

def format_chat(rec):
    return {
        "text": (
            f"<|system|>\n{SYSTEM_PROMPT}<|end|>\n"
            f"<|user|>\n{rec['instruction']}<|end|>\n"
            f"<|assistant|>\n{rec['output']}<|end|>"
        )
    }

MAX_CHARS = 384 * 4
ds = Dataset.from_list([{"text": format_chat(r)["text"][:MAX_CHARS]} for r in records])
ds = ds.train_test_split(test_size=0.02, seed=42)
print(f"Train: {len(ds['train'])} | Val: {len(ds['test'])}")
steps_per_epoch = max(1, len(ds["train"]) // (PHI_BATCH_SIZE * PHI_GRAD_ACCUM))
print(f"Estimated optimizer steps per epoch: {steps_per_epoch}")

# ── 4-bit quantization config ─────────────────────────────────────────────────
# Free VRAM from Phase 2/3 models before loading LLM
import gc
for _var in ["clf2", "profa", "model", "tokenizer"]:
    if _var in globals():
        del globals()[_var]
gc.collect()
if not torch.cuda.is_available():
    raise RuntimeError("Phase 4 LLM QLoRA fine-tuning requires a CUDA GPU. Run this cell in the GPU kernel used for the app artifacts.")
torch.cuda.empty_cache()
print(f"Free VRAM: {torch.cuda.mem_get_info()[0]/1e9:.1f} GB")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, )
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map={"": 0},
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
)
model.config.use_cache = False
# Prepare k-bit model for LoRA training. For this environment, gradient
# checkpointing can hang or become extremely slow, so keep it off for smoke tests.
model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=PHI_USE_GRADIENT_CHECKPOINTING,
    gradient_checkpointing_kwargs={"use_reentrant": False} if PHI_USE_GRADIENT_CHECKPOINTING else None,
)

# ── LoRA config ───────────────────────────────────────────────────────────────
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ── Training args (RTX 3080 10GB) ─────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir=LORA_OUT,
    num_train_epochs=1,  # tăng lên 3 sau khi verify
    per_device_train_batch_size=PHI_BATCH_SIZE,      # safer on RTX 3080 10GB
    gradient_accumulation_steps=PHI_GRAD_ACCUM,      # effective batch = PHI_BATCH_SIZE * PHI_GRAD_ACCUM
    per_device_eval_batch_size=1,
    learning_rate=PHI_LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_steps=5 if PHI_SMOKE_MAX_STEPS else 100,
    fp16=False,
    bf16=True,
    logging_steps=25,
    logging_first_step=True,
    disable_tqdm=False,
    eval_strategy="steps",
    eval_steps=25 if PHI_SMOKE_MAX_STEPS else 200,
    save_steps=25 if PHI_SMOKE_MAX_STEPS else 200,
    save_total_limit=2,
    max_steps=PHI_SMOKE_MAX_STEPS if PHI_SMOKE_MAX_STEPS else -1,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    report_to="none",
    dataloader_num_workers=2,
    dataloader_pin_memory=True,
    gradient_checkpointing=PHI_USE_GRADIENT_CHECKPOINTING,
    gradient_checkpointing_kwargs={"use_reentrant": False} if PHI_USE_GRADIENT_CHECKPOINTING else None,
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=ds["train"],
    eval_dataset=ds["test"],
    processing_class=tokenizer,
    callbacks=[EarlyStoppingCallback(
        early_stopping_patience=PHI_EARLY_STOPPING_PATIENCE,
        early_stopping_threshold=PHI_EARLY_STOPPING_THRESHOLD,
    )],
)

print("Starting QLoRA fine-tuning...")
print({"max_steps": PHI_SMOKE_MAX_STEPS, "batch_size": PHI_BATCH_SIZE, "grad_accum": PHI_GRAD_ACCUM, "learning_rate": PHI_LEARNING_RATE, "gradient_checkpointing": PHI_USE_GRADIENT_CHECKPOINTING, "early_stopping_patience": PHI_EARLY_STOPPING_PATIENCE})
print("If the progress bar is not visible, watch for logs every 10 optimizer steps.")
train_result = trainer.train()
print("Training finished:", train_result)
trainer.save_model(LORA_OUT)
tokenizer.save_pretrained(LORA_OUT)
print(f"✓ Model saved → {LORA_OUT}")

# Free training-time LLM objects immediately after saving.
import gc
for _name in ["trainer", "model", "base_model", "tokenizer"]:
    if _name in globals():
        del globals()[_name]
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


# %%
## PHASE 4 LLM — Generate reports on holdout set (batch mode)

import os, json, torch
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import gc

LLM_DIR    = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_llm"
PHASE1_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase1_outputs_v2"
PHASE4_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1"
LORA_OUT   = f"{LLM_DIR}/phi35_qlora_cxr"
MODEL_NAME = "microsoft/Phi-3.5-mini-instruct"
INFER_BATCH = 8   # tăng nếu còn VRAM

SYSTEM_PROMPT = (
    "You are an expert radiologist. Given predicted pathology findings and "
    "retrieved clinical evidence, write a concise radiology report with "
    "FINDINGS and IMPRESSION sections."
)
CHEX_LABELS = [
    "Enlarged Cardiomediastinum","Cardiomegaly","Lung Opacity","Lung Lesion",
    "Edema","Consolidation","Pneumonia","Atelectasis","Pneumothorax",
    "Pleural Effusion","Pleural Other","Fracture","Support Devices","No Finding",
]

# Free VRAM
for _v in ["model","trainer","clf2","profa"]:
    if _v in globals(): del globals()[_v]
gc.collect()
if not torch.cuda.is_available():
    raise RuntimeError("Phase 4 LLM generation requires a CUDA GPU. Use the GPU kernel, or skip this cell if you only need the existing LoRA artifact.")
torch.cuda.empty_cache()
print(f"Free VRAM: {torch.cuda.mem_get_info()[0]/1e9:.1f} GB")

# Load model
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(LORA_OUT)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"   # left-pad for batch generation

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, quantization_config=bnb_config, device_map={"": 0},
    torch_dtype=torch.bfloat16, attn_implementation="eager",
)
model = PeftModel.from_pretrained(base_model, LORA_OUT)
model.eval()

def make_prompt(label_probs, evidence):
    pos_labels = [CHEX_LABELS[i] for i, p in enumerate(label_probs) if p > 0.5]
    label_str  = ", ".join(pos_labels) if pos_labels else "No significant findings"
    instr = f"Predicted pathologies: {label_str}\nRetrieved evidence: {str(evidence)[:400]}"
    return (f"<|system|>\n{SYSTEM_PROMPT}<|end|>\n"
            f"<|user|>\n{instr}<|end|>\n<|assistant|>\n")

@torch.no_grad()
def generate_batch(prompts, max_new_tokens=128):
    enc = tokenizer(prompts, return_tensors="pt", padding=True,
                    truncation=True, max_length=512).to(model.device)
    out = model.generate(
        **enc, max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    input_len = enc["input_ids"].shape[1]
    return [tokenizer.decode(o[input_len:], skip_special_tokens=True) for o in out]

# Load holdout
df_ho = pd.read_parquet(f"{PHASE1_DIR}/mimic_val_chexbert.parquet")
path_col = next(c for c in ["best_frontal_path","path"] if c in df_ho.columns)

ev_path = f"{PHASE4_DIR}/holdout_evidence.parquet"
ev_map  = {}
if os.path.exists(ev_path):
    df_ev = pd.read_parquet(ev_path)
    ev_col = next((c for c in df_ev.columns if "findings" in c.lower() or "evidence" in c.lower()), None)
    if ev_col:
        ev_map = dict(zip(df_ev.get("path", df_ev.get(path_col, [])), df_ev[ev_col]))

# Batch inference with visible report-level progress
rows = df_ho.to_dict("records")
results = []
out_path = f"{PHASE4_DIR}/holdout_generated_llm.parquet"
partial_path = f"{PHASE4_DIR}/holdout_generated_llm.partial.parquet"
num_batches = (len(rows) + INFER_BATCH - 1) // INFER_BATCH
print(f"Generating {len(rows)} reports | batch_size={INFER_BATCH} | batches={num_batches}")

pbar = tqdm(total=len(rows), desc="LLM holdout generation", unit="report", dynamic_ncols=True, mininterval=0.5)
try:
    for batch_id, start in enumerate(range(0, len(rows), INFER_BATCH), start=1):
        batch = rows[start:start+INFER_BATCH]
        prompts = []
        for r in batch:
            lp = json.loads(r["label_probs_json"]) if "label_probs_json" in r else [0.0]*14
            ev = ev_map.get(r.get(path_col, ""), "")
            prompts.append(make_prompt(lp, ev))

        generated = generate_batch(prompts)
        for r, g in zip(batch, generated):
            results.append({"path": r.get(path_col,""), "generated_llm": g})

        pbar.update(len(batch))
        pbar.set_postfix({"batch": f"{batch_id}/{num_batches}", "saved": len(results)})

        # Save progress every 10 batches and on the final batch. Useful if generation is interrupted.
        if batch_id % 10 == 0 or len(results) == len(rows):
            pd.DataFrame(results).to_parquet(partial_path, index=False)
            tqdm.write(f"partial saved: {len(results)}/{len(rows)} → {partial_path}")
finally:
    pbar.close()

df_out = pd.DataFrame(results)
df_out.to_parquet(out_path, index=False)
print(f"✓ Saved {len(df_out)} reports → {out_path}")

# Free the generation-time LLM before moving to evaluation.
import gc
for _name in ["model", "base_model", "tokenizer", "bnb_config", "df_ev", "ev_map", "results", "rows"]:
    if _name in globals():
        del globals()[_name]
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


# %%
## EVAL — LLM Generated vs RAG Baseline

import os, json, re
import importlib
import numpy as np
import pandas as pd
import bert_score.utils as _bsu
from bert_score import score as bert_score_fn
from rouge_score import rouge_scorer as rouge_lib
import nltk
# Ensure punkt tokenizer available
nltk.download("punkt", quiet=True)

PHASE1_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase1_outputs_v2"
PHASE4_DIR = "/home/vu/PyCharmMiscProject/MIMIC/outputs/phase4_outputs_v1"

# Patch BERTScore sent_encode safely (reload module to avoid stacking patches)
_bsu = importlib.reload(_bsu)
_orig_sent_encode = _bsu.sent_encode

def _patched_sent_encode(tokenizer, sent):
    old = getattr(tokenizer, "model_max_length", None)
    try:
        if old is not None:
            tokenizer.model_max_length = 512
        return _orig_sent_encode(tokenizer, sent)
    finally:
        if old is not None:
            tokenizer.model_max_length = old

_bsu.sent_encode = _patched_sent_encode

def clean(t):
    """Strip common junk prefixes from generated text."""
    t = re.sub(r"^(findings:|impression:|finding:|f:|i:)\s*", "", str(t).strip(), flags=re.I)
    return t.strip()

def score_pair(hyps, refs):
    hyps = [clean(h) for h in hyps]
    refs = [clean(r) for r in refs]
    # ROUGE
    scorer = rouge_lib.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=True)
    r1,r2,rl = [],[],[]
    for h,r in tqdm(zip(hyps,refs), total=len(hyps), desc="ROUGE pair scoring"):
        s = scorer.score(r,h)
        r1.append(s["rouge1"].fmeasure); r2.append(s["rouge2"].fmeasure); rl.append(s["rougeL"].fmeasure)
    # BERTScore
    # choose device dynamically
    import torch
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _,_,F = bert_score_fn(hyps, refs, model_type="emilyalsentzer/Bio_ClinicalBERT",
                           num_layers=9, lang="en", device=_device, batch_size=32, verbose=False)
    return {
        "rouge1": np.mean(r1), "rouge2": np.mean(r2), "rougeL": np.mean(rl),
        "bertscore_F1": float(F.mean()),
        "n": len(hyps),
    }

# Load ground truth
df_ho = pd.read_parquet(f"{PHASE1_DIR}/mimic_val_chexbert.parquet")
path_col = next(c for c in ["best_frontal_path","path"] if c in df_ho.columns)
df_ho = df_ho[[path_col,"text"]].rename(columns={path_col:"path"}).drop_duplicates("path")

results = {}

# 1. LLM generated
llm_path = f"{PHASE4_DIR}/holdout_generated_llm.parquet"
if os.path.exists(llm_path):
    df_llm = pd.read_parquet(llm_path).merge(df_ho, on="path", how="inner")
    results["LLM (Phi-3.5 QLoRA)"] = score_pair(df_llm["generated_llm"].tolist(),
                                                  df_llm["text"].tolist())

# 2. RAG baseline (best available version)
for ver, col in [("v5","generated_impression_v5"),("v4","generated_impression_v4"),
                 ("v3","generated_impression_v3"),("v2","generated_impression_v2"),
                 ("v1","generated_findings")]:
    p = f"{PHASE4_DIR}/holdout_generated_{ver}.parquet"
    if os.path.exists(p):
        df_rag = pd.read_parquet(p)
        if col in df_rag.columns:
            df_rag = df_rag.merge(df_ho, on="path", how="inner")
            results[f"RAG {ver}"] = score_pair(df_rag[col].tolist(), df_rag["text"].tolist())
            break

# Print comparison table
print(f"\n{'Model':<25} {'ROUGE-1':>8} {'ROUGE-2':>8} {'ROUGE-L':>8} {'BERTScore':>10} {'N':>6}")
print("-"*65)
for name, m in results.items():
    print(f"{name:<25} {m['rouge1']:>8.4f} {m['rouge2']:>8.4f} {m['rougeL']:>8.4f} {m['bertscore_F1']:>10.4f} {m['n']:>6}")

# Save
out = f"{PHASE4_DIR}/eval_comparison.json"
with open(out,"w") as f: json.dump({k:{kk:float(vv) for kk,vv in v.items()} for k,v in results.items()}, f, indent=2)
print(f"\nSaved → {out}")

# Final cleanup: return VRAM to the notebook after the last cell finishes.
import gc
for _name in ["df_llm", "df_rag", "results", "_bsu"]:
    if _name in globals():
        del globals()[_name]
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


# %% [markdown]
# ## Final Dashboard - Per-model Metrics And Plots
# %%

# ============================================================
# FINAL APP ARTIFACT VALIDATION + PER-MODEL EVALUATION PLOTS
# ============================================================
from pathlib import Path
import json, os, re, math
os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')
import numpy as np
import pandas as pd
try:
    from IPython.display import display
except Exception:
    def display(x):
        print(x)

try:
    import matplotlib.pyplot as plt
except Exception as exc:
    plt = None
    print('matplotlib unavailable:', exc)

BASE = Path('/home/vu/PyCharmMiscProject/MIMIC/outputs')
PHASE1_DIR = BASE / 'phase1_outputs_v2'
PHASE2_DIR = BASE / 'phase2_outputs_v1'
PHASE3_DIR = BASE / 'phase3_outputs_v1'
PHASE4_DIR = BASE / 'phase4_outputs_v1'
PHASE4B_DIR = PHASE4_DIR / 'retrieval_index_v1'
LLM_DIR = BASE / 'phase4_llm'
PLOT_DIR = BASE / 'report_plots' / 'final_model_dashboard'
PLOT_DIR.mkdir(parents=True, exist_ok=True)

CHEX_LABELS = [
    'Enlarged Cardiomediastinum','Cardiomegaly','Lung Opacity','Lung Lesion',
    'Edema','Consolidation','Pneumonia','Atelectasis','Pneumothorax',
    'Pleural Effusion','Pleural Other','Fracture','Support Devices','No Finding',
]

APP_ARTIFACTS = {
    'Phase 2 checkpoint': PHASE2_DIR / 'best_multiview_classifier_clean.pt',
    'Phase 2 metrics': PHASE2_DIR / 'phase2_metrics_and_thresholds.json',
    'Phase 3 checkpoint': PHASE3_DIR / 'phase3_profa_best.pt',
    'Phase 3 concept bank': PHASE3_DIR / 'phase3_concept_bank.json',
    'Concept embeddings': PHASE4_DIR / 'concept_emb_bioclinicalbert.pt',
    'Retrieval vectors': PHASE4B_DIR / 'train_vecs_norm_fp32.npy',
    'Retrieval metadata': PHASE4B_DIR / 'train_meta.parquet',
    'LoRA adapter config': LLM_DIR / 'phi35_qlora_cxr' / 'adapter_config.json',
    'LoRA adapter weights': LLM_DIR / 'phi35_qlora_cxr' / 'adapter_model.safetensors',
}

missing = [f'{name}: {path}' for name, path in APP_ARTIFACTS.items() if not path.exists()]
if missing:
    print('Missing app artifacts:')
    for item in missing:
        print(' -', item)
else:
    print('All app artifacts required by cxr_report_app.py are present.')


def load_json(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def clean_text(text):
    text = '' if text is None else str(text)
    text = text.replace('\\n', ' ').replace('\\t', ' ')
    text = re.sub(r'<\|.*?\|>', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def extract_impression_or_text(text):
    text = clean_text(text)
    m = re.search(r'impression\s*:\s*(.*?)(?=findings\s*:|$)', text, flags=re.I | re.S)
    if m and m.group(1).strip():
        return clean_text(m.group(1))
    m = re.search(r'findings\s*:\s*(.*?)(?=impression\s*:|$)', text, flags=re.I | re.S)
    if m and m.group(1).strip():
        return clean_text(m.group(1))
    return text


def tokens(text):
    return re.findall(r'[a-z0-9]+', clean_text(text).lower())


def token_overlap_f1(hyp, ref):
    ht, rt = tokens(hyp), tokens(ref)
    if not ht or not rt:
        return 0.0
    hs, rs = set(ht), set(rt)
    inter = len(hs & rs)
    if inter == 0:
        return 0.0
    precision = inter / max(len(hs), 1)
    recall = inter / max(len(rs), 1)
    return 2 * precision * recall / max(precision + recall, 1e-12)


def rouge_l_fallback(hyp, ref):
    h, r = tokens(hyp), tokens(ref)
    if not h or not r:
        return 0.0
    dp = np.zeros((len(h) + 1, len(r) + 1), dtype=np.int16)
    for i, hv in enumerate(h, 1):
        for j, rv in enumerate(r, 1):
            dp[i, j] = dp[i - 1, j - 1] + 1 if hv == rv else max(dp[i - 1, j], dp[i, j - 1])
    lcs = float(dp[len(h), len(r)])
    precision = lcs / max(len(h), 1)
    recall = lcs / max(len(r), 1)
    return 2 * precision * recall / max(precision + recall, 1e-12)


def detect_gen_col(df):
    preferred = [
        'generated_llm', 'generated_impression_v5', 'generated_impression_v4',
        'generated_impression_v3', 'generated_impression_v2', 'generated_impression',
        'generated_findings', 'generated', 'text'
    ]
    for col in preferred:
        if col in df.columns:
            return col
    for col in df.columns:
        if any(k in col.lower() for k in ['generated', 'report', 'impression', 'findings', 'text']):
            return col
    return None


def plot_bar(df, x, y, title, filename, hue=None):
    if plt is None or df.empty:
        return None
    plt.figure(figsize=(max(8, 0.55 * len(df)), 4.8))
    if hue is None:
        plt.bar(df[x].astype(str), df[y].astype(float))
        plt.xticks(rotation=30, ha='right')
    else:
        pivot = df.pivot_table(index=x, columns=hue, values=y, aggfunc='mean')
        pivot.plot(kind='bar', ax=plt.gca())
        plt.xticks(rotation=30, ha='right')
        plt.legend(loc='best', fontsize=8)
    plt.title(title)
    plt.ylabel(y)
    plt.tight_layout()
    out = PLOT_DIR / filename
    plt.savefig(out, dpi=180, bbox_inches='tight')
    backend = str(plt.get_backend()).lower()
    if 'agg' not in backend:
        plt.show()
    else:
        plt.close()
    print('Saved plot:', out)
    return out

# -------------------------
# 1) Classifier / concept-model metrics
# -------------------------
model_metric_rows = []
p2 = load_json(PHASE2_DIR / 'phase2_metrics_and_thresholds.json')
if p2:
    for split_key in ['val_metrics_recomputed', 'holdout_metrics']:
        for metric, value in p2.get(split_key, {}).items():
            model_metric_rows.append({
                'model': 'Phase2 ConvNeXt MultiView',
                'split': split_key.replace('_metrics_recomputed', '').replace('_metrics', ''),
                'metric': metric,
                'value': float(value),
            })
    model_metric_rows.append({
        'model': 'Phase2 ConvNeXt MultiView',
        'split': 'train_val',
        'metric': 'best_score',
        'value': float(p2.get('best_score', np.nan)),
    })

try:
    import torch
    p3_ckpt = PHASE3_DIR / 'phase3_profa_best.pt'
    if p3_ckpt.exists():
        ck3 = torch.load(p3_ckpt, map_location='cpu', weights_only=False)
        model_metric_rows.append({
            'model': 'Phase3 PROFA Concept Grounding',
            'split': 'val',
            'metric': 'best_score',
            'value': float(ck3.get('best_score', np.nan)),
        })
        model_metric_rows.append({
            'model': 'Phase3 PROFA Concept Grounding',
            'split': 'val',
            'metric': 'best_epoch',
            'value': float(ck3.get('epoch', np.nan)),
        })
except Exception as exc:
    print('Skip Phase3 checkpoint metric load:', exc)

for json_path, model_name in [
    (PHASE4_DIR / 'phase4_holdout_eval_chexbert.json', 'RAG v0 CheXbert Eval'),
    (PHASE4_DIR / 'phase4_v5_holdout_eval_chexbert.json', 'RAG v5 CheXbert Eval'),
]:
    data = load_json(json_path)
    if isinstance(data, dict):
        for metric, value in data.items():
            if isinstance(value, (int, float, np.floating)):
                model_metric_rows.append({
                    'model': model_name,
                    'split': 'holdout',
                    'metric': metric,
                    'value': float(value),
                })

model_metrics_df = pd.DataFrame(model_metric_rows)
model_metrics_path = PLOT_DIR / 'per_model_artifact_metrics.csv'
model_metrics_df.to_csv(model_metrics_path, index=False)
print('Saved metrics table:', model_metrics_path)
if not model_metrics_df.empty:
    display(model_metrics_df)
    plot_bar(
        model_metrics_df[model_metrics_df['metric'].str.contains('f1|score|ap', case=False, na=False)],
        x='model', y='value', hue='metric',
        title='Per-model artifact metrics', filename='per_model_artifact_metrics.png'
    )

# -------------------------
# 2) Report-generation metrics for every generated model file
# -------------------------
gt_path = PHASE1_DIR / 'mimic_val_chexbert.parquet'
generation_rows = []
pair_rows = []
if gt_path.exists():
    gt = pd.read_parquet(gt_path)
    gt_path_col = next((c for c in ['best_frontal_path', 'path'] if c in gt.columns), None)
    if gt_path_col is None or 'text' not in gt.columns:
        print('Cannot evaluate generations: missing path/text in ground truth.')
    else:
        gt = gt[[gt_path_col, 'text']].rename(columns={gt_path_col: 'path', 'text': 'reference'}).dropna()
        gt = gt.drop_duplicates('path')
        gen_files = sorted(PHASE4_DIR.glob('holdout_generated_v*.parquet')) + [PHASE4_DIR / 'holdout_generated_llm.parquet']
        gen_files = [p for p in gen_files if p.exists()]
        per_model_pairs = {}
        for path in gen_files:
            df = pd.read_parquet(path)
            path_col = next((c for c in ['path', 'best_frontal_path'] if c in df.columns), None)
            gen_col = detect_gen_col(df)
            if path_col is None or gen_col is None:
                print('Skip generation eval, missing columns:', path.name, list(df.columns))
                continue
            model_name = path.stem.replace('holdout_generated_', '').upper()
            if model_name == 'LLM':
                model_name = 'Phi-3.5 QLoRA LLM'
            else:
                model_name = 'RAG ' + model_name
            merged = df[[path_col, gen_col]].rename(columns={path_col: 'path', gen_col: 'generated'}).dropna()
            merged = merged.drop_duplicates('path')
            merged = merged.merge(gt, on='path', how='inner')
            merged['generated_eval'] = merged['generated'].map(extract_impression_or_text)
            merged['reference_eval'] = merged['reference'].map(extract_impression_or_text)
            per_model_pairs[model_name] = merged

        # Fair set: only paths available for every model. Fall back to per-model rows if intersection is empty.
        common_paths = None
        for merged in per_model_pairs.values():
            paths = set(merged['path'])
            common_paths = paths if common_paths is None else common_paths & paths
        use_common = bool(common_paths)
        print('Generation models:', list(per_model_pairs.keys()))
        print('Common evaluation path count:', len(common_paths or []))
        for model_name, merged in per_model_pairs.items():
            if use_common:
                merged = merged[merged['path'].isin(common_paths)].copy()
            overlaps = [token_overlap_f1(h, r) for h, r in zip(merged['generated_eval'], merged['reference_eval'])]
            rouge_l = [rouge_l_fallback(h, r) for h, r in zip(merged['generated_eval'], merged['reference_eval'])]
            generation_rows.extend([
                {'model': model_name, 'metric': 'token_overlap_f1', 'value': float(np.mean(overlaps)) if overlaps else np.nan, 'n': len(merged)},
                {'model': model_name, 'metric': 'rougeL_fallback', 'value': float(np.mean(rouge_l)) if rouge_l else np.nan, 'n': len(merged)},
                {'model': model_name, 'metric': 'avg_generated_tokens', 'value': float(np.mean([len(tokens(x)) for x in merged['generated_eval']])) if len(merged) else np.nan, 'n': len(merged)},
            ])
            pair_rows.append(merged.assign(model=model_name)[['model', 'path', 'generated_eval', 'reference_eval']].head(20))
else:
    print('Ground truth not found:', gt_path)

generation_metrics_df = pd.DataFrame(generation_rows)
generation_metrics_path = PLOT_DIR / 'generation_model_metrics.csv'
generation_metrics_df.to_csv(generation_metrics_path, index=False)
print('Saved generation metrics:', generation_metrics_path)
if pair_rows:
    samples_df = pd.concat(pair_rows, ignore_index=True)
    samples_path = PLOT_DIR / 'generation_eval_samples.csv'
    samples_df.to_csv(samples_path, index=False)
    print('Saved generation samples:', samples_path)
if not generation_metrics_df.empty:
    display(generation_metrics_df)
    plot_bar(
        generation_metrics_df[generation_metrics_df['metric'].isin(['token_overlap_f1', 'rougeL_fallback'])],
        x='model', y='value', hue='metric',
        title='Generation quality by model on common holdout paths',
        filename='generation_quality_by_model.png'
    )
    plot_bar(
        generation_metrics_df[generation_metrics_df['metric'].eq('avg_generated_tokens')],
        x='model', y='value',
        title='Average generated length by model',
        filename='generation_length_by_model.png'
    )
    counts = generation_metrics_df.drop_duplicates('model')[['model', 'n']].rename(columns={'n': 'value'})
    plot_bar(counts, x='model', y='value', title='Evaluation sample count by model', filename='generation_eval_n_by_model.png')

# -------------------------
# 3) Save one JSON summary for app/report use
# -------------------------
summary = {
    'missing_app_artifacts': missing,
    'artifact_metrics_csv': str(model_metrics_path),
    'generation_metrics_csv': str(generation_metrics_path),
    'plot_dir': str(PLOT_DIR),
}
summary_path = PLOT_DIR / 'final_dashboard_summary.json'
with open(summary_path, 'w') as f:
    json.dump(summary, f, indent=2)
print('Saved final dashboard summary:', summary_path)
print('Final plot directory:', PLOT_DIR)

# %%
