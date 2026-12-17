# =====================================================================
# Cellscopic - Phase 2d: lymphoid weak spot (lymphoblasts + reactive lymphs)
# For research and education use only — not for diagnosis.
#
# WHY: locked Phase 2c called 10/86 KU-Optofil blasts and 32/885 WBCBench
# blasts "lymphocyte", flagged only 31% of WBCBench variant lymphs, and called
# 35/223 of them "blast". Phase 2d starts from the Phase 2c recipe
# (DinoBloom-B, same aug/sampler/schedule) and changes the data:
#   + Bodzas (Ostrava, Olympus+Basler, MGG; CC0) INTO training incl. all
#     2,557 lymphoblasts (+ Bodzas normal lymphs from the same domain)
#   + NEW 10th class reactive_lymphocyte (Level 1 ABNORMAL) from
#       DeepAPL "Lymphocyte, variant" (CC0), BCDD-SUST reactive lymphs
#       (Sylhet, 100x oil; CC BY 4.0; slide-level split), MLL23 lymphocyte_reactive (CC BY 4.0)
#   + BCDD-SUST normal lymphs / neutrophils / monocytes (same domain as its reactives)
#   * NEW selection tray: Multi-focus WBC (Asan, Noul miLab, hydrogel stain; CC0)
#     is held out of training ENTIRELY (leave-one-source-out) and, with
#     Raabin Test-B normals + in-domain val, picks the epoch and thresholds.
#     Its "abnormal_lymphocyte" is used as the reactive proxy on that tray.
#
# HARD RULES
#   * KU-Optofil and WBCBench are sealed: never used for training, tuning,
#     stain reference, model selection or thresholds. KU is scored once at the
#     end of this kernel; WBCBench is scored in a separate kernel afterwards.
#   * KeremTT/hemato is NOT used (it contains KU-Optofil).
#   * Raabin images never appear in figures (license unclear).
#   * Patient/slide-level splits wherever IDs exist.
# =====================================================================
# %% Cell 1 - setup
import os, re, sys, time, json, random, subprocess, zipfile, traceback, hashlib, io, math, shutil, urllib.request
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter, ImageOps
Image.MAX_IMAGE_PIXELS = None

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.metrics import confusion_matrix

try:
    import cv2
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "opencv-python-headless"])
    import cv2
try:
    import timm
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "timm"])
    import timm

try:
    display
except NameError:
    def display(x):
        print(x)

T0 = time.time()
DISCLAIMER = "For research and education use only — not for diagnosis."
print(DISCLAIMER)
print("KU-Optofil is sealed: no training, no tuning, no stain reference, no selection.")

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")
if DEVICE.type == "cuda":
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
print("torch", torch.__version__, "timm", timm.__version__, "python", sys.version.split()[0])

INPUT_ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working"); OUT.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/p2d"); TMP.mkdir(parents=True, exist_ok=True)
CACHE_DIR = TMP / "cache"; CACHE_DIR.mkdir(parents=True, exist_ok=True)
KU_DIR = TMP / "ku_optofil"; KU_DIR.mkdir(parents=True, exist_ok=True)

BACKBONE = "dinobloom_b"          # falls back to convnext_tiny if loading fails
IMG_SIZE = 224
CACHE_SIZE = 256
BATCH_SIZE = 48
NUM_WORKERS = 4
PROBE_EPOCHS = 1                  # linear probe (backbone frozen)
FT_EPOCHS = 9                     # full fine-tune
SAMPLES_PER_EPOCH = 36000
PATIENCE = 3
TRAIN_TIME_LIMIT_SEC = 4.5 * 3600
CAP_PER_SOURCE_CLASS = 3000       # training cap per (source, class); blasts <= 3000/source
VAL_CAP_NEW = 800                 # val cap per (source, class) for new sources
TEST_CAP_NEW = 1500               # internal test cap per (source, class) for new sources
BLAST_SENS_TARGET = 0.95          # threshold picking target on held-out non-KU val
REVIEW_SENS_TARGET = 0.98         # blast-or-IG review flag target
ABNORMAL_SENS_TARGET = 0.97
SHIFT_FPR_BUDGET = 0.05
ZENODO_KU = 17333317
ZENODO_MLL23 = 14277609
FIGSHARE_MF_FILE = "https://ndownloader.figshare.com/files/48650791"     # Park 2024 multi-focus zip (CC0)
FIGSHARE_APL_META = "https://ndownloader.figshare.com/files/27233801"    # DeepAPL Images_metadata_table.csv (CC0)
FIGSHARE_APL_ZIP = "https://ndownloader.figshare.com/files/27233798"     # DeepAPL images (fallback if Kaggle mount missing)
FIGSHARE_BCDD_ZIP = "https://ndownloader.figshare.com/files/69171136"    # BCDD-SUST (CC BY 4.0), doi:10.6084/m9.figshare.33951064
SHIFT_CAP = {"blast": 1500, "immature_granulocyte": 1200, "reactive_lymphocyte": 1045}   # MultiFocus selection tray caps (others 800)
# Phase 2c locked results (for the side-by-side)
P2C_KU = dict(blast_sensitivity_argmax=0.8604651162790697, blast_sensitivity_threshold=0.8604651162790697,
              level1_fpr_on_normal_argmax=0.013270722743977134, level1_fpr_on_normal_threshold=0.017558187015108206,
              blasts_called_lymphocyte=10, blast_support=86, reactive_level1_abnormal_frac=0.13513513513513514)

CLASS_NAMES = ["neutrophil_segmented", "neutrophil_band", "lymphocyte", "monocyte",
               "eosinophil", "basophil", "immature_granulocyte", "erythroblast", "blast",
               "reactive_lymphocyte"]
SHORT = {"neutrophil_segmented": "segNeut", "neutrophil_band": "band", "lymphocyte": "lymph",
         "monocyte": "mono", "eosinophil": "eos", "basophil": "baso",
         "immature_granulocyte": "IG", "erythroblast": "nRBC", "blast": "blast",
         "reactive_lymphocyte": "reactLy"}
NORMAL_L2 = {"neutrophil_segmented", "neutrophil_band", "lymphocyte", "monocyte", "eosinophil", "basophil"}
ABNORMAL_L2 = {"immature_granulocyte", "erythroblast", "blast", "reactive_lymphocyte"}
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
BLAST_IDX = CLASS_TO_IDX["blast"]; IG_IDX = CLASS_TO_IDX["immature_granulocyte"]
REACT_IDX = CLASS_TO_IDX["reactive_lymphocyte"]; LYMPH_IDX = CLASS_TO_IDX["lymphocyte"]
SEG_IDX = CLASS_TO_IDX["neutrophil_segmented"]; BAND_IDX = CLASS_TO_IDX["neutrophil_band"]
ABNORMAL_IDXS = [CLASS_TO_IDX[c] for c in CLASS_NAMES if c in ABNORMAL_L2]
NORMAL_IDXS = [CLASS_TO_IDX[c] for c in CLASS_NAMES if c in NORMAL_L2]
NEUT_UNSPLIT = "neutrophil_unsplit"   # Raabin neutrophils: seg OR band counts as right

# Baselines (exact numbers from the completed Phase 2 / 2b kernels)
BASE_P2 = {
    "internal": dict(level2_accuracy_argmax=0.9482722069111723, level2_macro_f1_argmax=0.9392632363941947,
                     blast_sensitivity_argmax=0.9787234042553191, blast_sensitivity_threshold=0.9914893617021276,
                     level1_abnormal_sensitivity_argmax=0.9689387402933564, level1_fpr_on_normal_argmax=0.012366498032602586,
                     level1_abnormal_sensitivity_threshold=0.9810181190681622, level1_fpr_on_normal_threshold=0.019955030916245082),
    "external": dict(level2_accuracy_argmax=0.6037735849056604, level2_macro_f1_argmax=0.568929617362453,
                     blast_sensitivity_argmax=0.5, blast_precision_argmax=1.0,
                     blast_sensitivity_threshold=0.6395348837209303, blast_precision_threshold=0.9482758620689655,
                     level1_abnormal_sensitivity_argmax=0.9708029197080292, level1_fpr_on_normal_argmax=0.20722743977133523,
                     level1_abnormal_sensitivity_threshold=0.9854014598540146, level1_fpr_on_normal_threshold=0.2574520212331564),
}
BASE_P2B = {
    "internal": dict(level2_accuracy_argmax=0.944244223023108, level2_macro_f1_argmax=0.9353119479719696,
                     blast_sensitivity_argmax=0.9148936170212766, blast_sensitivity_threshold=0.9829787234042553,
                     level1_abnormal_sensitivity_argmax=0.9577221742881795, level1_fpr_on_normal_argmax=0.015458122540753232,
                     level1_abnormal_sensitivity_threshold=0.9775668679896462, level1_fpr_on_normal_threshold=0.020517144463181564),
    "external": dict(level2_accuracy_argmax=0.749553128103277, level2_macro_f1_argmax=0.5357002193194527,
                     blast_sensitivity_argmax=0.05813953488372093, blast_precision_argmax=0.8333333333333334,
                     blast_sensitivity_threshold=0.3023255813953488, blast_precision_threshold=0.9629629629629629,
                     level1_abnormal_sensitivity_argmax=0.9562043795620438, level1_fpr_on_normal_argmax=0.10861576153532054,
                     level1_abnormal_sensitivity_threshold=0.9781021897810219, level1_fpr_on_normal_threshold=0.13005308289097592,
                     blast_or_ig_argmax_sensitivity=79 / 86),
}


def level1_from_l2(l2):
    if l2 == NEUT_UNSPLIT:
        return "NORMAL"
    return "NORMAL" if l2 in NORMAL_L2 else "ABNORMAL"


def assert_clean(frame, name):
    """Guard rail: no KU-Optofil and no KeremTT/hemato in anything we fit on."""
    if frame is None or len(frame) == 0:
        return
    s = (frame["source"].astype(str) + " " + frame["path"].astype(str)).str.lower()
    bad = s.str.contains("optofil|ku_optofil|ku-optofil|keremtt|/hemato|wbcbench")
    if int(bad.sum()):
        raise RuntimeError(f"Sealed-data leak into {name}: {int(bad.sum())} rows")
    print(f"Seal check passed for {name} ({len(frame):,} rows)")


def download(url, dest, tries=4, min_bytes=1000):
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest
    last = None
    for i in range(1, tries + 1):
        try:
            t = time.time()
            print(f"Downloading {url} -> {dest} (try {i})", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 cellscopic"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f, length=8 << 20)
            print(f"  {dest.stat().st_size/1e6:,.0f} MB in {time.time()-t:.0f}s", flush=True)
            return dest
        except Exception as e:
            last = e; print("  failed:", e); time.sleep(5 * i)
    raise RuntimeError(f"Download failed {url}: {last}")


def zenodo_files(record_id):
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{record_id}", timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    files = {f["key"]: dict(size=f.get("size"), url=(f.get("links") or {}).get("self")) for f in data.get("files", [])}
    return data, files


def find_dirs(root, name):
    out = []
    for dp, dns, fns in os.walk(root):
        if os.path.basename(dp) == name:
            out.append(Path(dp))
    return out

print("Mounted inputs:")
for p in sorted(INPUT_ROOT.glob("*/*")) + sorted(INPUT_ROOT.glob("*/*/*")):
    if p.is_dir():
        print("  ", p)
# %% Cell 2 - backbone: DinoBloom-B (built first so a load failure shows up in minute 1)
# DinoBloom is DINOv2 retrained on blood/marrow cells. Think of it as a
# reader who has already looked at a lot of smears from many labs; we
# teach it our 9 answers on top.
DINOBLOOM_REPO = "MarrLab/DinoBloom"   # Apache-2.0 (verified on the model card + LICENSE)
DINOBLOOM_FILE = {"dinobloom_s": "pytorch_model_s.bin", "dinobloom_b": "pytorch_model_b.bin"}
DINOBLOOM_TIMM = {"dinobloom_s": "vit_small_patch14_dinov2", "dinobloom_b": "vit_base_patch14_dinov2"}


def hf_download(repo, filename):
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=repo, filename=filename)
    except Exception as e:
        print("hf_hub_download failed, trying direct URL:", e)
        return str(download(f"https://huggingface.co/{repo}/resolve/main/{filename}", TMP / filename, min_bytes=10_000_000))


class CellNet(nn.Module):
    """Backbone + head on [CLS, mean(patch tokens)] for ViTs, pooled features for CNNs."""
    def __init__(self, kind, backbone, feat_dim, n_classes):
        super().__init__()
        self.kind, self.backbone = kind, backbone
        in_dim = feat_dim * 2 if kind == "vit" else feat_dim
        self.head = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(0.1), nn.Linear(in_dim, n_classes))

    def features(self, x):
        f = self.backbone.forward_features(x)
        if self.kind == "vit":
            npre = getattr(self.backbone, "num_prefix_tokens", 1)
            return torch.cat([f[:, 0], f[:, npre:].mean(1)], dim=1)
        return self.backbone.forward_head(f, pre_logits=True)

    def forward(self, x):
        return self.head(self.features(x))


def build_dinobloom(name):
    bb = timm.create_model(DINOBLOOM_TIMM[name], pretrained=False, img_size=IMG_SIZE, num_classes=0)
    ckpt_path = hf_download(DINOBLOOM_REPO, DINOBLOOM_FILE[name])
    sd = torch.load(ckpt_path, map_location="cpu")
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}
    sd.pop("mask_token", None)
    tgt = bb.state_dict()
    if "pos_embed" in sd and sd["pos_embed"].shape != tgt["pos_embed"].shape:
        print("pos_embed shape", tuple(sd["pos_embed"].shape), "-> resampling to", tuple(tgt["pos_embed"].shape))
        from timm.layers import resample_abs_pos_embed
        gs = int(math.sqrt(tgt["pos_embed"].shape[1] - 1))
        sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], new_size=(gs, gs), num_prefix_tokens=1)
    missing, unexpected = bb.load_state_dict(sd, strict=False)
    print(f"DinoBloom load: missing={len(missing)} {missing[:6]} unexpected={len(unexpected)} {unexpected[:6]}")
    if len(missing) > 0 or len(unexpected) > 0:
        raise RuntimeError("DinoBloom checkpoint did not map cleanly onto timm ViT")
    return CellNet("vit", bb, bb.num_features, len(CLASS_NAMES))


def build_convnext():
    bb = timm.create_model("convnext_tiny", pretrained=True, num_classes=0)
    return CellNet("cnn", bb, bb.num_features, len(CLASS_NAMES))


try:
    model = build_dinobloom(BACKBONE)
    MODEL_KIND = "vit"
except Exception as e:
    traceback.print_exc()
    print(f"\n*** DinoBloom failed ({e}); FALLING BACK to convnext_tiny (ImageNet) ***\n")
    BACKBONE = "convnext_tiny"; MODEL_KIND = "cnn"
    model = build_convnext()
model = model.to(DEVICE)
print(f"Backbone {BACKBONE}: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params")
with torch.no_grad():
    _o = model(torch.zeros(2, 3, IMG_SIZE, IMG_SIZE, device=DEVICE))
print("Smoke forward OK:", tuple(_o.shape))
# %% Cell 3 - sources and label maps (documented in label_map.csv)
# Every source is mapped onto the same 9 answers. Cells that do not fit
# (smudge, variant lymphs, plasma cells, platelets, artifacts, APL
# abnormal promyelocytes) are held aside, never forced into a class.
LABEL_MAP_ROWS = []


def note_map(source, original, mapped, why=""):
    LABEL_MAP_ROWS.append(dict(source=source, original_label=original, mapped_to=mapped, note=why))


def relocate_path(stored, roots):
    p = Path(stored)
    if p.exists():
        return str(p)
    parts = p.parts
    tails = [Path(*parts[i:]) for i, part in enumerate(parts)
             if part in {"Matek-19 Dataset", "PBC_dataset_normal_DIB", "datasets"}]
    tails += [Path(*parts[-3:]), Path(*parts[-4:])] if len(parts) >= 4 else []
    for root in roots:
        for tail in tails:
            g = Path(root) / tail
            if g.exists():
                return str(g)
    return None


ROWS = []   # dicts: path, source, patient_id, level2, detail, split


# ---- 3a. LMU + PBC frozen Phase 2 splits (patient-level for LMU) ----
splits_hits = list(INPUT_ROOT.rglob("splits.csv"))
print("splits.csv hits:", splits_hits)
if not splits_hits:
    raise FileNotFoundError("Attach the Phase 1 step 2 kernel output (splits.csv) as a Kaggle input.")
sp = pd.read_csv(splits_hits[0])
if sum(Path(x).exists() for x in sp["path"].head(30)) < 30:
    roots = [d for d in INPUT_ROOT.rglob("*") if d.is_dir() and d.name in
             {"matek-19-dataset", "microscopic-peripheral-blood-cell-images"}] or [INPUT_ROOT]
    sp["path"] = [relocate_path(x, roots) or x for x in sp["path"]]
sp = sp[sp["hold_aside"].fillna("").astype(str) == ""]
sp = sp[sp["level2"].isin(CLASS_NAMES)]
sp = sp[[Path(x).exists() for x in sp["path"]]]
for r in sp.itertuples():
    ROWS.append(dict(path=r.path, source=r.source, patient_id=str(r.patient_id), level2=r.level2,
                     detail=str(r.detail), split={"train": "train", "val": "val_in", "test": "test_internal"}[r.split]))
print("LMU/PBC rows:", Counter((r["source"], r["split"]) for r in ROWS))
note_map("AML_LMU/PBC", "(Phase 1 map)", "unchanged", "frozen Phase 2 splits; LMU split by patient, PBC by image")


# ---- 3b. Raabin-WBC (normals; Test-B = smartphone/microscope shift, normal FPR tray) ----
RAABIN_MAP = {"neutrophil": NEUT_UNSPLIT, "lymphocyte": "lymphocyte", "eosinophil": "eosinophil",
              "monocyte": "monocyte", "basophil": "basophil"}
raabin_roots = [d for d in INPUT_ROOT.glob("*/*/*") if "raabin" in str(d).lower()] + \
               [d for d in INPUT_ROOT.glob("*/*") if "raabin" in str(d).lower()]
n_r = 0
seen = set()
for root in raabin_roots:
    for p in root.rglob("*"):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"} or p.name.startswith(".") or str(p) in seen:
            continue
        folder = p.parent.name.lower().rstrip("s")
        if folder not in RAABIN_MAP:
            continue
        j = "/".join(x.lower() for x in p.parts)
        if "testb" in j or "test-b" in j or "test_b" in j:
            split = "shift_normal"
        elif "testa" in j or "test-a" in j or "test_a" in j or "train" in j:
            split = "train"
        else:
            continue
        seen.add(str(p))
        ROWS.append(dict(path=str(p), source="Raabin", patient_id="", level2=RAABIN_MAP[folder],
                         detail=f"raabin {folder}", split=split)); n_r += 1
    if n_r:
        break
print("Raabin rows:", n_r)
if n_r == 0:
    raise FileNotFoundError("Raabin-WBC not mounted (raabindata/raabin-wbc).")
for k, v in RAABIN_MAP.items():
    note_map("Raabin", k, v, "Train+TestA -> train; TestB -> normal-FPR shift tray")


# ---- 3c. DeepAPL (Johns Hopkins; patient-level split; APL promyelocytes held aside) ----
APL_MAP = {
    "Segmented neutrophils": "neutrophil_segmented", "Band neutrophils": "neutrophil_band",
    "Lymphocyte": "lymphocyte", "Monocyte": "monocyte", "Eosinophils": "eosinophil", "Basophil": "basophil",
    "Myelocyte": "immature_granulocyte", "Metamyelocyte": "immature_granulocyte",
    "Promyelocyte": "immature_granulocyte",          # non-APL patients only (APL -> held aside)
    "Erythroblast": "erythroblast", "Blast, no lineage spec": "blast",   # non-APL patients only
    "Lymphocyte, variant": "reactive_lymphocyte",     # NEW in 2d (CC0; CellaVision-verified label)
}
APL_EXCLUDE = ["Smudge cells", "Promonocyte", "Giant thrombocyte", "Plasma cells",
               "Arifact", "Unidentified", "Thrombocyte aggregation", "Young Unidentified", "Prolymphocyte"]
for k, v in APL_MAP.items():
    note_map("DeepAPL", k, v, "AML (non-APL) patients" if k in ("Promyelocyte", "Blast, no lineage spec") else "")
note_map("DeepAPL", "Promyelocyte / Blast in APL patients", "HELD ASIDE: abnormal_promyelocyte_candidate",
         "APL abnormal promyelocytes must not be taught as IG or blast; scored separately")
for k in APL_EXCLUDE:
    note_map("DeepAPL", k, "excluded", "outside the 10 classes")

apl_root = None
for d in INPUT_ROOT.rglob("Patient_00"):
    if d.is_dir() and (d / "Signed slides").exists():
        apl_root = d.parent; break
if apl_root is None:
    print("DeepAPL not mounted; downloading from Figshare (CC0)...")
    z = download(FIGSHARE_APL_ZIP, TMP / "apl.zip", min_bytes=100_000_000)
    with zipfile.ZipFile(z) as zz:
        zz.extractall(TMP / "apl")
    apl_root = next(d.parent for d in (TMP / "apl").rglob("Patient_00") if d.is_dir())
print("DeepAPL root:", apl_root)
apl_meta = pd.read_csv(download(FIGSHARE_APL_META, TMP / "apl_meta.csv"))
print(apl_meta["Diagnosis"].value_counts().to_dict(), apl_meta["Cohort"].value_counts().to_dict())
apl_dx = dict(zip(apl_meta["Patient_ID"], apl_meta["Diagnosis"]))
apl_cohort = dict(zip(apl_meta["Patient_ID"], apl_meta["Cohort"]))
rng = random.Random(SEED)
disc = sorted([p for p, c in apl_cohort.items() if c == "Discovery"])
val_pts = set()
for dx in ("AML", "APL"):
    pts = [p for p in disc if apl_dx[p] == dx]; rng.shuffle(pts)
    val_pts |= set(pts[:max(1, round(0.18 * len(pts)))])
HELD_ROWS = []
n_a = Counter()
for pdir in sorted(apl_root.glob("Patient_*")):
    pid = pdir.name
    if pid not in apl_dx:
        continue
    split = "test_internal" if apl_cohort[pid] == "Validation" else ("val_in" if pid in val_pts else "train")
    for cdir in (pdir / "Signed slides").glob("*"):
        cname = cdir.name
        for f in cdir.glob("*.jpg"):
            if apl_dx[pid] == "APL" and cname in ("Promyelocyte", "Blast, no lineage spec"):
                HELD_ROWS.append(dict(path=str(f), source="DeepAPL", patient_id=pid, detail=cname,
                                      held="APL abnormal promyelocyte candidate"))
                continue
            if cname not in APL_MAP:
                continue
            ROWS.append(dict(path=str(f), source="DeepAPL", patient_id=pid, level2=APL_MAP[cname],
                             detail=f"{apl_dx[pid]} {cname}", split=split))
            n_a[(split, APL_MAP[cname])] += 1
print("DeepAPL rows:", sum(n_a.values()), " held aside (APL promyelo/blast):", len(HELD_ROWS))
print("DeepAPL blasts by split:", {k[0]: v for k, v in n_a.items() if k[1] == "blast"})
# ---- 3d. Multi-focus WBC (Asan Medical Center; Noul miLab; slide-level split) ----
MF_MAP = {"seg_neutrophil": "neutrophil_segmented", "band_neutrophil": "neutrophil_band",
          "lymphocyte": "lymphocyte", "monocyte": "monocyte", "eosinophil": "eosinophil",
          "basophil": "basophil", "myelocyte": "immature_granulocyte", "metamyelocyte": "immature_granulocyte",
          "promyelocyte": "immature_granulocyte", "n_rbc": "erythroblast", "blast": "blast",
          "abnormal_lymphocyte": "reactive_lymphocyte"}
for k, v in MF_MAP.items():
    note_map("MultiFocus", k, v, "NOT trained on (2d): leave-one-source-out selection/threshold tray"
             + ("; 'abnormal lymphocyte' used as reactive proxy (may include some neoplastic lymphs)" if k == "abnormal_lymphocyte" else ""))
note_map("MultiFocus", "immature_wbc", "excluded", "ambiguous bucket (paper: confused with blasts); not forced into IG")
for k in ["smudge", "agg_plt", "g_plt", "artifact", "unk_wbc"]:
    note_map("MultiFocus", k, "excluded", "outside the 10 classes")
note_map("MultiFocus", "z-stack", "best-focus plane", "plane with max Laplacian variance of 10")

mf_zip = download(FIGSHARE_MF_FILE, TMP / "multifocus.zip", min_bytes=1_000_000_000)
MF_DIR = TMP / "mf"
if not (MF_DIR / "multi-focus-wbc-dataset" / "labels.csv").exists():
    t = time.time()
    with zipfile.ZipFile(mf_zip) as zz:
        members = [m for m in zz.namelist() if m.startswith("multi-focus-wbc-dataset/")
                   and "/validation/" not in m and "__MACOSX" not in m]
        zz.extractall(MF_DIR, members=members)
    print(f"Multi-focus unzipped {len(members):,} files in {time.time()-t:.0f}s")
mf_root = MF_DIR / "multi-focus-wbc-dataset"
mf_lab = pd.read_csv(mf_root / "labels.csv").merge(pd.read_csv(mf_root / "slide_number.csv"), on="img_num")
mf_lab = mf_lab[mf_lab["label"].isin(MF_MAP)].copy()
mf_lab["level2"] = mf_lab["label"].map(MF_MAP)
# 2d: the WHOLE source is the selection tray (no MultiFocus cell is trained on)
mf_lab["split"] = "shift"
# cap BEFORE focus search (saves time)
def cap_frame(frame, by, cap, seed=SEED):
    return (frame.groupby(by, group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), cap), random_state=seed)))
mf_sel = pd.concat([g.sample(n=min(len(g), SHIFT_CAP.get(k, 800)), random_state=SEED)
                    for k, g in mf_lab.groupby("level2")])


def best_focus_plane(img_num):
    best, best_v = None, -1
    for z in range(10):
        p = mf_root / f"{img_num}_{z}.jpg"
        if not p.exists():
            continue
        a = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if a is None:
            continue
        h, w = a.shape
        v = cv2.Laplacian(a[h//4:3*h//4, w//4:3*w//4], cv2.CV_64F).var()
        if v > best_v:
            best, best_v = str(p), v
    return best

t = time.time()
with ProcessPoolExecutor(NUM_WORKERS) as ex:
    mf_sel["path"] = list(ex.map(best_focus_plane, mf_sel["img_num"].tolist(), chunksize=64))
mf_sel = mf_sel[mf_sel["path"].notna()]
print(f"Multi-focus focus search: {len(mf_sel):,} cells in {time.time()-t:.0f}s")
for r in mf_sel.itertuples():
    ROWS.append(dict(path=r.path, source="MultiFocus", patient_id=f"slide{r.slide_num}", level2=r.level2,
                     detail=f"mf {r.label}", split=r.split))
print("MultiFocus by split x class:\n", pd.crosstab(mf_sel["level2"], mf_sel["split"]))


# ---- 3e. MLL23 subset (Munich Leukemia Lab; no patient IDs -> image-level split) ----
MLL_MAP = {"myeloblast": "blast", "promyelocyte": "immature_granulocyte", "myelocyte": "immature_granulocyte",
           "metamyelocyte": "immature_granulocyte", "normoblast": "erythroblast",
           "neutrophil_band": "neutrophil_band", "neutrophil_segmented": "neutrophil_segmented",
           "lymphocyte": "lymphocyte", "monocyte": "monocyte", "eosinophil": "eosinophil", "basophil": "basophil",
           "lymphocyte_reactive": "reactive_lymphocyte"}
for k, v in MLL_MAP.items():
    note_map("MLL23", k, v, "image-level split (no patient IDs published)")
note_map("MLL23", "promyelocyte_atypical", "HELD ASIDE: abnormal_promyelocyte_candidate", "APL-type; scored separately")
for k in ["hairy_cell", "plasma_cell", "smudge_cell", "lymphocyte_large_granular",
          "lymphocyte_neoplastic"]:
    note_map("MLL23", k, "excluded", "Phase 3 classes")
MLL_PER_CLASS = {k: 2200 for k in MLL_MAP}
MLL_PER_CLASS["myeloblast"] = 3000 + 1100   # 3000 train cap + val/test
MLL_PER_CLASS["neutrophil_segmented"] = 1800
MLL_PER_CLASS["lymphocyte"] = 2000
_, mll_files = zenodo_files(ZENODO_MLL23)
MLL_DIR = TMP / "mll23"
mll_rows = []
for cls in list(MLL_MAP) + ["promyelocyte_atypical"]:
    key = f"{cls}.zip"
    if key not in mll_files:
        print("MLL23 missing", key); continue
    zp = download(mll_files[key]["url"], TMP / f"mll23_{key}", min_bytes=1_000_000)
    with zipfile.ZipFile(zp) as zz:
        names = [n for n in zz.namelist() if n.lower().endswith((".tif", ".tiff", ".png", ".jpg"))
                 and "__MACOSX" not in n]
        random.Random(SEED).shuffle(names)
        names = names[:(600 if cls == "promyelocyte_atypical" else MLL_PER_CLASS[cls])]
        zz.extractall(MLL_DIR / cls, members=names)
    os.remove(zp)
    for n in names:
        mll_rows.append(dict(path=str(MLL_DIR / cls / n), cls=cls))
    print(f"  MLL23 {cls}: kept {len(names)}", flush=True)
mll = pd.DataFrame(mll_rows)
held_mll = mll[mll.cls == "promyelocyte_atypical"]
for r in held_mll.itertuples():
    HELD_ROWS.append(dict(path=r.path, source="MLL23", patient_id="", detail="promyelocyte_atypical",
                          held="MLL23 atypical promyelocyte"))
mll = mll[mll.cls != "promyelocyte_atypical"].copy()
mll["level2"] = mll["cls"].map(MLL_MAP)
rng = np.random.RandomState(SEED)
u = rng.rand(len(mll))
mll["split"] = np.where(u < 0.15, "test_internal", np.where(u < 0.27, "val_in", "train"))
for r in mll.itertuples():
    ROWS.append(dict(path=r.path, source="MLL23", patient_id="", level2=r.level2,
                     detail=f"mll23 {r.cls}", split=r.split))
print("MLL23 by split x class:\n", pd.crosstab(mll["level2"], mll["split"]))


# ---- 3f. Bodzas (Ostrava; Olympus BX51 + Basler; MGG; CC0) = TRAINING source in 2d ----
# No patient IDs are published -> image-level split (optimistic internal numbers; documented).
BOD_MAP = {"Neutrophile_Segment": "neutrophil_segmented", "Neutrophile_Band": "neutrophil_band",
           "Lymphocyte": "lymphocyte", "Monocyte": "monocyte", "Eosinophile": "eosinophil",
           "Basophile": "basophil", "Normoblast": "erythroblast", "Myeloblast": "blast", "Lymphoblast": "blast"}
for k, v in BOD_MAP.items():
    note_map("Bodzas", k, v, "TRAINED ON in 2d (image-level split; no patient IDs)")
BOD_N = {"Lymphoblast": 2557, "Myeloblast": 1000, "Normoblast": 510, "Neutrophile_Segment": 1200,
         "Lymphocyte": 1500, "Monocyte": 1000, "Eosinophile": 800, "Basophile": 800, "Neutrophile_Band": 99}
bod = []
bod_roots = [d for d in list(INPUT_ROOT.glob("*/*/*")) + list(INPUT_ROOT.glob("*/*")) + list(INPUT_ROOT.glob("*")) if d.name == "wbc-dataset-1"]
print("Bodzas roots:", bod_roots)
bod_dirs = {}
for r0 in bod_roots[:1]:
    for d in r0.glob("*/Labelled/*"):
        bod_dirs[d.name] = d
print("Bodzas class dirs:", sorted(bod_dirs))
for k, v in BOD_MAP.items():
    if k not in bod_dirs:
        print("Bodzas folder missing:", k); continue
    fs = sorted(bod_dirs[k].glob("*.bmp"))
    random.Random(SEED).shuffle(fs)
    fs = fs[:BOD_N.get(k, 1500)]
    u = np.random.RandomState(SEED + 7).rand(len(fs))
    for f, uu in zip(fs, u):
        split = "test_internal" if uu < 0.15 else ("val_in" if uu < 0.27 else "train")
        bod.append(dict(path=str(f), source="Bodzas", patient_id="", level2=v, detail=f"bodzas {k}", split=split))
print("Bodzas rows:", Counter((r["level2"], r["split"]) for r in bod))
if len(bod) < 500:
    raise FileNotFoundError("Bodzas not mounted (prabhashkumarjha/wbc-dataset-1).")
ROWS.extend(bod)

# ---- 3f2. BCDD-SUST (Sylhet, Bangladesh; dengue NS1+/- films; 100x oil; CC BY 4.0) ----
# Field images 2560x1920 with YOLO boxes. Official splits are image-level (all 50 slides
# appear in all three), so we re-split BY SLIDE (slide id = SM_<id> in the file name).
BCDD_CLS = {0: "neutrophil_band", 2: "monocyte", 3: "lymphocyte", 5: "reactive_lymphocyte", 6: "neutrophil_segmented"}
BCDD_NAMES = {0: "Band_Neutrophil", 2: "Monocyte", 3: "Normal_Lymphocyte", 5: "Reactive_Lymphocyte", 6: "Segmented_Neutrophil"}
for k, v in BCDD_CLS.items():
    note_map("BCDD-SUST", BCDD_NAMES[k], v, "box crop x1.3; slide-level split; boxes touching the field edge dropped")
for k in ("Giant_Platelet", "Platelet"):
    note_map("BCDD-SUST", k, "excluded", "platelets (Phase 4)")
BCDD_CAP = {"neutrophil_band": 1500, "neutrophil_segmented": 800, "monocyte": 600, "lymphocyte": 1400, "reactive_lymphocyte": 1000}
try:
    bz = download(FIGSHARE_BCDD_ZIP, TMP / "bcdd.zip", min_bytes=1_000_000_000)
    BC_DIR = TMP / "bcdd_crops"; BC_DIR.mkdir(exist_ok=True)
    bc_rows = []
    with zipfile.ZipFile(bz) as zz:
        labs = [n for n in zz.namelist() if "/labels/" in n and n.endswith(".txt")]
        boxes = []
        for n in labs:
            for j, line in enumerate(zz.read(n).decode().split("\n")):
                pr = line.split()
                if len(pr) != 5 or int(pr[0]) not in BCDD_CLS:
                    continue
                c, xc, yc, w, h = int(pr[0]), *map(float, pr[1:])
                if xc - w / 2 < 0.003 or yc - h / 2 < 0.003 or xc + w / 2 > 0.997 or yc + h / 2 > 0.997:
                    continue
                img = n.replace("/labels/", "/images/")[:-4]
                slide = re.search(r"SM_(\d+)_", n).group(1) if re.search(r"SM_(\d+)_", n) else "unk"
                boxes.append(dict(lab=n, img=img, j=j, c=c, xc=xc, yc=yc, w=w, h=h, slide=slide))
        bx = pd.DataFrame(boxes)
        bx["level2"] = bx["c"].map(BCDD_CLS)
        sl = sorted(bx.slide.unique()); rr = random.Random(SEED + 3); rr.shuffle(sl)
        n_te, n_va = round(0.18 * len(sl)), round(0.14 * len(sl))
        smap = {x: ("test_internal" if i < n_te else "val_in" if i < n_te + n_va else "train") for i, x in enumerate(sl)}
        bx["split"] = bx.slide.map(smap)
        bx = pd.concat([g.sample(n=min(len(g), BCDD_CAP[k] if sp_ == "train" else 400), random_state=SEED)
                        for (k, sp_), g in bx.groupby(["level2", "split"])])
        img_names = {m.rsplit(".", 1)[0]: m for m in zz.namelist() if "/images/" in m}
        for img, g in bx.groupby("img"):
            if img not in img_names:
                continue
            with Image.open(io.BytesIO(zz.read(img_names[img]))) as im:
                im = im.convert("RGB"); W, H = im.size
                for r in g.itertuples():
                    side = 1.3 * max(r.w * W, r.h * H)
                    x0, y0 = int(r.xc * W - side / 2), int(r.yc * H - side / 2)
                    cr = im.crop((x0, y0, x0 + int(side), y0 + int(side)))
                    out = BC_DIR / f"{Path(img).name}_{r.j}.jpg"; cr.save(out, "JPEG", quality=95)
                    bc_rows.append(dict(path=str(out), source="BCDD-SUST", patient_id=f"slide{r.slide}",
                                        level2=r.level2, detail=f"bcdd {BCDD_NAMES[r.c]}", split=r.split))
    os.remove(bz)
    ROWS.extend(bc_rows)
    print("BCDD-SUST crops:", pd.crosstab(pd.DataFrame(bc_rows).level2, pd.DataFrame(bc_rows).split))
except Exception:
    traceback.print_exc(); print("*** BCDD-SUST failed; continuing without it (reactive class then = DeepAPL + MLL23) ***")

# ---- 3g. assemble + caps ----
df = pd.DataFrame(ROWS)
df["y"] = df["level2"].map(lambda l: -1 if l == NEUT_UNSPLIT else CLASS_TO_IDX[l]).astype(int)
df["level1"] = df["level2"].map(level1_from_l2)
tr = df[df.split == "train"]
tr = pd.concat([cap_frame(tr[tr.source == s], "level2", CAP_PER_SOURCE_CLASS) for s in tr.source.unique()])
df = pd.concat([tr, df[df.split != "train"]], ignore_index=True)
for name in ["train", "val_in", "shift", "shift_normal", "test_internal"]:
    assert_clean(df[df.split == name], name)
held_df = pd.DataFrame(HELD_ROWS)
pd.DataFrame(LABEL_MAP_ROWS).to_csv(OUT / "label_map.csv", index=False)
counts = pd.crosstab([df["source"], df["level2"]], df["split"])
counts.to_csv(OUT / "data_counts.csv")
print(counts)
print("Blasts in train per source:", df[(df.split == "train") & (df.level2 == "blast")].source.value_counts().to_dict())
print(f"Data assembled at {(time.time()-T0)/60:.1f} min")
# %% Cell 4 - cell-centred crops (cached) + train-only stain reference
def open_rgb(path):
    with Image.open(path) as im:
        im = im.convert("RGB")
    if max(im.size) > 700:                      # Bodzas 1200x1200 BMPs: shrink first (speed)
        im.thumbnail((600, 600), Image.Resampling.BILINEAR)
    return im


def locate_cell(arr):
    r, g, b = [arr[..., i].astype(np.float32) for i in range(3)]
    score = (255.0 - g) + 0.5 * np.clip((r + b) / 2.0 - g, 0, None)
    score = cv2.GaussianBlur(score, (0, 0), 2)
    u8 = cv2.normalize(score, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, th = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    H, W = u8.shape
    best, best_key = None, None
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 0.008 * H * W:
            continue
        (x, y), rad = cv2.minEnclosingCircle(c)
        dist = ((x - W / 2) ** 2 + (y - H / 2) ** 2) ** 0.5
        key = (dist < 0.40 * min(H, W), area, -dist)
        if best_key is None or key > best_key:
            best_key, best = key, (float(x), float(y), float(max(rad, 8.0)))
    return best


def cell_centered_crop(pil, out=CACHE_SIZE, margin=1.35):
    arr = np.array(pil.convert("RGB"))
    H, W = arr.shape[:2]
    loc = locate_cell(arr)
    if loc is None:
        side = int(min(H, W) * 0.92); x0 = (W - side) // 2; y0 = (H - side) // 2
        crop = arr[y0:y0 + side, x0:x0 + side]
    else:
        cx, cy, rad = loc
        side = int(max(2 * rad * margin, 32))
        x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
        x1, y1 = x0 + side, y0 + side
        pl, pt, pr, pb = max(0, -x0), max(0, -y0), max(0, x1 - W), max(0, y1 - H)
        if pl or pt or pr or pb:
            ap = cv2.copyMakeBorder(arr, pt, pb, pl, pr, cv2.BORDER_REFLECT)
            crop = ap[y0 + pt:y0 + pt + side, x0 + pl:x0 + pl + side]
        else:
            crop = arr[y0:y1, x0:x1]
    return Image.fromarray(crop).resize((out, out), Image.Resampling.BILINEAR)


def cache_path(path):
    return CACHE_DIR / f"{hashlib.md5(path.encode('utf-8')).hexdigest()}.jpg"


def cache_one(path):
    cp = cache_path(path)
    if cp.exists():
        return True
    try:
        cell_centered_crop(open_rgb(path)).save(cp, "JPEG", quality=92)
        return True
    except Exception:
        return False


def cache_many(paths, label):
    t = time.time()
    with ProcessPoolExecutor(NUM_WORKERS) as ex:
        ok = list(ex.map(cache_one, paths, chunksize=32))
    print(f"Cached {label}: {sum(ok):,}/{len(ok):,} in {(time.time()-t)/60:.1f} min", flush=True)
    return np.array(ok, dtype=bool)


def get_crop(path):
    with Image.open(cache_path(path)) as im:
        return im.convert("RGB")


ok = cache_many(df["path"].tolist(), "all non-KU rows")
bad = df[~ok]
if len(bad):
    print("Unreadable images dropped (e.g. DeepAPL issue #31 corrupt JPGs):", bad.source.value_counts().to_dict())
    bad[["path", "source", "level2"]].to_csv(OUT / "dropped_unreadable.csv", index=False)
df = df[ok].reset_index(drop=True)
if len(held_df):
    hok = cache_many(held_df["path"].tolist(), "held-aside promyelocytes")
    held_df = held_df[hok].reset_index(drop=True)


def lab_stats(pil):
    lab = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
    return lab.mean(0), lab.std(0) + 1e-6


def reinhard(pil, mu_ref, sd_ref):
    lab = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2LAB).astype(np.float32)
    mu, sd = lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0) + 1e-6
    lab = np.clip((lab - mu) / sd * sd_ref + mu_ref, 0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


train_df = df[df.split == "train"].reset_index(drop=True)
# stain reference: equal sample from every TRAINING source (no KU, no WBCBench, no Multi-focus, no Raabin Test-B)
mus, sds, style_bag = [], [], []
for s in sorted(train_df.source.unique()):
    for p in train_df[train_df.source == s].sample(n=min(80, (train_df.source == s).sum()), random_state=SEED)["path"]:
        mu, sd = lab_stats(get_crop(p)); mus.append(mu); sds.append(sd); style_bag.append((mu, sd))
MU_REF, SD_REF = np.mean(mus, 0), np.mean(sds, 0)
np.savez(OUT / "train_stain_reference.npz", mu=MU_REF, sd=SD_REF, n=len(mus),
         note="Fit on training sources only (LMU, PBC, Raabin train, DeepAPL, MLL23, Bodzas, BCDD-SUST train splits).")
print("Stain reference LAB mean", MU_REF.round(1), "std", SD_REF.round(1), "from", len(mus), "crops")

RGB_FROM_HED = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]], dtype=np.float32)
HED_FROM_RGB = np.linalg.inv(RGB_FROM_HED)


def hed_jitter(pil, sigma=0.06, scale=0.25):
    rgb = np.clip(np.array(pil).astype(np.float32) / 255.0, 1e-6, 1.0)
    hed = (-np.log(rgb)) @ HED_FROM_RGB.T
    s = 1.0 + np.random.uniform(-scale, scale, (1, 1, 3)).astype(np.float32)
    t = np.random.uniform(-sigma, sigma, (1, 1, 3)).astype(np.float32)
    od = np.clip((hed * s + t) @ RGB_FROM_HED.T, 0, None)
    return Image.fromarray((np.clip(np.exp(-od), 0, 1) * 255).astype(np.uint8))


def train_visual_aug(pil):
    r = random.random()
    if r < 0.40:
        pil = reinhard(pil, MU_REF, SD_REF)
    elif r < 0.85:                      # restain toward ANOTHER source's style (cross-source mixing)
        mu, sd = random.choice(style_bag); a = random.uniform(0.5, 1.0)
        pil = reinhard(pil, (1 - a) * MU_REF + a * mu, (1 - a) * SD_REF + a * sd)
    if random.random() < 0.7:
        pil = hed_jitter(pil)
    if random.random() < 0.8:
        pil = transforms.ColorJitter(0.25, 0.25, 0.25, 0.04)(pil)
    if random.random() < 0.08:
        pil = ImageOps.grayscale(pil).convert("RGB")
    if random.random() < 0.25:
        pil = pil.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.4, 1.6)))
    if random.random() < 0.25:
        buf = io.BytesIO(); pil.save(buf, format="JPEG", quality=random.randint(40, 90)); buf.seek(0)
        pil = Image.open(buf).convert("RGB")
    return pil


NORM = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
geom_train = transforms.Compose([transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0), ratio=(0.85, 1.18)),
                                 transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                                 transforms.RandomRotation(180), transforms.ToTensor(), NORM])
geom_eval = transforms.Compose([transforms.Resize(IMG_SIZE), transforms.CenterCrop(IMG_SIZE), transforms.ToTensor(), NORM])


class CellDataset(Dataset):
    def __init__(self, frame, train=False):
        self.paths = frame["path"].tolist()
        self.y = [int(v) for v in frame["y"].tolist()] if "y" in frame.columns else [0] * len(frame)
        self.train = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = get_crop(self.paths[i])
        if self.train:
            return geom_train(train_visual_aug(img)), self.y[i]
        return geom_eval(reinhard(img, MU_REF, SD_REF)), self.y[i]


def eval_loader(frame, batch=128):
    return DataLoader(CellDataset(frame, False), batch_size=batch, shuffle=False, num_workers=NUM_WORKERS,
                      pin_memory=DEVICE.type == "cuda")


# Source-balanced sampler: each training source gets equal total weight;
# inside a source, classes get weight ~ sqrt(count) (rare classes boosted).
key = train_df["source"] + "|" + train_df["level2"]
cnt = key.value_counts()
src_tot = train_df.groupby("source")["level2"].apply(lambda s: np.sqrt(s.value_counts()).sum())
w = np.array([np.sqrt(cnt[k]) / src_tot[s] / cnt[k] for k, s in zip(key, train_df["source"])])
# then lift globally rare classes (e.g. basophil, nRBC) a bit more
cls_mass = pd.Series(w).groupby(train_df["level2"].values).sum()
lift = (cls_mass.mean() / cls_mass) ** 0.5
w = w * train_df["level2"].map(lift).values
sampler_w = torch.tensor(w / w.sum(), dtype=torch.double)
exp_mass = pd.Series(w / w.sum()).groupby([train_df["source"].values, train_df["level2"].values]).sum().unstack().fillna(0)
exp_mass.round(4).to_csv(OUT / "sampler_mass_source_x_class.csv")
print("Expected sampling mass by source:", exp_mass.sum(1).round(3).to_dict())
print("Expected sampling mass by class:", exp_mass.sum(0).round(3).to_dict())
train_loader = DataLoader(CellDataset(train_df, True), batch_size=BATCH_SIZE,
                          sampler=WeightedRandomSampler(sampler_w, SAMPLES_PER_EPOCH, replacement=True),
                          num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda", drop_last=True,
                          persistent_workers=True)
val_in_df = df[df.split == "val_in"].reset_index(drop=True)
shift_df = df[df.split == "shift"].reset_index(drop=True)              # Multi-focus (LOSO selection tray)
shift_norm_df = df[df.split == "shift_normal"].reset_index(drop=True)  # Raabin Test-B
test_df = df[df.split == "test_internal"].reset_index(drop=True)
print({k: len(v) for k, v in dict(train=train_df, val_in=val_in_df, shift=shift_df,
                                   shift_normal=shift_norm_df, test=test_df).items()})
# %% Cell 5 - training: linear probe, then full fine-tune with layer-wise LR decay
USE_AMP = DEVICE.type == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)


def autocast_ctx():
    return torch.amp.autocast("cuda", enabled=USE_AMP, dtype=torch.float16)


def cell_loss(logits, y, smoothing=0.05):
    logp = F.log_softmax(logits.float(), dim=1)
    loss = logits.new_zeros(logits.size(0), dtype=torch.float32)
    m = y >= 0
    if m.any():
        loss[m] = F.nll_loss(logp[m], y[m], reduction="none") * (1 - smoothing) - logp[m].mean(1) * smoothing
    if (~m).any():   # Raabin neutrophil: seg OR band is correct
        loss[~m] = -torch.logsumexp(logp[~m][:, [SEG_IDX, BAND_IDX]], dim=1)
    return loss.mean()


@torch.no_grad()
def collect_probs(frame, batch=128):
    model.eval()
    out = []
    for x, _ in eval_loader(frame, batch):
        with autocast_ctx():
            out.append(torch.softmax(model(x.to(DEVICE, non_blocking=True)).float(), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(CLASS_NAMES)))


def flex_correct(y, pred):
    y = np.asarray(y); pred = np.asarray(pred)
    return np.where(y == -1, np.isin(pred, [SEG_IDX, BAND_IDX]), pred == y)


def macro_f1(y, pred):
    y = np.asarray(y); pred = np.asarray(pred); m = y >= 0
    f1s = []
    for c in range(len(CLASS_NAMES)):
        tp = np.sum((pred[m] == c) & (y[m] == c)); fp = np.sum((pred[m] == c) & (y[m] != c)); fn = np.sum((pred[m] != c) & (y[m] == c))
        if tp + fn == 0:
            continue
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1s)) if f1s else float("nan")


def is_normal_y(y):
    y = np.asarray(y)
    return (y == -1) | np.isin(y, NORMAL_IDXS)


def p_abnormal(p):
    return p[:, ABNORMAL_IDXS].sum(1)


def recall_at_fpr(pos_scores, neg_scores, fpr=0.05):
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return float("nan"), float("nan")
    t = float(np.quantile(neg_scores, 1 - fpr))
    return float((pos_scores > t).mean()), t


def tray_scores(p_in, y_in, p_sh, y_sh, p_sn, y_sn):
    """Selection metrics on held-out NON-KU trays only."""
    pred_in = p_in.argmax(1)
    f1_in = macro_f1(y_in, pred_in)
    blast_in = float((pred_in[y_in == BLAST_IDX] == BLAST_IDX).mean()) if (y_in == BLAST_IDX).any() else float("nan")
    sh_bl = p_sh[y_sh == BLAST_IDX, BLAST_IDX]
    neg = np.concatenate([p_sh[is_normal_y(y_sh), BLAST_IDX], p_sn[:, BLAST_IDX]])
    r5, _ = recall_at_fpr(sh_bl, neg, 0.05)
    pred_sh = p_sh.argmax(1)
    blast_sh_arg = float((pred_sh[y_sh == BLAST_IDX] == BLAST_IDX).mean())
    norm_pred = np.concatenate([pred_sh[is_normal_y(y_sh)], p_sn.argmax(1)])
    fpr_sh = float(np.isin(norm_pred, ABNORMAL_IDXS).mean())
    react_sh = float(np.isin(pred_sh[y_sh == REACT_IDX], ABNORMAL_IDXS).mean()) if (y_sh == REACT_IDX).any() else 0.0
    blast_as_lymph_sh = float((pred_sh[y_sh == BLAST_IDX] == LYMPH_IDX).mean())
    score = 0.30 * r5 + 0.15 * blast_sh_arg + 0.20 * f1_in + 0.25 * (1 - fpr_sh) + 0.10 * react_sh
    if blast_in == blast_in and blast_in < 0.85:
        score -= 0.2
    return dict(score=score, val_in_macro_f1=f1_in, val_in_blast_sens_argmax=blast_in,
                shift_blast_recall_at_5pct_fpr=r5, shift_blast_sens_argmax=blast_sh_arg,
                shift_normal_fpr_argmax=fpr_sh, shift_reactive_level1_abnormal=react_sh,
                shift_blast_called_lymph=blast_as_lymph_sh)


def param_groups(base_lr, head_lr, decay=0.75, wd=0.05):
    if MODEL_KIND != "vit":
        return [dict(params=model.backbone.parameters(), lr=base_lr, weight_decay=wd),
                dict(params=model.head.parameters(), lr=head_lr, weight_decay=wd)]
    nb = len(model.backbone.blocks)
    groups = defaultdict(list)
    for n, p in model.backbone.named_parameters():
        if n.startswith("blocks."):
            layer = int(n.split(".")[1]) + 1
        elif n.startswith(("norm", "fc_norm")):
            layer = nb + 1
        else:
            layer = 0
        nd = p.ndim == 1 or n.endswith(".bias") or "pos_embed" in n or "cls_token" in n or "gamma" in n
        groups[(layer, nd)].append(p)
    out = [dict(params=ps, lr=base_lr * decay ** (nb + 1 - layer), weight_decay=0.0 if nd else wd)
           for (layer, nd), ps in groups.items()]
    out.append(dict(params=model.head.parameters(), lr=head_lr, weight_decay=wd))
    return out


def run_epoch(optimizer, sched=None, freeze_backbone=False):
    model.train()
    if freeze_backbone:
        model.backbone.eval()
    tot, n, t = 0.0, 0, time.time()
    for i, (x, y) in enumerate(train_loader):
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with autocast_ctx():
            if freeze_backbone:
                with torch.no_grad():
                    f = model.features(x)
                logits = model.head(f.float())
            else:
                logits = model(x)
        loss = cell_loss(logits, y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        if sched is not None:
            sched.step()
        tot += loss.item() * len(y); n += len(y)
        if i % 200 == 0:
            print(f"    step {i}/{len(train_loader)} loss {tot/max(n,1):.4f} ({time.time()-t:.0f}s)", flush=True)
    return tot / max(n, 1)


history = []
CKPT = OUT / f"cellscopic_phase2d_{BACKBONE}.pth"
best = dict(score=-1e9)


def evaluate_and_maybe_save(tag, train_loss):
    global best
    t = time.time()
    p_in = collect_probs(val_in_df); p_sh = collect_probs(shift_df); p_sn = collect_probs(shift_norm_df)
    s = tray_scores(p_in, val_in_df.y.values, p_sh, shift_df.y.values, p_sn, shift_norm_df.y.values)
    s.update(tag=tag, train_loss=train_loss, eval_sec=time.time() - t, minutes=(time.time() - T0) / 60)
    history.append(s)
    print(f"  [{tag}] " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()), flush=True)
    pd.DataFrame(history).to_csv(OUT / "training_history.csv", index=False)
    if s["score"] > best["score"]:
        best = dict(s)
        torch.save(dict(state_dict=model.state_dict(), backbone=BACKBONE, kind=MODEL_KIND, classes=CLASS_NAMES,
                        img_size=IMG_SIZE, stain_mu=MU_REF, stain_sd=SD_REF, selection=s), CKPT)
        print(f"  -> new best ({tag}) saved", flush=True)
        return True
    return False


T_TRAIN = time.time()
print(f"\n=== Stage 1: linear probe ({PROBE_EPOCHS} epoch, backbone frozen) ===")
for p in model.backbone.parameters():
    p.requires_grad = False
opt = torch.optim.AdamW(model.head.parameters(), lr=1e-3, weight_decay=0.01)
for ep in range(PROBE_EPOCHS):
    l = run_epoch(opt, freeze_backbone=True)
    evaluate_and_maybe_save(f"probe{ep+1}", l)
for p in model.backbone.parameters():
    p.requires_grad = True

print(f"\n=== Stage 2: full fine-tune (up to {FT_EPOCHS} epochs, LLRD) ===")
base_lr = 4e-5 if MODEL_KIND == "vit" else 1e-4
opt = torch.optim.AdamW(param_groups(base_lr, 3e-4), betas=(0.9, 0.999))
steps = FT_EPOCHS * len(train_loader); warm = len(train_loader) // 2
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
bad_epochs = 0
for ep in range(FT_EPOCHS):
    te = time.time()
    l = run_epoch(opt, sched)
    improved = evaluate_and_maybe_save(f"ft{ep+1}", l)
    bad_epochs = 0 if improved else bad_epochs + 1
    ep_min = (time.time() - te) / 60
    print(f"  epoch {ep+1} took {ep_min:.1f} min; total {(time.time()-T0)/60:.1f} min", flush=True)
    if bad_epochs >= PATIENCE:
        print("Early stop (no selection-score gain)."); break
    if time.time() - T_TRAIN + ep_min * 60 > TRAIN_TIME_LIMIT_SEC:
        print("Stopping: training time budget."); break
print("Best (selected on non-KU trays only):", best)
ck = torch.load(CKPT, map_location=DEVICE, weights_only=False)
model.load_state_dict(ck["state_dict"]); model.eval()
# %% Cell 6 - lock thresholds on held-out trays (val_in + MultiFocus + Raabin Test-B); no KU, no WBCBench
p_in = collect_probs(val_in_df); y_in = val_in_df.y.values
p_sh = collect_probs(shift_df); y_sh = shift_df.y.values
p_sn = collect_probs(shift_norm_df); y_sn = shift_norm_df.y.values
pos_blast = np.concatenate([p_in[y_in == BLAST_IDX], p_sh[y_sh == BLAST_IDX]])
neg_norm = np.concatenate([p_in[is_normal_y(y_in)], p_sh[is_normal_y(y_sh)], p_sn])
abn_in = p_in[np.isin(y_in, ABNORMAL_IDXS)]
GRID = np.unique(np.concatenate([np.linspace(0.005, 0.995, 199), np.quantile(pos_blast[:, BLAST_IDX], np.linspace(0, 0.2, 41))]))


def pick_threshold(pos_score, neg_score, target, budget):
    rows = []
    for t in GRID:
        rows.append(dict(t=float(t), sens=float((pos_score >= t).mean()), fpr=float((neg_score >= t).mean())))
    tab = pd.DataFrame(rows)
    ok = tab[(tab.sens >= target) & (tab.fpr <= budget)]
    if len(ok):
        ch = ok.sort_values(["t"], ascending=False).iloc[0]; why = "meets sensitivity target within FPR budget"
    else:
        ok2 = tab[tab.fpr <= budget]
        ch = (ok2.sort_values("sens", ascending=False).iloc[0] if len(ok2) else tab.sort_values("fpr").iloc[0])
        why = "target not reachable within FPR budget; best sensitivity inside budget"
    return dict(threshold=float(ch.t), sens=float(ch.sens), fpr=float(ch.fpr), why=why), tab


blast_choice, tab_b = pick_threshold(pos_blast[:, BLAST_IDX], neg_norm[:, BLAST_IDX], BLAST_SENS_TARGET, SHIFT_FPR_BUDGET / 2)
review_pos = pos_blast[:, BLAST_IDX] + pos_blast[:, IG_IDX]
review_neg = neg_norm[:, BLAST_IDX] + neg_norm[:, IG_IDX]
review_choice, tab_r = pick_threshold(review_pos, review_neg, REVIEW_SENS_TARGET, SHIFT_FPR_BUDGET)
abn_choice, tab_a = pick_threshold(p_abnormal(np.concatenate([abn_in, pos_blast])), p_abnormal(neg_norm),
                                   ABNORMAL_SENS_TARGET, SHIFT_FPR_BUDGET)
BLAST_T, REVIEW_T, ABN_T = blast_choice["threshold"], review_choice["threshold"], abn_choice["threshold"]
tab_b.to_csv(OUT / "val_blast_threshold_tradeoff.csv", index=False)
tab_r.to_csv(OUT / "val_review_flag_threshold_tradeoff.csv", index=False)
tab_a.to_csv(OUT / "val_abnormal_threshold_tradeoff.csv", index=False)
print("Locked (no KU):", json.dumps(dict(blast=blast_choice, review=review_choice, abnormal=abn_choice), indent=1))
# %% Cell 7 - metrics
def pred_with_blast_t(p, t):
    pred = p.argmax(1).copy(); pred[p[:, BLAST_IDX] >= t] = BLAST_IDX
    return pred


def binm(y_true, y_hat):
    y_true = np.asarray(y_true, bool); y_hat = np.asarray(y_hat, bool)
    tp = int((y_true & y_hat).sum()); fn = int((y_true & ~y_hat).sum())
    fp = int((~y_true & y_hat).sum()); tn = int((~y_true & ~y_hat).sum())
    return dict(sensitivity=tp / (tp + fn) if tp + fn else float("nan"),
                precision=tp / (tp + fp) if tp + fp else float("nan"),
                fpr=fp / (fp + tn) if fp + tn else float("nan"), tp=tp, fn=fn, fp=fp, tn=tn)


def metrics_for(p, y):
    y = np.asarray(y)
    pa = p.argmax(1); pt = pred_with_blast_t(p, BLAST_T)
    isb = y == BLAST_IDX; isn = is_normal_y(y); isab = np.isin(y, ABNORMAL_IDXS)
    m = dict(n=int(len(y)), blast_support=int(isb.sum()), normal_support=int(isn.sum()),
             level2_accuracy_argmax=float(flex_correct(y, pa).mean()), level2_macro_f1_argmax=macro_f1(y, pa),
             level2_accuracy_threshold=float(flex_correct(y, pt).mean()), level2_macro_f1_threshold=macro_f1(y, pt))
    for tag, pr in (("argmax", pa), ("threshold", pt)):
        b = binm(isb, pr == BLAST_IDX)
        m[f"blast_sensitivity_{tag}"] = b["sensitivity"]; m[f"blast_precision_{tag}"] = b["precision"]
        m[f"blast_fpr_{tag}"] = b["fpr"]
    l1_arg = np.isin(pa, ABNORMAL_IDXS); l1_thr = (p_abnormal(p) >= ABN_T) | (pt == BLAST_IDX)
    m["level1_abnormal_sensitivity_argmax"] = float(l1_arg[isab].mean()) if isab.any() else float("nan")
    m["level1_fpr_on_normal_argmax"] = float(l1_arg[isn].mean()) if isn.any() else float("nan")
    m["level1_abnormal_sensitivity_threshold"] = float(l1_thr[isab].mean()) if isab.any() else float("nan")
    m["level1_fpr_on_normal_threshold"] = float(l1_thr[isn].mean()) if isn.any() else float("nan")
    rev_arg = np.isin(pa, [BLAST_IDX, IG_IDX]); rev_thr = (p[:, BLAST_IDX] + p[:, IG_IDX]) >= REVIEW_T
    m["blast_or_ig_argmax_sensitivity"] = float(rev_arg[isb].mean()) if isb.any() else float("nan")
    m["review_flag_blast_sensitivity"] = float(rev_thr[isb].mean()) if isb.any() else float("nan")
    m["review_flag_fpr_on_normal"] = float(rev_thr[isn].mean()) if isn.any() else float("nan")
    m["blast_called_IG_argmax"] = int(((pa == IG_IDX) & isb).sum())
    m["blast_called_lymphocyte_argmax"] = int(((pa == LYMPH_IDX) & isb).sum())
    isr = y == REACT_IDX
    m["reactive_support"] = int(isr.sum())
    m["reactive_recall_argmax"] = float((pa[isr] == REACT_IDX).mean()) if isr.any() else float("nan")
    m["reactive_level1_abnormal_frac_argmax"] = float(l1_arg[isr].mean()) if isr.any() else float("nan")
    m["reactive_called_blast_argmax"] = int(((pa == BLAST_IDX) & isr).sum())
    return m


def per_class_table(y, pred):
    y = np.asarray(y); pred = np.asarray(pred)
    rows = []
    for c, name in enumerate(CLASS_NAMES):
        sup = int((y == c).sum()); tp = int(((pred == c) & (y == c)).sum()); fp = int(((pred == c) & (y != c) & (y >= 0)).sum())
        rows.append(dict(cls=name, support=sup, recall=tp / sup if sup else np.nan,
                         precision=tp / (tp + fp) if tp + fp else np.nan))
    # FIX (Phase 2c Raabin Test-B bug): neutrophil_unsplit rows (y == -1, e.g. Raabin neutrophils) used to be
    # invisible here (support 0). Report them as their own row: correct = called seg OR band.
    unsplit = y == -1
    if unsplit.any():
        rows.append(dict(cls=NEUT_UNSPLIT + " (seg or band = correct)", support=int(unsplit.sum()),
                         recall=float(np.isin(pred[unsplit], [SEG_IDX, BAND_IDX]).mean()), precision=np.nan))
    return pd.DataFrame(rows)


def plot_cm(y, pred, path, title):
    y = np.asarray(y); pred = np.asarray(pred)
    y2 = np.where(y == -1, np.where(np.isin(pred, [SEG_IDX, BAND_IDX]), pred, SEG_IDX), y)
    cm = confusion_matrix(y2, pred, labels=list(range(len(CLASS_NAMES))))
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > 0.6 * max(cm[i].sum(), 1) else "black")
    lab = [SHORT[c] for c in CLASS_NAMES]
    ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, rotation=45, ha="right")
    ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title + "\n" + DISCLAIMER, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(str(path).replace(".png", ".csv"))


RESULTS = {}


def report(name, frame, p=None):
    if len(frame) == 0:
        return None
    p = collect_probs(frame) if p is None else p
    y = frame.y.values
    m = metrics_for(p, y); RESULTS[name] = m
    per_class_table(y, p.argmax(1)).to_csv(OUT / f"{name}_per_class_argmax.csv", index=False)
    plot_cm(y, p.argmax(1), OUT / f"{name}_confusion_argmax.png", f"Phase 2d {name} (argmax)")
    print(f"\n== {name} ==\n" + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}, indent=1))
    return p


p_test_all = report("internal_all_sources", test_df)
p2_mask = test_df.source.isin(["AML_LMU", "PBC"]).values
report("internal_lmu_pbc_phase2_test", test_df[p2_mask], p_test_all[p2_mask])
for s in sorted(test_df.source.unique()):
    if s not in ("AML_LMU", "PBC"):
        msk = (test_df.source == s).values
        report(f"internal_{s}", test_df[msk], p_test_all[msk])
report("shift_multifocus_selection_tray", shift_df, p_sh)
report("shift_raabin_testB_normals", shift_norm_df, p_sn)

held_report = {}
if len(held_df):
    ph = collect_probs(held_df.assign(y=0))
    for grp in held_df["held"].unique():
        msk = (held_df["held"] == grp).values
        pa = ph[msk].argmax(1)
        held_report[grp] = dict(n=int(msk.sum()),
                                called_as={CLASS_NAMES[k]: int(v) for k, v in Counter(pa.tolist()).most_common()},
                                level1_abnormal_frac_argmax=float(np.isin(pa, ABNORMAL_IDXS).mean()),
                                review_flag_frac=float(((ph[msk, BLAST_IDX] + ph[msk, IG_IDX]) >= REVIEW_T).mean()))
    print("\nHeld-aside APL-type promyelocytes (never trained):", json.dumps(held_report, indent=1))
# %% Cell 8 - KU-Optofil external test (scored ONCE; nothing below changes any decision)
KU_L2 = {"segmented_neutrophil": "neutrophil_segmented", "band_neutrophil": "neutrophil_band",
         "lymphocyte": "lymphocyte", "reactive_lymphocyte": "reactive_lymphocyte", "monocyte": "monocyte",
         "eosinophil": "eosinophil", "basophil": "basophil", "blast": "blast",
         "myelocyte": "immature_granulocyte", "metamyelocyte": "immature_granulocyte",
         "erythroblast": "erythroblast", "giant_platelet": "platelet_giant", "platelet_cluster": "platelet_clump"}
LOCKED = dict(backbone=BACKBONE, blast_threshold=BLAST_T, review_threshold=REVIEW_T, abnormal_threshold=ABN_T,
              selected=best.get("tag"))
json.dump(LOCKED, open(OUT / "locked_before_ku.json", "w"), indent=1, default=float)
print("Locked before KU:", LOCKED)

rec, kfiles = zenodo_files(ZENODO_KU)
print("KU license:", (rec.get("metadata") or {}).get("license"))
meta_p = download(kfiles["metadata_with_patient_level_splits.csv"]["url"], KU_DIR / "meta.csv")
zip_p = download(kfiles["dataset.zip"]["url"], KU_DIR / "dataset.zip", min_bytes=100_000_000)
with zipfile.ZipFile(zip_p) as zz:
    zz.extractall(KU_DIR / "images")
idx = {}
for pth in (KU_DIR / "images").rglob("*"):
    if pth.is_file() and pth.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
        idx.setdefault(pth.name, str(pth))
ku = pd.read_csv(meta_p)
ku = ku.loc[:, ~pd.Index(ku.columns).duplicated()].copy()
# FIX (Phase 2b bug 1): never rename file->path on top of KU's own 'path' column.
ku = ku.drop(columns=[c for c in ["path"] if c in ku.columns])
ku["path"] = ku["image_name"].map(idx)
ku = ku[ku["path"].notna()].copy()
ku["level2"] = ku["cell_type"].map(KU_L2)
ku_test = ku[ku["split"] == "test"].copy()
ku_main = ku_test[ku_test["level2"].isin([c for c in CLASS_NAMES if c != "reactive_lymphocyte"])].copy()  # same 9-class tray as 2c; reactives scored separately
ku_main["y"] = ku_main["level2"].map(CLASS_TO_IDX).astype(int)
ku_main["source"] = "KU-Optofil"
# FIX (Phase 2b bug 2): reactive lymphs have no class index -> give a dummy y=0, never cast NaN to int.
ku_react = ku_test[ku_test["level2"] == "reactive_lymphocyte"].copy()
ku_react["y"] = REACT_IDX; ku_react["source"] = "KU-Optofil"
print(f"KU official test: main 9-class {len(ku_main):,} (blasts {int((ku_main.y == BLAST_IDX).sum())}), "
      f"reactive lymph {len(ku_react):,}, patients {ku_test['patient_id'].nunique()}")
kok = cache_many(ku_main["path"].tolist(), "KU main"); ku_main = ku_main[kok].reset_index(drop=True)
if len(ku_react):
    rok = cache_many(ku_react["path"].tolist(), "KU reactive"); ku_react = ku_react[rok].reset_index(drop=True)
p_ku = report("external_ku_optofil", ku_main)
y_ku = ku_main.y.values
pt_ku = pred_with_blast_t(p_ku, BLAST_T)
plot_cm(y_ku, pt_ku, OUT / "external_ku_optofil_confusion_blast_threshold.png", "Phase 2d KU-Optofil (blast threshold)")
pd.DataFrame(dict(image_name=ku_main["image_name"], patient_id=ku_main["patient_id"], true=ku_main["level2"],
                  pred_argmax=[CLASS_NAMES[i] for i in p_ku.argmax(1)], p_blast=p_ku[:, BLAST_IDX].round(4),
                  p_ig=p_ku[:, IG_IDX].round(4))).to_csv(OUT / "external_ku_predictions.csv", index=False)
react_report = None
if len(ku_react):
    pr = collect_probs(ku_react); pa = pr.argmax(1)
    react_report = dict(n=int(len(pa)), called_as={CLASS_NAMES[k]: int(v) for k, v in Counter(pa.tolist()).most_common()},
                        level1_abnormal_frac_argmax=float(np.isin(pa, ABNORMAL_IDXS).mean()),
                        recall_reactive_argmax=float((pa == REACT_IDX).mean()),
                        called_blast=int((pa == BLAST_IDX).sum()),
                        note="2d: reactive_lymphocyte IS a training class (DeepAPL variant + BCDD-SUST + MLL23)")
    print("KU reactive lymphs:", react_report)
# %% Cell 9 - attention maps (Grad-CAM on ViT tokens) incl. KU cells; no Raabin images
def target_layer():
    return model.backbone.blocks[-1] if MODEL_KIND == "vit" else model.backbone.stages[-1]


def gradcam(x, cls):
    acts, grads = {}, {}
    h1 = target_layer().register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = target_layer().register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        out = model(x.requires_grad_(True)); out[0, cls].backward()
    h1.remove(); h2.remove()
    a, g = acts["a"].detach().float(), grads["g"].detach().float()
    if MODEL_KIND == "vit":
        npre = getattr(model.backbone, "num_prefix_tokens", 1)
        a, g = a[:, npre:], g[:, npre:]
        s = int(math.sqrt(a.shape[1]))
        a = a.reshape(1, s, s, -1).permute(0, 3, 1, 2); g = g.reshape(1, s, s, -1).permute(0, 3, 1, 2)
    w = g.mean((2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)
    return cam.cpu().numpy(), torch.softmax(out.detach().float(), 1)[0].cpu().numpy()


def cam_panel(frame, picks, title, path):
    if not picks:
        return
    n = len(picks); cols = 4; rows_ = math.ceil(n / cols)
    fig, axes = plt.subplots(rows_ * 2, cols, figsize=(cols * 2.6, rows_ * 5.4))
    axes = np.array(axes).reshape(rows_ * 2, cols)
    for ax in axes.ravel():
        ax.axis("off")
    model.eval()
    for k, (i, lab) in enumerate(picks):
        img = reinhard(get_crop(frame.path.iloc[i]), MU_REF, SD_REF)
        x = geom_eval(img).unsqueeze(0).to(DEVICE)
        p0 = collect_probs(frame.iloc[[i]])[0]
        pred = int(p0.argmax())
        cam, _ = gradcam(x, pred)
        rgb = np.array(img.resize((IMG_SIZE, IMG_SIZE)))
        heat = (plt.cm.jet(cam)[..., :3] * 255).astype(np.uint8)
        over = (0.55 * rgb + 0.45 * heat).astype(np.uint8)
        r, c = (k // cols) * 2, k % cols
        axes[r, c].imshow(rgb); axes[r, c].set_title(f"{lab}\ntrue {SHORT.get(frame.level2.iloc[i], frame.level2.iloc[i])}", fontsize=7)
        axes[r + 1, c].imshow(over); axes[r + 1, c].set_title(f"pred {SHORT[CLASS_NAMES[pred]]} p={p0[pred]:.2f}\nP(blast)={p0[BLAST_IDX]:.2f}", fontsize=7)
    fig.suptitle(title + "\n" + DISCLAIMER, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    print("saved", path)


rs = np.random.RandomState(SEED)
def choose(mask, n):
    ids = np.where(mask)[0]
    return [int(i) for i in rs.choice(ids, size=min(n, len(ids)), replace=False)] if len(ids) else []

pa_ku = p_ku.argmax(1)
picks = [(i, "KU blast hit") for i in choose((y_ku == BLAST_IDX) & (pa_ku == BLAST_IDX), 4)] + \
        [(i, "KU blast->IG miss") for i in choose((y_ku == BLAST_IDX) & (pa_ku == IG_IDX), 4)] + \
        [(i, "KU normal OK") for i in choose(is_normal_y(y_ku) & np.isin(pa_ku, NORMAL_IDXS), 4)] + \
        [(i, "KU normal false+") for i in choose(is_normal_y(y_ku) & np.isin(pa_ku, ABNORMAL_IDXS), 4)]
try:
    cam_panel(ku_main, picks, "Phase 2d attention (Grad-CAM) on KU-Optofil test cells (CC BY 4.0, Yarikan et al.)",
              OUT / "attention_ku_optofil.png")
    pd.DataFrame([dict(image_name=ku_main.image_name.iloc[i], group=g) for i, g in picks]).to_csv(OUT / "attention_ku_index.csv", index=False)
    pub = test_df[test_df.source.isin(["DeepAPL", "Bodzas"])].reset_index(drop=True)   # CC0 sources only
    pp = collect_probs(pub); yy = pub.y.values; pa2 = pp.argmax(1)
    picks2 = [(i, f"{pub.source.iloc[i]} blast") for i in choose(yy == BLAST_IDX, 4)] + \
             [(i, f"{pub.source.iloc[i]} reactLy") for i in choose(yy == REACT_IDX, 4)]
    cam_panel(pub, picks2, "Phase 2d attention on internal CC0 test cells (DeepAPL, Bodzas)", OUT / "attention_internal_cc0.png")
except Exception:
    traceback.print_exc(); print("Attention maps failed (non-fatal).")
# %% Cell 10 - side by side vs locked Phase 2c on KU-Optofil
ku_m = RESULTS.get("external_ku_optofil", {})
cmp_rows = [dict(metric="blast_sensitivity_argmax", phase2c=P2C_KU["blast_sensitivity_argmax"], phase2d=ku_m.get("blast_sensitivity_argmax")),
            dict(metric="blast_sensitivity_threshold", phase2c=P2C_KU["blast_sensitivity_threshold"], phase2d=ku_m.get("blast_sensitivity_threshold")),
            dict(metric="blasts_called_lymphocyte", phase2c=P2C_KU["blasts_called_lymphocyte"], phase2d=ku_m.get("blast_called_lymphocyte_argmax")),
            dict(metric="normal_fpr_argmax", phase2c=P2C_KU["level1_fpr_on_normal_argmax"], phase2d=ku_m.get("level1_fpr_on_normal_argmax")),
            dict(metric="normal_fpr_threshold", phase2c=P2C_KU["level1_fpr_on_normal_threshold"], phase2d=ku_m.get("level1_fpr_on_normal_threshold")),
            dict(metric="reactive_level1_abnormal_frac", phase2c=P2C_KU["reactive_level1_abnormal_frac"],
                 phase2d=(react_report or {}).get("level1_abnormal_frac_argmax"))]
cmp_rows += [dict(metric=k, phase2c=None, phase2d=ku_m.get(k)) for k in
             ["level2_accuracy_argmax", "level2_macro_f1_argmax", "level1_abnormal_sensitivity_argmax",
              "review_flag_blast_sensitivity", "review_flag_fpr_on_normal", "blast_or_ig_argmax_sensitivity"]]
cmp = pd.DataFrame(cmp_rows); cmp.to_csv(OUT / "ku_phase2c_vs_2d.csv", index=False)
display(cmp)
targets = dict(
    ku_blast_sensitivity_gt_90_argmax=ku_m.get("blast_sensitivity_argmax", 0) > 0.90,
    ku_blast_sensitivity_gt_90_threshold=ku_m.get("blast_sensitivity_threshold", 0) > 0.90,
    ku_normal_fpr_lt_5_argmax=ku_m.get("level1_fpr_on_normal_argmax", 1) < 0.05,
    ku_normal_fpr_lt_5_threshold=ku_m.get("level1_fpr_on_normal_threshold", 1) < 0.05,
)


def _js(o):
    if isinstance(o, dict):
        return {str(k): _js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_js(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and o != o:
        return None
    return o


summary = dict(disclaimer=DISCLAIMER, backbone=BACKBONE, model_kind=MODEL_KIND,
               backbone_license="DinoBloom: Apache-2.0 (MarrLab/DinoBloom)" if MODEL_KIND == "vit" else "timm convnext_tiny ImageNet",
               selected_epoch=best.get("tag"), selection=best, locked_thresholds=dict(blast=blast_choice, review=review_choice, abnormal=abn_choice),
               results=RESULTS, ku_reactive_lymphocyte=react_report, held_aside_promyelocytes=held_report,
               targets=targets, data_counts_file="data_counts.csv", label_map_file="label_map.csv",
               notes=["KU-Optofil and WBCBench never used for training, selection, stain reference or thresholds.",
                      "Multi-focus (Asan) held out of training (leave-one-source-out) and used to select the epoch and thresholds, so its numbers are optimistic.",
                      "Bodzas is now TRAINED ON (image-level split), so it is no longer an external or selection set.",
                      "MultiFocus 'abnormal lymphocyte' is a reactive proxy on the selection tray (may include neoplastic lymphs).",
                      "DeepAPL variant lymphs may include non-reactive variants; BCDD-SUST reactive labels (NS1+ dengue films) anchor the class.",
                      "BCDD-SUST re-split by slide (its official split is image-level).",
                      "DinoBloom was self-supervised pretrained on public blood-cell datasets (per its authors); KU-Optofil (2025) post-dates it.",
                      "MLL23 and Bodzas have no public patient IDs: their splits are image-level (optimistic internal numbers).",
                      "Raabin images are never shown in figures."],
               runtime_min=(time.time() - T0) / 60)
json.dump(_js(summary), open(OUT / "summary.json", "w"), indent=1)
lines = [DISCLAIMER, f"Phase 2d backbone: {BACKBONE} (selected {best.get('tag')})", "", "KU-Optofil: locked Phase 2c vs Phase 2d"]
for r in cmp_rows:
    f = lambda v: "  n/a " if v is None or (isinstance(v, float) and v != v) else f"{v:6.3f}"
    lines.append(f"  {r['metric']:40s} p2c {f(r['phase2c'])}  p2d {f(r['phase2d'])}")
lines += ["", "Targets (KU): " + json.dumps(targets), "Held-aside promyelocytes: " + json.dumps(_js(held_report)),
          "KU reactive lymphs: " + json.dumps(_js(react_report)), f"Runtime {(time.time()-T0)/60:.0f} min"]
open(OUT / "SUMMARY.txt", "w").write("\n".join(lines))
print("\n".join(lines))
for f in [TMP / "multifocus.zip", KU_DIR / "dataset.zip", TMP / "bcdd.zip"]:
    try: os.remove(f)
    except Exception: pass
print("DONE.", DISCLAIMER)