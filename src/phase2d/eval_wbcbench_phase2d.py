# Cellscopic — WBCBench 2026 external test of the LOCKED Phase 2d model (generic: class list read from checkpoint).
# For research and education use only — not for diagnosis.
#
# Evaluation ONLY. Nothing here trains, tunes thresholds or picks models:
# weights, stain reference and thresholds come unchanged from the Phase 2c
# kernel (locked_before_ku.json was written before any external data was seen).
# Data: Xin-Tian/wbcbench2026 (WBCBench 2026 Data Use Licence v1.0: non-commercial
# research/teaching, no redistribution). Cite Tian et al., ISBI 2026,
# doi:10.1109/ISBI61048.2026.11515899. Outputs are AGGREGATE metrics only: no images,
# no per-image rows, no image IDs. Internet is off in this kernel.
import io, json, time, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, timm
import pyarrow.parquet as pq
from PIL import Image
from torchvision import transforms
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

DISCLAIMER = "For research and education use only — not for diagnosis."
OUT = Path("/kaggle/working"); OUT.mkdir(parents=True, exist_ok=True)
INP = Path("/kaggle/input")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(DISCLAIMER, "| device:", DEVICE, flush=True)

def find(name):
    hits = sorted(INP.rglob(name))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]

CKPT = sorted(INP.rglob("cellscopic_phase2*_dinobloom_b.pth"))[-1]
LOCK = json.load(open(find("locked_before_ku.json")))
PARQ = find("wbcbench2026_pristine_phase2_test.parquet")
print("ckpt:", CKPT, "| locked:", LOCK, flush=True)

_ck0 = torch.load(CKPT, map_location="cpu", weights_only=False)
CLASS_NAMES = list(_ck0["classes"])
_SH = {"neutrophil_segmented": "segNeut", "neutrophil_band": "band", "lymphocyte": "lymph", "monocyte": "mono",
       "eosinophil": "eos", "basophil": "baso", "immature_granulocyte": "IG", "erythroblast": "nRBC", "blast": "blast",
       "reactive_lymphocyte": "reactLy"}
SHORT = [_SH[c] for c in CLASS_NAMES]
NC = len(CLASS_NAMES)
C2I = {c: i for i, c in enumerate(CLASS_NAMES)}
BLAST, IG = C2I["blast"], C2I["immature_granulocyte"]
NORMAL_IDXS = [C2I[c] for c in CLASS_NAMES[:6]]
ABN_IDXS = [C2I[c] for c in ("immature_granulocyte", "erythroblast", "blast", "reactive_lymphocyte") if c in C2I]
BLAST_T, REVIEW_T, ABN_T = LOCK["blast_threshold"], LOCK["review_threshold"], LOCK["abnormal_threshold"]

# Mapping documented in docs/wbcbench_plan.md
WB_MAP = {"SNE": "neutrophil_segmented", "BNE": "neutrophil_band", "LY": "lymphocyte", "MO": "monocyte",
          "EO": "eosinophil", "BA": "basophil", "MMY": "immature_granulocyte", "MY": "immature_granulocyte",
          "PMY": "immature_granulocyte", "BL": "blast"}
if "reactive_lymphocyte" in C2I:
    WB_MAP["VLY"] = "reactive_lymphocyte"
UNSCORED = ["VLY", "PC", "PLY"]          # 'called as' breakdown always reported (VLY also scored when the class exists)

# ---------- model (architecture identical to Phase 2c CellNet; no DinoBloom download needed) ----------
class CellNet(nn.Module):
    def __init__(self, backbone, feat_dim, n):
        super().__init__()
        self.kind, self.backbone = "vit", backbone
        self.head = nn.Sequential(nn.LayerNorm(feat_dim * 2), nn.Dropout(0.1), nn.Linear(feat_dim * 2, n))
    def forward(self, x):
        f = self.backbone.forward_features(x)
        npre = getattr(self.backbone, "num_prefix_tokens", 1)
        return self.head(torch.cat([f[:, 0], f[:, npre:].mean(1)], 1))

ck = _ck0
IMG = int(ck.get("img_size", 224))
bb = timm.create_model("vit_base_patch14_dinov2", pretrained=False, img_size=IMG, num_classes=0)
model = CellNet(bb, bb.num_features, len(CLASS_NAMES))
model.load_state_dict(ck["state_dict"], strict=True)
model = model.to(DEVICE).eval()
MU_REF, SD_REF = np.asarray(ck["stain_mu"], np.float32), np.asarray(ck["stain_sd"], np.float32)
print("model loaded strict; selection:", ck.get("selection", {}).get("tag"), flush=True)

# ---------- preprocessing: identical to Phase 2c eval path ----------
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
    H, W = u8.shape; best, best_key = None, None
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

def cell_centered_crop(pil, out=256, margin=1.35):
    arr = np.array(pil.convert("RGB")); H, W = arr.shape[:2]; loc = locate_cell(arr)
    if loc is None:
        side = int(min(H, W) * 0.92); x0 = (W - side) // 2; y0 = (H - side) // 2
        crop = arr[y0:y0 + side, x0:x0 + side]
    else:
        cx, cy, rad = loc; side = int(max(2 * rad * margin, 32))
        x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2)); x1, y1 = x0 + side, y0 + side
        pl, pt, pr, pb = max(0, -x0), max(0, -y0), max(0, x1 - W), max(0, y1 - H)
        if pl or pt or pr or pb:
            ap = cv2.copyMakeBorder(arr, pt, pb, pl, pr, cv2.BORDER_REFLECT)
            crop = ap[y0 + pt:y0 + pt + side, x0 + pl:x0 + pl + side]
        else:
            crop = arr[y0:y1, x0:x1]
    return Image.fromarray(crop).resize((out, out), Image.Resampling.BILINEAR)

def reinhard(pil):
    lab = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2LAB).astype(np.float32)
    mu, sd = lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0) + 1e-6
    lab = np.clip((lab - mu) / sd * SD_REF + MU_REF, 0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))

NORM = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
geom_eval = transforms.Compose([transforms.Resize(IMG), transforms.CenterCrop(IMG), transforms.ToTensor(), NORM])

def prep(jpeg_bytes):
    with Image.open(io.BytesIO(jpeg_bytes)) as im:
        im = im.convert("RGB")
    crop = cell_centered_crop(im)
    buf = io.BytesIO(); crop.save(buf, "JPEG", quality=92); buf.seek(0)   # Phase 2c cached crops as JPEG q92
    with Image.open(buf) as c2:
        c2 = c2.convert("RGB")
    return geom_eval(reinhard(c2))

class PQ(torch.utils.data.Dataset):
    def __init__(self, imgs): self.imgs = imgs
    def __len__(self): return len(self.imgs)
    def __getitem__(self, i): return prep(self.imgs[i])

tab = pq.read_table(PARQ, columns=["image", "label", "wbcbench_split", "severity"]).to_pandas()
assert set(tab.wbcbench_split) == {"phase2_test"} and set(tab.severity) == {"pristine"}
labels = tab["label"].astype(str).values
imgs = [d["bytes"] for d in tab["image"]]
del tab
print("WBCBench pristine phase2_test:", len(labels), dict(Counter(labels)), flush=True)

loader = torch.utils.data.DataLoader(PQ(imgs), batch_size=128, shuffle=False, num_workers=4)
probs, t0 = [], time.time()
with torch.no_grad():
    for bi, x in enumerate(loader):
        with torch.amp.autocast("cuda", enabled=DEVICE.type == "cuda", dtype=torch.float16):
            probs.append(torch.softmax(model(x.to(DEVICE)).float(), 1).cpu().numpy())
        if bi % 20 == 0:
            print(f"batch {bi}/{len(loader)}  {time.time()-t0:.0f}s", flush=True)
P = np.concatenate(probs); del imgs
print(f"inference done in {(time.time()-t0)/60:.1f} min", flush=True)

# ---------- metrics (same definitions as Phase 2c metrics_for) ----------
pa = P.argmax(1)
pt = pa.copy(); pt[P[:, BLAST] >= BLAST_T] = BLAST
scored = np.isin(labels, list(WB_MAP))
y = np.array([C2I[WB_MAP[l]] if l in WB_MAP else -9 for l in labels])
ys, pas, pts, Ps = y[scored], pa[scored], pt[scored], P[scored]

def macro_f1(yy, pp):
    f = []
    for c in range(len(CLASS_NAMES)):
        tp = np.sum((pp == c) & (yy == c)); fp = np.sum((pp == c) & (yy != c)); fn = np.sum((pp != c) & (yy == c))
        if tp + fn: f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))

def rate(mask, flag):
    return float(flag[mask].mean()) if mask.any() else float("nan")

isb = ys == BLAST; isn = np.isin(ys, NORMAL_IDXS); isab_s = np.isin(ys, ABN_IDXS)
l1_arg = np.isin(pas, ABN_IDXS); l1_thr = (Ps[:, ABN_IDXS].sum(1) >= ABN_T) | (pts == BLAST)
rev = (Ps[:, BLAST] + Ps[:, IG]) >= REVIEW_T
# Level 1 incl. the unscored abnormal classes (VLY/PC/PLY are ABNORMAL at Level 1 by definition)
unsc = np.isin(labels, UNSCORED)
l1_arg_all = np.isin(pa, ABN_IDXS); l1_thr_all = (P[:, ABN_IDXS].sum(1) >= ABN_T) | (pt == BLAST)
isab_all = np.isin(labels, ["MMY", "MY", "PMY", "BL", "VLY", "PC", "PLY"])
unsc = np.isin(labels, ["PC", "PLY"] + ([] if "VLY" in WB_MAP else ["VLY"]))

def blast_prec(pp):
    hit = pp == BLAST
    return float((ys[hit] == BLAST).mean()) if hit.any() else float("nan")

M = dict(
    dataset="WBCBench 2026 pristine phase2_test (current labels, incl. post-challenge corrections)",
    n_total=int(len(labels)), n_scored_9class=int(scored.sum()), n_unscored_VLY_PC_PLY=int(unsc.sum()),
    blast_support=int(isb.sum()), normal_support=int(isn.sum()),
    locked_thresholds=LOCK,
    level2_accuracy_argmax=float((pas == ys).mean()), level2_macro_f1_argmax=macro_f1(ys, pas),
    level2_accuracy_threshold=float((pts == ys).mean()), level2_macro_f1_threshold=macro_f1(ys, pts),
    blast_sensitivity_argmax=rate(isb, pas == BLAST), blast_precision_argmax=blast_prec(pas),
    blast_sensitivity_threshold=rate(isb, pts == BLAST), blast_precision_threshold=blast_prec(pts),
    normal_fpr_argmax=rate(isn, l1_arg), normal_fpr_threshold=rate(isn, l1_thr),
    level1_abnormal_sensitivity_argmax=rate(isab_s, l1_arg), level1_abnormal_sensitivity_threshold=rate(isab_s, l1_thr),
    level1_fpr_on_normal_argmax=rate(isn, l1_arg), level1_fpr_on_normal_threshold=rate(isn, l1_thr),
    level1_abnormal_sensitivity_incl_VLY_PC_PLY_argmax=rate(isab_all, l1_arg_all),
    level1_abnormal_sensitivity_incl_VLY_PC_PLY_threshold=rate(isab_all, l1_thr_all),
    blast_or_ig_argmax_sensitivity=rate(isb, np.isin(pas, [BLAST, IG])),
    review_flag_blast_sensitivity=rate(isb, rev), review_flag_fpr_on_normal=rate(isn, rev),
    blast_called_lymphocyte_argmax=int(((pas == C2I["lymphocyte"]) & isb).sum()),
    vly_level1_abnormal_frac_argmax=rate(labels == "VLY", l1_arg_all),
    vly_called_blast_argmax=int(((labels == "VLY") & (pa == BLAST)).sum()),
    vly_review_flag_frac=rate(labels == "VLY", (P[:, BLAST] + P[:, IG]) >= REVIEW_T),
    checkpoint=CKPT.name, classes=CLASS_NAMES,
    notes=["Model, stain reference and thresholds locked in the training kernel before any external data; WBCBench used for nothing but this score.",
           "Our erythroblast class has no WBCBench counterpart: any erythroblast call is an error.",
           "WBCBench MMY/MY/PMY are pooled into our immature_granulocyte class.",
           "Labels are the current release (257 test labels corrected after the challenge); not comparable to the leaderboard.",
           "WBCBench cases are blood films, not patients; some people appear in several splits."],
    disclaimer=DISCLAIMER)

rows = []
for c, name in enumerate(CLASS_NAMES):
    sup = int((ys == c).sum()); tp = int(((pas == c) & (ys == c)).sum()); fp = int(((pas == c) & (ys != c)).sum())
    rec = tp / sup if sup else np.nan; prec = tp / (tp + fp) if tp + fp else np.nan
    rows.append(dict(cls=name, wbcbench_labels="+".join(k for k, v in WB_MAP.items() if v == name) or "(none)",
                     support=sup, recall=rec, precision=prec,
                     f1=(2 * rec * prec / (rec + prec)) if sup and tp else (0.0 if sup else np.nan)))
pd.DataFrame(rows).to_csv(OUT / "wbcbench_per_class_argmax.csv", index=False)
# per original WBCBench label: recall of the mapped class (shows MMY vs MY vs PMY separately)
orows = []
for l in sorted(set(labels)):
    m = labels == l; pc = Counter(pa[m].tolist())
    orows.append(dict(wbcbench_label=l, n=int(m.sum()), mapped_to=WB_MAP.get(l, "unscored"),
                      recall_mapped=(float((pa[m] == C2I[WB_MAP[l]]).mean()) if l in WB_MAP else np.nan),
                      level1_abnormal_frac_argmax=float(np.isin(pa[m], ABN_IDXS).mean()),
                      review_flag_frac=float(((P[m, BLAST] + P[m, IG]) >= REVIEW_T).mean()),
                      **{f"called_{SHORT[k]}": int(pc.get(k, 0)) for k in range(len(CLASS_NAMES))}))
pd.DataFrame(orows).to_csv(OUT / "wbcbench_by_original_label.csv", index=False)

called = {}
for l in UNSCORED:
    m = labels == l
    called[l] = dict(n=int(m.sum()), called_as={CLASS_NAMES[k]: int(v) for k, v in Counter(pa[m].tolist()).most_common()},
                     level1_abnormal_frac_argmax=float(np.isin(pa[m], ABN_IDXS).mean()) if m.any() else None,
                     level1_abnormal_frac_threshold=float(l1_thr_all[m].mean()) if m.any() else None,
                     review_flag_frac=float(((P[m, BLAST] + P[m, IG]) >= REVIEW_T).mean()) if m.any() else None)
M["called_as_unscored"] = called
json.dump(called, open(OUT / "wbcbench_called_as_VLY_PC_PLY.json", "w"), indent=1)
P2C = json.loads('''{"blast_sensitivity_argmax": 0.9254237288135593, "blast_sensitivity_threshold": 0.9344632768361582, "normal_fpr_argmax": 0.030942334739803096, "normal_fpr_threshold": 0.04025182506195164, "blast_called_lymphocyte_argmax": 32, "review_flag_blast_sensitivity": 0.976271186440678, "review_flag_fpr_on_normal": 0.04936039113254303, "level1_abnormal_sensitivity_incl_VLY_PC_PLY_argmax": 0.849609375, "level2_macro_f1_argmax": 0.781680312138596, "vly_level1_abnormal_frac_argmax": 0.3094170403587444, "vly_called_blast_argmax": 35, "vly_review_flag_frac": 0.4618834080717489}''')   # locked Phase 2c WBCBench result
cmp = [dict(metric=k, phase2c=v, phase2d=M.get(k)) for k, v in P2C.items()]
pd.DataFrame(cmp).to_csv(OUT / "wbcbench_phase2c_vs_2d.csv", index=False)
M["phase2c_vs_2d"] = cmp
M["notes"].append("Phase 2d scores VLY as reactive_lymphocyte, so macro-F1 and the scored Level-1 sensitivity include one more class than 2c; blast, normal-FPR and VLY rows are like-for-like.")

def save_cm(pp, tag):
    cm = np.zeros((NC, NC), int)
    for a, b in zip(ys, pp): cm[a, b] += 1
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(OUT / f"wbcbench_confusion_{tag}.csv")
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    for i in range(NC):
        for j in range(NC):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > 0.6 * max(cm[i].sum(), 1) else "black")
    ax.set_xticks(range(NC)); ax.set_xticklabels(SHORT, rotation=45, ha="right")
    ax.set_yticks(range(NC)); ax.set_yticklabels(SHORT); ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{CKPT.name.split('_')[1]} (locked) on WBCBench 2026 pristine phase2_test ({tag})\n{DISCLAIMER}", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / f"wbcbench_confusion_{tag}.png", dpi=130); plt.close(fig)
save_cm(pas, "argmax"); save_cm(pts, "blast_threshold")

json.dump(M, open(OUT / "summary.json", "w"), indent=1, default=float)
f = lambda v: f"{100*v:.1f}%"
txt = f"""Cellscopic {CKPT.name} (LOCKED) — WBCBench 2026 external test
{DISCLAIMER}

Data: WBCBench 2026 pristine phase2_test, n={M['n_total']:,} (King Chulalongkorn Memorial Hospital,
CellaVision DI-60, Wright-Giemsa). Scored n={M['n_scored_9class']:,}; unscored (PC/PLY, and VLY if no reactive class) n={M['n_unscored_VLY_PC_PLY']}.
VLY: Level-1 abnormal {M['vly_level1_abnormal_frac_argmax']:.3f}, called blast {M['vly_called_blast_argmax']}.
Model, stain reference and thresholds unchanged from training kernel (blast t={BLAST_T:.4f}, review t={REVIEW_T}, abnormal t={ABN_T}).

Accuracy (argmax / blast threshold):     {f(M['level2_accuracy_argmax'])} / {f(M['level2_accuracy_threshold'])}
Macro-F1 (argmax / blast threshold):     {M['level2_macro_f1_argmax']:.3f} / {M['level2_macro_f1_threshold']:.3f}
Blast sensitivity (argmax / threshold):  {f(M['blast_sensitivity_argmax'])} / {f(M['blast_sensitivity_threshold'])}  (n={M['blast_support']}; target >90%)
Blast precision (argmax / threshold):    {f(M['blast_precision_argmax'])} / {f(M['blast_precision_threshold'])}
Normal FPR (Level 1, argmax / thresh):   {f(M['level1_fpr_on_normal_argmax'])} / {f(M['level1_fpr_on_normal_threshold'])}  (target <5%)
Level 1 sensitivity (IG+blast; arg/thr): {f(M['level1_abnormal_sensitivity_argmax'])} / {f(M['level1_abnormal_sensitivity_threshold'])}
Level 1 sens. incl. VLY/PC/PLY (arg/thr):{f(M['level1_abnormal_sensitivity_incl_VLY_PC_PLY_argmax'])} / {f(M['level1_abnormal_sensitivity_incl_VLY_PC_PLY_threshold'])}
Review flag (blast+IG>=t) on blasts:     {f(M['review_flag_blast_sensitivity'])}, FPR on normals {f(M['review_flag_fpr_on_normal'])}
Blast-or-IG argmax on blasts:            {f(M['blast_or_ig_argmax_sensitivity'])}
Blasts called lymphocyte (argmax):       {M['blast_called_lymphocyte_argmax']}

Called as (not training classes):
""" + "\n".join(f"  {k}: n={v['n']} {v['called_as']} | L1 abnormal {v['level1_abnormal_frac_argmax']}" for k, v in called.items()) + f"""

Caveats: our erythroblast class has no WBCBench counterpart; MMY/MY/PMY pooled as IG; current (corrected) labels,
not leaderboard-comparable; cases are films, not patients; one run, no confidence intervals.
Aggregate metrics only. No WBCBench images are saved or shown.
{DISCLAIMER}
"""
txt += "\nPhase 2c (locked) vs Phase 2d on WBCBench:\n" + "\n".join(
    f"  {r['metric']:52s} 2c {r['phase2c']:.4g}  2d {r['phase2d'] if r['phase2d'] is None else format(r['phase2d'], '.4g')}" for r in cmp)
open(OUT / "SUMMARY.txt", "w").write(txt); print(txt)
