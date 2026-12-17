# ======== Cellscopic CEL-30 Step 2 (PREREG_STEP2 sha 335f1bde): WBCBench scoring of matched heads (old crop vs R1) + cross arms + references. ========
# For research and education use only — not for diagnosis.
# Data: WBCBench 2026 (Data Use Licence v1.0: evaluation only, non-commercial, no redistribution). Cite Tian et al., ISBI 2026.
# Internet OFF. GPU off. Outputs AGGREGATE ONLY (no images, per-cell rows, IDs or per-film tables).
import base64, math
from collections import Counter
import pyarrow.parquet as pq
from torch.utils.data import Dataset, DataLoader
def load_head(key):
    b64, sha = HEADS[key]; hb = base64.b64decode(b64); assert hashlib.sha256(hb).hexdigest() == sha, f"{key} head hash mismatch"
    h = nn.Sequential(nn.LayerNorm(1536), nn.Dropout(0.1), nn.Linear(1536, 10)); h.load_state_dict(torch.load(io.BytesIO(hb), map_location="cpu")); h.eval(); return h
HO, HR, HC = load_head("old"), load_head("r1"), load_head("cel26"); H2D = MODEL.head; H2D.eval()
print("HEADS VERIFIED", {k: v[1][:12] for k, v in HEADS.items()}, flush=True)
T2D = dict(blast=0.135, abnormal=0.585); TO, TR = T_STEP2["old"], T_STEP2["r1"]
BLAST, LY = 8, 2; ABN = [6, 7, 8, 9]; NORM = [0, 1, 2, 3, 4, 5]
WB_MAP = {"SNE": 0, "BNE": 1, "LY": 2, "MO": 3, "EO": 4, "BA": 5, "MMY": 6, "MY": 6, "PMY": 6, "BL": 8, "VLY": 9}
PARQ = sorted(INP.rglob("wbcbench2026_pristine_phase2_test.parquet"))[0]
tab = pq.read_table(PARQ, columns=["image", "label", "wbcbench_split", "severity", "patient_hash"]).to_pandas()
assert set(tab.wbcbench_split) == {"phase2_test"} and set(tab.severity) == {"pristine"}
labels = tab["label"].astype(str).values; imgs = [d["bytes"] for d in tab["image"]]; CL = pd.factorize(tab["patient_hash"].astype(str).values)[0]
del tab; print("WBCBench n", len(labels), "films", int(CL.max()) + 1, dict(Counter(labels)), flush=True)
def pil_of(b):
    with Image.open(io.BytesIO(b)) as im: return im.convert("RGB")
class DS(Dataset):
    def __len__(self): return len(imgs)
    def __getitem__(self, i):
        im = pil_of(imgs[i]); arr = np.array(im); H, W = arr.shape[:2]
        old = to_tensor(jpeg92(cell_centered_crop(im)[0]))
        s = 0.5 * min(H, W); box = (W / 2 - s / 2, H / 2 - s / 2, W / 2 + s / 2, H / 2 + s / 2); p = new_params_r1(arr, box, True)
        return old, to_tensor(jpeg92(square(arr, p[0], p[1], p[2])))
ARMS = {"A": ("old 2d: 2d head on old crop (locked 0.585/0.135)", H2D, "o", T2D), "O": ("Head_OldCrop on old crop", HO, "o", TO), "R": ("Head_R1 on R1 crop", HR, "r", TR),
        "Ox": ("Head_OldCrop on R1 crop (cross)", HO, "r", TO), "Rx": ("Head_R1 on old crop (cross)", HR, "o", TR),
        "C": ("CEL-26 head on R1 crop (reference)", HC, "r", T_CEL26), "D": ("CEL-26 head on old crop (reference)", HC, "o", T_CEL26)}
PR = {k: [] for k in ARMS}; t0 = time.time()
with torch.no_grad():
    for bi, (xo, xr) in enumerate(DataLoader(DS(), batch_size=16, shuffle=False, num_workers=3)):
        fo = MODEL.features(xo); fr = MODEL.features(xr)
        for k, (_, h, c, _) in ARMS.items(): PR[k].append(torch.softmax(h(fo if c == "o" else fr), 1).numpy())
        if bi % 25 == 0: print(f"  {(bi+1)*16}/{len(imgs)} {time.time()-t0:.0f}s", flush=True)
PR = {k: np.concatenate(v) for k, v in PR.items()}; del imgs
y = np.array([WB_MAP.get(l, -9) for l in labels]); scored = y >= 0
isb = y == BLAST; isn = np.isin(y, NORM); isly = y == LY; isab = np.isin(y, ABN)
def wilson(k, n, z=1.96):
    if n == 0: return [float("nan")] * 2
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return [c - h, c + h]
def rate(mask, flag): k, n = int(flag[mask].sum()), int(mask.sum()); return dict(k=k, n=n, rate=k / n if n else float("nan"), ci95_wilson=wilson(k, n))
def outputs(P, T):
    A_, B_ = P[:, ABN].sum(1), P[:, BLAST]; cut = B_ >= T["blast"]; am = P.argmax(1); lab = np.where(cut, BLAST, am)
    return dict(cut=cut, ovr=lab == BLAST, am=am == BLAST, flag=(A_ >= T["abnormal"]) | cut, lab=lab, argmax=am)
def metrics(P, T):
    f = outputs(P, T)
    return dict(thresholds=T, hard_blast_cutoff_blast_recall=rate(isb, f["cut"]), argmax_override_blast_recall=rate(isb, f["ovr"]), argmax_blast_recall=rate(isb, f["am"]),
                review_queue_true_blast_recall=rate(isb, f["flag"]), normal_false_flag=rate(isn, f["flag"]), lymphocyte_false_flag=rate(isly, f["flag"]),
                normal_false_flag_by_class={CLASS_NAMES[c]: rate(y == c, f["flag"]) for c in NORM if (y == c).any()},
                abnormal_sensitivity_flag=rate(isab, f["flag"]), total_images_flagged=dict(k=int(f["flag"].sum()), n=len(P), frac=float(f["flag"].mean())))
R, FL = {}, {}
for a, (nm, _, c, T) in ARMS.items():
    P = PR[a]; f = outputs(P, T); FL[a] = f
    for kind, pred in (("argmax", f["argmax"]), ("override", f["lab"])):
        cm = np.zeros((10, 10), int)
        for u, v in zip(y[scored], pred[scored]): cm[u, v] += 1
        pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(OUT / f"wbcbench_step2_confusion_{kind}_arm{a}.csv")
    R[a] = dict(name=nm, crop=c, own=metrics(P, T), argmax_recall={CLASS_NAMES[k]: rate(y == k, f["argmax"] == k) for k in range(10) if (y == k).any()},
                blasts_called_lymphocyte_argmax=int(((f["argmax"] == LY) & isb).sum()), accuracy_argmax=float((f["argmax"][scored] == y[scored]).mean()))
    if a in ("O", "R", "Ox", "Rx"): R[a]["fixed_2d_locked_descriptive"] = metrics(P, T2D); R[a]["fixed_cel26_descriptive"] = metrics(P, T_CEL26)
NB, SEED = 5000, 20261120
def paired(first, second, key, mask):
    a, b = FL[first][key][mask], FL[second][key][mask]; d = b.astype(float) - a.astype(float); cl = CL[mask]
    u, inv = np.unique(cl, return_inverse=True); G = len(u); sd, sn = np.bincount(inv, d, G), np.bincount(inv, None, G)
    rng = np.random.default_rng(SEED); bs = np.empty(NB); be = np.empty(NB); fm = sd / sn
    for i in range(NB):
        ix = rng.integers(0, G, G); bs[i] = sd[ix].sum() / sn[ix].sum(); be[i] = fm[ix].mean()
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum()); n = n01 + n10; k = min(n01, n10)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return dict(first_rate=float(a.mean()), second_rate=float(b.mean()), diff_second_minus_first=float(d.mean()),
                film_bootstrap_ci95=[float(x) for x in np.percentile(bs, [2.5, 97.5])], films_contributing=int(G),
                films_with_discordance=int((np.bincount(inv, np.abs(d), G) > 0).sum()), equal_film_diff=float(fm.mean()),
                equal_film_ci95=[float(x) for x in np.percentile(be, [2.5, 97.5])], mcnemar=dict(first_only=n10, second_only=n01, p_exact=p))
PAIRS = [("R", "O"), ("A", "O"), ("A", "R"), ("Ox", "O"), ("Rx", "R"), ("R", "Rx"), ("O", "Ox"), ("C", "D")]
MET = [("review_queue_true_blast_recall", "flag", isb), ("hard_blast_cutoff", "cut", isb), ("argmax_override_blast", "ovr", isb), ("argmax_blast", "am", isb),
       ("normal_false_flag", "flag", isn), ("lymphocyte_false_flag", "flag", isly)]
PAIRED = {f"{z}_minus_{x}": {mn: paired(x, z, key, mk) for mn, key, mk in MET} for x, z in PAIRS}
REPRO = dict(A=dict(path_k=int((FL["A"]["cut"] | FL["A"]["am"])[isb].sum()), expected_path=856, normal_flag_k=int(FL["A"]["flag"][isn].sum()), expected_normal=650),
             C=dict(path_k=int((FL["C"]["cut"] | FL["C"]["am"])[isb].sum()), expected_path=664), D=dict(path_k=int((FL["D"]["cut"] | FL["D"]["am"])[isb].sum()), expected_path=819))
S = dict(dataset="WBCBench 2026 pristine phase2_test", citation="Tian et al., ISBI 2026", n_total=int(len(labels)), n_scored=int(scored.sum()), n_blast=int(isb.sum()),
         n_normal=int(isn.sum()), n_lymphocyte=int(isly.sum()), films=int(CL.max()) + 1, films_with_blasts=int(len(np.unique(CL[isb]))),
         head_sha256={k: v[1] for k, v in HEADS.items()}, backbone_sha256=CK_SHA, thresholds=dict(A=T2D, O=TO, R=TR, CEL26=T_CEL26),
         arms=R, paired=PAIRED, reproduction_check=REPRO, prereg_sha256_prefix="335f1bde",
         notes=["aggregate only", "paired film-level cluster bootstrap on patient_hash, 5000 reps, seed 20261120", "fixed-threshold swaps descriptive only", "PC/PLY unscored"],
         disclaimer=DISCLAIMER)
json.dump(S, open(OUT / "wbcbench_step2_summary.json", "w"), indent=1, default=float)
print("REPRO", REPRO)
for a in ARMS: print(a, ARMS[a][0], {k: round(R[a]["own"][k]["rate"], 4) for k in ("review_queue_true_blast_recall", "hard_blast_cutoff_blast_recall", "argmax_override_blast_recall", "normal_false_flag", "lymphocyte_false_flag")})
pr = PAIRED["O_minus_R"]["review_queue_true_blast_recall"]; print("PRIMARY O-R review-queue blast recall", round(pr["diff_second_minus_first"], 4), pr["film_bootstrap_ci95"])
print("DONE.", DISCLAIMER, flush=True)
