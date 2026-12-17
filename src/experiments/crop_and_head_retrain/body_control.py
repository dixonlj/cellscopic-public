# ======== Cellscopic CEL-28 control (PREREG_CONTROL sha e0271277): WBCBench, old-crop vs R1-crop features x 2d head vs CEL-26 head. ========
# For research and education use only — not for diagnosis.
# Data: Xin-Tian/wbcbench2026 (WBCBench 2026 Data Use Licence v1.0: non-commercial research/teaching, no redistribution).
# Cite Tian et al., ISBI 2026, doi:10.1109/ISBI61048.2026.11515899. Internet OFF. Outputs AGGREGATE ONLY (no images, per-cell rows or IDs).
import base64, math
from collections import Counter
import pyarrow.parquet as pq
from torch.utils.data import Dataset, DataLoader
hb = base64.b64decode(HEAD_B64); assert hashlib.sha256(hb).hexdigest() == HEAD_SHA, "frozen head hash mismatch"
NEW = nn.Sequential(nn.LayerNorm(1536), nn.Dropout(0.1), nn.Linear(1536, 10)); NEW.load_state_dict(torch.load(io.BytesIO(hb), map_location="cpu")); NEW.eval()
H2D = MODEL.head; H2D.eval()
print("FROZEN HEAD VERIFIED", HEAD_SHA[:12], "| 2d head from verified checkpoint", flush=True)
T2D = dict(blast=0.135, abnormal=0.585, review=0.10); TNEW = NEW_T
BLAST, IG, LY = 8, 6, 2; ABN = [6, 7, 8, 9]; NORM = [0, 1, 2, 3, 4, 5]
WB_MAP = {"SNE": 0, "BNE": 1, "LY": 2, "MO": 3, "EO": 4, "BA": 5, "MMY": 6, "MY": 6, "PMY": 6, "BL": 8, "VLY": 9}
PARQ = sorted(INP.rglob("wbcbench2026_pristine_phase2_test.parquet"))[0]
sch = pq.read_schema(PARQ); print("PARQUET COLUMNS:", [(f.name, str(f.type)[:20]) for f in sch], flush=True)
KEYS = ["film", "slide", "smear", "case", "patient", "subject", "specimen", "sample"]; BASE = {"image", "label", "wbcbench_split", "severity"}
cand = [n for n in sch.names if n not in BASE]; ckey = None
for kw in KEYS:
    hit = [n for n in cand if kw in n.lower()]
    if hit: ckey = hit[0]; break
cols = ["image", "label", "wbcbench_split", "severity"] + ([ckey] if ckey else [])
tab = pq.read_table(PARQ, columns=cols).to_pandas()
assert set(tab.wbcbench_split) == {"phase2_test"} and set(tab.severity) == {"pristine"}
labels = tab["label"].astype(str).values; imgs = [d["bytes"] for d in tab["image"]]
CL_NAME, CL = None, None
if ckey is not None:
    cc = tab[ckey].astype(str).values; nu = len(set(cc))
    if 2 <= nu <= len(cc) // 5: CL_NAME, CL = ckey, pd.factorize(cc)[0]
    print("film-key candidate:", ckey, "distinct:", nu, "usable:", CL is not None, flush=True)
else: print("no film/slide key column found", flush=True)
del tab; print("WBCBench n", len(labels), dict(Counter(labels)), flush=True)
def pil_of(b):
    with Image.open(io.BytesIO(b)) as im: return im.convert("RGB")
class DS(Dataset):
    def __len__(self): return len(imgs)
    def __getitem__(self, i):
        im = pil_of(imgs[i]); arr = np.array(im); H, W = arr.shape[:2]
        old = to_tensor(jpeg92(cell_centered_crop(im)[0]))
        s = 0.5 * min(H, W); box = (W / 2 - s / 2, H / 2 - s / 2, W / 2 + s / 2, H / 2 + s / 2); p = new_params_r1(arr, box, True)
        return old, to_tensor(jpeg92(square(arr, p[0], p[1], p[2]))), bool(p[3])
PR = {k: [] for k in "ABCD"}; CAND = []; t0 = time.time()
with torch.no_grad():
    for bi, (xo, xn, c) in enumerate(DataLoader(DS(), batch_size=16, shuffle=False, num_workers=3)):
        fo = MODEL.features(xo); fn = MODEL.features(xn)
        PR["A"].append(torch.softmax(H2D(fo), 1).numpy()); PR["B"].append(torch.softmax(H2D(fn), 1).numpy())
        PR["C"].append(torch.softmax(NEW(fn), 1).numpy()); PR["D"].append(torch.softmax(NEW(fo), 1).numpy()); CAND.append(c.numpy())
        if bi % 25 == 0: print(f"  {(bi+1)*16}/{len(imgs)} {time.time()-t0:.0f}s", flush=True)
PR = {k: np.concatenate(v) for k, v in PR.items()}; CAND = np.concatenate(CAND); del imgs
ARMS = {"A": ("old 2d (old crop, 2d head)", "2d", T2D), "B": ("2d head on R1 crop", "2d", T2D), "C": ("new head on R1 crop", "new", TNEW), "D": ("new head on OLD crop (control)", "new", TNEW)}
y = np.array([WB_MAP.get(l, -9) for l in labels]); scored = y >= 0
isb = y == BLAST; isn = np.isin(y, NORM); isly = y == LY; isab = np.isin(y, ABN)
def wilson(k, n, z=1.96):
    if n == 0: return [float("nan")] * 2
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return [c - h, c + h]
def rate(mask, flag): k, n = int(flag[mask].sum()), int(mask.sum()); return dict(k=k, n=n, rate=k / n if n else float("nan"), ci95=wilson(k, n))
def flags(P, T):
    cut = P[:, BLAST] >= T["blast"]; am = P.argmax(1) == BLAST
    return dict(cut=cut, path=cut | am, flag=(P[:, ABN].sum(1) >= T["abnormal"]) | cut, rev=(P[:, BLAST] + P[:, IG]) >= T["review"])
def metrics(P, T):
    f = flags(P, T); n_all = len(P)
    return dict(cutoffs=T, blast_recall_score_cutoff_hits=rate(isb, f["cut"]), blast_recall_threshold_path=rate(isb, f["path"]),
                blast_review_queue_recall_flag_rule=rate(isb, f["flag"]), normal_false_flag=rate(isn, f["flag"]), lymphocyte_false_flag=rate(isly, f["flag"]),
                total_images_flagged=dict(k=int(f["flag"].sum()), n=n_all, frac=float(f["flag"].mean())),
                abnormal_sensitivity_flag_rule_scored=rate(isab, f["flag"]),
                review_rule_blast_recall=rate(isb, f["rev"]), review_rule_normal_rate=rate(isn, f["rev"]), review_rule_total_images=int(f["rev"].sum()))
R = {}; FL = {}
for a, (nm, hd, own) in ARMS.items():
    P = PR[a]; sw = TNEW if hd == "2d" else T2D; pa = P.argmax(1)
    cm = np.zeros((10, 10), int)
    for u, v in zip(y[scored], pa[scored]): cm[u, v] += 1
    pd.DataFrame(cm).to_csv(OUT / f"wbcbench_confusion_argmax_arm{a}.csv")
    R[a] = dict(name=nm, head=hd, argmax_recall={CLASS_NAMES[c]: rate(y == c, pa == c) for c in range(10) if (y == c).any()},
                blasts_called_lymphocyte_argmax=int(((pa == LY) & isb).sum()), accuracy_argmax=float((pa[scored] == y[scored]).mean()),
                own_cutoffs=metrics(P, own), swapped_cutoffs=metrics(P, sw)); FL[a] = flags(P, own)
def mcnemar(a, b):
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum()); n = n01 + n10
    if n == 0: return dict(first_only=n10, second_only=n01, p_exact=1.0)
    k = min(n01, n10); return dict(first_only=n10, second_only=n01, p_exact=min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n))
NB, SEED = 5000, 20261120
def boot(cl, d):
    u, inv = np.unique(cl, return_inverse=True); G = len(u); s, n = np.bincount(inv, d, G), np.bincount(inv, None, G); rng = np.random.default_rng(SEED); out = np.empty(NB)
    for i in range(NB): ix = rng.integers(0, G, G); out[i] = s[ix].sum() / n[ix].sum()
    return [float(x) for x in np.percentile(out, [2.5, 97.5])], int(G)
PAIRS = [("A", "D"), ("A", "B"), ("D", "C"), ("B", "C"), ("A", "C")]; PAIRED = {}
for x, z in PAIRS:
    r = {}
    for mname, key, mask in (("blast_threshold_path", "path", isb), ("blast_review_queue_flag", "flag", isb), ("blast_score_cutoff_hits", "cut", isb), ("normal_false_flag", "flag", isn)):
        a, b = FL[x][key][mask], FL[z][key][mask]; d = b.astype(float) - a.astype(float)
        e = dict(first_rate=float(a.mean()), second_rate=float(b.mean()), diff=float(d.mean()), **mcnemar(a, b))
        e["bootstrap_image_level"] = dict(zip(("ci95", "clusters"), boot(np.arange(int(mask.sum())), d)))
        if CL is not None and mname != "normal_false_flag": e["bootstrap_film_level"] = dict(zip(("ci95", "clusters"), boot(CL[mask], d)), key=CL_NAME)
        r[mname] = e
    PAIRED[f"{x}_vs_{z}"] = r
EXPECT = {"A": dict(path=856, flag_normal=650), "B": dict(path=851, flag_normal=1323), "C": dict(path=664, flag_normal=784)}   # CEL-26 counts
REPRO = {a: dict(path_blast_k=R[a]["own_cutoffs"]["blast_recall_threshold_path"]["k"], expected=v["path"], normal_flag_k=R[a]["own_cutoffs"]["normal_false_flag"]["k"], expected_normal=v["flag_normal"]) for a, v in EXPECT.items()}
S = dict(dataset="WBCBench 2026 pristine phase2_test (current labels)", n_total=int(len(labels)), n_scored=int(scored.sum()), n_blast=int(isb.sum()), n_normal=int(isn.sum()), n_lymphocyte=int(isly.sum()),
         support={k: int(v) for k, v in Counter(labels).items()}, r1_candidate_rate=float(CAND.mean()), head_sha256=HEAD_SHA, backbone_sha256=CK_SHA, film_key=dict(column=CL_NAME, found=CL is not None),
         arms=R, paired=PAIRED, reproduction_check_vs_CEL26=REPRO, prereg_control_sha256_prefix="e0271277",
         notes=["aggregate only", "swapped cutoffs descriptive only", "PC/PLY unscored except in total images flagged"], disclaimer=DISCLAIMER)
json.dump(S, open(OUT / "wbcbench_control_summary.json", "w"), indent=1, default=float)
print("REPRO", REPRO)
for a in "ABCD": print(a, ARMS[a][0], {k: R[a]["own_cutoffs"][k]["rate"] if isinstance(R[a]["own_cutoffs"][k], dict) and "rate" in R[a]["own_cutoffs"][k] else R[a]["own_cutoffs"][k] for k in ("blast_recall_threshold_path", "blast_review_queue_recall_flag_rule", "normal_false_flag")})
print("DONE.", DISCLAIMER, flush=True)
