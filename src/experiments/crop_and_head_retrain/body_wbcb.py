# ======== Cellscopic head-only retrain (PREREG sha e46edf3e) — PRIMARY TEST: WBCBench 2026 pristine phase2_test, scored ONCE. ========
# For research and education use only — not for diagnosis.
# Data: Xin-Tian/wbcbench2026 (WBCBench 2026 Data Use Licence v1.0: non-commercial research/teaching, no redistribution).
# Cite Tian et al., ISBI 2026, doi:10.1109/ISBI61048.2026.11515899. Internet OFF. Outputs AGGREGATE ONLY (no images, rows or IDs).
import base64, math
from collections import Counter
import pyarrow.parquet as pq
from torch.utils.data import Dataset, DataLoader
hb = base64.b64decode(HEAD_B64); assert hashlib.sha256(hb).hexdigest() == HEAD_SHA, "frozen head hash mismatch"
NEW = nn.Sequential(nn.LayerNorm(1536), nn.Dropout(0.1), nn.Linear(1536, 10)); NEW.load_state_dict(torch.load(io.BytesIO(hb), map_location="cpu")); NEW.eval()
print("FROZEN HEAD VERIFIED", HEAD_SHA[:12], "thresholds", NEW_T, flush=True)
OLD_T = dict(blast=0.135, abnormal=0.585, review=0.10)   # 2d locked (summary.json)
BLAST, IG, LY = C2I["blast"], C2I["immature_granulocyte"], C2I["lymphocyte"]; ABN = [6, 7, 8, 9]; NORM = [0, 1, 2, 3, 4, 5]
WB_MAP = {"SNE": "neutrophil_segmented", "BNE": "neutrophil_band", "LY": "lymphocyte", "MO": "monocyte", "EO": "eosinophil", "BA": "basophil",
          "MMY": "immature_granulocyte", "MY": "immature_granulocyte", "PMY": "immature_granulocyte", "BL": "blast", "VLY": "reactive_lymphocyte"}
PARQ = sorted(INP.rglob("wbcbench2026_pristine_phase2_test.parquet"))[0]
tab = pq.read_table(PARQ, columns=["image", "label", "wbcbench_split", "severity"]).to_pandas()
assert set(tab.wbcbench_split) == {"phase2_test"} and set(tab.severity) == {"pristine"}
labels = tab["label"].astype(str).values; imgs = [d["bytes"] for d in tab["image"]]; del tab
print("WBCBench n", len(labels), dict(Counter(labels)), flush=True)
def pil_of(b):
    with Image.open(io.BytesIO(b)) as im: return im.convert("RGB")
class DS(Dataset):
    def __len__(self): return len(imgs)
    def __getitem__(self, i):
        im = pil_of(imgs[i]); arr = np.array(im); H, W = arr.shape[:2]
        old = to_tensor(jpeg92(cell_centered_crop(im)[0]))              # exact 2d eval path (no open_rgb thumbnail, as in 2d's WBCBench kernel)
        s = 0.5 * min(H, W); box = (W / 2 - s / 2, H / 2 - s / 2, W / 2 + s / 2, H / 2 + s / 2); p = new_params_r1(arr, box, True)
        new = to_tensor(jpeg92(square(arr, p[0], p[1], p[2])))
        return old, new, bool(p[3])
PO, PN2d, PNEW, CAND = [], [], [], []; t0 = time.time()
with torch.no_grad():
    for bi, (xo, xn, c) in enumerate(DataLoader(DS(), batch_size=16, shuffle=False, num_workers=3)):
        fo = MODEL.features(xo); fn = MODEL.features(xn)
        PO.append(torch.softmax(MODEL.head(fo), 1).numpy()); PN2d.append(torch.softmax(MODEL.head(fn), 1).numpy()); PNEW.append(torch.softmax(NEW(fn), 1).numpy()); CAND.append(c.numpy())
        if bi % 25 == 0: print(f"  {(bi+1)*16}/{len(imgs)} {time.time()-t0:.0f}s", flush=True)
PO, PN2d, PNEW, CAND = map(np.concatenate, (PO, PN2d, PNEW, CAND)); del imgs
scored = np.isin(labels, list(WB_MAP)); y = np.array([C2I[WB_MAP[l]] if l in WB_MAP else -9 for l in labels])
isb, isn = y == BLAST, np.isin(y, NORM); isab = np.isin(y, ABN); isab_all = np.isin(labels, ["MMY", "MY", "PMY", "BL", "VLY", "PC", "PLY"])
def wilson(k, n, z=1.96):
    if n == 0: return [float("nan")] * 2
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return [c - h, c + h]
def rate(mask, flag): k, n = int(flag[mask].sum()), int(mask.sum()); return dict(k=k, n=n, rate=k / n if n else float("nan"), ci95=wilson(k, n))
def arm(P, T):
    pa = P.argmax(1); pt = pa.copy(); pt[P[:, BLAST] >= T["blast"]] = BLAST
    flag = (P[:, ABN].sum(1) >= T["abnormal"]) | (P[:, BLAST] >= T["blast"]); rev = (P[:, BLAST] + P[:, IG]) >= T["review"]
    rec = {CLASS_NAMES[c]: rate(y == c, pa == c) for c in range(10) if (y == c).any()}
    rec_t = {CLASS_NAMES[c]: rate(y == c, pt == c) for c in range(10) if (y == c).any()}
    cm = np.zeros((10, 10), int)
    for a, b in zip(y[scored], pa[scored]): cm[a, b] += 1
    cmt = np.zeros((10, 10), int)
    for a, b in zip(y[scored], pt[scored]): cmt[a, b] += 1
    out = dict(per_class_recall_argmax=rec, per_class_recall_blast_threshold=rec_t,
               blast_sensitivity_threshold_path=rate(isb, pt == BLAST), blast_sensitivity_argmax=rate(isb, pa == BLAST),
               blast_precision_threshold=float((y[pt == BLAST] == BLAST).mean()) if (pt == BLAST).any() else None,
               abnormal_sensitivity_flag_rule_scored=rate(isab, flag), abnormal_sensitivity_flag_rule_incl_PC_PLY=rate(isab_all, flag),
               normal_fpr_flag_rule=rate(isn, flag), lymphocyte_false_flag=rate(y == LY, flag),
               review_flag_blast_sens=rate(isb, rev), review_flag_normal_fpr=rate(isn, rev),
               blasts_called_lymphocyte_argmax=int(((pa == LY) & isb).sum()), vly_called_blast_argmax=int(((labels == "VLY") & (pa == BLAST)).sum()),
               macro_recall_argmax=float(np.mean([v["rate"] for v in rec.values()])), accuracy_argmax=float((pa[scored] == y[scored]).mean()))
    return out, cm, cmt, flag, pt == BLAST
R = {}; FL = {}
for name, P, T in (("old_2d", PO, OLD_T), ("new_head_R1", PNEW, NEW_T), ("ref_2dhead_on_R1crop", PN2d, OLD_T)):
    out, cm, cmt, flag, bl = arm(P, T); R[name] = out; FL[name] = (flag, bl)
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(OUT / f"wbcbench_confusion_argmax_{name}.csv")
    pd.DataFrame(cmt, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(OUT / f"wbcbench_confusion_blastthr_{name}.csv")
def mcnemar(a, b):
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum()); n = n01 + n10
    if n == 0: return dict(old_only=n10, new_only=n01, p=1.0)
    k = min(n01, n10); p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n); return dict(old_only=n10, new_only=n01, p_exact=p)
PAIRED = dict(blast_threshold_path=mcnemar(FL["old_2d"][1][isb], FL["new_head_R1"][1][isb]),
              abnormal_flag_scored=mcnemar(FL["old_2d"][0][isab], FL["new_head_R1"][0][isab]),
              normal_false_flag=mcnemar(FL["old_2d"][0][isn], FL["new_head_R1"][0][isn]))
S = dict(dataset="WBCBench 2026 pristine phase2_test (current labels)", n_total=int(len(labels)), n_scored=int(scored.sum()),
         support={k: int(v) for k, v in Counter(labels).items()}, r1_candidate_rate=float(CAND.mean()),
         head_sha256=HEAD_SHA, backbone_sha256=CK_SHA, new_thresholds=NEW_T, old_thresholds=OLD_T, arms=R, paired_mcnemar=PAIRED,
         notes=["scored once, after the head and thresholds were frozen", "erythroblast has no WBCBench counterpart", "MMY/MY/PMY pooled as IG; VLY scored as reactive_lymphocyte",
                "abnormal (scored) = IG + blast + VLY; PC/PLY counted only in the incl. row", "films, not patients: CIs are image-level Wilson"], disclaimer=DISCLAIMER)
json.dump(S, open(OUT / "wbcbench_newhead_summary.json", "w"), indent=1, default=float)
print(json.dumps(dict(old=R["old_2d"]["per_class_recall_argmax"], new=R["new_head_R1"]["per_class_recall_argmax"]), default=float)[:3000])
print(json.dumps({k: {m: R[k][m] for m in ("blast_sensitivity_threshold_path", "abnormal_sensitivity_flag_rule_scored", "normal_fpr_flag_rule")} for k in R}, default=float))
print("PAIRED", PAIRED, "\nDONE.", DISCLAIMER, flush=True)
