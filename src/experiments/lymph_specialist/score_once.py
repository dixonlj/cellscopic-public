# CEL-32 single-look scorer. For research and education use only — not for diagnosis.
# Usage: python3 score_once.py {wbcbench|ku|lld} <expected head_frozen.npz sha256> <expected head_frozen.json sha256>
# Aggregate outputs only (no per-cell rows). Refuses to re-score a set.
import numpy as np, pandas as pd, json, hashlib, sys, os, math
C_ = os.environ.get("CELLSCOPIC_ROOT", "data_local"); D = os.environ.get("LSP_DIR", "runs_local/lymph_specialist"); FZ = f"{D}/frozen"; RS = f"{D}/results"; os.makedirs(RS, exist_ok=True)
SET, SH_NPZ, SH_JSON = sys.argv[1], sys.argv[2], sys.argv[3]
assert not os.path.exists(f"{RS}/{SET}_summary.json"), "already scored once - single-look rule"
for f, s in (("head_frozen.npz", SH_NPZ), ("head_frozen.json", SH_JSON)):
    assert hashlib.sha256(open(f"{FZ}/{f}", "rb").read()).hexdigest() == s, f"{f} hash mismatch - abort"
print("frozen head hashes verified", flush=True)
Z = np.load(f"{FZ}/head_frozen.npz"); HJ = json.load(open(f"{FZ}/head_frozen.json")); t, t2, tadd = HJ["t"], HJ["t2"], HJ["t_add"]
CN = ["SNE", "band", "LY", "MO", "EO", "BA", "IG", "erythroblast", "blast", "reactive_LY"]
NB, SEED = 5000, 20261120
extra = {}
if SET == "wbcbench":
    W = os.environ.get("LSP_WBCB_WORK", "work_local/lsp/wbcb"); F = np.load(f"{W}/wbcb_feats_PRIVATE.npy"); P = np.load(f"{W}/wbcb_probs2d_PRIVATE.npy"); y = np.load(f"{W}/wbcb_y_PRIVATE.npy"); cl = np.load(f"{W}/wbcb_film_PRIVATE.npy")
    ok = np.load(f"{W}/wbcb_ok.npy"); assert ok.all(); unit = "film (patient_hash)"
elif SET == "ku":
    d = f"{C_}/anomaly_test/feats"; F = np.load(f"{d}/ku_feats.npy"); P = np.load(f"{d}/ku_probs2d.npy"); m = pd.read_csv(f"{d}/ku_meta_PRIVATE.csv")
    L = {"neutrophil_segmented": 0, "neutrophil_band": 1, "lymphocyte": 2, "monocyte": 3, "eosinophil": 4, "basophil": 5, "immature_granulocyte": 6, "erythroblast": 7, "blast": 8, "reactive_lymphocyte": 9}
    y = m.level2.map(L).fillna(-9).astype(int).values; cl = pd.factorize(m.patient_id.astype(str))[0]; unit = "patient"
else:
    d = f"{C_}/monoblast_head/out/lld_dec3"; F = np.load(f"{d}/lld_feats.npy"); P = np.load(f"{d}/lld_probs2d.npy"); m = pd.read_csv(f"{d}/lld_meta_PRIVATE.csv")
    BL = ["myeloblast", "lymphoblast", "monoblast", "promonocyte", "abnormal promyelocyte"]
    L = {"lymphocyte": 2, "neutrophil": 0, "monocyte": 3, "eosinophil": 4, "basophil": 5, "myelocyte": 6, "metamyelocyte": 6, **{b: 8 for b in BL}}
    y = m.lld_class.map(L).fillna(-1).astype(int).values; cl = pd.factorize(m.patient.astype(str))[0]; unit = "patient (from filename, unconfirmed)"; sub = m.lld_class.values
P = P.astype(np.float64)
def xin(F, P): return np.hstack([F.astype(np.float32), P[:, [8]], P[:, [6, 7, 8, 9]].sum(1, keepdims=True), P[:, [2]], P[:, [9]]])
X = (xin(F, P) - Z["mean"]) / Z["scale"]
def sm(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
q = sm(X @ Z["coef3"].T + Z["int3"]); q2 = 1 / (1 + np.exp(-(X @ Z["coef2"].T + Z["int2"]).ravel()))
pb, pab, am = P[:, 8], P[:, [6, 7, 8, 9]].sum(1), P.argmax(1)
gate = np.isin(am, [2, 8, 9]) | ((pb >= 0.0675) & (pb <= 0.27))
def run2d(k=1.0):
    cut = pb >= 0.135 * k; flag = (pab >= 0.585 * k) | cut; lab = np.where(cut, 8, am); return flag, cut, lab
def runS(k=1.0):
    flag, cut, lab = run2d(k); act = gate & flag & (q[:, 2] < t); rem = act & (q[:, 0] >= q[:, 1]); rel = act & ~rem
    lab = lab.copy(); lab[rem] = 2; lab[rel] = 9; return flag & ~rem, cut & ~act, lab, act, rem, rel
f2, c2, l2 = run2d(); fS, cS, lS, act, rem, rel = runS()
isb, isn, isly, isr = y == 8, np.isin(y, [0, 1, 2, 3, 4, 5]), y == 2, y == 9; isab = np.isin(y, [6, 7, 8, 9])
def wil(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k / n; dd = 1 + z * z / n; c = (p + z * z / (2 * n)) / dd; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / dd; return [round(c - h, 4), round(c + h, 4)]
def rate(mask, fl): k, n = int(fl[mask].sum()), int(mask.sum()); return dict(k=k, n=n, rate=(round(k / n, 4) if n else None), wilson95=wil(k, n))
def paired(mask, a, b):
    if mask.sum() == 0: return None
    dlt = b[mask].astype(float) - a[mask].astype(float); u, inv = np.unique(cl[mask], return_inverse=True); G = len(u)
    sd, sn = np.bincount(inv, dlt, G), np.bincount(inv, None, G); rng = np.random.default_rng(SEED); bs = np.empty(NB)
    for i in range(NB): ix = rng.integers(0, G, G); bs[i] = sd[ix].sum() / sn[ix].sum()
    return dict(diff=round(float(dlt.mean()), 5), cluster_boot95=[round(float(x), 5) for x in np.percentile(bs, [2.5, 97.5])], clusters=int(G),
                lost_or_removed=int((a[mask] & ~b[mask]).sum()), added=int((~a[mask] & b[mask]).sum()))
def block(fl, ct, lb):
    return dict(review_queue_blast_recall=rate(isb, fl), hard_cutoff_blast_recall=rate(isb, ct), override_blast_recall=rate(isb, lb == 8),
                normal_false_flag=rate(isn, fl), ly_false_flag=rate(isly, fl), reactive_flag=rate(isr, fl), reactive_called_blast_hardcut=rate(isr, ct),
                reactive_called_blast_label=rate(isr, lb == 8), abnormal_sensitivity=rate(isab, fl),
                per_class_override_recall={CN[c]: rate(y == c, lb == c) for c in range(10) if (y == c).any()})
S = dict(set=SET, cluster_unit=unit, n=int(len(y)), clusters=int(cl.max() + 1), blast_clusters=int(len(np.unique(cl[isb]))), t=t, C=HJ["C"],
         gated=dict(n=int(gate.sum()), share_by_class={CN[c]: round(float(gate[y == c].mean()), 4) for c in range(10) if (y == c).any()}),
         actions=dict(acted=int(act.sum()), flags_removed=int(rem.sum()), relabelled_reactive=int(rel.sum()), removed_with_2d_pblast_ge_0_90=int((rem & (pb >= 0.90)).sum())),
         model_2d=block(f2, c2, l2), S_minus=block(fS, cS, lS))
S["paired_S_minus_vs_2d"] = {nm: paired(mk, a, b) for nm, mk, a, b in [("review_queue_blast_recall", isb, f2, fS), ("hard_cutoff_blast_recall", isb, c2, cS),
    ("ly_false_flag", isly, f2, fS), ("normal_false_flag", isn, f2, fS), ("reactive_flag", isr, f2, fS), ("reactive_called_blast_hardcut", isr, c2, cS), ("abnormal_sensitivity", isab, f2, fS)]}
# R3 matched recall
rS = fS[isb].mean() if isb.any() else None; r3 = None
if rS is not None:
    for k in np.round(np.arange(1.0, 8.0, 0.01), 2):
        fk, _, _ = run2d(k)
        if fk[isb].mean() <= rS + 1e-12:
            r3 = dict(k=float(k), recall_2d_k=rate(isb, fk), ly_ff_2d_k=rate(isly, fk), normal_ff_2d_k=rate(isn, fk), ly_ff_S=rate(isly, fS),
                      paired_ly_ff_S_minus_2dk=paired(isly, fk, fS), paired_normal_ff_S_minus_2dk=paired(isn, fk, fS)); break
S["R3_matched_recall"] = r3
# 5% normal false-flag operating point (descriptive)
best = None
for k in np.round(np.arange(0.01, 3.0, 0.01), 2):
    fk, _, _ = run2d(k); nf = fk[isn].mean() if isn.any() else 1
    if nf <= 0.05 and (best is None or nf > best[1]): best = (float(k), nf)
if best and isb.any():
    k = best[0]; fk, _, _ = run2d(k); fSk = runS(k)[0]
    S["op_5pct_normal_ff"] = dict(k=k, d2=dict(recall=rate(isb, fk), normal_ff=rate(isn, fk), ly_ff=rate(isly, fk)), S_minus=dict(recall=rate(isb, fSk), normal_ff=rate(isn, fSk), ly_ff=rate(isly, fSk)))
# exploratory S± and 2-class sensitivity
add = gate & ~fS & (q[:, 2] >= tadd) if tadd is not None else np.zeros(len(y), bool); fpm = fS | add
S["exploratory_S_plusminus"] = dict(t_add=tadd, recall=rate(isb, fpm), ly_ff=rate(isly, fpm), normal_ff=rate(isn, fpm))
if t2 is not None:
    a2 = gate & f2 & (q2 < t2) & (am == 2); f2c = f2 & ~a2
    S["sensitivity_2class"] = dict(t2=t2, recall=rate(isb, f2c), ly_ff=rate(isly, f2c), normal_ff=rate(isn, f2c), reactive_flag=rate(isr, f2c))
if SET == "lld":
    S["lld_by_class"] = {c: dict(n=int((sub == c).sum()), d2=rate(sub == c, f2), S_minus=rate(sub == c, fS)) for c in BL + ["lymphocyte", "atypical lymphocyte", "monocyte"]}
    S["lld_paired_pooled_blast"] = paired(isb, f2, fS); S["lld_paired_atypical_ly"] = paired(sub == "atypical lymphocyte", f2, fS)
# confusion matrices (aggregate)
sc_ = y >= 0
for nm, lb in (("2d", l2), ("S_minus", lS)):
    cm = np.zeros((10, 10), int)
    for u, v in zip(y[sc_], lb[sc_]): cm[u, v] += 1
    pd.DataFrame(cm, index=CN, columns=CN).to_csv(f"{RS}/{SET}_confusion_override_{nm}.csv")
grp = np.select([y == 2, y == 9, y == 8], ["true_LY", "true_reactive", "true_blast"], "true_other")
pd.crosstab(grp[gate], np.array(["pred_N", "pred_R", "pred_B"])[q[gate].argmax(1)]).to_csv(f"{RS}/{SET}_specialist3_confusion_gated.csv")
S["disclaimer"] = "For research and education use only — not for diagnosis."; S["head_sha256"] = dict(npz=SH_NPZ, json=SH_JSON)
json.dump(S, open(f"{RS}/{SET}_summary.json", "w"), indent=1, default=str)
print(json.dumps({k: S[k] for k in ("set", "t", "actions")}, default=str)); print("SAVED", SET)
