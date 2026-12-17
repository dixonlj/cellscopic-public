# One-shot test of the FROZEN head on LLD + added false flags on KU. For research and education use only — not for diagnosis.
import os, json, hashlib, sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
R = Path(os.environ.get("CELLSCOPIC_ROOT", "data_local")); H = R / "monoblast_head"; SEED, NB = 20261120, 5000
EXPECT = sys.argv[1]  # sha256 of head_frozen.npz recorded in PROGRESS.md before this run
assert hashlib.sha256(open(H / "head_frozen.npz", "rb").read()).hexdigest() == EXPECT, "frozen head hash mismatch"
z = np.load(H / "head_frozen.npz"); t = float(z["t"]); ABN = [6, 7, 8, 9]
def rule2d(P): return (P[:, ABN].sum(1) >= 0.585) | (P[:, 8] >= 0.135)
def head(F, P):
    X = np.hstack([F, P[:, [8]], P[:, ABN].sum(1, keepdims=True)]); X = (X - z["mean"]) / z["scale"]
    return 1 / (1 + np.exp(-(X @ z["coef"] + z["intercept"][0])))
def wilson(k, n, zc=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + zc**2 / n; c = (p + zc**2 / (2 * n)) / d; h = zc * np.sqrt(p * (1 - p) / n + zc**2 / (4 * n * n)) / d
    return (c - h, c + h)
def boot_rate(x, g, rng):
    ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}; out = []
    for _ in range(NB):
        s = rng.choice(ug, len(ug)); ii = np.concatenate([idx[u] for u in s]); out.append(x[ii].mean())
    return np.percentile(out, [2.5, 97.5])
def boot_auc(s, y, g, rng):
    gp, gn = np.unique(g[y == 1]), np.unique(g[y == 0]); ip = {u: np.where((g == u) & (y == 1))[0] for u in gp}; inn = {u: np.where((g == u) & (y == 0))[0] for u in gn}; out = []
    for _ in range(NB):
        ii = np.concatenate([ip[u] for u in rng.choice(gp, len(gp))] + [inn[u] for u in rng.choice(gn, len(gn))]); out.append(roc_auc_score(y[ii], s[ii]))
    return np.percentile(out, [2.5, 97.5])
def rate_rows(name, f2, fc, g):
    rng = np.random.default_rng(SEED); n = len(f2); rows = []
    for lab, f in [("2d only", f2), ("2d + head", fc)]:
        k = int(f.sum()); w = wilson(k, n); b = boot_rate(f.astype(float), g, rng)
        rows.append(dict(set=name, rule=lab, n=n, patients=len(np.unique(g)), flagged=k, rate=k / n, wilson_lo=w[0], wilson_hi=w[1], boot_lo=b[0], boot_hi=b[1]))
    add = (fc & ~f2).astype(float); b = boot_rate(add, g, rng); w = wilson(int(add.sum()), n)
    rows.append(dict(set=name, rule="added by head", n=n, patients=len(np.unique(g)), flagged=int(add.sum()), rate=add.mean(), wilson_lo=w[0], wilson_hi=w[1], boot_lo=b[0], boot_hi=b[1]))
    return rows
out = {}; rows = []
for tag, base, nm in [("primary_auto", H / "out/feats", "lld_mono"), ("secondary_box13_dec3", H / "out/lld_dec3", "lld")]:
    m = pd.read_csv(base / f"{nm}_meta_PRIVATE.csv"); F = np.load(base / f"{nm}_feats.npy"); P = np.load(base / f"{nm}_probs2d.npy")
    k = (m.lld_class.isin(["monoblast", "promonocyte", "monocyte"]) & m.ok).values; m, F, P = m[k].reset_index(drop=True), F[k], P[k]
    h = head(F, P); f2 = rule2d(P); fc = f2 | (h >= t); g = m.patient.values
    for c in ["monoblast", "promonocyte", "monocyte"]:
        s = (m.lld_class == c).values
        for r in rate_rows(f"LLD {c}", f2[s], fc[s], g[s]): rows.append(dict(analysis=tag, **r))
    aucs = {}
    for pos in ["monoblast", "promonocyte"]:
        s = m.lld_class.isin([pos, "monocyte"]).values; y = (m.lld_class[s] == pos).values.astype(int)
        for sname, sc in [("head h", h[s]), ("2d P(blast)", P[s, 8])]:
            rng = np.random.default_rng(SEED); aucs[f"{pos} vs monocyte | {sname}"] = (roc_auc_score(y, sc), *boot_auc(sc, y, g[s], rng))
    out[tag] = dict(n=dict(m.lld_class.value_counts()), auc=aucs,
                    located=float(m.located.mean()) if "located" in m else None, center_in_box=float(m.center_in_box.mean()) if "center_in_box" in m else None)
# KU added false flags
km = pd.read_csv(R / "anomaly_test/feats/ku_meta_PRIVATE.csv"); KF = np.load(R / "anomaly_test/feats/ku_feats.npy"); KP = np.load(R / "anomaly_test/feats/ku_probs2d.npy")
ok = km.ok.values.astype(bool) if "ok" in km else np.ones(len(km), bool); km, KF, KP = km[ok].reset_index(drop=True), KF[ok], KP[ok]
kh = head(KF, KP); k2 = rule2d(KP); kc = k2 | (kh >= t); kg = km.patient_id.values
for nm, s in [("KU lymphocyte", km.y_mapped.values == 2), ("KU monocyte", km.y_mapped.values == 3), ("KU all normal classes (0-5)", km.y_mapped.isin([0, 1, 2, 3, 4, 5]).values), ("KU blast (recall)", km.y_mapped.values == 8)]:
    for r in rate_rows(nm, k2[s], kc[s], kg[s]): rows.append(dict(analysis="KU saved features (auto crop)", **r))
T = pd.DataFrame(rows); T.to_csv(H / "results_aggregate.csv", index=False)
json.dump(dict(threshold=t, lld=out), open(H / "results_aggregate.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else int(o) if isinstance(o, np.integer) else str(o))
pd.set_option("display.width", 250); print(T.round(4).to_string()); print(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else int(o)))
