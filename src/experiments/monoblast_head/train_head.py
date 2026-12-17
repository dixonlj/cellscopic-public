# Train + freeze the MoB-vs-MO head per PREREG.md (CytologIA only). For research and education use only — not for diagnosis.
import os, json, hashlib, math, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
R = Path(os.environ.get("CELLSCOPIC_ROOT", "data_local")); H = R / "monoblast_head"; SEED = 20261120
ABN = [6, 7, 8, 9]
def rule2d(P): return (P[:, ABN].sum(1) >= 0.585) | (P[:, 8] >= 0.135)
def load(meta, feats, probs, labels):
    m = pd.read_csv(meta); F = np.load(feats); P = np.load(probs)
    k = (m["mode"] == "auto") & (m.grp == "single") & m.label.isin(labels) & m.ok
    return m[k].reset_index(drop=True), F[k.values], P[k.values]
parts = [load(R/"cytologia_mono/out/cytologia_mono_meta_PRIVATE.csv", R/"cytologia_mono/out/cytologia_mono_feats.npy", R/"cytologia_mono/out/cytologia_mono_probs2d.npy", ["MO", "MoB", "PNN"]),
         load(R/"cytologia_myeloid/out/cytologia_myeloid_meta_PRIVATE.csv", R/"cytologia_myeloid/out/cytologia_myeloid_feats.npy", R/"cytologia_myeloid/out/cytologia_myeloid_probs2d.npy", ["MoB"]),
         load(H/"out/feats/cyto_mo_rest_meta_PRIVATE.csv", H/"out/feats/cyto_mo_rest_feats.npy", H/"out/feats/cyto_mo_rest_probs2d.npy", ["MO"])]
M = pd.concat([p[0] for p in parts], ignore_index=True); F = np.vstack([p[1] for p in parts]); P = np.vstack([p[2] for p in parts])
assert not M.NAME.duplicated().any()
def X_of(F, P): return np.hstack([F, P[:, [8]], P[:, ABN].sum(1, keepdims=True)])
tr = M.label.isin(["MO", "MoB"]).values; Xtr = X_of(F[tr], P[tr]); y = (M.label[tr] == "MoB").values.astype(int); f2 = rule2d(P[tr])
print("train n", len(y), "MoB", y.sum(), "MO", (1 - y).sum())
def thr_for(h, y, f2, target=0.90):
    mob = y == 1; need = math.ceil(target * mob.sum()) - int(f2[mob].sum())
    if need <= 0: return np.inf
    cand = np.sort(h[mob & ~f2])[::-1]
    return cand[need - 1] if need <= len(cand) else None
skf = StratifiedKFold(5, shuffle=True, random_state=SEED); res = []; oofs = {}
for C in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]:
    oof = np.zeros(len(y))
    for a, b in skf.split(Xtr, y):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
        pipe.fit(Xtr[a], y[a]); oof[b] = pipe.predict_proba(Xtr[b])[:, 1]
    t = thr_for(oof, y, f2); fl = f2 | (oof >= t)
    r = dict(C=C, t=float(t), oof_auc_head=roc_auc_score(y, oof), mob_sens=fl[y == 1].mean(), mo_ff=fl[y == 0].mean(),
             mob_sens_2d=f2[y == 1].mean(), mo_ff_2d=f2[y == 0].mean()); res.append(r); oofs[C] = oof; print(r, flush=True)
R_ = pd.DataFrame(res); best = R_.sort_values(["mo_ff", "C"]).iloc[0]; C, t = float(best.C), float(best.t)
print("CHOSEN C", C, "t", t)
pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)).fit(Xtr, y)
sc, lr = pipe[0], pipe[1]
np.savez(H / "head_frozen.npz", mean=sc.mean_, scale=sc.scale_, coef=lr.coef_.ravel(), intercept=lr.intercept_, C=C, t=t)
json.dump(dict(C=C, threshold=t, inputs="1536-d frozen 2d embedding + P(blast) + P(abnormal), StandardScaler", n_MoB=int(y.sum()), n_MO=int((1 - y).sum()),
               cv=R_.to_dict("records"), note="For research and education use only — not for diagnosis."), open(H / "head_frozen.json", "w"), indent=1)
# CytologIA PNN added false flags (not in training)
pn = (M.label == "PNN").values; h_pn = pipe.predict_proba(X_of(F[pn], P[pn]))[:, 1]; f2p = rule2d(P[pn])
cyto = dict(cv_table=R_.to_dict("records"), chosen=dict(C=C, t=t), pnn_n=int(pn.sum()), pnn_ff_2d=float(f2p.mean()), pnn_ff_comb=float((f2p | (h_pn >= t)).mean()))
json.dump(cyto, open(H / "cytologia_cv_PRIVATE.json", "w"), indent=1, default=float); print(cyto["pnn_n"], cyto["pnn_ff_2d"], cyto["pnn_ff_comb"])
for f in ["head_frozen.npz", "head_frozen.json"]: print(f, hashlib.sha256(open(H / f, "rb").read()).hexdigest())
