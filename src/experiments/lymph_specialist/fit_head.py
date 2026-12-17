# CEL-32 fit + Asan threshold + freeze. For research and education use only — not for diagnosis.
# Python (sklearn LR on cached 2d features). Box CPU (light). PREREG sha e77c8201 (Amendments 1-2).
import numpy as np, pandas as pd, json, hashlib, glob, os, time, sys
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
T0 = time.time(); C_ = os.environ.get("CELLSCOPIC_ROOT", "data_local"); W = os.environ.get("LSP_WORK", "work_local/lsp"); D = os.environ.get("LSP_DIR", "runs_local/lymph_specialist"); FZ = f"{D}/frozen"; os.makedirs(FZ, exist_ok=True); os.makedirs(f"{D}/results", exist_ok=True)
SEED = 20261120; N_, R_, B_ = 0, 1, 2
def xin(F, P):  # 1536 emb + P(blast), P(abnormal), P(LY), P(reactive)
    P = P.astype(np.float32); return np.hstack([F.astype(np.float32), P[:, [8]], P[:, [6, 7, 8, 9]].sum(1, keepdims=True), P[:, [2]], P[:, [9]]])
rows = []  # (X, y, src, group, sub)
AMXL = []
# --- CytologIA new
d = f"{W}/out/cellscopic-lsp-cyto"; m = pd.read_csv(f"{d}/lsp_cyto_meta_PRIVATE.csv"); F = np.load(f"{d}/lsp_cyto_feats.npy"); P = np.load(f"{d}/lsp_cyto_probs2d.npy")
k = m.ok.values.astype(bool); MAP = {"LY": N_, "LGL": N_, "LH_lyAct": R_, "LyB": B_, "B": B_}
AMXL.append(P[k].argmax(1)); rows.append((xin(F[k], P[k]), m.label[k].map(MAP).values, np.array(["CytologIA"] * k.sum()), ("cyto|" + m.NAME[k]).values, m.label[k].values))
# --- CytologIA cached (auto crop rows only)
rs = np.random.RandomState(SEED)
for nm, labs in (("cytologia_myeloid", ["MBL", "MoB", "LAM3"]), ("cytologia_mono", ["MoB"])):
    dd = f"{C_}/{nm}/out"; m = pd.read_csv(f"{dd}/{nm}_meta_PRIVATE.csv"); F = np.load(f"{dd}/{nm}_feats.npy"); P = np.load(f"{dd}/{nm}_probs2d.npy")
    for lb in labs:
        idx = np.where((m.label == lb) & (m["mode"] == "auto") & m.ok.astype(bool))[0]
        if lb == "LAM3" and len(idx) > 1000: idx = np.sort(idx[rs.permutation(len(idx))[:1000]])
        AMXL.append(P[idx].argmax(1)); rows.append((xin(F[idx], P[idx]), np.full(len(idx), B_), np.array(["CytologIA"] * len(idx)), ("cyto|" + m.NAME.values[idx]), np.array([lb] * len(idx))))
# --- 2d-source dev shards
L2 = {"lymphocyte": N_, "reactive_lymphocyte": R_, "blast": B_}
for sh in ["lmu-pbc", "bodzas", "apl-bcdd", "mll23"]:
    d = f"{W}/out/cellscopic-lsp-dev-{sh}"; m = pd.read_csv(f"{d}/lsp-{sh}_meta_PRIVATE.csv"); F = np.load(f"{d}/lsp-{sh}_feats_PRIVATE.npy"); P = np.load(f"{d}/lsp-{sh}_probs2d_PRIVATE.npy"); ok = np.load(f"{d}/lsp-{sh}_ok.npy")
    assert len(m) == len(F) == len(P) == len(ok)
    pid = m.patient_id.fillna("").astype(str); grp = np.where(pid.str.len() > 0, m.source + "|" + pid, m.source + "|" + m.path)
    AMXL.append(P[ok].argmax(1)); rows.append((xin(F[ok], P[ok]), m.level2[ok].map(L2).values, m.source[ok].values, grp[ok], (m.source + ":" + m.level2)[ok].values))
X = np.vstack([r[0] for r in rows]); y = np.concatenate([r[1] for r in rows]).astype(int); src = np.concatenate([r[2] for r in rows]); grp = np.concatenate([r[3] for r in rows]); sub = np.concatenate([r[4] for r in rows]); AMX = np.concatenate(AMXL)
assert not any("Raabin" in s for s in src)
cnt = pd.crosstab(src, y).rename(columns={0: "N", 1: "R", 2: "B"}); print("TRAIN COUNTS\n", cnt.to_string(), "\nby sublabel", pd.Series(sub).value_counts().to_dict(), flush=True)
# weights: within class sqrt source balancing, classes equal total
w = np.zeros(len(y))
for c in range(3):
    for s in np.unique(src[y == c]):
        mk = (y == c) & (src == s); n = mk.sum(); w[mk] = np.sqrt(n) / n
    w[y == c] *= (len(y) / 3) / w[y == c].sum()
sc = StandardScaler().fit(X); Xs = sc.transform(X)
gk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED); folds = list(gk.split(Xs, y, grp))
def lr(C): return LogisticRegression(C=C, solver="lbfgs", max_iter=5000)
def wll(Pp, yy, ww): return float(-(ww * np.log(np.clip(Pp[np.arange(len(yy)), yy], 1e-12, 1))).sum() / ww.sum())
CV = {}; OOF = {}
for C in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]:
    oof = np.zeros((len(y), 3))
    for tr, te in folds:
        md = lr(C).fit(Xs[tr], y[tr], sample_weight=w[tr]); oof[te] = md.predict_proba(Xs[te])
    OOF[C] = oof; CV[C] = wll(oof, y, w); print("C", C, "OOF wlogloss", round(CV[C], 4), "oof acc", round(float((oof.argmax(1) == y).mean()), 4), round(time.time() - T0), "s", flush=True)
best = min(CV.values()); Cb = min(c for c, v in CV.items() if v - best <= 1e-12)
M3 = lr(Cb).fit(Xs, y, sample_weight=w)
y2 = (y == B_).astype(int); w2 = np.zeros(len(y))
for c in (0, 1):
    for s in np.unique(src[y2 == c]):
        mk = (y2 == c) & (src == s); n = mk.sum(); w2[mk] = np.sqrt(n) / n
    w2[y2 == c] *= (len(y) / 2) / w2[y2 == c].sum()
M2 = lr(Cb).fit(Xs, y2, sample_weight=w2)
# ---- Asan selection (crop-effect features)
m = pd.read_csv(f"{W}/crop_effect/crop_effect_meta_PRIVATE.csv"); F = np.load(f"{W}/crop_effect/crop_effect_feats.npy"); P = np.load(f"{W}/crop_effect/crop_effect_probs2d.npy")
a = (m.set == "asan").values & m.ok.astype(bool).values; F, P, lab, slide = F[a], P[a].astype(np.float64), m.label.values[a], m.slide_num.values[a]
pb = P[:, 8]; pab = P[:, [6, 7, 8, 9]].sum(1); flag2d = (pab >= 0.585) | (pb >= 0.135); am = P.argmax(1)
gate = np.isin(am, [2, 8, 9]) | ((pb >= 0.0675) & (pb <= 0.27))
isly, isab, isbl = lab == "lymphocyte", lab == "abnormal_lymphocyte", lab == "blast"
chk = int(flag2d[isly].sum()); print("ASAN 2d check LY flags", chk, "/", isly.sum(), "(expected 1456)", flush=True); assert chk == 1456
Xa = sc.transform(xin(F, P)); q = M3.predict_proba(Xa); q2 = M2.predict_proba(Xa)[:, 1]
def sminus(t, qB, qN, qR, two=False):
    act = gate & flag2d & (qB < t)
    if two: act = act & (am == 2); rem = act
    else: rem = act & (qN >= qR)
    return flag2d & ~rem
def pick(fn):
    res = []
    for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
        f = fn(t); bl = int(flag2d[isbl].sum() - f[isbl].sum()); abl = (flag2d[isab].mean() - f[isab].mean()) * 100
        ok_ = bl <= int(np.floor(0.005 * isbl.sum())) and abl <= 5.0; res.append((t, bl, abl, (flag2d[isly].mean() - f[isly].mean()) * 100, ok_))
    feas = [r for r in res if r[4]]; return (max(feas, key=lambda r: r[0]) if feas else None), res
sel3, res3 = pick(lambda t: sminus(t, q[:, 2], q[:, 0], q[:, 1]))
sel2, res2 = pick(lambda t: sminus(t, q2, None, None, two=True))
print("ASAN t (3-class)", sel3, "\nASAN t (2-class)", sel2, flush=True)
if sel3 is None: print("INFEASIBLE - STOP per §6"); sys.exit(2)
t = float(sel3[0]); fS = sminus(t, q[:, 2], q[:, 0], q[:, 1])
tadd = None
for ta in np.round(np.arange(0.01, 1.0, 0.01), 2):
    add = gate & ~fS & (q[:, 2] >= ta)
    if (fS | add)[isly].mean() - fS[isly].mean() <= 0.01: tadd = float(ta); break
np.savez(f"{FZ}/head_frozen.npz", mean=sc.mean_, scale=sc.scale_, coef3=M3.coef_, int3=M3.intercept_, coef2=M2.coef_, int2=M2.intercept_)
hj = dict(C=Cb, t=t, t2=(float(sel2[0]) if sel2 else None), t_add=tadd, classes3=["normal_lymph", "reactive_lymph", "blast_keep"], gate=dict(argmax=[2, 8, 9], pblast_band=[0.0675, 0.27]),
          flag_rule=dict(abnormal=0.585, blast=0.135), inputs="2d emb1536 + P(blast), P(abnormal), P(LY), P(reactive)", cv_wlogloss=CV, train_counts=cnt.to_dict(),
          asan=dict(sel3=sel3, sel2=sel2, n=dict(ly=int(isly.sum()), abn=int(isab.sum()), blast=int(isbl.sum())), ly_flag_2d=float(flag2d[isly].mean()), ly_flag_S=float(fS[isly].mean()),
                    abn_flag_2d=float(flag2d[isab].mean()), abn_flag_S=float(fS[isab].mean()), blast_flag_2d=float(flag2d[isbl].mean()), blast_flag_S=float(fS[isbl].mean()), gated_share_ly=float(gate[isly].mean())),
          prereg_sha256="e77c82012df38557e5f7d7b49637169b71494f7a92a19ab460f389d9a78a0251", disclaimer="For research and education use only — not for diagnosis.")
json.dump(hj, open(f"{FZ}/head_frozen.json", "w"), indent=1, default=str)
# CytologIA descriptive (TRAINING data; out-of-fold specialist scores; not evidence)
oq = OOF[Cb]; Pin = X[:, 1536:]; cy = (src == "CytologIA")
pbi, pabi = X[:, 1536], X[:, 1537]; f2i = (pabi >= 0.585) | (pbi >= 0.135)
# 2d argmax needs full probs: reload per-row argmax proxy from P(LY)/P(react)/P(blast) is insufficient, so gate uses stored argmax
gi = np.isin(AMX, [2, 8, 9]) | ((pbi >= 0.0675) & (pbi <= 0.27)); acti = gi & f2i & (oq[:, 2] < t); remi = acti & (oq[:, 0] >= oq[:, 1]); fSi = f2i & ~remi
cyd = {}
for lb in ["LY", "LGL", "LH_lyAct", "LyB", "B", "MBL", "MoB", "LAM3"]:
    mk = cy & (sub == lb)
    if mk.any(): cyd[lb] = dict(n=int(mk.sum()), flag_2d=round(float(f2i[mk].mean()), 4), flag_S_oof=round(float(fSi[mk].mean()), 4))
json.dump(dict(note="CytologIA is TRAINING data for the specialist; out-of-fold scores, image-grouped CV, optimistic; descriptive only", by_label=cyd,
               disclaimer="For research and education use only — not for diagnosis."), open(f"{D}/results/cytologia_descriptive_oof.json", "w"), indent=1)
print("CYTO OOF", cyd, flush=True)
pd.DataFrame(res3, columns=["t", "asan_blasts_lost", "asan_abnlymph_flag_loss_pts", "asan_ly_ff_drop_pts", "feasible"]).to_csv(f"{FZ}/asan_t_grid_3class.csv", index=False)
for f in ("head_frozen.npz", "head_frozen.json"): print("SHA", f, hashlib.sha256(open(f"{FZ}/{f}", "rb").read()).hexdigest(), flush=True)
print("DONE", round(time.time() - T0), "s")
