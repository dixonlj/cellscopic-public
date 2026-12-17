# CEL-30 Step 2 exploratory secondary: KU-Optofil, cached features, head INFERENCE only on box (no training). Aggregate output only.
# For research and education use only — not for diagnosis.
import json, io, os, sys, numpy as np, pandas as pd, torch, torch.nn as nn
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); HD = os.environ.get("S2_HEADS", f"{D}/out/step2/heads"); OUTF = os.environ.get("S2_KU_OUT", f"{D}/out/step2/ku_step2_summary.json")
a = pd.read_csv(f"{D}/../anomaly_test/feats_PRIVATE/ku_meta_PRIVATE.csv"); fo = np.load(f"{D}/../anomaly_test/feats_PRIVATE/ku_feats.npy").astype(np.float32)
b = pd.read_csv(f"{D}/out/sec-ku/ku_feat_PRIVATE.csv"); fr = np.load(f"{D}/out/sec-ku/ku_r1feats_PRIVATE.npy").astype(np.float32)
pos = pd.Series(np.arange(len(b)), index=b.image_name); fr = fr[pos[a.image_name].values]; assert len(fr) == len(fo)
y = a.y_mapped.values.astype(int); cl = pd.factorize(a.patient_id.astype(str))[0]
def mk(): return nn.Sequential(nn.LayerNorm(1536), nn.Dropout(0.1), nn.Linear(1536, 10))
def load(p):
    h = mk(); h.load_state_dict(torch.load(p, map_location="cpu")); h.eval(); return h
ck = torch.load(f"{D}/ref/phase2d/cellscopic_phase2d_dinobloom_b.pth", map_location="cpu", weights_only=False)
H2D = mk(); H2D.load_state_dict({k[5:]: v for k, v in ck["state_dict"].items() if k.startswith("head.")}); H2D.eval()
HO, HR = load(f"{HD}/head_oldcrop.pt"), load(f"{HD}/head_r1.pt"); TH = json.load(open(f"{HD}/thresholds_step2.json"))
TO, TR, T2D = TH["old"]["chosen"], TH["r1"]["chosen"], dict(abnormal=0.585, blast=0.135)
def P(h, X):
    with torch.no_grad(): return torch.softmax(h(torch.from_numpy(X)), 1).numpy()
ARMS = dict(A=(H2D, fo, T2D), O=(HO, fo, TO), R=(HR, fr, TR), Ox=(HO, fr, TO), Rx=(HR, fo, TR))
isb, isn, isly = y == 8, np.isin(y, [0, 1, 2, 3, 4, 5]), y == 2
FL, RES = {}, {}
for k, (h, X, T) in ARMS.items():
    p = P(h, X); A_, B_ = p[:, [6, 7, 8, 9]].sum(1), p[:, 8]; cut = B_ >= T["blast"]; am = p.argmax(1)
    FL[k] = dict(flag=(A_ >= T["abnormal"]) | cut, cut=cut, ovr=np.where(cut, 8, am) == 8)
    r = lambda f, m: dict(k=int(f[m].sum()), n=int(m.sum()), rate=float(f[m].mean()))
    RES[k] = dict(review_queue_true_blast_recall=r(FL[k]["flag"], isb), hard_blast_cutoff=r(cut, isb), argmax_override_blast=r(FL[k]["ovr"], isb),
                  normal_false_flag=r(FL[k]["flag"], isn), lymphocyte_false_flag=r(FL[k]["flag"], isly))
def boot(x, z, key, m, NB=5000):
    d = FL[z][key][m].astype(float) - FL[x][key][m].astype(float); u, inv = np.unique(cl[m], return_inverse=True); G = len(u)
    sd, sn = np.bincount(inv, d, G), np.bincount(inv, None, G); rng = np.random.default_rng(20261120)
    bs = [sd[ix].sum() / sn[ix].sum() for ix in (rng.integers(0, G, G) for _ in range(NB))]
    return dict(diff=float(d.mean()), patient_ci95=[float(v) for v in np.percentile(bs, [2.5, 97.5])], patients=int(G))
PAIRED = {f"{z}_minus_{x}": {mn: boot(x, z, key, m) for mn, key, m in (("review_queue_true_blast_recall", "flag", isb), ("normal_false_flag", "flag", isn), ("lymphocyte_false_flag", "flag", isly))}
          for x, z in (("R", "O"), ("A", "O"), ("A", "R"))}
json.dump(dict(dataset="KU-Optofil (exploratory; previously inspected; 86 blasts from few patients)", n=len(y), arms=RES, paired=PAIRED, thresholds=dict(O=TO, R=TR, A=T2D),
               disclaimer="For research and education use only — not for diagnosis."), open(OUTF, "w"), indent=1)
print(json.dumps({k: {m: round(v[m]["rate"], 4) for m in v} for k, v in RES.items()}))
