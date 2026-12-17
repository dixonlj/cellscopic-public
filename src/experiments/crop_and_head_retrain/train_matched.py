# CEL-30 Step 2 matched refit (PREREG_STEP2 sha 335f1bde (amended)). CPU Kaggle kernel, internet OFF, GPU off.
# Trains Head_OldCrop and Head_R1 on the SAME 2d train rows with an identical recipe; selects epochs on val_sel and joint thresholds on val_thr.
# Python: same PyTorch stack as 2d / CEL-26 (loss, sampler, scorer copied verbatim). Outputs are head weights and aggregate metrics; keep weights and per-cell files out of any public repository.
# For research and education use only — not for diagnosis.
import glob, json, hashlib, os, sys, time, io
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
DISCLAIMER = "For research and education use only — not for diagnosis."
INP = Path(os.environ.get("S2_INPUT", "/kaggle/input")); OUT = Path(os.environ.get("S2_OUT", "/kaggle/working")); (OUT / "heads").mkdir(parents=True, exist_ok=True)
torch.set_num_threads(int(os.environ.get("S2_THREADS", 4)))
CLASS_NAMES = ["neutrophil_segmented", "neutrophil_band", "lymphocyte", "monocyte", "eosinophil", "basophil",
               "immature_granulocyte", "erythroblast", "blast", "reactive_lymphocyte"]
SEG_IDX, BAND_IDX, BLAST_IDX, IG_IDX, LY_IDX = 0, 1, 8, 6, 2
ABNORMAL_IDXS = [6, 7, 8, 9]; NORMAL_IDXS = [0, 1, 2, 3, 4, 5]; NONBLAST_ABN = [6, 7, 9]
SEED, BATCH, SPE, MAX_EP, PATIENCE = 42, 48, int(os.environ.get("S2_SPE", 36000)), int(os.environ.get("S2_MAXEP", 30)), 5
NORMAL_BUDGET, LY_BUDGET, TIE = 0.05, 0.10, 0.0025
SHARDS = ["lmu", "pbc", "raabin-bodzas", "apl-bcdd", "mll23"]
CK_SHA = "ea5c9652b9f49d011ef003a5e68a909abee994c50dbada58b5b007257fe96240"
T0 = time.time(); print(DISCLAIMER, flush=True)

def find_one(name):
    h = sorted(INP.rglob(name)); assert len(h) == 1, (name, h); return h[0]
def load_shard(sh):
    mp = find_one(f"{sh}_meta_PRIVATE.csv"); d = mp.parent; m = pd.read_csv(mp)
    fs = sorted(d.glob(f"{sh}_feats_[0-9][0-9][0-9]_PRIVATE.npy")); oks = sorted(d.glob(f"{sh}_ok_[0-9][0-9][0-9].npy"))
    f = np.concatenate([np.load(x) for x in fs]); ok = np.concatenate([np.load(x) for x in oks])
    assert len(f) == len(m) == len(ok), (sh, len(f), len(m), len(ok)); return m, f, ok

metas, FO, FR = [], [], []; match_rows = []
for sh in SHARDS:
    mr, fr, okr = load_shard(sh); mo, fo, oko = load_shard(f"old-{sh}")
    assert len(mr) == len(mo), (sh, len(mr), len(mo))
    for c in ("path", "source", "split", "y", "level2"): assert (mr[c].astype(str).values == mo[c].astype(str).values).all(), (sh, c)
    keep = okr & oko; match_rows.append(dict(shard=sh, rows=len(mr), r1_ok=int(okr.sum()), old_ok=int(oko.sum()), matched=int(keep.sum())))
    m = mr[keep].reset_index(drop=True); metas.append(m); FR.append(fr[keep]); FO.append(fo[keep])
m = pd.concat(metas, ignore_index=True); FR = np.concatenate(FR).astype(np.float32); FO = np.concatenate(FO).astype(np.float32)
pd.DataFrame(match_rows).to_csv(OUT / "matched_counts.csv", index=False); print(pd.DataFrame(match_rows).to_string(), flush=True)
y = m.y.values.astype(int)
grp = np.where(m.patient_id.isna() | (m.patient_id.astype(str) == "nan"), m.source.astype(str) + "|" + m.path.astype(str), m.source.astype(str) + "|" + m.patient_id.astype(str))
fold = np.array([int(hashlib.sha256(g.encode()).hexdigest(), 16) % 2 for g in grp])
tr = (m.split == "train").values; vin = (m.split == "val_in").values; vsel = vin & (fold == 0); vthr = vin & (fold == 1)
print("matched train", int(tr.sum()), "val_sel", int(vsel.sum()), "val_thr", int(vthr.sum()), "| val_thr blasts", int((y[vthr] == BLAST_IDX).sum()),
      "groups sel/thr", len(set(grp[vsel])), len(set(grp[vthr])), flush=True)
fold_tab = m[vin].assign(fold=np.where(fold[vin] == 0, "val_sel", "val_thr")).groupby(["fold", "level2"]).size().unstack(0).fillna(0).astype(int)
fold_tab.to_csv(OUT / "val_fold_class_counts.csv")

def cell_loss(logits, yb, smoothing=0.05):   # verbatim 2d
    logp = F.log_softmax(logits.float(), dim=1); loss = logits.new_zeros(logits.size(0), dtype=torch.float32); mm = yb >= 0
    if mm.any(): loss[mm] = F.nll_loss(logp[mm], yb[mm], reduction="none") * (1 - smoothing) - logp[mm].mean(1) * smoothing
    if (~mm).any(): loss[~mm] = -torch.logsumexp(logp[~mm][:, [SEG_IDX, BAND_IDX]], dim=1)
    return loss.mean()
def macro_f1(yy, pred):   # verbatim 2d
    mm = yy >= 0; f1s = []
    for c in range(10):
        tp = np.sum((pred[mm] == c) & (yy[mm] == c)); fp = np.sum((pred[mm] == c) & (yy[mm] != c)); fn = np.sum((pred[mm] != c) & (yy[mm] == c))
        if tp + fn: f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1s))
def val_score(p, yy):
    pred = p.argmax(1); f1 = macro_f1(yy, pred); bl = float((pred[yy == BLAST_IDX] == BLAST_IDX).mean())
    return dict(score=f1 - (0.2 if bl < 0.85 else 0.0), macro_f1=f1, blast_sens_argmax=bl)
def make_head(): return nn.Sequential(nn.LayerNorm(1536), nn.Dropout(0.1), nn.Linear(1536, 10))

# identical sampler weights (2d, verbatim) and identical per-epoch index sequences for both heads
trm = m[tr].reset_index(drop=True); key = trm["source"] + "|" + trm["level2"]; cnt = key.value_counts()
src_tot = trm.groupby("source")["level2"].apply(lambda s: np.sqrt(s.value_counts()).sum())
w = np.array([np.sqrt(cnt[k]) / src_tot[s] / cnt[k] for k, s in zip(key, trm["source"])])
cls_mass = pd.Series(w).groupby(trm["level2"].values).sum(); lift = (cls_mass.mean() / cls_mass) ** 0.5
w = w * trm["level2"].map(lift).values; w = w / w.sum()
rng = np.random.default_rng(SEED); EPOCH_IDX = [rng.choice(len(w), SPE, replace=True, p=w) for _ in range(MAX_EP)]
torch.manual_seed(SEED); INIT = {k: v.clone() for k, v in make_head().state_dict().items()}
init_sha = hashlib.sha256(b"".join(v.numpy().tobytes() for v in INIT.values())).hexdigest()
print("identical random init sha", init_sha[:12], "| index-seq sha", hashlib.sha256(np.concatenate(EPOCH_IDX).tobytes()).hexdigest()[:12], flush=True)
Ytr = torch.from_numpy(y[tr])

def train(name, F_all):
    Xtr = torch.from_numpy(F_all[tr]); Xsel = torch.from_numpy(F_all[vsel]); ysel = y[vsel]
    head = make_head(); head.load_state_dict(INIT); opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    torch.manual_seed(SEED); hist, best, bad, best_state = [], dict(score=-1e9), 0, None
    for ep in range(1, MAX_EP + 1):
        if bad >= PATIENCE: break
        t = time.time(); head.train(); idx = torch.from_numpy(EPOCH_IDX[ep - 1]); tot = 0.0
        for i in range(0, SPE - BATCH + 1, BATCH):
            b = idx[i:i + BATCH]; loss = cell_loss(head(Xtr[b]), Ytr[b])
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); tot += loss.item() * len(b)
        head.eval()
        with torch.no_grad(): p = torch.softmax(head(Xsel), 1).numpy()
        s = val_score(p, ysel); s.update(epoch=ep, train_loss=tot / (SPE // BATCH * BATCH), sec=round(time.time() - t, 1)); hist.append(s)
        if s["score"] > best["score"]: best, bad, best_state = dict(s), 0, {k: v.clone() for k, v in head.state_dict().items()}
        else: bad += 1
        print(name, json.dumps(s), flush=True)
    head.load_state_dict(best_state); head.eval(); pd.DataFrame(hist).to_csv(OUT / f"training_history_{name}.csv", index=False)
    return head, best

def probs(head, X):
    with torch.no_grad(): return torch.softmax(head(torch.from_numpy(X)), 1).numpy()

GRID = np.round(np.arange(0.005, 0.9951, 0.005), 3)
def pick_joint(p, yy):
    A, B = p[:, ABNORMAL_IDXS].sum(1), p[:, BLAST_IDX]
    groups = dict(blast=yy == BLAST_IDX, normal=np.isin(yy, NORMAL_IDXS) | (yy == -1), ly=yy == LY_IDX, nba=np.isin(yy, NONBLAST_ABN))
    rows = []
    for ta in GRID:
        fa = A >= ta; rec = {}
        for g, mk in groups.items():
            n = int(mk.sum()); base = int((fa & mk).sum()); rest = np.sort(B[mk & ~fa])
            rec[g] = (base + (len(rest) - np.searchsorted(rest, GRID, side="left"))) / max(n, 1)
        for j, tb in enumerate(GRID): rows.append((float(ta), float(tb), rec["blast"][j], rec["nba"][j], rec["normal"][j], rec["ly"][j]))
    tab = pd.DataFrame(rows, columns=["t_abn", "t_blast", "blast_queue_recall", "nonblast_abn_recall", "normal_ff", "ly_ff"])
    ok = tab[(tab.normal_ff <= NORMAL_BUDGET) & (tab.ly_ff <= LY_BUDGET)]; feasible = len(ok) > 0
    if feasible:
        top = ok[ok.blast_queue_recall >= ok.blast_queue_recall.max() - TIE]
        ch = top.sort_values(["nonblast_abn_recall", "normal_ff", "t_blast", "t_abn"], ascending=[False, True, True, False]).iloc[0]
    else:
        top = tab[tab.blast_queue_recall >= tab.blast_queue_recall.quantile(0.99)]; ch = top.sort_values(["normal_ff", "t_blast"], ascending=[True, False]).iloc[0]
    return dict(abnormal=float(ch.t_abn), blast=float(ch.t_blast), feasible=bool(feasible), n_feasible_pairs=int(len(ok)),
                val_thr=dict(blast_queue_recall=float(ch.blast_queue_recall), nonblast_abn_recall=float(ch.nonblast_abn_recall), normal_ff=float(ch.normal_ff), ly_ff=float(ch.ly_ff)))

def dev_metrics(p, yy, T):
    A, B = p[:, ABNORMAL_IDXS].sum(1), p[:, BLAST_IDX]; cut = B >= T["blast"]; am = p.argmax(1); lab = np.where(cut, BLAST_IDX, am); flag = (A >= T["abnormal"]) | cut
    bl = yy == BLAST_IDX; nm = np.isin(yy, NORMAL_IDXS) | (yy == -1)
    r = lambda k, mk: dict(k=int(k[mk].sum()), n=int(mk.sum()), rate=float(k[mk].mean()) if mk.any() else float("nan"))
    return dict(thresholds=T, hard_blast_cutoff=r(cut, bl), argmax_override_blast=r(lab == BLAST_IDX, bl), argmax_blast=r(am == BLAST_IDX, bl),
                review_queue_blast=r(flag, bl), normal_ff=r(flag, nm), ly_ff=r(flag, yy == LY_IDX), abnormal_sens=r(flag, np.isin(yy, ABNORMAL_IDXS)),
                macro_f1_argmax=macro_f1(yy, am))

# reproduction checks: 2d head path on old-crop features + cached Dec-3 old-crop subsample
ck = torch.load(find_one("cellscopic_phase2d_dinobloom_b.pth"), map_location="cpu", weights_only=False)
H2D = make_head(); H2D.load_state_dict({k[5:]: v for k, v in ck["state_dict"].items() if k.startswith("head.")}); H2D.eval()
REPRO = {}
try:
    om = pd.read_csv(find_one("old_meta_PRIVATE.csv")); of = np.load(find_one("old_feats.npy")).astype(np.float32)
    k1 = om.source.astype(str) + "|" + om.path.map(os.path.basename); k2 = m.source.astype(str) + "|" + m.path.map(os.path.basename)
    u1 = ~k1.duplicated(keep=False); u2 = ~k2.duplicated(keep=False)
    pos = pd.Series(np.where(u2)[0], index=k2[u2].values); inter = [(i, pos[k]) for i, k in enumerate(k1) if u1.iloc[i] and k in pos.index]
    if inter:
        a = of[[i for i, _ in inter]]; b = FO[[j for _, j in inter]]
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
        pa, pb = probs(H2D, a).argmax(1), probs(H2D, b).argmax(1)
        REPRO["vs_cached_dec3_old_feats"] = dict(n_overlap=len(inter), cos_median=float(np.median(cos)), cos_p01=float(np.quantile(cos, 0.01)), argmax_agree=float((pa == pb).mean()))
except Exception as e: REPRO["vs_cached_dec3_old_feats"] = dict(error=str(e)[:200])
for nm_, Fx in (("old", FO), ("r1", FR)):
    REPRO[f"2d_head_val_in_macro_f1_{nm_}crop"] = macro_f1(y[vin], probs(H2D, Fx[vin]).argmax(1))
print("REPRO", json.dumps(REPRO), flush=True)

HEADS, BEST, TH, DEV = {}, {}, {}, {}
for name, Fx in (("old", FO), ("r1", FR)):
    HEADS[name], BEST[name] = train(name, Fx)
    TH[name] = pick_joint(probs(HEADS[name], Fx[vthr]), y[vthr]); print(name, "thresholds", json.dumps(TH[name]), flush=True)
p2d_thr = probs(H2D, FO[vthr]); TH["2d_on_old_descriptive"] = pick_joint(p2d_thr, y[vthr])
FIX = {"2d_locked": dict(abnormal=0.585, blast=0.135), "cel26": dict(abnormal=0.29, blast=0.38)}
for name, Fx in (("old", FO), ("r1", FR)):
    p = probs(HEADS[name], Fx[vthr]); xF = FR if name == "old" else FO; px = probs(HEADS[name], xF[vthr])
    DEV[name] = dict(own=dev_metrics(p, y[vthr], TH[name]), **{f"fixed_{k}": dev_metrics(p, y[vthr], v) for k, v in FIX.items()},
                     cross_crop_own_thresholds=dev_metrics(px, y[vthr], TH[name]))
DEV["2d_on_old_locked"] = dev_metrics(p2d_thr, y[vthr], FIX["2d_locked"]); DEV["2d_on_r1_locked"] = dev_metrics(probs(H2D, FR[vthr]), y[vthr], FIX["2d_locked"])
SHA = {}
for name, fn in (("old", "head_oldcrop.pt"), ("r1", "head_r1.pt")):
    buf = io.BytesIO(); torch.save(HEADS[name].state_dict(), buf); bts = buf.getvalue(); (OUT / "heads" / fn).write_bytes(bts); SHA[name] = hashlib.sha256(bts).hexdigest()
json.dump({k: dict(chosen=dict(abnormal=v["abnormal"], blast=v["blast"]), **v) for k, v in TH.items()}, open(OUT / "heads" / "thresholds_step2.json", "w"), indent=1)
S = dict(prereg_sha256_prefix="335f1bde", backbone_sha256=CK_SHA, n_matched=len(m), n_train=int(tr.sum()), n_val_sel=int(vsel.sum()), n_val_thr=int(vthr.sum()),
         identical_init_sha=init_sha, best_epoch={k: v for k, v in BEST.items()}, thresholds=TH, dev_val_thr=DEV, repro=REPRO, head_sha256=SHA,
         budgets=dict(normal=NORMAL_BUDGET, lymphocyte=LY_BUDGET, tie=TIE), runtime_min=round((time.time() - T0) / 60, 1), disclaimer=DISCLAIMER)
json.dump(S, open(OUT / "dev_summary_step2.json", "w"), indent=1, default=float)
open(OUT / "README_PRIVATE.txt", "w").write("CEL-30 Step 2 matched heads (weights trained on public data) + aggregate dev metrics. Keep weights out of any public repository. " + DISCLAIMER + "\n")
print("HEADS", SHA, "DONE.", DISCLAIMER, flush=True)
