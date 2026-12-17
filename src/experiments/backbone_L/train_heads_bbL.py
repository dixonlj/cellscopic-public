# CEL-31 backbone-L Arm 1: head-only training on FROZEN features (2d recipe for selection + thresholds). CPU Kaggle kernel, internet OFF, GPU off.
# Python: same PyTorch stack as 2d / CEL-30 (loss, sampler, tray score and threshold picker copied from ref/phase2d_src.py and step2/train_matched.py).
# Outputs are head weights and aggregate dev metrics; keep weights and per-cell files out of any public repository. For research and education use only — not for diagnosis.
import json, hashlib, os, time, io
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
DISCLAIMER = "For research and education use only — not for diagnosis."
INP = Path(os.environ.get("BBL_INPUT", "/kaggle/input")); OUT = Path(os.environ.get("BBL_OUT", "/kaggle/working")); (OUT / "heads").mkdir(parents=True, exist_ok=True)
torch.set_num_threads(int(os.environ.get("BBL_THREADS", 4)))
CLASS_NAMES = ["neutrophil_segmented", "neutrophil_band", "lymphocyte", "monocyte", "eosinophil", "basophil", "immature_granulocyte", "erythroblast", "blast", "reactive_lymphocyte"]
SEG_IDX, BAND_IDX, LY_IDX, IG_IDX, BLAST_IDX, REACT_IDX = 0, 1, 2, 6, 8, 9
ABNORMAL_IDXS = [6, 7, 8, 9]; NORMAL_IDXS = [0, 1, 2, 3, 4, 5]
SEED, BATCH, SPE, MAX_EP, PATIENCE = 42, 48, int(os.environ.get("BBL_SPE", 36000)), int(os.environ.get("BBL_MAXEP", 30)), 5
BLAST_SENS_TARGET, REVIEW_SENS_TARGET, ABNORMAL_SENS_TARGET, SHIFT_FPR_BUDGET = 0.95, 0.98, 0.97, 0.05   # 2d verbatim
BACKBONES = json.loads(os.environ.get("BBL_BACKBONES", '["B2d", "Bpub", "L"]'))   # "G" only if the optional G pass exists
T0 = time.time(); print(DISCLAIMER, "backbones", BACKBONES, flush=True)

def find_all(pat): return sorted(INP.rglob(pat))
metas, FE, P2D = [], {b: [] for b in BACKBONES}, []
for mp in find_all("bbl-*_meta_PRIVATE.csv"):
    sh = mp.name[:-len("_meta_PRIVATE.csv")]; d = mp.parent; m = pd.read_csv(mp)
    ch = sorted(d.glob(f"{sh}_ok_[0-9][0-9][0-9].npy")); ok = np.concatenate([np.load(x) for x in ch])
    feats = {"B2d": np.concatenate([np.load(x) for x in sorted(d.glob(f"{sh}_feats_[0-9][0-9][0-9]_PRIVATE.npy"))])}
    for b in BACKBONES:
        if b != "B2d": feats[b] = np.concatenate([np.load(d / f"{sh}_{k:03d}_{b}_feats_PRIVATE.npy") for k in range(len(ch))])
    p2d = np.concatenate([np.load(x) for x in sorted(d.glob(f"{sh}_probs2d_[0-9][0-9][0-9]_PRIVATE.npy"))])
    assert all(len(feats[b]) == len(m) == len(ok) for b in BACKBONES), sh
    keep = ok & np.all([np.isfinite(feats[b].astype(np.float32)).all(1) for b in BACKBONES], axis=0)
    metas.append(m[keep].reset_index(drop=True)); P2D.append(p2d[keep]); [FE[b].append(feats[b][keep]) for b in BACKBONES]
    print(sh, "rows", len(m), "kept (all backbones ok)", int(keep.sum()), flush=True)
m = pd.concat(metas, ignore_index=True); FE = {b: np.concatenate(v).astype(np.float32) for b, v in FE.items()}; P2D = np.concatenate(P2D).astype(np.float32)
y = m.y.values.astype(int); split = m.split.values
tr, vin, sh_, sn_ = split == "train", split == "val_in", split == "shift", split == "shift_normal"
print("train", int(tr.sum()), "val_in", int(vin.sum()), "MultiFocus tray", int(sh_.sum()), "Raabin Test-B", int(sn_.sum()), flush=True)
assert sh_.sum() > 0 and sn_.sum() > 0, "selection trays missing"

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
def is_normal_y(yy): return np.isin(yy, NORMAL_IDXS) | (yy == -1)
def recall_at_fpr(pos, neg, fpr=0.05):
    if len(pos) == 0 or len(neg) == 0: return float("nan"), float("nan")
    t = float(np.quantile(neg, 1 - fpr)); return float((pos > t).mean()), t
def tray_scores(p_in, y_in, p_sh, y_sh, p_sn):   # verbatim 2d selection score (val_in + MultiFocus + Raabin Test-B)
    pred_in = p_in.argmax(1); f1_in = macro_f1(y_in, pred_in)
    blast_in = float((pred_in[y_in == BLAST_IDX] == BLAST_IDX).mean()) if (y_in == BLAST_IDX).any() else float("nan")
    sh_bl = p_sh[y_sh == BLAST_IDX, BLAST_IDX]; neg = np.concatenate([p_sh[is_normal_y(y_sh), BLAST_IDX], p_sn[:, BLAST_IDX]])
    r5, _ = recall_at_fpr(sh_bl, neg, 0.05); pred_sh = p_sh.argmax(1)
    blast_sh_arg = float((pred_sh[y_sh == BLAST_IDX] == BLAST_IDX).mean())
    norm_pred = np.concatenate([pred_sh[is_normal_y(y_sh)], p_sn.argmax(1)]); fpr_sh = float(np.isin(norm_pred, ABNORMAL_IDXS).mean())
    react_sh = float(np.isin(pred_sh[y_sh == REACT_IDX], ABNORMAL_IDXS).mean()) if (y_sh == REACT_IDX).any() else 0.0
    score = 0.30 * r5 + 0.15 * blast_sh_arg + 0.20 * f1_in + 0.25 * (1 - fpr_sh) + 0.10 * react_sh
    if blast_in == blast_in and blast_in < 0.85: score -= 0.2
    return dict(score=score, val_in_macro_f1=f1_in, val_in_blast_sens_argmax=blast_in, shift_blast_recall_at_5pct_fpr=r5,
                shift_blast_sens_argmax=blast_sh_arg, shift_normal_fpr_argmax=fpr_sh, shift_reactive_level1_abnormal=react_sh)

# identical sampler weights (2d, verbatim) and one per-epoch index sequence shared by every backbone
trm = m[tr].reset_index(drop=True); key = trm["source"] + "|" + trm["level2"]; cnt = key.value_counts()
src_tot = trm.groupby("source")["level2"].apply(lambda s: np.sqrt(s.value_counts()).sum())
w = np.array([np.sqrt(cnt[k]) / src_tot[s] / cnt[k] for k, s in zip(key, trm["source"])])
cls_mass = pd.Series(w).groupby(trm["level2"].values).sum(); lift = (cls_mass.mean() / cls_mass) ** 0.5
w = w * trm["level2"].map(lift).values; w = w / w.sum()
rng = np.random.default_rng(SEED); EPOCH_IDX = [rng.choice(len(w), SPE, replace=True, p=w) for _ in range(MAX_EP)]
IDX_SHA = hashlib.sha256(np.concatenate(EPOCH_IDX).tobytes()).hexdigest(); print("index-seq sha", IDX_SHA[:12], flush=True)
Ytr = torch.from_numpy(y[tr])
def make_head(d): torch.manual_seed(SEED); return nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.1), nn.Linear(d, 10))
def probs(head, X):
    with torch.no_grad(): return torch.softmax(head(torch.from_numpy(X)), 1).numpy()
def train(name, Fx):
    d = Fx.shape[1]; Xtr = torch.from_numpy(Fx[tr]); head = make_head(d); opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    torch.manual_seed(SEED); hist, best, bad, best_state = [], dict(score=-1e9), 0, None
    for ep in range(1, MAX_EP + 1):
        if bad >= PATIENCE: break
        t = time.time(); head.train(); idx = torch.from_numpy(EPOCH_IDX[ep - 1]); tot = 0.0
        for i in range(0, SPE - BATCH + 1, BATCH):
            b = idx[i:i + BATCH]; loss = cell_loss(head(Xtr[b]), Ytr[b])
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); tot += loss.item() * len(b)
        head.eval(); s = tray_scores(probs(head, Fx[vin]), y[vin], probs(head, Fx[sh_]), y[sh_], probs(head, Fx[sn_]))
        s.update(epoch=ep, train_loss=tot / (SPE // BATCH * BATCH), sec=round(time.time() - t, 1)); hist.append(s)
        if s["score"] > best["score"]: best, bad, best_state = dict(s), 0, {k: v.clone() for k, v in head.state_dict().items()}   # tie -> earlier epoch
        else: bad += 1
        print(name, json.dumps(s), flush=True)
    head.load_state_dict(best_state); head.eval(); pd.DataFrame(hist).to_csv(OUT / f"training_history_{name}.csv", index=False); return head, best

def p_abnormal(p): return p[:, ABNORMAL_IDXS].sum(1)
def lock_thresholds(p_in, y_in, p_sh, y_sh, p_sn):   # 2d Cell 6 verbatim, with a deterministic tie-break (PREREG §6)
    pos_blast = np.concatenate([p_in[y_in == BLAST_IDX], p_sh[y_sh == BLAST_IDX]])
    neg_norm = np.concatenate([p_in[is_normal_y(y_in)], p_sh[is_normal_y(y_sh)], p_sn]); abn_in = p_in[np.isin(y_in, ABNORMAL_IDXS)]
    GRID = np.unique(np.concatenate([np.linspace(0.005, 0.995, 199), np.quantile(pos_blast[:, BLAST_IDX], np.linspace(0, 0.2, 41))]))
    def pick(pos, neg, target, budget):
        tab = pd.DataFrame(dict(t=GRID, sens=[(pos >= t).mean() for t in GRID], fpr=[(neg >= t).mean() for t in GRID]))
        ok = tab[(tab.sens >= target) & (tab.fpr <= budget)]
        if len(ok): ch = ok.sort_values("t", ascending=False, kind="mergesort").iloc[0]; why = "meets sensitivity target within FPR budget"
        else:
            ok2 = tab[tab.fpr <= budget]
            ch = (ok2.sort_values(["sens", "fpr", "t"], ascending=[False, True, False], kind="mergesort").iloc[0] if len(ok2) else tab.sort_values(["fpr", "t"], ascending=[True, False], kind="mergesort").iloc[0])
            why = "target not reachable within FPR budget; best sensitivity inside budget"
        return dict(threshold=float(ch.t), sens=float(ch.sens), fpr=float(ch.fpr), why=why)
    b = pick(pos_blast[:, BLAST_IDX], neg_norm[:, BLAST_IDX], BLAST_SENS_TARGET, SHIFT_FPR_BUDGET / 2)
    r = pick(pos_blast[:, BLAST_IDX] + pos_blast[:, IG_IDX], neg_norm[:, BLAST_IDX] + neg_norm[:, IG_IDX], REVIEW_SENS_TARGET, SHIFT_FPR_BUDGET)
    a = pick(p_abnormal(np.concatenate([abn_in, pos_blast])), p_abnormal(neg_norm), ABNORMAL_SENS_TARGET, SHIFT_FPR_BUDGET)
    return dict(blast=b["threshold"], abnormal=a["threshold"], review=r["threshold"], detail=dict(blast=b, review=r, abnormal=a))
def sel_metrics(p, yy, T):   # aggregate only, on the selection trays (optimistic by construction)
    A, B = p_abnormal(p), p[:, BLAST_IDX]; flag = (A >= T["abnormal"]) | (B >= T["blast"]); bl = yy == BLAST_IDX; nm = is_normal_y(yy)
    return dict(review_queue_blast=float(flag[bl].mean()) if bl.any() else None, normal_ff=float(flag[nm].mean()) if nm.any() else None,
                ly_ff=float(flag[yy == LY_IDX].mean()) if (yy == LY_IDX).any() else None, n=int(len(yy)))

HEADS, BEST, TH, SEL, SHA = {}, {}, {}, {}, {}
for b in BACKBONES:
    HEADS[b], BEST[b] = train(b, FE[b])
    pi, ps, pn = probs(HEADS[b], FE[b][vin]), probs(HEADS[b], FE[b][sh_]), probs(HEADS[b], FE[b][sn_])
    TH[b] = lock_thresholds(pi, y[vin], ps, y[sh_], pn); print(b, "LOCKED", json.dumps({k: TH[b][k] for k in ("blast", "abnormal", "review")}), flush=True)
    SEL[b] = dict(val_in=sel_metrics(pi, y[vin], TH[b]), multifocus=sel_metrics(ps, y[sh_], TH[b]))
    buf = io.BytesIO(); torch.save(HEADS[b].state_dict(), buf); bts = buf.getvalue(); (OUT / "heads" / f"head_{b}.pt").write_bytes(bts); SHA[b] = hashlib.sha256(bts).hexdigest()
T2D = dict(blast=0.135, abnormal=0.585, review=0.10)
SEL["2d_locked_reference"] = dict(val_in=sel_metrics(P2D[vin], y[vin], T2D), multifocus=sel_metrics(P2D[sh_], y[sh_], T2D))
json.dump(TH, open(OUT / "heads" / "thresholds_bbl.json", "w"), indent=1)
S = dict(study="CEL-31 backbone-L Arm 1", n=len(m), n_train=int(tr.sum()), index_seq_sha=IDX_SHA, best_epoch=BEST, thresholds=TH, selection_tray_metrics=SEL,
         head_sha256=SHA, feature_dims={b: int(FE[b].shape[1]) for b in BACKBONES}, runtime_min=round((time.time() - T0) / 60, 1), disclaimer=DISCLAIMER)
json.dump(S, open(OUT / "dev_summary_bbl.json", "w"), indent=1, default=float)
open(OUT / "README_PRIVATE.txt", "w").write("CEL-31 frozen-backbone heads + aggregate dev metrics. Keep weights out of any public repository. " + DISCLAIMER + "\n")
print("HEADS", SHA, "DONE.", DISCLAIMER, flush=True)
