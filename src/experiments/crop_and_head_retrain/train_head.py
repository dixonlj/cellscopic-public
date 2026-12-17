# Head-only retrain of 2d on frozen R1-crop features (PREREG sha e46edf3e). CPU. Resumable (per-epoch checkpoints).
# Python: same language/stack as 2d so the head, loss, sampler and threshold code are copied verbatim.
# For research and education use only — not for diagnosis.
import glob, json, hashlib, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler
torch.set_num_threads(4)
D = os.path.dirname(os.path.abspath(__file__)); OUTD = os.environ.get("HEADOUT", f"{D}/head")
CLASS_NAMES = ["neutrophil_segmented", "neutrophil_band", "lymphocyte", "monocyte", "eosinophil", "basophil",
               "immature_granulocyte", "erythroblast", "blast", "reactive_lymphocyte"]
C2I = {c: i for i, c in enumerate(CLASS_NAMES)}
SEG_IDX, BAND_IDX, BLAST_IDX, IG_IDX = 0, 1, 8, 6
ABNORMAL_IDXS = [6, 7, 8, 9]; NORMAL_IDXS = [0, 1, 2, 3, 4, 5]
SEED, BATCH, SPE, MAX_EP, PATIENCE = 42, 48, 36000, int(os.environ.get("MAXEP", 30)), 5
BLAST_SENS_TARGET, REVIEW_SENS_TARGET, ABNORMAL_SENS_TARGET, FPR_BUDGET = 0.95, 0.98, 0.97, 0.05

def load_all():
    metas, feats = [], []
    for mp in sorted(glob.glob(f"{D}/out/*/*_meta_PRIVATE.csv")):
        sh = os.path.basename(mp).replace("_meta_PRIVATE.csv", ""); m = pd.read_csv(mp)
        fs = sorted(glob.glob(f"{os.path.dirname(mp)}/{sh}_feats_[0-9][0-9][0-9]_PRIVATE.npy"))
        oks = sorted(glob.glob(f"{os.path.dirname(mp)}/{sh}_ok_[0-9][0-9][0-9].npy"))
        f = np.concatenate([np.load(x) for x in fs]); ok = np.concatenate([np.load(x) for x in oks])
        assert len(f) == len(m) == len(ok), (sh, len(f), len(m)); m["ok"] = ok; m["shard"] = sh
        metas.append(m); feats.append(f)
    m = pd.concat(metas, ignore_index=True); f = np.concatenate(feats).astype(np.float32)
    keep = m.ok.values; print("rows", len(m), "failed crops dropped", int((~keep).sum())); return m[keep].reset_index(drop=True), f[keep]

def cell_loss(logits, y, smoothing=0.05):   # verbatim 2d
    logp = F.log_softmax(logits.float(), dim=1); loss = logits.new_zeros(logits.size(0), dtype=torch.float32); m = y >= 0
    if m.any(): loss[m] = F.nll_loss(logp[m], y[m], reduction="none") * (1 - smoothing) - logp[m].mean(1) * smoothing
    if (~m).any(): loss[~m] = -torch.logsumexp(logp[~m][:, [SEG_IDX, BAND_IDX]], dim=1)
    return loss.mean()

def macro_f1(y, pred):   # verbatim 2d
    m = y >= 0; f1s = []
    for c in range(10):
        tp = np.sum((pred[m] == c) & (y[m] == c)); fp = np.sum((pred[m] == c) & (y[m] != c)); fn = np.sum((pred[m] != c) & (y[m] == c))
        if tp + fn: f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1s))

def is_normal_y(y): return (y == -1) | np.isin(y, NORMAL_IDXS)
def p_abnormal(p): return p[:, ABNORMAL_IDXS].sum(1)

def val_score(p, y):
    pred = p.argmax(1); f1 = macro_f1(y, pred); bl = float((pred[y == BLAST_IDX] == BLAST_IDX).mean())
    flex = float(np.where(y == -1, np.isin(pred, [0, 1]), pred == y).mean())
    return dict(score=f1 - (0.2 if bl < 0.85 else 0.0), val_in_macro_f1=f1, val_in_blast_sens_argmax=bl, val_in_acc_flex=flex)

def make_head():
    return nn.Sequential(nn.LayerNorm(1536), nn.Dropout(0.1), nn.Linear(1536, 10))

def main():
    os.makedirs(OUTD, exist_ok=True)
    m, f = load_all(); y = m.y.values.astype(int)
    tr = (m.split == "train").values; va = (m.split == "val_in").values
    trm = m[tr].reset_index(drop=True); Xtr = torch.from_numpy(f[tr]); Ytr = torch.from_numpy(y[tr]); Xva = torch.from_numpy(f[va]); yva = y[va]
    print("train", len(trm), "val_in", int(va.sum()))
    key = trm["source"] + "|" + trm["level2"]; cnt = key.value_counts()   # 2d sampler, verbatim
    src_tot = trm.groupby("source")["level2"].apply(lambda s: np.sqrt(s.value_counts()).sum())
    w = np.array([np.sqrt(cnt[k]) / src_tot[s] / cnt[k] for k, s in zip(key, trm["source"])])
    cls_mass = pd.Series(w).groupby(trm["level2"].values).sum(); lift = (cls_mass.mean() / cls_mass) ** 0.5
    w = w * trm["level2"].map(lift).values; sampler_w = torch.tensor(w / w.sum(), dtype=torch.double)
    pd.Series(w / w.sum()).groupby([trm["source"].values, trm["level2"].values]).sum().unstack().fillna(0).round(4).to_csv(f"{OUTD}/sampler_mass_source_x_class.csv")
    cp = f"{D}/ref/phase2d/cellscopic_phase2d_dinobloom_b.pth"; hh = hashlib.sha256()
    with open(cp, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 22), b""): hh.update(c)
    assert hh.hexdigest() == ck_sha, "2d checkpoint hash mismatch"; print("2d CHECKPOINT VERIFIED", ck_sha[:12])
    ck = torch.load(cp, map_location="cpu", weights_only=False)
    h2d = {k[5:]: v for k, v in ck["state_dict"].items() if k.startswith("head.")}
    head = make_head(); head.load_state_dict(h2d)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    state_p = f"{OUTD}/train_state.pt"; hist, best, bad, ep0 = [], dict(score=-1e9), 0, 0
    if os.path.exists(state_p):
        st = torch.load(state_p, weights_only=False); head.load_state_dict(st["head"]); opt.load_state_dict(st["opt"])
        hist, best, bad, ep0 = st["hist"], st["best"], st["bad"], st["epoch"]; torch.set_rng_state(st["rng"]); print("RESUMED after epoch", ep0)
    else:
        torch.manual_seed(SEED)
        head.eval()
        with torch.no_grad(): p = torch.softmax(head(Xva), 1).numpy()
        s = val_score(p, yva); s.update(epoch=0, tag="2d head on R1 feats (reference, not selectable)", train_loss=float("nan")); hist.append(s); print(s)
    for ep in range(ep0 + 1, MAX_EP + 1):
        if bad >= PATIENCE: break
        t = time.time(); head.train(); idx = torch.tensor(list(WeightedRandomSampler(sampler_w, SPE, replacement=True)))
        tot = 0.0
        for i in range(0, SPE - BATCH + 1, BATCH):   # drop_last like 2d
            b = idx[i:i + BATCH]; loss = cell_loss(head(Xtr[b]), Ytr[b])
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); tot += loss.item() * len(b)
        head.eval()
        with torch.no_grad(): p = torch.softmax(head(Xva), 1).numpy()
        s = val_score(p, yva); s.update(epoch=ep, train_loss=tot / (SPE // BATCH * BATCH), sec=round(time.time() - t, 1)); hist.append(s)
        if s["score"] > best["score"]:
            best = dict(s); torch.save(head.state_dict(), f"{OUTD}/head_best_candidate.pt"); bad = 0
        else: bad += 1
        print(json.dumps(s), flush=True)
        torch.save(dict(head=head.state_dict(), opt=opt.state_dict(), hist=hist, best=best, bad=bad, epoch=ep, rng=torch.get_rng_state()), state_p)
        pd.DataFrame(hist).to_csv(f"{OUTD}/training_history.csv", index=False)
    print("BEST", best)
    # thresholds on val_in ONLY (2d pick_threshold + grid, verbatim except negatives = val_in normals only)
    head.load_state_dict(torch.load(f"{OUTD}/head_best_candidate.pt")); head.eval()
    with torch.no_grad(): p_in = torch.softmax(head(Xva), 1).numpy()
    pos_blast = p_in[yva == BLAST_IDX]; neg_norm = p_in[is_normal_y(yva)]; abn_in = p_in[np.isin(yva, ABNORMAL_IDXS)]
    GRID = np.unique(np.concatenate([np.linspace(0.005, 0.995, 199), np.quantile(pos_blast[:, BLAST_IDX], np.linspace(0, 0.2, 41))]))
    def pick_threshold(pos_score, neg_score, target, budget):
        tab = pd.DataFrame([dict(t=float(t), sens=float((pos_score >= t).mean()), fpr=float((neg_score >= t).mean())) for t in GRID])
        ok = tab[(tab.sens >= target) & (tab.fpr <= budget)]
        if len(ok): ch = ok.sort_values(["t"], ascending=False).iloc[0]; why = "meets sensitivity target within FPR budget"
        else:
            ok2 = tab[tab.fpr <= budget]; ch = (ok2.sort_values("sens", ascending=False).iloc[0] if len(ok2) else tab.sort_values("fpr").iloc[0])
            why = "target not reachable within FPR budget; best sensitivity inside budget"
        return dict(threshold=float(ch.t), sens=float(ch.sens), fpr=float(ch.fpr), why=why), tab
    bc, tb = pick_threshold(pos_blast[:, BLAST_IDX], neg_norm[:, BLAST_IDX], BLAST_SENS_TARGET, FPR_BUDGET / 2)
    rc, trv = pick_threshold(pos_blast[:, BLAST_IDX] + pos_blast[:, IG_IDX], neg_norm[:, BLAST_IDX] + neg_norm[:, IG_IDX], REVIEW_SENS_TARGET, FPR_BUDGET)
    ac, ta = pick_threshold(p_abnormal(np.concatenate([abn_in, pos_blast])), p_abnormal(neg_norm), ABNORMAL_SENS_TARGET, FPR_BUDGET)
    tb.to_csv(f"{OUTD}/val_blast_threshold_tradeoff.csv", index=False); trv.to_csv(f"{OUTD}/val_review_threshold_tradeoff.csv", index=False); ta.to_csv(f"{OUTD}/val_abnormal_threshold_tradeoff.csv", index=False)
    flag = (p_abnormal(p_in) >= ac["threshold"]) | (p_in[:, BLAST_IDX] >= bc["threshold"])
    sd = {k: v.contiguous() for k, v in head.state_dict().items()}
    torch.save(sd, f"{OUTD}/head_frozen.pt")
    info = dict(prereg_sha256="e46edf3eda6efc24820fbbff805f3cdf9823c0373e1c5c627a5214ae77825c54", backbone_sha256=ck_sha,
                classes=CLASS_NAMES, selected=best, thresholds=dict(blast=bc, review=rc, abnormal=ac),
                val_in_flag_rule=dict(abnormal_sens=float(flag[np.isin(yva, ABNORMAL_IDXS)].mean()), normal_fpr=float(flag[is_normal_y(yva)].mean())),
                n_train=int(tr.sum()), n_val_in=int(va.sum()), disclaimer="For research and education use only — not for diagnosis.")
    json.dump(info, open(f"{OUTD}/head_frozen.json", "w"), indent=1)
    for fn in ("head_frozen.pt", "head_frozen.json"):
        print(fn, hashlib.sha256(open(f"{OUTD}/{fn}", "rb").read()).hexdigest())
    print(json.dumps(info["thresholds"], indent=1), info["val_in_flag_rule"])

ck_sha = "ea5c9652b9f49d011ef003a5e68a909abee994c50dbada58b5b007257fe96240"
if __name__ == "__main__": main()
