# CEL-31 scoring library v2 (aggregate only). For research and education use only — not for diagnosis.
# Python/numpy. Same statistics as PREREG §8: own-cutoff rates, matched-rate rates (k re-derived per replicate), paired cluster bootstrap 5000 reps, seed 20261120.
import numpy as np
BLAST, LY = 8, 2; ABN = [6, 7, 8, 9]
NB, BOOT_SEED = 5000, 20261120
def outputs(P, T):
    A, B = P[:, ABN].sum(1), P[:, BLAST]; cut = B >= T["blast"]; am = P.argmax(1)
    return dict(cut=cut, lab=np.where(cut, BLAST, am), am=am, flag=(A >= T["abnormal"]) | cut, R=np.maximum(A / T["abnormal"], B / T["blast"]))
def kq(r, target):
    if len(r) == 0 or target is None: return np.inf
    return float(np.quantile(r, 1 - target)) if target > 0 else float(r.max()) + 1e-9
def draws(cl, nb=NB, seed=BOOT_SEED):
    order = np.argsort(cl, kind="mergesort"); _, start, cnt = np.unique(cl[order], return_index=True, return_counts=True); G = len(start)
    rng = np.random.default_rng(seed)
    for _ in range(nb):
        pick = rng.integers(0, G, G); c = cnt[pick]; off = np.repeat(start[pick] - np.concatenate([[0], np.cumsum(c)[:-1]]), c) + np.arange(c.sum())
        yield order[off]
def score_set(name, groups, cl, P, T, ref_arm, pairs, neg_name="lymphocyte", normal_name="normal", nb=NB, cluster_kind="patient"):
    arms = list(P); O = {a: outputs(P[a], T[a]) for a in arms}; G = {g: m for g, m in groups.items() if m.any()}
    neg, nrm = G.get(neg_name), G.get(normal_name)
    tgt_ly = float(O[ref_arm]["flag"][neg].mean()) if neg is not None else None
    tgt_nm = float(O[ref_arm]["flag"][nrm].mean()) if nrm is not None else None
    def flags(idx):
        out = {}
        for a in arms:
            o = O[a]; R = o["R"][idx]; f = dict(own=o["flag"][idx])
            if neg is not None: f["matched_ly"] = R >= kq(R[neg[idx]], tgt_ly)
            if nrm is not None: f["matched_normal"] = R >= kq(R[nrm[idx]], tgt_nm)
            out[a] = f
        return out
    full = flags(np.arange(len(cl))); kinds = list(next(iter(full.values())).keys())
    res = dict(set=name, cluster_kind=cluster_kind, n=int(len(cl)), clusters=int(len(np.unique(cl))), ref_arm=ref_arm,
               matched_targets=dict(lymphocyte=tgt_ly, normal=tgt_nm), groups={g: dict(n=int(m.sum()), clusters=int(len(np.unique(cl[m])))) for g, m in G.items()}, arms={})
    for a in arms:
        res["arms"][a] = dict(thresholds={k: float(T[a][k]) for k in ("blast", "abnormal")},
                              **{kd: {g: dict(k=int(full[a][kd][m].sum()), n=int(m.sum()), rate=round(float(full[a][kd][m].mean()), 4)) for g, m in G.items()} for kd in kinds},
                              hard_blast_cutoff={g: round(float(O[a]["cut"][m].mean()), 4) for g, m in G.items()},
                              argmax_override_blast={g: round(float((O[a]["lab"][m] == BLAST).mean()), 4) for g, m in G.items()},
                              argmax_blast={g: round(float((O[a]["am"][m] == BLAST).mean()), 4) for g, m in G.items()})
    B = {(a, kd, g): [] for a in arms for kd in kinds for g in G}
    for ix in draws(cl, nb):
        F = flags(ix)
        for g, m in G.items():
            mm = m[ix]; n = mm.sum()
            for a in arms:
                for kd in kinds: B[(a, kd, g)].append(F[a][kd][mm].mean() if n else np.nan)
    res["paired"] = {}
    for a, b in pairs:
        if a not in O or b not in O: continue
        out = {}
        for g, m in G.items():
            for kd in kinds:
                d = np.array(B[(a, kd, g)]) - np.array(B[(b, kd, g)]); d = d[np.isfinite(d)]
                pt = float(full[a][kd][m].mean() - full[b][kd][m].mean())
                out[f"{g}|{kd}"] = dict(diff_pts=round(100 * pt, 2), ci95_pts=[round(100 * float(v), 2) for v in np.percentile(d, [2.5, 97.5])] if len(d) > 50 else None, reps=int(len(d)))
        res["paired"][f"{a}_minus_{b}"] = out
    return res, O
def confusion(groups_label, lab, names):
    import pandas as pd
    return pd.crosstab(pd.Series(groups_label, name="true"), pd.Series([names[i] for i in lab], name="pred_argmax_override")).reindex(columns=names, fill_value=0)
