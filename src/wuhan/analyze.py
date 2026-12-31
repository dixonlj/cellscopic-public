# Analysis of the Wuhan lymphoblast test (Amendment 1). Aggregate only.
# For research and education use only — not for diagnosis.
import json, math, os, sys
import numpy as np, pandas as pd
from pathlib import Path
D = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("WUHAN_OUT", "runs_local/wuhan"))
df = pd.read_csv(D / "wuhan_lymphoblast_cells_PRIVATE.csv")
info = json.load(open(D / "wuhan_run_info.json"))
NAMES = ["neutrophil_segmented", "neutrophil_band", "lymphocyte", "monocyte", "eosinophil", "basophil",
         "immature_granulocyte", "erythroblast", "blast", "reactive_lymphocyte"]
def wilson(k, n, z=1.959963984540054):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; den = 1 + z*z/n
    c = (p + z*z/(2*n)) / den; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return (c - h, c + h)
def summarize(d):
    n = len(d); kf = int(d.flagged.astype(bool).sum()); kb = int(d.blast_call.astype(bool).sum())
    miss = d[~d.flagged.astype(bool)]
    return dict(n=n, flagged=kf, sensitivity=kf/n, ci=wilson(kf, n), blast_calls=kb, blast_only=kb/n, blast_ci=wilson(kb, n),
                missed=len(miss),
                argmax_all={NAMES[i]: int(v) for i, v in d.argmax.value_counts().sort_index().items()},
                argmax_missed={NAMES[i]: int(v) for i, v in miss.argmax.value_counts().sort_index().items()},
                pblast_pct={str(q): float(np.percentile(d.p_blast, q)) for q in (5, 10, 25, 50, 75, 90)},
                by_ext={e: dict(n=int(len(g)), flagged=int(g.flagged.astype(bool).sum()), sens=float(g.flagged.astype(bool).mean()),
                                blast=float(g.blast_call.astype(bool).mean())) for e, g in d.groupby(d.member.str.lower().str.extract(r"\.(jpg|png)$")[0])})
ok = df[~df.failed.astype(bool)]
kept = ok[ok.kept.astype(bool)]
res = dict(total_rows=len(df), failed=int(df.failed.astype(bool).sum()), dedup=summarize(kept), all_including_duplicates=summarize(ok),
           sizes=dict(min_w=int(ok.width.min()), max_w=int(ok.width.max()), min_h=int(ok.height.min()), max_h=int(ok.height.max()),
                      thumbnailed=int(ok.thumbnailed.astype(bool).sum())),
           run=info.get("scoring"), dedup_info=info.get("dedup"), sanity=info.get("sanity_v2"))
# No near-duplicate pair list was saved. Worst-case bounds from removing 30 arbitrary images.
def bounds(s, key, r=30):
    k, n = s[key], s["n"]
    lo, hi = (k-r)/(n-r), k/(n-r)
    return dict(removed=r, lower=lo, lower_flagged=k-r, lower_ci=wilson(k-r,n-r),
                upper=hi, upper_flagged=k, upper_ci=wilson(k,n-r), remaining=n-r)
res["near_duplicate_bounds"] = dict(primary=bounds(res["dedup"], "flagged"), blast_only=bounds(res["dedup"], "blast_calls"))
json.dump(res, open(D / "results_aggregate.json", "w"), indent=1)
print(json.dumps(res, indent=1))

# For research and education use only — not for diagnosis.
