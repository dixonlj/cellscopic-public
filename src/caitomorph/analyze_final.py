# Final analysis for the cAItomorph test of frozen Model 2d (plan sha256 21a302b12f2e4bc2f66e781b47d636c887532b1025751c68c592b8851f6695fc).
# Input: per-patient aggregate CSVs from the scoring shards + metadata.csv. Aggregate output only.
# For research and education use only — not for diagnosis.
import json, os, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
D = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CAITOMORPH_OUT", "runs_local/caitomorph"))
META = Path(sys.argv[2] if len(sys.argv) > 2 else os.environ.get("CAITOMORPH_METADATA", "data_local/caitomorph/metadata.csv"))
SEED, NBOOT = 20261229, 10000
DISCLAIMER = "For research and education use only — not for diagnosis."

files = sorted(glob.glob(str(D / "caito_shard*_patients.csv")))
assert files, f"no complete shard files in {D}"
A = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
M = pd.read_csv(META)
assert A.patient_id.is_unique, "duplicate patients across shards"
complete = len(A) == 409
A = A.merge(M, on="patient_id", how="left", validate="1:1")
A["F"] = A.n_flagged / A.n_scored
A["B"] = A.n_blast_call / A.n_scored

def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort"); ranks = np.empty(len(allv)); sv = allv[order]
    i = 0
    while i < len(sv):  # average ranks for ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

def boot_ci(pos, neg, seed=SEED):
    rng = np.random.default_rng(seed); pos, neg = np.asarray(pos), np.asarray(neg); vals = []
    for _ in range(NBOOT):
        vals.append(auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

def grp(mask, col):
    return A.loc[mask, col].values
ctrl = A.diagnosis_coarse.isin(["Healthy", "Reactive changes"])
AL = A.diagnosis_coarse == "Acute leukemia"
res = dict(disclaimer=DISCLAIMER, complete_409=complete, n_patients=int(len(A)), cells_scored=int(A.n_scored.sum()), cells_failed=int(A.n_failed.sum()),
           locate_fail_cells=int(A.locate_fail.sum()), reflect_padded_cells=int(A.reflect_padded.sum()))
P = dict(auroc=auroc(grp(AL, "F"), grp(ctrl, "F")), ci=boot_ci(grp(AL, "F"), grp(ctrl, "F")), n_pos=int(AL.sum()), n_neg=int(ctrl.sum()))
if P["auroc"] >= 0.80 and P["ci"][0] > 0.70: P["verdict"] = "Pass"
elif P["auroc"] >= 0.80 or P["ci"][0] > 0.70: P["verdict"] = "Partial"
else: P["verdict"] = "Fail"
res["primary_F_acute_vs_healthy_reactive"] = P
sec = {}
for name, fine in [("ALL", "ALL"), ("AML", "AML"), ("AL_nos", "AL")]:
    m = AL & (A.diagnosis_fine == fine)
    sec[f"{name}_vs_ctrl_F"] = dict(n=int(m.sum()), auroc=auroc(grp(m, "F"), grp(ctrl, "F")), ci=boot_ci(grp(m, "F"), grp(ctrl, "F")))
sec["blast_only_B_acute_vs_ctrl"] = dict(auroc=auroc(grp(AL, "B"), grp(ctrl, "B")), ci=boot_ci(grp(AL, "B"), grp(ctrl, "B")))
H, R = A.diagnosis_coarse == "Healthy", A.diagnosis_coarse == "Reactive changes"
sec["reactive_vs_healthy_F"] = dict(auroc=auroc(grp(R, "F"), grp(H, "F")), ci=boot_ci(grp(R, "F"), grp(H, "F")))
for g in ["Lymphoma", "MDS", "MDS-MPN", "MPN", "Plasma cell neoplasm", "Acute leukemia", "Reactive changes", "Healthy"]:
    m = A.diagnosis_coarse == g
    d = dict(n=int(m.sum()), F_median=float(A.loc[m, "F"].median()), F_q25=float(A.loc[m, "F"].quantile(.25)), F_q75=float(A.loc[m, "F"].quantile(.75)),
             B_median=float(A.loc[m, "B"].median()))
    if g not in ("Healthy", "Reactive changes"):
        d["auroc_vs_ctrl_F"] = auroc(grp(m, "F"), grp(ctrl, "F")); d["ci"] = boot_ci(grp(m, "F"), grp(ctrl, "F"))
    sec[f"group_{g}"] = d
dup = D / "duplicate_patients_PRIVATE.csv"
if dup.exists():
    dd = set(pd.read_csv(dup).patient_id)
    keep = ~A.patient_id.isin(dd)
    sec["duplicate_sensitivity"] = dict(removed=len(dd), auroc=auroc(grp(AL & keep, "F"), grp(ctrl & keep, "F")), ci=boot_ci(grp(AL & keep, "F"), grp(ctrl & keep, "F")))
else:
    sec["duplicate_sensitivity"] = "not run (MLL23 duplicate check not available)"
res["secondary_descriptive"] = sec
res["note"] = "Per-cell recall and confusion matrices not possible (no cell labels). No patient-level threshold was fixed in advance, so no patient confusion matrix."
out = D / "RESULTS_caitomorph.json"
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1)); print("saved", out); print(DISCLAIMER)

# For research and education use only — not for diagnosis.
