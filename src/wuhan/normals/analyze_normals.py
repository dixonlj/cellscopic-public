# Single aggregate analysis of the Wuhan normal-cell test.
# For research and education use only — not for diagnosis.
import json, math, hashlib, os, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
O=Path(sys.argv[1] if len(sys.argv)>1 else os.environ.get("WUHAN_OUT","runs_local/wuhan_normals"))
info=json.loads((O/"spec_run_info.json").read_text())
agg=json.loads((O/"spec_aggregate.json").read_text())
cfg=json.loads((HERE/"spec_config.json").read_text())
DISC="For research and education use only — not for diagnosis."
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
# Hashes of the original frozen documents; public copies are sanitized.
plan="6865763a5d139b09a888b9c19eca71ebfac22d20e9f6df94721ad53c0841b793"
amd="13faa100f208674a6014f5d7cba088e3604a9b0ddd1a2c08a335c0484b0393f0"
assert plan==info["prereg_sha"]==agg["prereg_sha"] and plan in (HERE/"SPEC_PLAN.md").read_text()
assert amd==info["amendment_sha"]==agg["amendment_sha"] and amd in (HERE/"SPEC_AMENDMENT_1.md").read_text()
assert info["finished"] and agg["finished"]
assert info["ckpt_sha"]=="ea5c9652b9f49d011ef003a5e68a909abee994c50dbada58b5b007257fe96240"
assert info["cutoffs"]==dict(abnormal=.585,blast=.135) and info["crop"]=="clamped (default)"
assert set(info["downloads"])==set(cfg["files"])
for f,e in cfg["files"].items():
 d=info["downloads"][f]
 assert d["verified"] and d["md5"]==e["md5"] and d["bytes"]==e["size"]
out=O/"RESULTS_spec.md"
assert not out.exists(),"Analysis has already been written."

def metric(s):
 n,k=s["n"],s["flagged"]
 if not n:return dict(n=0,flagged=0,rate=None,ci=None,specificity=None,specificity_ci=None)
 z=1.959963984540054;p=k/n;den=1+z*z/n
 c=(p+z*z/(2*n))/den;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 lo,hi=max(0.,c-h),min(1.,c+h)
 return dict(n=n,flagged=k,rate=p,ci=[lo,hi],specificity=1-p,specificity_ci=[1-hi,1-lo])
def pct(x):return "n/a" if x is None else f"{100*x:.2f}%"
def ci(x):return "n/a" if x is None else f"{pct(x[0])}–{pct(x[1])}"
def band(p):
 if p is None:return "n/a"
 return "good" if p<=.10 else ("concerning" if p<=.25 else "poor")
def table(headers,rows):
 return ["| "+" | ".join(headers)+" |","|"+"---| "*0+"---|",*["| "+" | ".join(map(str,r))+" |" for r in rows],""]
def tab(headers,rows):
 return ["| "+" | ".join(headers)+" |","|"+"---|"*len(headers),*["| "+" | ".join(str(v) for v in r)+" |" for r in rows],""]

classes=cfg["classes"];data=info["classes"]
per={c["name"]:metric(data[c["name"]]["results"]) for c in classes if "results" in data.get(c["name"],{})}
for st in ("normal","separate"):
 ns=[c["name"] for c in classes if c["stratum"]==st and c["name"] in per]
 assert sum(per[n]["n"] for n in ns)==agg["strata"][st]["n"]
 assert sum(per[n]["flagged"] for n in ns)==agg["strata"][st]["flagged"]
primary=metric(agg["strata"]["normal"]);separate=metric(agg["strata"]["separate"])
normal=[c["name"] for c in classes if c["stratum"]=="normal" and c["name"] in per and per[c["name"]]["n"]]
macro=sum(per[n]["rate"] for n in normal)/len(normal) if normal else None
weight=sum(data[n]["deduplicated"] for n in normal)
weighted=sum(per[n]["rate"]*data[n]["deduplicated"] for n in normal)/weight if weight else None
mapping=dict(zip(["Lymphocyte","Monocyte","Segmented_neutrophil","Band_neutrophil","Eosinophil","Basophil"],
 ["lymphocyte","monocyte","neutrophil_segmented","neutrophil_band","eosinophil","basophil"]))
N=agg["strata"]["normal"];S=agg["strata"]["separate"]
names=list(N["predicted"])

L=["# Wuhan ALSNet normal-cell false-flag test: aggregate results","",f"**{DISC}**","",
f"- Plan SHA-256: {plan}",f"- Colab hardware amendment SHA-256: {amd}",
f"- Hardware: {info.get('platform')} {info.get('hardware',{}).get('gpu','')}. Active runtime: {info['total_minutes']:.2f} minutes.",
f"- Model 2d checkpoint: {info['ckpt_sha']}. Default clamped crop; locked cutoffs 0.585 (abnormal) and 0.135 (blast).",
f"- All {len(info['downloads'])} archives matched their Zenodo sizes and MD5 checksums.",
"- Language: Python, because the existing Model 2d pipeline is Python.","",
"## Primary result","",
f"**False flags: {primary['flagged']:,}/{primary['n']:,} = {pct(primary['rate'])}** (95% Wilson CI {ci(primary['ci'])}).",
f"**Specificity: {pct(primary['specificity'])}** (95% Wilson CI {ci(primary['specificity_ci'])}).",
f"Descriptive band: **{band(primary['rate'])}**. These bands are descriptive, not pass/fail: good ≤10%, concerning >10% to 25%, poor >25%.","",
f"Secondary: unweighted mean across normal classes {pct(macro)}; weighted by deduplicated class counts {pct(weighted)}.",
f"Blast-only rule on normal cells: {N['blast_calls']}/{N['n']} = {pct(N['blast_calls']/N['n'] if N['n'] else None)}.",
f"Normal-cell flag triggers: both {N['both_triggers']}; abnormal only {N['abnormal_only']}; blast only {N['blast_only_trigger']}.","",
"## Inventory and deduplication",""]
L+=tab(["Class","Group","Images","Decode failures","Duplicates removed","Deduplicated","Sampled","Scored","Scoring failures"],
 [[c["name"],c["stratum"],*[data.get(c["name"],{}).get(k,"—") for k in ["images","decode_failures","duplicates_removed","deduplicated","sampled"]],
   data.get(c["name"],{}).get("results",{}).get("n",0),data.get(c["name"],{}).get("scoring_failures","—")] for c in classes])
L+=["## Normal WBC by class",""]
rows=[];correct=0
for n in normal+[c["name"] for c in classes if c["stratum"]=="normal" and c["name"] in per and not per[c["name"]]["n"]]:
 m=per[n];co=data[n]["results"]["predicted"][mapping[n]];correct+=co
 rows.append([n,f"{m['flagged']}/{m['n']}",pct(m["rate"]),ci(m["ci"]),pct(m["specificity"]),f"{co}/{m['n']}",band(m["rate"])])
L+=tab(["Class","Flagged/scored","False-flag rate","95% Wilson CI","Specificity","Correct argmax","Descriptive band"],rows)
L += [f"Overall correct argmax classification: {correct}/{primary['n']} ({pct(correct/primary['n'] if primary['n'] else None)}).","",
"## Separate stratum","",
"Erythroid precursors, immature granulocytes, plasma cells and promonocytes are excluded from specificity.","",
f"**Pooled: {separate['flagged']:,}/{separate['n']:,} = {pct(separate['rate'])}** (95% Wilson CI {ci(separate['ci'])}).",""]
L+=tab(["Class","Flagged/scored","Flag rate","95% Wilson CI"],
 [[c["name"],f"{per[c['name']]['flagged']}/{per[c['name']]['n']}",pct(per[c["name"]]["rate"]),ci(per[c["name"]]["ci"])] for c in classes if c["stratum"]=="separate" and c["name"] in per])
L+=["## Predicted classes","",
 "The table below shows what the false flags on normal cells were predicted as, and the overall distributions.",""]
L+=tab(["Predicted class","Normal false flags","Share of false flags","All normal cells","All separate-stratum cells"],
 [[p,N["predicted_flagged"][p],pct(N["predicted_flagged"][p]/N["flagged"] if N["flagged"] else None),N["predicted"][p],S["predicted"][p]] for p in names])
L+=["## Confusion matrix","","Rows are dataset classes; columns are Model 2d argmax predictions.",""]
L+=tab(["True class"]+["Seg N","Band N","Lymph","Mono","Eos","Baso","IG","Erythro","Blast","React L"],
 [[c["name"]]+[data[c["name"]]["results"]["predicted"][p] for p in names] for c in classes if c["name"] in per])
L+=["## Crop and duplicate checks",""]
L+=tab(["Class","Located","Not located","Clamped","Shifted","Padded","Thumbnailed","Near-duplicate pairs in sample"],
 [[c["name"],*[data[c["name"]]["results"]["crop"][k] for k in ["located","locate_failed","clamped","shifted","padded","thumbnailed"]],
 data[c["name"]]["near_duplicates_in_sample"]["confirmed_pairs"]] for c in classes if c["name"] in per])
cross=agg["cross_class_exact_duplicates"]
L += [f"Exact pixel images shared across classes: {cross['unique_pixel_images_in_multiple_classes']}. Sampled images affected: {sum(cross['sampled_images_affected'].values())}. Cross-class duplicates and near-duplicates were reported only and retained.",""]
missing=[c["name"] for c in classes if data.get(c["name"],{}).get("status")!="complete"]
if missing:L += ["Classes not completed: "+", ".join(missing)+".",""]
dl=sum(x["minutes"] for x in info["downloads"].values())
dd=sum(x.get("dedup_minutes",0) for x in data.values())
sc=sum(x.get("scoring_minutes",0) for x in data.values())
L += [f"Recorded time: downloads {dl:.1f} min; deduplication and sampling {dd:.1f} min; scoring {sc:.1f} min.","",
"## Caveats","",
"- No patient IDs are available. Cells may be correlated within patients or smears, so the cell-level Wilson confidence intervals are too tight.",
"- These images are bone marrow, not peripheral blood. Model 2d was built for peripheral blood smears.",
"- The dataset includes marrow from patients with ALL, AML and APL and from healthy controls. Normal labels refer to cell types, not necessarily to healthy donors.",
"- The Lymphocyte class does not distinguish reactive lymphocytes.",
"- The primary result pools seeded samples with equal caps per normal class; the population-weighted result is secondary.",
"- Other blasts, malignant cells, megakaryocytes, and ambiguous or artifact classes were excluded.",
"- Scanner, stain and laboratory differences are possible. Overlap with training data was not checked. Dataset labels were taken as given.",
"- Colab GPU float32 results can differ slightly from CPU results near the cutoffs.","",
"Credit: Guangqi Wang et al., ALSNet dataset, Zenodo 16901779, CC BY-SA 4.0; paper DOI 10.1007/s00428-026-04492-4.","",
f"**{DISC}**",""]
out.write_text("\n".join(L))
(O/"results_aggregate_spec.json").write_text(json.dumps(dict(disclaimer=DISC,prereg_sha=plan,amendment_sha=amd,
 primary=primary,descriptive_band=band(primary["rate"]),macro_false_flag_rate=macro,
 population_weighted_false_flag_rate=weighted,separate=separate,per_class=per),indent=1)+"\n")
print(out)

# Credit: Wang et al., ALSNet dataset, Zenodo 16901779, CC BY-SA 4.0.
# For research and education use only — not for diagnosis.
