# Builds RESULTS.md from aggregate summaries only. For research and education use only — not for diagnosis.
import json, os, glob, hashlib, re
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "results_PRIVATE")
def J(s):
    p = os.path.join(R, f"{s}_summary.json"); return json.load(open(p)) if os.path.exists(p) else None
S = {s: J(s) for s in ("lld", "ku", "cytologia", "asan", "wbcbench")}
dev = json.load(open(os.path.join(H, "out/cellscopic-bbl-heads/dev_summary_bbl.json")))
def pr(s, a, b, key):
    x = (S[s] or {}).get("paired", {}).get(f"{a}_minus_{b}", {}).get(key); return x
def fmt(x): return "n/a" if not x else f"{x['diff_pts']:+.1f} pts (95% CI {x['ci95_pts'][0]:+.1f} to {x['ci95_pts'][1]:+.1f})" if x.get("ci95_pts") else f"{x['diff_pts']:+.1f} pts (no CI)"
def rate(s, a, kind, g):
    try: v = S[s]["arms"][a][kind][g]; return v["rate"], v["k"], v["n"]
    except Exception: return None
def rs(s, a, kind, g):
    v = rate(s, a, kind, g); return "—" if v is None else f"{100*v[0]:.1f}% ({v[1]}/{v[2]})"
# §9
prim = pr("lld", "L", "Bpub", "blast|matched_ly")
lo, hi, d = (prim["ci95_pts"][0], prim["ci95_pts"][1], prim["diff_pts"]) if prim and prim.get("ci95_pts") else (None, None, None)
def diffrate(s, g, kind="own"):
    a, b = rate(s, "L", kind, g), rate(s, "Bpub", kind, g); return None if a is None or b is None else 100 * (a[0] - b[0])
g1 = diffrate("lld", "normal"); g2 = diffrate("wbcbench", "lymphocyte")
guard = (g1 is not None and g1 <= 2.0) and (g2 is not None and g2 <= 2.0)
if lo is not None and lo > 0 and d >= 3.0 and guard: verdict = "L wins"
elif hi is not None and hi < 0: verdict = "L loses"
else: verdict = "no clear difference"
def better(vals, higher=True):
    v = [x for x in vals if x is not None]; need = len(vals) // 2 + 1
    return sum((x > 0) if higher else (x < 0) for x in v) >= need, v
s1 = better([pr("wbcbench", "L", "Bpub", "blast|matched_ly") and pr("wbcbench", "L", "Bpub", "blast|matched_ly")["diff_pts"], pr("cytologia", "L", "Bpub", "blast|matched_ly") and pr("cytologia", "L", "Bpub", "blast|matched_ly")["diff_pts"]])
s2 = better([diffrate("ku", "lymphocyte"), diffrate("lld", "lymphocyte"), diffrate("cytologia", "lymphocyte"), diffrate("wbcbench", "lymphocyte")], higher=False)
s3 = better([diffrate("ku", "reactive_lymphocyte"), diffrate("cytologia", "reactive_lymphocyte"), diffrate("wbcbench", "reactive_lymphocyte")], higher=False)
s4 = better([diffrate("lld", "monoblast"), diffrate("lld", "promonocyte"), diffrate("cytologia", "monoblast")])
nsec = sum(x[0] for x in (s1, s2, s3, s4)); gate = verdict == "L wins" and nsec >= 2
ph = hashlib.sha256(open(os.path.join(H, "PREREG.md"), "rb").read()).hexdigest()
A = ["Bpub", "L", "B2d", "2d"]; AN = {"Bpub": "frozen public B head", "L": "frozen L head", "B2d": "frozen-2d-features head", "2d": "locked 2d (0.585/0.135)"}
L = ["# CEL-31 RESULTS — DinoBloom-L vs DinoBloom-B, Arm 1 (frozen features)", "**For research and education use only — not for diagnosis.**", "",
     f"PREREG.md sha256 at scoring: {ph}. Aggregate results only; no images, per-cell, per-image, per-patient or per-film rows.", "",
     "## §9 verdict", f"**{verdict}.** Primary (LLD, blast review-queue recall at matched lymphocyte false-flag rate, L − Bpub): {fmt(prim)}; patient-cluster bootstrap, 5,000 reps.",
     f"Guardrails: LLD normal false flags L − Bpub (own cutoffs) {g1:+.1f} pts; WBCBench lymphocyte false flags L − Bpub {g2:+.1f} pts (limit +2.0 each)." if g1 is not None and g2 is not None else "Guardrails: not computable.",
     f"Secondary targets favouring L (Amendment 3): S1 {s1[0]}, S2 {s2[0]}, S3 {s3[0]}, S4 {s4[0]} → {nsec}/4. Gate to Arm 2: **{'met (still needs a quota check and Liam\'s OK)' if gate else 'not met'}**.",
     "Model 2d stays the deployed reference in every case. CEL-32 (lymph specialist) uses L features only if the verdict is 'L wins'.", ""]
L += ["## Heads and cutoffs (selected on val_in + Asan MultiFocus tray + Raabin Test-B, 2d rule)", "| Arm | best epoch | t_blast | t_abnormal | tray score |", "|---|---|---|---|---|"]
for b in ("Bpub", "L", "B2d"):
    L.append(f"| {AN[b]} | {dev['best_epoch'][b].get('epoch')} | {dev['thresholds'][b]['blast']:.3f} | {dev['thresholds'][b]['abnormal']:.3f} | {dev['best_epoch'][b].get('score', float('nan')):.3f} |")
L.append(f"| {AN['2d']} | — | 0.135 | 0.585 | — |"); L.append("")
SETN = {"lld": "LLD (LeukemiaAttri H_100X_C2; Rehman et al. 2024; CC BY-NC-ND 4.0) — patient clusters", "ku": "KU-Optofil (sealed; CC BY 4.0) — patient clusters; blasts from 3 patients", "cytologia": "CytologIA (credit: GFHC; Licence Ouverte 2.0 / CC BY) — image clusters", "asan": "Asan MultiFocus — selection-tray source, descriptive only", "wbcbench": "WBCBench 2026 (Tian et al., ISBI 2026) — RE-USED DEVELOPMENT BENCHMARK, scored on the box only; film clusters"}
for s, x in S.items():
    if not x: L += [f"## {SETN[s]}", "Not scored (see PROGRESS.md).", ""]; continue
    L += [f"## {SETN[s]}", f"n = {x['n']}, clusters = {x['clusters']}; matched targets (locked 2d): lymphocyte {100*x['matched_targets']['lymphocyte']:.1f}%" + (f", normal {100*x['matched_targets']['normal']:.1f}%" if x['matched_targets'].get('normal') is not None else "") + f"; dropped (failed) {x.get('n_dropped_failed', 0)}.", ""]
    gs = list(x["groups"])
    L += ["Review-queue flag rate at own cutoffs (blast rows = recall; normal/lymph/reactive rows = false flags):", "| group (n, clusters) | " + " | ".join(AN[a] for a in A if a in x["arms"]) + " |", "|---|" + "---|" * sum(a in x["arms"] for a in A)]
    for g in gs: L.append(f"| {g} ({x['groups'][g]['n']}, {x['groups'][g]['clusters']}) | " + " | ".join(rs(s, a, "own", g) for a in A if a in x["arms"]) + " |")
    if "blast" in gs:
        L += ["", "At matched lymphocyte false-flag rate:", "| group | " + " | ".join(AN[a] for a in A if a in x["arms"]) + " |", "|---|" + "---|" * sum(a in x["arms"] for a in A)]
        for g in gs: L.append(f"| {g} | " + " | ".join(rs(s, a, "matched_ly", g) for a in A if a in x["arms"]) + " |")
    L += ["", "Paired differences (cluster bootstrap 95% CI):"]
    for pair in ("L_minus_Bpub", "L_minus_B2d", "Bpub_minus_B2d", "L_minus_2d"):
        P = x["paired"].get(pair, {})
        keys = [k for k in ("blast|matched_ly", "blast|matched_normal", "blast|own", "lymphocyte|own", "normal|own", "reactive_lymphocyte|own", "monoblast|own", "promonocyte|own", "monoblast|matched_ly", "promonocyte|matched_ly") if k in P]
        if keys: L.append(f"- {pair}: " + "; ".join(f"{k} {fmt(P[k])}" for k in keys))
    L += ["", f"Confusion matrices (argmax-with-override, aggregate counts, local only): results_PRIVATE/{s}_confusion_override_{{Bpub,L,B2d,2d}}.csv", ""] + [f"_{n}_" for n in x.get("notes", [])] + [""]
open(os.path.join(H, "RESULTS_BODY.tmp.md"), "w").write("\n".join(L)); print(verdict, fmt(prim), "sec", nsec, "gate", gate)
