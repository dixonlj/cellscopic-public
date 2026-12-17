# CEL-31 scoring driver (box; aggregate output only). For research and education use only — not for diagnosis.
# usage: python3 run_scoring.py {lld|ku|cytologia|asan|wbcbench} [nb]
import sys, os, json, glob, io, hashlib
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from score_lib import score_set, confusion
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out"); RES = os.path.join(HERE, "results_PRIVATE"); os.makedirs(RES, exist_ok=True)
DISC = "For research and education use only — not for diagnosis."
CN = ["neutrophil_segmented", "neutrophil_band", "lymphocyte", "monocyte", "eosinophil", "basophil", "immature_granulocyte", "erythroblast", "blast", "reactive_lymphocyte"]
s = sys.argv[1]; nb = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
HD = os.path.join(OUT, "cellscopic-bbl-heads", "heads"); TH = json.load(open(os.path.join(HD, "thresholds_bbl.json")))
def head(b):
    sd = torch.load(os.path.join(HD, f"head_{b}.pt"), map_location="cpu"); d = sd["0.weight"].shape[0]
    h = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.1), nn.Linear(d, 10)); h.load_state_dict(sd); h.eval(); return h
def P(h, X):
    with torch.no_grad(): return torch.softmax(h(torch.from_numpy(X.astype(np.float32))), 1).numpy()
T = {b: dict(blast=TH[b]["blast"], abnormal=TH[b]["abnormal"]) for b in ("Bpub", "L", "B2d")}; T["2d"] = dict(blast=0.135, abnormal=0.585)
PAIRS = [("L", "Bpub"), ("L", "B2d"), ("Bpub", "B2d"), ("L", "2d"), ("Bpub", "2d"), ("B2d", "2d")]
notes = []
if s == "wbcbench":
    FD = os.path.join(HERE, "wbcbench_local_PRIVATE", "feats"); L2 = "/tmp/lsp_work/wbcb"
    nch = len(glob.glob(os.path.join(FD, "wb_*_ok.npy")))
    F = {b: np.concatenate([np.load(os.path.join(FD, f"wb_{k:03d}_{b}_feats_PRIVATE.npy")) for k in range(nch)]) for b in ("Bpub", "L")}
    ok = np.concatenate([np.load(os.path.join(FD, f"wb_{k:03d}_ok.npy")) for k in range(nch)])
    lab = np.load(os.path.join(FD, "labels_PRIVATE.npy"), allow_pickle=True); film = pd.factorize(np.load(os.path.join(FD, "film_PRIVATE.npy"), allow_pickle=True))[0]
    F["B2d"] = np.load(os.path.join(L2, "wbcb_feats_PRIVATE.npy")); p2d = np.load(os.path.join(L2, "wbcb_probs2d_PRIVATE.npy")); ok2 = np.load(os.path.join(L2, "wbcb_ok.npy"))
    assert len(F["B2d"]) == len(F["L"]) == len(lab) == 16467, "row mismatch"
    assert (pd.factorize(np.load(os.path.join(L2, "wbcb_film_PRIVATE.npy")))[0] == film).all(), "film order mismatch vs CEL-32 arrays"
    keep = ok & ok2; WB = {"SNE": "neutrophil_segmented", "BNE": "neutrophil_band", "LY": "lymphocyte", "MO": "monocyte", "EO": "eosinophil", "BA": "basophil",
                           "MMY": "immature_granulocyte", "MY": "immature_granulocyte", "PMY": "immature_granulocyte", "BL": "blast", "VLY": "reactive_lymphocyte"}
    g = np.array([WB.get(str(x), "unscored") for x in lab]); keep &= g != "unscored"; cl = film; ck = "film (patient_hash is a film key)"
    notes.append("WBCBench 2026 pristine phase-2 test — RE-USED DEVELOPMENT BENCHMARK, not clean; scored on the box only; Tian et al., ISBI 2026")
    G = {"blast": g == "blast", "lymphocyte": g == "lymphocyte", "reactive_lymphocyte": g == "reactive_lymphocyte", "normal": np.isin(g, CN[:6]), "monocyte": g == "monocyte"}
else:
    d = os.path.join(OUT, f"cellscopic-bbl-ext-{s}"); m = pd.read_csv(glob.glob(os.path.join(d, "*_score_PRIVATE.csv"))[0])
    nm = os.path.basename(glob.glob(os.path.join(d, "*_score_PRIVATE.csv"))[0]).replace("_score_PRIVATE.csv", "")
    F = {b: np.load(os.path.join(d, f"{nm}_{b}_feats_PRIVATE.npy"))[m.ti_old.values] for b in ("Bpub", "L")}
    p2d = m[[f"po_{j}" for j in range(10)]].values.astype(np.float32); ok = m.ok.values.astype(bool) if "ok" in m else np.ones(len(m), bool)
    f2 = os.path.join(d, f"{nm}_B2d_feats_PRIVATE.npy")
    if os.path.exists(f2): F["B2d"] = np.load(f2)[m.ti_old.values]
    else:
        d2 = os.path.join(OUT, f"cellscopic-bbl-ext-{s}-2dfeat"); m2 = pd.read_csv(glob.glob(os.path.join(d2, "*_score_PRIVATE.csv"))[0])
        p22 = m2[[f"po_{j}" for j in range(10)]].values.astype(np.float32); diff = float(np.abs(p22 - p2d).max()) if len(m2) == len(m) else 9.0
        notes.append(f"{s}: frozen-2d head features from the -2dfeat kernel; 2d-probability reproduction max abs diff {diff:.2e}")
        if diff <= 1e-3: F["B2d"] = np.load(os.path.join(d2, f"{nm}_B2d_feats_PRIVATE.npy"))[m2.ti_old.values]
        else: notes.append(f"{s}: reproduction FAILED (> 1e-3); frozen-2d head NOT reported (Amendment 2)")
    keep = ok.copy(); cl = pd.factorize(m.cluster.astype(str))[0]
    if s == "lld":
        g = m.group.astype(str).values; ck = "patient (IDs parsed from filenames, unconfirmed)"
        G = {"blast": np.isin(g, ["myeloblast", "lymphoblast", "monoblast", "abnormal promyelocyte"]), "lymphocyte": g == "lymphocyte",
             "normal": np.isin(g, ["neutrophil", "lymphocyte", "monocyte", "eosinophil", "basophil"]), "monoblast": g == "monoblast", "promonocyte": g == "promonocyte",
             "myeloblast": g == "myeloblast", "lymphoblast": g == "lymphoblast", "abnormal_promyelocyte": g == "abnormal promyelocyte", "monocyte": g == "monocyte",
             "atypical_lymphocyte": g == "atypical lymphocyte"}
        notes.append("LeukemiaAttri/LLD H_100X_C2 (Rehman et al., MICCAI 2024, arXiv:2405.10803; CC BY-NC-ND 4.0) — aggregate only")
    elif s == "ku":
        g = m.level2.astype(str).values; ck = "patient"
        G = {"blast": g == "blast", "lymphocyte": g == "lymphocyte", "reactive_lymphocyte": g == "reactive_lymphocyte", "normal": np.isin(g, CN[:6]), "monocyte": g == "monocyte"}
        notes.append("KU-Optofil (Zenodo 17333317, CC BY 4.0) — sealed set; blasts from 3 patients: descriptive")
    elif s == "cytologia":
        g = m.cls.astype(str).values; ck = "image (no patient IDs; CIs too narrow)"
        G = {"blast": np.isin(g, ["LyB", "B", "MBL", "LAM3", "MoB"]), "lymphocyte": g == "LY", "reactive_lymphocyte": g == "LH_lyAct", "normal": np.isin(g, ["PNN", "LY", "MO"]),
             "monoblast": g == "MoB", "monocyte": g == "MO", "lymphoblast": g == "LyB", "myeloblast": g == "MBL", "apl_blast": g == "LAM3", "cll": g == "LLC", "promyelocyte": g == "PM"}
        notes.append("CytologIA (GFHC; Licence Ouverte 2.0 / CC BY; credit the Groupe Francophone d'Hématologie Cellulaire) — aggregate only")
    elif s == "asan":
        g = m.group.astype(str).values; ck = "slide"
        G = {"blast": g == "blast", "lymphocyte": g == "lymphocyte", "reactive_lymphocyte": g == "abnormal_lymphocyte", "normal": g == "lymphocyte"}
        notes.append("Asan MultiFocus (CC0) — 2d's and every head's SELECTION tray source: descriptive only, optimistic")
Pr = {"2d": p2d}
for b in F: Pr[b] = P(head(b), F[b])
keep &= np.all([np.isfinite(Pr[a]).all(1) for a in Pr], axis=0)
Pr = {a: v[keep] for a, v in Pr.items()}; G = {k: v[keep] for k, v in G.items()}; cl = cl[keep]
res, O = score_set(s, G, cl, Pr, T, "2d", PAIRS, nb=nb, cluster_kind=ck)
res["notes"] = notes + [DISC]; res["n_dropped_failed"] = int((~keep).sum())
json.dump(res, open(os.path.join(RES, f"{s}_summary.json"), "w"), indent=1)
lbl = g[keep]
for a in O: confusion(lbl, O[a]["lab"], CN).to_csv(os.path.join(RES, f"{s}_confusion_override_{a}.csv"))
print(json.dumps({k: res[k] for k in ("set", "n", "clusters", "matched_targets")}), "|", "; ".join(notes))
