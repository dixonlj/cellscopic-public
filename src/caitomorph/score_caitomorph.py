# Cellscopic cAItomorph scoring shard. Frozen Model 2d, locked crop and cutoffs. CPU.
# For research and education use only — not for diagnosis.
import io, json, os, ssl, sys, time, zipfile, shutil, urllib.request, types
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_2d as L
SHARD_ID, N_SHARDS = int(os.environ.get("CAITOMORPH_SHARD", "0")), int(os.environ.get("CAITOMORPH_N_SHARDS", "4"))
assert 0 <= SHARD_ID < N_SHARDS
SCRIPT_SHA = ""  # filled in below from this file
TIME_GUARD_S = 10.5 * 3600     # stop cleanly before the 12 h session limit; partial aggregates are kept
DISCLAIMER = "For research and education use only — not for diagnosis."
OUT = Path(os.environ.get("CAITOMORPH_OUT", "runs_local/caitomorph")); TMP = Path(os.environ.get("CAITOMORPH_TMP", "data_local/caitomorph"))
OUT.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
SCRIPT_SHA = L.sha256(Path(__file__).resolve())
T0 = time.time()
torch.set_num_threads(max(1, os.cpu_count() or 1))
print(DISCLAIMER, "| shard", SHARD_ID, "of", N_SHARDS, "| cpu", os.cpu_count(), "| torch", torch.__version__, flush=True)

# TLS verification stays on. If the dataset server omits an intermediate certificate,
# set CAITOMORPH_EXTRA_CA to a PEM file containing that intermediate certificate.
import certifi
CTX = ssl.create_default_context(); CTX.load_verify_locations(cafile=certifi.where())
if os.environ.get("CAITOMORPH_EXTRA_CA"): CTX.load_verify_locations(cafile=os.environ["CAITOMORPH_EXTRA_CA"])
assert CTX.verify_mode == ssl.CERT_REQUIRED and CTX.check_hostname
BASE = "https://nefeli.helmholtz-munich.de/records/9bv4e-3ag16/files/"
def download(name, dest, expect=None):
    t = time.time(); n = 0
    with urllib.request.urlopen(BASE + name + "?download=1", context=CTX, timeout=120) as r, open(dest, "wb") as f:
        while True:
            b = r.read(1 << 22)
            if not b: break
            f.write(b); n += len(b)
    print(f"downloaded {name}: {n} bytes in {(time.time()-t)/60:.1f} min", flush=True)
    if expect: assert n == expect, f"size mismatch {n} != {expect}"

MODEL, STAIN = L.load_2d()
download("metadata.csv", TMP / "metadata.csv", 13411)
meta = pd.read_csv(TMP / "metadata.csv")
ZIP = TMP / "caitomorph_test_set.zip"
download("caitomorph_test_set.zip", ZIP, 8711383454)
zsha = L.sha256(ZIP); print("zip sha256", zsha, flush=True)
EXPECT_ZIP_SHA = 'd8f9e3206236a2178d0cf537265511db91bea40b9b45523c8719a55a817c2d2f'
if EXPECT_ZIP_SHA: assert zsha == EXPECT_ZIP_SHA, "zip hash differs from sanity kernel"
zf = zipfile.ZipFile(ZIP)
byp = defaultdict(list)
for n in zf.namelist():
    if not n.endswith("/") and n.lower().endswith((".tif", ".tiff")):
        byp[n.split("/")[-2]].append(n)
folders = sorted(byp)
assert len(folders) == 409 and sum(len(v) for v in byp.values()) == 201560
# balanced shards: patients sorted by folder name, dealt round-robin (label-blind)
mine = [p for i, p in enumerate(folders) if i % N_SHARDS == SHARD_ID]
print("shard patients", len(mine), "cells", sum(len(byp[p]) for p in mine), flush=True)

PART = OUT / f"caito_shard{SHARD_ID}_patients_PARTIAL.csv"
rows = []; stopped = False; n_done = 0; n_cells_done = 0
def save_partial():
    pd.DataFrame(rows).to_csv(PART, index=False)

BS = 16
for pi, p in enumerate(mine):
    if time.time() - T0 > TIME_GUARD_S:
        stopped = True; print("TIME GUARD reached; stopping with partial results", flush=True); break
    members = sorted(byp[p])
    probs = []; failed = 0; loc_fail = 0; padded = 0; batch = []
    def run(batch):
        if not batch: return
        x = torch.stack(batch)
        with torch.no_grad():
            lg = MODEL.head(MODEL.features(x))
        probs.append(torch.softmax(lg.float(), 1).numpy())
    for m in members:
        try:
            im, mode, size, fmt = L.open_rgb_bytes(zf.read(m))
            crop, located, side, pad = L.cell_centered_crop_info(im)
            loc_fail += (not located); padded += pad
            batch.append(L.to_tensor(L.jpeg92(crop), STAIN))
        except Exception as e:
            failed += 1; sys.stderr.write(f"failed {m}: {e}\n"); continue
        if len(batch) == BS: run(batch); batch = []
    run(batch)
    P = np.concatenate(probs) if probs else np.zeros((0, 10), np.float32)
    flag, blast = L.flag_rule(P) if len(P) else (np.zeros(0, bool), np.zeros(0, bool))
    pb = P[:, L.BLAST] if len(P) else np.zeros(0)
    rows.append(dict(patient_id=p, shard=SHARD_ID, n_files=len(members), n_scored=int(len(P)), n_failed=int(failed),
                     n_flagged=int(flag.sum()), n_blast_call=int(blast.sum()),
                     mean_pblast=float(pb.mean()) if len(pb) else np.nan, p90_pblast=float(np.percentile(pb, 90)) if len(pb) else np.nan,
                     locate_fail=int(loc_fail), reflect_padded=int(padded)))
    n_done += 1; n_cells_done += len(members)
    if n_done % 5 == 0 or n_done == len(mine):
        save_partial(); el = time.time() - T0
        print(f"  patients {n_done}/{len(mine)} cells {n_cells_done} {el/60:.1f} min ({n_cells_done/max(el,1):.2f} cells/s incl. download)", flush=True)
save_partial()
df = pd.DataFrame(rows)
final = OUT / f"caito_shard{SHARD_ID}_patients.csv"
if not stopped and n_done == len(mine): df.to_csv(final, index=False)
json.dump(dict(shard=SHARD_ID, n_shards=N_SHARDS, patients_assigned=len(mine), patients_done=n_done, complete=(not stopped and n_done == len(mine)),
               cells=int(df.n_files.sum()) if len(df) else 0, failed=int(df.n_failed.sum()) if len(df) else 0, ckpt_sha=L.CK_SHA, zip_sha256=zsha,
               script_sha=SCRIPT_SHA, cutoffs=dict(abnormal=L.ABN_CUT, blast=L.BLAST_CUT), runtime_min=round((time.time()-T0)/60, 1),
               disclaimer=DISCLAIMER), open(OUT / f"caito_shard{SHARD_ID}_run_info.json", "w"), indent=1)
open(OUT / "README_PRIVATE.txt", "w").write(f"PRIVATE per-patient aggregates for the cAItomorph test. Never publish. {DISCLAIMER}\n")
print("DONE shard", SHARD_ID, "complete", (not stopped and n_done == len(mine)), DISCLAIMER, flush=True)

# For research and education use only — not for diagnosis.
