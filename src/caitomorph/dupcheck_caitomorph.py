# Cellscopic cAItomorph vs MLL23 duplicate check. CPU only. No model scoring.
# For research and education use only — not for diagnosis.
import io, json, os, ssl, sys, time, zipfile, hashlib, urllib.request
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np, pandas as pd, cv2
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
DISCLAIMER = "For research and education use only — not for diagnosis."
OUT = Path(os.environ.get("CAITOMORPH_OUT", "runs_local/caitomorph")); TMP = Path(os.environ.get("CAITOMORPH_TMP", "data_local/caitomorph"))
OUT.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
T0 = time.time(); TIME_GUARD_S = 10.5 * 3600
HAM_MAX = 6; NCC_MIN = 0.98
print(DISCLAIMER, "| cpu", os.cpu_count(), "| numpy", np.__version__, flush=True)

# TLS verification stays on. If the dataset server omits an intermediate certificate,
# set CAITOMORPH_EXTRA_CA to a PEM file containing that intermediate certificate.
import certifi
CTX = ssl.create_default_context(); CTX.load_verify_locations(cafile=certifi.where())
if os.environ.get("CAITOMORPH_EXTRA_CA"): CTX.load_verify_locations(cafile=os.environ["CAITOMORPH_EXTRA_CA"])
assert CTX.verify_mode == ssl.CERT_REQUIRED and CTX.check_hostname

def download(url, dest, expect=None, ctx=None):
    t = time.time(); n = 0
    with urllib.request.urlopen(url, context=ctx, timeout=180) as r, open(dest, "wb") as f:
        while True:
            b = r.read(1 << 22)
            if not b: break
            f.write(b); n += len(b)
    print(f"downloaded {dest.name}: {n} bytes in {(time.time()-t)/60:.1f} min", flush=True)
    if expect: assert n == expect, f"size mismatch {n} != {expect}"

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""): h.update(c)
    return h.hexdigest()

def dct_matrix(N=32):
    n = np.arange(N); k = n.reshape(-1, 1)
    M = np.cos(np.pi * (2 * n + 1) * k / (2 * N)); M[0] *= 1 / np.sqrt(2)
    return M * np.sqrt(2 / N)
DCT = dct_matrix(32)
def phash(im):
    g = im.convert("L").resize((32, 32), Image.LANCZOS)
    c = DCT @ np.asarray(g, dtype=float) @ DCT.T
    low = c[:8, :8].flatten(); med = np.median(low[1:])
    v = 0
    for b in (low > med).astype(np.uint8): v = (v << 1) | int(b)
    return v
def dhash(im):
    g = np.asarray(im.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    v = 0
    for b in (g[:, 1:] > g[:, :-1]).flatten().astype(np.uint8): v = (v << 1) | int(b)
    return v
def gray64(im):
    return np.asarray(im.convert("L").resize((64, 64), Image.BILINEAR), dtype=np.float32)
def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else 0.0
def pix_sha(im):
    a = np.asarray(im.convert("RGB"))
    return hashlib.sha256(np.asarray(a.shape, np.int64).tobytes() + a.tobytes()).hexdigest()

info = dict(disclaimer=DISCLAIMER, thresholds=dict(hamming_max=HAM_MAX, ncc_min=NCC_MIN))
# ---- cAItomorph
CZ = TMP / "caitomorph_test_set.zip"
download("https://nefeli.helmholtz-munich.de/records/9bv4e-3ag16/files/caitomorph_test_set.zip?download=1", CZ, 8711383454, CTX)
h = hashlib.sha256()
with open(CZ, "rb") as f:
    for c in iter(lambda: f.read(1 << 22), b""): h.update(c)
info["caito_zip_sha256"] = h.hexdigest()
assert info["caito_zip_sha256"] == 'd8f9e3206236a2178d0cf537265511db91bea40b9b45523c8719a55a817c2d2f', "cAItomorph zip differs from sanity kernel"
czf = zipfile.ZipFile(CZ)
cmembers = sorted(n for n in czf.namelist() if not n.endswith("/") and n.lower().endswith((".tif", ".tiff")))
assert len(cmembers) == 201560
crows = []; cthumb = np.zeros((len(cmembers), 64, 64), np.uint8); cfail = 0
for i, n in enumerate(cmembers):
    try:
        im = Image.open(io.BytesIO(czf.read(n))); im.load()
        crows.append(dict(idx=i, patient_id=n.split("/")[-2], member=n, pix_sha=pix_sha(im), phash=phash(im), dhash=dhash(im), size=f"{im.size[0]}x{im.size[1]}"))
        cthumb[i] = gray64(im).astype(np.uint8)
    except Exception as e:
        cfail += 1; sys.stderr.write(f"caito read fail {n}: {e}\n")
    if i % 20000 == 0: print(f"  caito hashed {i}/{len(cmembers)} {(time.time()-T0)/60:.1f} min", flush=True)
C = pd.DataFrame(crows)
info["caito_images"] = int(len(C)); info["caito_read_failures"] = cfail
info["caito_sizes"] = C["size"].value_counts().to_dict()
print("caito hashed", len(C), "fails", cfail, flush=True)

# ---- MLL23 from Zenodo 14277609 (all 18 class zips, every image)
with urllib.request.urlopen("https://zenodo.org/api/records/14277609", timeout=120) as r:
    zd = json.loads(r.read().decode())
zfiles = {f["key"]: f for f in zd["files"]}
mrows = []; mthumb = []; mfail = 0; md5_ok = {}
for key in sorted(zfiles):
    if not key.endswith(".zip"): continue
    f = zfiles[key]; zp = TMP / key
    download((f.get("links") or {}).get("self"), zp, f.get("size"))
    md5_ok[key] = (md5(zp) == str(f.get("checksum", "")).replace("md5:", ""))
    with zipfile.ZipFile(zp) as zz:
        names = [n for n in zz.namelist() if not n.endswith("/") and n.lower().endswith((".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")) and "__MACOSX" not in n]
        for n in names:
            try:
                im = Image.open(io.BytesIO(zz.read(n))); im.load()
                mrows.append(dict(cls=key[:-4], member=n, pix_sha=pix_sha(im), phash=phash(im), dhash=dhash(im), size=f"{im.size[0]}x{im.size[1]}"))
                mthumb.append(gray64(im).astype(np.uint8))
            except Exception as e:
                mfail += 1; sys.stderr.write(f"mll23 read fail {key}:{n}: {e}\n")
    os.remove(zp)
    print(f"  MLL23 {key}: {len(names)} images, md5 ok {md5_ok[key]}, total {len(mrows)}, {(time.time()-T0)/60:.1f} min", flush=True)
M = pd.DataFrame(mrows); MT = np.stack(mthumb)
info["mll23_images"] = int(len(M)); info["mll23_read_failures"] = mfail; info["mll23_zip_md5_ok"] = md5_ok
info["mll23_sizes"] = M["size"].value_counts().to_dict()
info["mll23_per_class"] = M.cls.value_counts().to_dict()

# ---- exact duplicates
msha = set(M.pix_sha)
C["exact"] = C.pix_sha.isin(msha)

# ---- near duplicates: Hamming <= 6 on pHash or dHash, confirmed by NCC >= 0.98
def popcnt64(x):
    x = x.astype(np.uint64)
    return np.bitwise_count(x) if hasattr(np, "bitwise_count") else np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)
cp = C.phash.values.astype(np.uint64); cd = C.dhash.values.astype(np.uint64)
mp = M.phash.values.astype(np.uint64); md = M.dhash.values.astype(np.uint64)
cand = []
for s in range(0, len(C), 256):
    hp = popcnt64(cp[s:s+256, None] ^ mp[None, :])
    hd = popcnt64(cd[s:s+256, None] ^ md[None, :])
    ii, jj = np.nonzero((hp <= HAM_MAX) | (hd <= HAM_MAX))
    for a, b in zip(ii, jj): cand.append((s + int(a), int(b), int(hp[a, b]), int(hd[a, b])))
print("candidate pairs", len(cand), f"{(time.time()-T0)/60:.1f} min", flush=True)
conf = []
for a, b, hp, hd in cand:
    v = ncc(cthumb[int(C.idx.values[a])].astype(np.float32), MT[b].astype(np.float32))
    if v >= NCC_MIN: conf.append((a, b, hp, hd, v))
C["near"] = False
if conf: C.loc[[c[0] for c in conf], "near"] = True
C["dup"] = C.exact | C.near
pairs = pd.DataFrame([dict(patient_id=C.patient_id.values[a], caito_member=C.member.values[a], mll23_class=M.cls.values[b], mll23_member=M.member.values[b],
                           phash_hamming=hp, dhash_hamming=hd, ncc=v) for a, b, hp, hd, v in conf])
pairs.to_csv(OUT / "duplicate_pairs_near_PRIVATE.csv", index=False)
C.loc[C.exact, ["patient_id", "member", "pix_sha"]].to_csv(OUT / "duplicate_cells_exact_PRIVATE.csv", index=False)
dup_pat = sorted(set(C.loc[C.dup, "patient_id"]))
pd.DataFrame(dict(patient_id=dup_pat)).to_csv(OUT / "duplicate_patients_PRIVATE.csv", index=False)

meta = pd.read_csv(io.BytesIO(urllib.request.urlopen("https://nefeli.helmholtz-munich.de/records/9bv4e-3ag16/files/metadata.csv?download=1", context=CTX, timeout=120).read()))
mm = meta.set_index("patient_id")
info.update(exact_duplicate_cells=int(C.exact.sum()), near_duplicate_cells_confirmed=int(C.near.sum()),
            near_candidate_pairs=len(cand), near_confirmed_pairs=len(conf),
            duplicate_cells_any=int(C.dup.sum()), patients_with_duplicate=len(dup_pat),
            patients_with_duplicate_by_coarse=Counter(mm.loc[[p for p in dup_pat if p in mm.index], "diagnosis_coarse"]).copy(),
            patients_with_duplicate_by_fine_acute=Counter(mm.loc[[p for p in dup_pat if p in mm.index and mm.loc[p, "diagnosis_coarse"] == "Acute leukemia"], "diagnosis_fine"]).copy(),
            exact_dup_cells_by_mll23_class=None, complete=True, runtime_min=round((time.time()-T0)/60, 1))
info["patients_with_duplicate_by_coarse"] = dict(info["patients_with_duplicate_by_coarse"])
info["patients_with_duplicate_by_fine_acute"] = dict(info["patients_with_duplicate_by_fine_acute"])
json.dump(info, open(OUT / "duplicate_check_summary.json", "w"), indent=1, default=str)
print("DUPCHECK", json.dumps(info, default=str), flush=True)
print("DONE.", DISCLAIMER, flush=True)

# For research and education use only — not for diagnosis.
