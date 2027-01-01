# Cellscopic Wuhan ALSNet lymphoblast test (Amendment 2): download, dedup, locked-crop sanity check, score all with frozen Model 2d.
# Public copy of the v4 kernel script (Amendment 2, original reflect-padded crop) (SHA-256 of the executed script: 1ac901a58ec8406d38d207e0cbb353f8c5a66a3247286ec98b134b2aaa4117c0). CPU only. Plan sha256 373f7a3f4d69ef5f5bbd41240719fa8ff959ba2c6758e1555a064f69207229c4.
# For research and education use only — not for diagnosis.
import io, json, os, sys, time, zipfile, hashlib, errno, ssl, socket, http.client, urllib.request, urllib.error, types, cv2
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np, pandas as pd, torch
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_2d as L
DISCLAIMER = "For research and education use only — not for diagnosis."
OUT = Path(os.environ.get("WUHAN_OUT", "runs_local/wuhan_lockedcrop")); TMP = Path(os.environ.get("WUHAN_TMP", "data_local/wuhan_lockedcrop"))
OUT.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
T0 = time.time()
torch.set_num_threads(max(1, os.cpu_count() or 1))
print(DISCLAIMER, "| cpu", os.cpu_count(), "| torch", torch.__version__, flush=True)
info = dict(plan_sha="373f7a3f4d69ef5f5bbd41240719fa8ff959ba2c6758e1555a064f69207229c4", amendment1_sha="9227212d9908c3d0deb090bfe7de655be2077ca1649ea8f7fa6244dd7548ba03", amendment2_sha="f6df8b66b84ddcadd31dd48fdf770bd955ce83491d21c92d9552b7e8d889faa2", disclaimer=DISCLAIMER)
def save_info():
    json.dump(info, open(OUT / "wuhan_run_info.json", "w"), indent=1, default=str)

REC_API = "https://zenodo.org/api/records/16901779"
FNAME = "Lymphoblast.zip"
EXP_MD5 = "062f8379d3ceb26d21d585253ee11d7f"
EXP_SIZE = 1634938224
UA = {"User-Agent": "cellscopic-research/1.0 (python urllib)"}
CTX = ssl.create_default_context()

def transient(e):
    if isinstance(e, urllib.error.HTTPError):
        return e.code in (403, 408, 429) or 500 <= e.code <= 599
    r = e.reason if isinstance(e, urllib.error.URLError) else e
    if isinstance(r, ssl.SSLCertVerificationError): return False
    if isinstance(r, (TimeoutError, ConnectionError, ssl.SSLEOFError, ssl.SSLZeroReturnError, ssl.SSLSyscallError,
                      http.client.IncompleteRead, http.client.RemoteDisconnected, http.client.BadStatusLine, socket.gaierror)):
        return True
    if isinstance(r, OSError):
        return r.errno in {errno.ECONNRESET, errno.ECONNREFUSED, errno.ECONNABORTED, errno.ETIMEDOUT, errno.EPIPE,
                           errno.EHOSTUNREACH, errno.ENETUNREACH, errno.ENETDOWN, errno.EAGAIN}
    return False

def backoff(e, attempt):
    ra = 0
    if isinstance(e, urllib.error.HTTPError):
        try: ra = min(600, max(0, int(e.headers.get("Retry-After", "0"))))
        except Exception: ra = 0
        try: e.close()
        except Exception: pass
    return max(ra, min(300, 20 * 2 ** (attempt - 1)))

ATTEMPTS = 8
def get_record():
    for a in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(REC_API, headers=UA), context=CTX, timeout=120) as r:
                return json.load(r)
        except Exception as e:
            if not transient(e) or a == ATTEMPTS: raise
            d = backoff(e, a); print(f"record API attempt {a} failed: {type(e).__name__}: {e}; retry in {d}s", flush=True); time.sleep(d)

rec = get_record()
files = {f["key"]: f for f in rec.get("files", [])}
assert FNAME in files, f"{FNAME} not in record"
fmeta = files[FNAME]
api_md5 = fmeta["checksum"].split(":")[-1].lower(); api_size = int(fmeta["size"])
url = fmeta["links"]["self"]
info["record"] = dict(updated=rec.get("updated"), license=(rec.get("metadata", {}).get("license") or {}), access=rec.get("metadata", {}).get("access_right"),
                      api_md5=api_md5, api_size=api_size, n_files=len(files))
print("RECORD", json.dumps(info["record"]), flush=True)
assert api_md5 == EXP_MD5 and api_size == EXP_SIZE, "record md5/size differs from plan"
save_info()

ZIP = TMP / FNAME
def md5_of(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""): h.update(c)
    return h.hexdigest()

ok = False
for a in range(1, ATTEMPTS + 1):
    t = time.time(); n = 0; h = hashlib.md5()
    try:
        print(f"download start attempt {a}/{ATTEMPTS}", flush=True)
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), context=CTX, timeout=300) as r, open(ZIP, "wb") as f:
            last = time.time()
            while True:
                b = r.read(1 << 22)
                if not b: break
                f.write(b); h.update(b); n += len(b)
                if time.time() - last >= 60:
                    print(f"download progress {n/1e9:.2f} GB", flush=True); last = time.time()
            rem = getattr(r, "length", None)
            if isinstance(rem, int) and rem > 0: raise ConnectionError(f"closed with {rem} bytes remaining")
        got = h.hexdigest()
        print(f"downloaded {n} bytes in {(time.time()-t)/60:.1f} min, md5 {got}", flush=True)
        if n != EXP_SIZE or got != EXP_MD5:
            raise ConnectionError(f"size/md5 mismatch n={n} md5={got}")
        ok = True; break
    except Exception as e:
        if a == ATTEMPTS or (not transient(e) and not isinstance(e, ConnectionError)): raise
        d = backoff(e, a); print(f"download attempt {a} failed: {type(e).__name__}: {e}; retry in {d}s", flush=True); time.sleep(d)
assert ok
info["download"] = dict(bytes=ZIP.stat().st_size, md5=md5_of(ZIP), sha256=L.sha256(ZIP), verified=True, minutes=round((time.time()-T0)/60, 1))
print("DOWNLOAD VERIFIED", json.dumps(info["download"]), flush=True)
save_info()

zf = zipfile.ZipFile(ZIP)
names = zf.namelist()
IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
imgs = sorted(n for n in names if not n.endswith("/") and n.lower().endswith(IMG_EXT) and "__MACOSX" not in n and not n.split("/")[-1].startswith("."))
others = Counter(Path(n).suffix.lower() for n in names if not n.endswith("/") and n not in set(imgs))
dirs = sorted(set("/".join(n.split("/")[:-1]) for n in imgs))
info["inventory"] = dict(members=len(names), images=len(imgs), other_files=dict(others), n_dirs=len(dirs),
                         dirs_sample=dirs[:60],
                         depth_counts=dict(Counter(n.count("/") for n in imgs)),
                         ext_counts=dict(Counter(Path(n).suffix.lower() for n in imgs)))
print("INVENTORY", json.dumps(info["inventory"]), flush=True)
save_info()
assert len(imgs) > 0

MODEL, STAIN = L.load_2d()

def prep(member):
    im, mode, size, fmt = L.open_rgb_bytes(zf.read(member))
    crop, located, side, pad = L.cell_centered_crop_info(im)
    return im, crop, dict(mode=mode, width=size[0], height=size[1], format=fmt, thumbnailed=max(size) > 700,
                          located=located, crop_side_before_resize=side, reflect_padded=pad)

# ---- deduplication (Amendment 1) ----
import re
TD = time.time()
def gray64(arr):
    g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else 0.0
def dhash(arr):
    g = cv2.resize(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return bits
def phash(arr):
    g = cv2.resize(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8].flatten()
    med = np.median(d[1:])
    return d > med

pix = {}; g64 = {}; dh = {}; ph = {}; dec_fail = []
for m in imgs:
    try:
        with Image.open(io.BytesIO(zf.read(m))) as im0:
            arr = np.array(im0.convert("RGB"))
    except Exception as e:
        dec_fail.append(m); continue
    hh = hashlib.sha256(np.array(arr.shape, np.int64).tobytes() + arr.tobytes()).hexdigest()
    pix[m] = hh; g64[m] = gray64(arr); dh[m] = dhash(arr); ph[m] = phash(arr)
print(f"decoded {len(pix)} images for dedup, failures {len(dec_fail)}, {(time.time()-TD)/60:.1f} min", flush=True)

parent = {m: m for m in pix}
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb: parent[rb] = ra

byhash = defaultdict(list)
for m, hh in pix.items(): byhash[hh].append(m)
exact_groups = [v for v in byhash.values() if len(v) > 1]
for v in exact_groups:
    for m in v[1:]: union(v[0], m)

pat = re.compile(r"^Lymphoblast/Lymphoblast_\((\d+)\)\.(jpg|png)$", re.I)
bynum = defaultdict(dict); unmatched = []
for m in pix:
    mm = pat.match(m)
    if mm: bynum[mm.group(1)][mm.group(2).lower()] = m
    else: unmatched.append(m)
pair_stats = dict(numbers=len(bynum), both=0, jpg_only=0, png_only=0, identical_pixels=0, ncc_ge_098=0, below=0)
pair_nccs = []; below_pairs = []
for num, d in bynum.items():
    if "jpg" in d and "png" in d:
        pair_stats["both"] += 1
        a, b = d["jpg"], d["png"]
        if pix[a] == pix[b]:
            pair_stats["identical_pixels"] += 1; union(a, b)
        else:
            c = ncc(g64[a], g64[b]); pair_nccs.append(c)
            if c >= 0.98: pair_stats["ncc_ge_098"] += 1; union(a, b)
            else: pair_stats["below"] += 1; below_pairs.append(round(c, 4))
    elif "jpg" in d: pair_stats["jpg_only"] += 1
    else: pair_stats["png_only"] += 1
if pair_nccs:
    q = np.percentile(pair_nccs, [0, 1, 5, 25, 50])
    pair_stats["ncc_nonidentical_percentiles_min_p1_p5_p25_median"] = [round(float(x), 4) for x in q]
pair_stats["below_ncc_values"] = sorted(below_pairs)[:50]

groups = defaultdict(list)
for m in pix: groups[find(m)].append(m)
def rank(m):
    return (0 if m.lower().endswith(".png") else 1, m)
kept = set(); group_sizes = Counter()
for g in groups.values():
    group_sizes[len(g)] += 1
    kept.add(sorted(g, key=rank)[0])
kept_sorted = sorted(kept)
dedup = dict(images=len(imgs), decoded=len(pix), decode_failures=len(dec_fail), unmatched_names=len(unmatched),
             exact_duplicate_groups=len(exact_groups),
             exact_duplicate_extra_files=sum(len(v) - 1 for v in exact_groups),
             same_number_pairs=pair_stats, groups=len(groups), kept=len(kept), removed=len(pix) - len(kept),
             group_size_counts={str(k): v for k, v in sorted(group_sizes.items())},
             kept_ext=dict(Counter(Path(m).suffix.lower() for m in kept)))

# near-duplicates across different numbers, among kept images
def num_of(m):
    mm = pat.match(m); return mm.group(1) if mm else m
K = kept_sorted
DH = np.array([dh[m] for m in K], dtype=np.uint8); PH = np.array([ph[m] for m in K], dtype=np.uint8)
cand = set()
for i in range(len(K)):
    hd = (DH[i+1:] != DH[i]).sum(1); hp = (PH[i+1:] != PH[i]).sum(1)
    for j in np.nonzero((hd <= 6) | (hp <= 6))[0]:
        cand.add((i, i + 1 + int(j)))
near_pairs = []; near_imgs = set()
for i, j in cand:
    if num_of(K[i]) == num_of(K[j]): continue
    if pix[K[i]] == pix[K[j]] or ncc(g64[K[i]], g64[K[j]]) >= 0.98:
        near_pairs.append((i, j)); near_imgs.add(i); near_imgs.add(j)
dedup["near_dup_across_numbers"] = dict(candidates_checked=len(cand), confirmed_pairs=len(near_pairs), images_involved=len(near_imgs),
                                        note="reported only, not removed")
dedup["minutes"] = round((time.time() - TD) / 60, 1)
info["dedup"] = dedup
print("DEDUP", json.dumps(dedup, default=str), flush=True)
pd.DataFrame([dict(member=m, kept=m in kept, group=find(m), pixel_sha256=pix[m]) for m in pix]).to_csv(OUT / "dedup_map_PRIVATE.csv", index=False)
save_info()

# ---- sanity check on the locked crop (same 12 files as v1) ----
N = len(imgs)
idx = sorted(set(int(round(i * (N - 1) / 11)) for i in range(12)))
srows = []; tiles = []
for j, k in enumerate(idx):
    m = imgs[k]
    try:
        im, crop, d = prep(m)
        srows.append(dict(j=j, index=k, member=m, readable=True, kept_after_dedup=m in kept, **d))
        tiles.append((im.convert("RGB"), crop.convert("RGB")))
    except Exception as e:
        srows.append(dict(j=j, index=k, member=m, readable=False, error=f"{type(e).__name__}: {e}"))
        tiles.append((Image.new("RGB", (160, 160), "gray"), Image.new("RGB", (160, 160), "gray")))
sdf = pd.DataFrame(srows); sdf.to_csv(OUT / "sanity_lockedcrop_12_PRIVATE.csv", index=False)
good = sdf[sdf.readable]
longest = [max(r.width, r.height) for r in good.itertuples()]
s = dict(n=len(sdf), readable=int(sdf.readable.sum()), thumbnailed=int(good.thumbnailed.astype(bool).sum()),
         sizes=[[int(r.width), int(r.height)] for r in good.itertuples()],
         median_longest=float(np.median(longest)) if longest else None,
         formats=good.format.value_counts().to_dict() if len(good) else {}, modes=good["mode"].value_counts().to_dict() if len(good) else {},
         kept_after_dedup=int(sdf.kept_after_dedup.astype(bool).sum()) if "kept_after_dedup" in sdf else None)
stop = []
if (s["n"] - s["readable"]) > 2 or s["median_longest"] is None or not (250 <= s["median_longest"] <= 900): stop.append("unreadable or unexpected size")
s["padded"] = int(good.reflect_padded.astype(bool).sum()) if len(good) else 0
s["located"] = int(good.located.astype(bool).sum()) if len(good) else 0
s["locate_failures"] = int(len(good) - s["located"])
s["crop_sides"] = [int(x) for x in good.crop_side_before_resize] if len(good) else []
s["padding_rule_waived"] = True
s["stop_rules_tripped"] = stop; s["sanity_pass_auto"] = not stop
info["sanity_lockedcrop"] = s
W = 180; sheet = Image.new("RGB", (12 * (W + 4), 2 * (W + 16) + 20), "white"); dr = ImageDraw.Draw(sheet)
dr.text((4, 2), "Wuhan lymphoblast sanity (Amendment 2): top = original, bottom = locked 2d automatic crop. " + DISCLAIMER, fill="black")
for j, (a, c) in enumerate(tiles):
    x = j * (W + 4)
    sheet.paste(a.resize((W, W)), (x, 20)); sheet.paste(c.resize((W, W)), (x, 20 + W + 16))
    r = srows[j]
    dr.text((x + 2, 20 + W + 2), f"#{j} {r.get('width','?')}x{r.get('height','?')} side {r.get('crop_side_before_resize','?')}{' pad' if r.get('reflect_padded') else ''}{'' if r.get('located', False) else ' NOLOC'}", fill="black")
sheet.save(OUT / "sanity_lockedcrop_contact_sheet.png")
print("SANITY_LOCKEDCROP", json.dumps(s, default=str), flush=True)
save_info()
if stop:
    print("STOP: sanity rules tripped; not scoring.", stop, DISCLAIMER, flush=True)
    sys.exit(0)

# ---- score all decoded images (kept flag recorded) ----
BS = 16
rows = []; batch = []; bmeta = []
def run(batch, bmeta):
    if not batch: return
    x = torch.stack(batch)
    with torch.no_grad():
        lg = MODEL.head(MODEL.features(x))
    P = torch.softmax(lg.float(), 1).numpy()
    flag, blast = L.flag_rule(P)
    for (m, d), p, fl, bl in zip(bmeta, P, flag, blast):
        row = dict(member=m, **d, kept=m in kept, flagged=bool(fl), blast_call=bool(bl), argmax=int(p.argmax()), failed=False)
        for ci, cn in enumerate(L.CLASS_NAMES): row["p_" + cn] = float(p[ci])
        rows.append(row)
TS = time.time()
for i, m in enumerate(imgs):
    try:
        im, crop, d = prep(m)
        batch.append(L.to_tensor(L.jpeg92(crop), STAIN)); bmeta.append((m, d))
    except Exception as e:
        rows.append(dict(member=m, kept=m in kept, failed=True, error=f"{type(e).__name__}: {e}"))
    if len(batch) == BS: run(batch, bmeta); batch, bmeta = [], []
    if (i + 1) % 500 == 0:
        el = time.time() - TS
        print(f"  scored {i+1}/{N} {el/60:.1f} min ({(i+1)/max(el,1):.2f} img/s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "wuhan_lymphoblast_cells_PARTIAL_PRIVATE.csv", index=False)
run(batch, bmeta)
df = pd.DataFrame(rows)
df.to_csv(OUT / "wuhan_lymphoblast_cells_PRIVATE.csv", index=False)
ok_df = df[~df.failed.astype(bool)]
kk = ok_df[ok_df.kept.astype(bool)]
info["scoring"] = dict(images=N, scored=int(len(ok_df)), failed=int(df.failed.astype(bool).sum()),
                       kept_scored=int(len(kk)), kept_flagged=int(kk.flagged.astype(bool).sum()), kept_blast_calls=int(kk.blast_call.astype(bool).sum()),
                       all_flagged=int(ok_df.flagged.astype(bool).sum()), all_blast_calls=int(ok_df.blast_call.astype(bool).sum()),
                       thumbnailed=int(ok_df.thumbnailed.astype(bool).sum()),
                       padded=int(ok_df.reflect_padded.astype(bool).sum()), located=int(ok_df.located.astype(bool).sum()),
                       locate_fail=int((~ok_df.located.astype(bool)).sum()),
                       scoring_minutes=round((time.time()-TS)/60, 1), total_minutes=round((time.time()-T0)/60, 1),
                       ckpt_sha=L.CK_SHA, cutoffs=dict(abnormal=L.ABN_CUT, blast=L.BLAST_CUT), path="amendment2_locked_crop", complete=True)
save_info()
open(OUT / "README_PRIVATE.txt", "w").write("PRIVATE per-image rows for the Wuhan lymphoblast test. Never publish. " + DISCLAIMER + "\n")
print("SCORING", json.dumps(info["scoring"]), flush=True)
print("DONE.", DISCLAIMER, flush=True)

# Credit: Wang et al., ALSNet dataset, Zenodo 16901779, CC BY-SA 4.0.
# For research and education use only — not for diagnosis.
