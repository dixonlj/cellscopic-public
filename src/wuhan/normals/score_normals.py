# Cellscopic Wuhan ALSNet normal-cell test. Public copy of the Colab GPU script (SHA-256 of the executed script: fa8a36f6cbfc9f2eec1394763d657ade4f9a0cef0e96a4594ab873258086b649).
# For research and education use only — not for diagnosis.
import io, json, os, sys, time, zipfile, hashlib, errno, ssl, socket, http.client, urllib.request, urllib.error, types, cv2, re, gc
import builtins, datetime, copy, zlib, base64
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
from PIL import Image

DISCLAIMER="For research and education use only — not for diagnosis."
HERE=Path(__file__).resolve().parent
OUT=Path(os.environ.get("WUHAN_OUT","runs_local/wuhan_normals"))
TMP=Path(os.environ.get("WUHAN_TMP","data_local/wuhan_normals"))
OUT.mkdir(parents=True,exist_ok=True);TMP.mkdir(parents=True,exist_ok=True)
T0=time.time()
DEVICE="cuda"

def file_sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<22),b""):h.update(b)
    return h.hexdigest()

def atomic_json(path,obj):
    tmp=path.with_name(path.name+".tmp")
    with open(tmp,"w",encoding="utf-8") as f:
        json.dump(obj,f,indent=1,default=str)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

CK=Path(os.environ.get("CELLSCOPIC_MODEL_DIR","models_local"))/"cellscopic_phase2d_dinobloom_b.pth"
assert CK.is_file(),f"Checkpoint not found: {CK}. Set CELLSCOPIC_MODEL_DIR."
assert file_sha(CK)=="ea5c9652b9f49d011ef003a5e68a909abee994c50dbada58b5b007257fe96240"
for name,expected in [("SPEC_PLAN.md","6865763a5d139b09a888b9c19eca71ebfac22d20e9f6df94721ad53c0841b793"),
                      ("SPEC_AMENDMENT_1.md","13faa100f208674a6014f5d7cba088e3604a9b0ddd1a2c08a335c0484b0393f0")]:
    assert expected in (HERE/name).read_text(),f"Plan reference mismatch: {name}"

LIB=HERE.parents[1]/"crop"/"lib_2d.py"
L=types.ModuleType("lib_2d");sys.modules["lib_2d"]=L
exec(compile(LIB.read_text(),"lib_2d.py","exec"),L.__dict__)
LIB_SHA=file_sha(LIB)
assert L.DEFAULT_CROP_MODE=="clamped"
cfg=json.loads((HERE/"spec_config.json").read_text())
CLASSES=cfg["classes"];FILES=cfg["files"]

LOG=OUT/"spec_progress.log"
if not LOG.exists():LOG.write_text(DISCLAIMER+"\n",encoding="utf-8")
def print(*args,sep=" ",end="\n",**kwargs):
    text=sep.join(str(a) for a in args)
    builtins.print(text,end=end,flush=True)
    with open(LOG,"a",encoding="utf-8") as f:
        f.write(datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")+" "+text+"\n")

RUN_KEY=hashlib.sha256(json.dumps(dict(public_files={name:file_sha(HERE/name) for name in
 ["SPEC_PLAN.md","SPEC_AMENDMENT_1.md","spec_config.json","score_normals.py"]},
 lib_sha=LIB_SHA,checkpoint_sha=file_sha(CK)),sort_keys=True).encode()).hexdigest()
torch.set_num_threads(max(1,os.cpu_count() or 1))
previous=None
if (OUT/"spec_run_info.json").exists():
    previous=json.loads((OUT/"spec_run_info.json").read_text())
    assert previous.get("run_key")==RUN_KEY,"Existing outputs belong to a different plan or code version; stopping without overwriting."
info=previous or dict(disclaimer=DISCLAIMER,prereg_sha="6865763a5d139b09a888b9c19eca71ebfac22d20e9f6df94721ad53c0841b793",amendment_sha="13faa100f208674a6014f5d7cba088e3604a9b0ddd1a2c08a335c0484b0393f0",lib_sha=LIB_SHA,
    platform="Google Colab",crop="clamped (default)",ckpt_sha=L.CK_SHA,
    cutoffs=dict(abnormal=L.ABN_CUT,blast=L.BLAST_CUT),classes={},downloads={},
    complete=False,finished=False,run_key=RUN_KEY,total_minutes=0.0,sessions=0)
PREVIOUS_MINUTES=float(info.get("total_minutes",0))

def save_info():
    info["total_minutes"]=round(PREVIOUS_MINUTES+(time.time()-T0)/60,2)
    atomic_json(OUT/"spec_run_info.json",info)

REC_API = "https://zenodo.org/api/records/16901779"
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




FINISHED_BEFORE=bool(info.get("finished"))
if FINISHED_BEFORE:
    final=json.loads((OUT/"spec_aggregate.json").read_text())
    assert final.get("finished") and final.get("run_key")==RUN_KEY
else:
    recovered=None
    if (OUT/"spec_aggregate.json").exists():
        saved=json.loads((OUT/"spec_aggregate.json").read_text())
        assert saved.get("run_key")==RUN_KEY,"Existing aggregate belongs to a different run."
        if saved.get("finished"):recovered=saved
    if recovered:
        info.pop("partial",None)
        info["complete"]=recovered["complete"];info["finished"]=True
        save_info()
        FINISHED_BEFORE=True

if FINISHED_BEFORE:
    print("Already complete. Existing results preserved; no images were rescored.")
    print("DONE.",DISCLAIMER)
else:
    assert torch.cuda.is_available(),"No CUDA GPU. Select Runtime > Change runtime type > T4 GPU and rerun."
    gpu=torch.cuda.get_device_name(0)
    assert "T4" in gpu,f"Expected the approved free T4 GPU, found {gpu}."
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    info["sessions"]=int(info.get("sessions",0))+1
    info["hardware"]=dict(gpu=gpu,device=DEVICE,precision="float32",torch=str(torch.__version__),cpu_count=os.cpu_count())
    print(DISCLAIMER)
    print(f"START session {info['sessions']} | GPU {gpu} | checkpoint verified")
    rec=get_record()
    api_files={f["key"]:f for f in rec.get("files",[])}
    info["record"]=dict(updated=rec.get("updated"),license=rec.get("metadata",{}).get("license"),
                        access=rec.get("metadata",{}).get("access_right"),n_files=len(api_files))
    assert (info["record"]["license"] or {}).get("id")=="cc-by-sa-4.0"
    assert info["record"]["access"]=="open"
    for fname,exp in FILES.items():
        assert fname in api_files,fname
        m=api_files[fname]
        assert m["checksum"].lower()=="md5:"+exp["md5"] and int(m["size"])==exp["size"],f"metadata mismatch: {fname}"
    print("Zenodo record verified: public, CC BY-SA 4.0.")
    import timm
    ck=torch.load(CK,map_location="cpu",weights_only=False)
    assert list(ck["classes"])==L.CLASS_NAMES
    bb=timm.create_model("vit_base_patch14_dinov2",pretrained=False,img_size=int(ck.get("img_size",L.IMG)),num_classes=0)
    MODEL=L.CellNet(bb,bb.num_features,len(L.CLASS_NAMES))
    MODEL.load_state_dict(ck["state_dict"],strict=True)
    STAIN=(np.asarray(ck["stain_mu"],np.float32),np.asarray(ck["stain_sd"],np.float32))
    del ck,bb
    MODEL.eval();MODEL.to(DEVICE)
    info["hardware"]["timm"]=str(timm.__version__)
    print("Model 2d loaded on",DEVICE)
    save_info()
def download(fname):
    exp = FILES[fname]
    url = api_files[fname]["links"]["self"]
    dest = TMP / fname
    start = time.time()
    for a in range(1, ATTEMPTS + 1):
        n = 0; h = hashlib.md5()
        try:
            print(f"download {fname} start attempt {a}/{ATTEMPTS}", flush=True)
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), context=CTX, timeout=300) as r, open(dest, "wb") as f:
                last = time.time()
                while True:
                    b = r.read(1 << 22)
                    if not b: break
                    f.write(b); h.update(b); n += len(b)
                    if time.time() - last >= 60:
                        print(f"download {fname} progress {n/1e9:.2f} GB", flush=True); last = time.time()
            rem = getattr(r, "length", None)
            if isinstance(rem, int) and rem > 0: raise ConnectionError(f"closed with {rem} bytes remaining")
            got = h.hexdigest()
            if n != exp["size"] or got != exp["md5"]:
                raise ConnectionError(f"size/md5 mismatch for {fname}: n={n} md5={got}")
            info["downloads"][fname] = dict(bytes=n, md5=got, verified=True, minutes=round((time.time()-start)/60, 2))
            print("DOWNLOAD VERIFIED", fname, json.dumps(info["downloads"][fname]), flush=True)
            save_info()
            return dest
        except Exception as e:
            if a == ATTEMPTS or (not transient(e) and not isinstance(e, ConnectionError)): raise
            d = backoff(e, a)
            print(f"download {fname} attempt {a} failed: {type(e).__name__}: {e}; retry in {d}s", flush=True)
            time.sleep(d)
    raise RuntimeError(f"download failed: {fname}")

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


LUT = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)


IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
pair_patterns = [
    ("under_paren", re.compile(r"^(.*)_\((\d+)\)$")),
    ("paren", re.compile(r"^(.*)\((\d+)\)$")),
    ("sep", re.compile(r"^(.*)[ _-](\d+)$")),
    ("bare", re.compile(r"^()(\d+)$")),
]

def pair_key(zipspec, key):
    ai, member = key
    directory, _, base = member.rpartition("/")
    stem, ext = os.path.splitext(base)
    ext = ext.lower()
    if ext not in (".jpg", ".jpeg", ".png"): return None, None
    for kind, pat in pair_patterns:
        m = pat.match(stem)
        if m:
            fmt = "png" if ext == ".png" else "jpg"
            return (ai, directory, kind, m.group(1).lower(), m.group(2)), fmt
    return None, None

def summarize(rows):
    n = len(rows)
    flagged = [r for r in rows if r["flagged"]]
    def dist(rr):
        c = Counter(r["argmax"] for r in rr)
        return {name: int(c.get(i, 0)) for i, name in enumerate(L.CLASS_NAMES)}
    return dict(
        n=n, flagged=len(flagged),
        blast_calls=sum(r["blast"] for r in rows),
        abnormal_trigger=sum(r["abnormal"] for r in rows),
        both_triggers=sum(r["abnormal"] and r["blast"] for r in rows),
        abnormal_only=sum(r["abnormal"] and not r["blast"] for r in rows),
        blast_only_trigger=sum(r["blast"] and not r["abnormal"] for r in rows),
        predicted=dist(rows), predicted_flagged=dist(flagged),
        crop=dict(
            located=sum(r["located"] for r in rows),
            locate_failed=sum(not r["located"] for r in rows),
            clamped=sum(r["clamped"] for r in rows),
            shifted=sum(r["shifted"] for r in rows),
            padded=sum(r["padded"] for r in rows),
            thumbnailed=sum(r["thumbnailed"] for r in rows),
        ))


first_seen={}
cross_hashes={}
class_summaries={}
sampled_hashes={}
cross_by_class={}

def merge(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        return {k:merge(a[k],b[k]) for k in a}
    return a+b

EMPTY=summarize([])
NAMES0=L.CLASS_NAMES

def pack(hs):
    return base64.b64encode(zlib.compress(b"".join(hs),level=1)).decode("ascii")
def unpack(s):
    raw=zlib.decompress(base64.b64decode(s))
    return [raw[i:i+32] for i in range(0,len(raw),32)]

def add_hashes(ci,hs):
    for hh in hs:
        if hh not in first_seen:first_seen[hh]=ci
        elif first_seen[hh]!=ci:cross_hashes.setdefault(hh,set([first_seen[hh]])).add(ci)

# Temporary private recovery index, removed when the final aggregate is written.
# It contains only pixel hashes needed to preserve exact cross-class duplicate counts.
def save_cross_cache():
    atomic_json(OUT/"spec_aggregate.json",dict(
        disclaimer=DISCLAIMER,prereg_sha=info["prereg_sha"],finished=False,run_key=RUN_KEY,
        resume_cross_class_index={n:dict(all=pack(hs),sampled=pack(sampled_hashes[n]))
                                  for n,hs in cross_by_class.items() if n in sampled_hashes}))

def restore():
    done=[]
    for ci,c in enumerate(CLASSES):
        if info["classes"].get(c["name"],{}).get("status") in ("complete","stopped_at_sanity"):
            done.append((ci,c["name"]))
    if not done:return
    cache=json.loads((OUT/"spec_aggregate.json").read_text())["resume_cross_class_index"]
    for ci,n in done:
        hs=unpack(cache[n]["all"])
        cross_by_class[n]=hs
        sampled_hashes[n]=unpack(cache[n]["sampled"])
        add_hashes(ci,hs)
        x=info["classes"][n]
        if "results" in x:class_summaries[n]=x["results"]

WORKERS=max(1,min(4,os.cpu_count() or 1))

def decode_features(data):
    try:
        if isinstance(data,Exception):raise data
        with Image.open(io.BytesIO(data)) as im0:
            arr=np.array(im0.convert("RGB"))
    except Exception:
        return None
    hh=hashlib.sha256(np.array(arr.shape,np.int64).tobytes()+arr.tobytes()).digest()
    return hh,gray64(arr),int.from_bytes(np.packbits(dhash(arr)).tobytes(),"big"),int.from_bytes(np.packbits(phash(arr)).tobytes(),"big")
def process_class(ci, c):
    cname=c["name"];start=time.time()
    if info["classes"].get(cname,{}).get("status") in ("complete","stopped_at_sanity"):
        print(f"[{ci+1}/{len(CLASSES)}] {cname}: already saved; skipping.")
        return
    leftover=info.get("partial",{}).get(cname)
    print(f"[{ci+1}/{len(CLASSES)}] CLASS START {cname}",flush=True)
    zips = []; paths = []
    try:
        for fname in c["files"]:
            p = download(fname); paths.append(p); zips.append(zipfile.ZipFile(p))
        imgs = []; others = Counter(); inv = {}
        for ai, z in enumerate(zips):
            members = sorted(n for n in z.namelist() if not n.endswith("/") and n.lower().endswith(IMG_EXT)
                             and "__MACOSX" not in n and not n.split("/")[-1].startswith("."))
            ms = set(members)
            oc = Counter(Path(n).suffix.lower() for n in z.namelist() if not n.endswith("/") and n not in ms)
            others.update(oc)
            dirs = Counter(n.rpartition("/")[0] for n in members)
            inv[c["files"][ai]] = dict(images=len(members), n_dirs=len(dirs),
                                       directory_depth_counts=dict(Counter(str(n.count("/")) for n in members)),
                                       # Directory names are summarized only by a digit-normalized pattern.
                                       directory_patterns=dict(Counter(re.sub(r"\d+", "#", n.rpartition("/")[0]) for n in members).most_common(20)),
                                       filename_patterns=dict(Counter(re.sub(r"\d+", "#", n.rpartition("/")[2]) for n in members).most_common(20)),
                                       extensions=dict(Counter(Path(n).suffix.lower() for n in members)))
            imgs.extend((ai, n) for n in members)
        assert imgs, f"no images in {cname}"
        imgs.sort()

        td=time.time()
        def read(key):
            return zips[key[0]].read(key[1])
        pix={};g64={};dh={};ph={};dec_fail=0
        for start_i in range(0,len(imgs),64):
            chunk=imgs[start_i:start_i+64];data=[]
            for key in chunk:
                try:data.append(read(key))
                except Exception as e:data.append(e)
            for key,feat in zip(chunk,POOL.map(decode_features,data)):
                if feat is None:
                    dec_fail+=1;continue
                hh,g,d,p=feat
                pix[key]=hh;g64[key]=g;dh[key]=d;ph[key]=p
            if (start_i//64+1)%160==0:
                print(f"  {cname}: decoded {min(start_i+64,len(imgs))}/{len(imgs)} for deduplication",flush=True)
        unique_hashes=list(dict.fromkeys(pix.values()))
        cross_by_class[cname]=unique_hashes
        add_hashes(ci,unique_hashes)
        print(f"{cname}: decoded {len(pix)}, failures {dec_fail}, {(time.time()-td)/60:.1f} min", flush=True)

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

        bynum = defaultdict(lambda: defaultdict(list)); unmatched = 0; keys = {}
        for m in pix:
            pk, fmt = pair_key(None, m)
            if pk is None:
                unmatched += 1; keys[m] = ("single", m)
            else:
                bynum[pk][fmt].append(m); keys[m] = pk
        pair_stats = dict(paired_groups=0, comparisons=0, identical_pixels=0, ncc_ge_098=0, below=0)
        for pk, d in bynum.items():
            if d.get("jpg") and d.get("png"):
                pair_stats["paired_groups"] += 1
                for a in d["jpg"]:
                    for b in d["png"]:
                        pair_stats["comparisons"] += 1
                        if pix[a] == pix[b]:
                            pair_stats["identical_pixels"] += 1; union(a, b)
                        elif ncc(g64[a], g64[b]) >= 0.98:
                            pair_stats["ncc_ge_098"] += 1; union(a, b)
                        else:
                            pair_stats["below"] += 1
        groups = defaultdict(list)
        for m in pix: groups[find(m)].append(m)
        kept = sorted(sorted(g, key=lambda m: (0 if m[1].lower().endswith(".png") else 1, m[0], m[1]))[0]
                      for g in groups.values())
        assert kept, f"no readable images in {cname}"

        seed = int.from_bytes(hashlib.sha256(f"20270101:{cname}".encode()).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        n = min(c["cap"], len(kept))
        chosen = rng.choice(len(kept), size=n, replace=False)
        sample = [kept[int(i)] for i in sorted(chosen)]
        sample_sha = hashlib.sha256(json.dumps([[c["files"][a], m] for a, m in sample]).encode()).hexdigest()

        # Near-duplicates among sampled kept images: report only.
        DH = np.array([[dh[m] >> s & 255 for s in range(56, -1, -8)] for m in sample], dtype=np.uint8)
        PH = np.array([[ph[m] >> s & 255 for s in range(56, -1, -8)] for m in sample], dtype=np.uint8)
        confirmed = 0; candidates = 0; involved = set()
        for i in range(len(sample)-1):
            hd = LUT[np.bitwise_xor(DH[i+1:], DH[i])].sum(1)
            hp = LUT[np.bitwise_xor(PH[i+1:], PH[i])].sum(1)
            for jj in np.nonzero((hd <= 6) | (hp <= 6))[0]:
                j = i + 1 + int(jj)
                if keys[sample[i]] == keys[sample[j]]: continue
                candidates += 1
                a, b = sample[i], sample[j]
                if pix[a] == pix[b] or ncc(g64[a], g64[b]) >= 0.98:
                    confirmed += 1; involved.update((i, j))

        ci_info = dict(stratum=c["stratum"], inventory=inv, images=len(imgs), other_files=dict(others),
                       decoded=len(pix), decode_failures=dec_fail, unmatched_names=unmatched,
                       exact_duplicate_groups=len(exact_groups),
                       exact_duplicate_extra_files=sum(len(v)-1 for v in exact_groups),
                       same_number_pairs=pair_stats, deduplicated=len(kept),
                       duplicates_removed=len(pix)-len(kept), sampled=len(sample),
                       sample_sha256=sample_sha,
                       sampled_by_archive=dict(Counter(c["files"][a] for a, _ in sample)),
                       near_duplicates_in_sample=dict(candidates=candidates, confirmed_pairs=confirmed,
                                                      images_involved=len(involved), note="reported only, not removed"),
                       dedup_minutes=round((time.time()-td)/60, 2))
        if leftover:
            assert leftover["sample_sha256"]==sample_sha,"Sample changed on resume; stopping."
            print(f"  {cname}: resuming at sampled image {leftover['cursor']}/{len(sample)}")
        info["classes"][cname]=ci_info
        sampled_hashes[cname] = [pix[m] for m in sample]
        del parent, byhash, exact_groups, bynum, groups, pix, g64, dh, ph, keys
        gc.collect()
        print("DEDUP", cname, json.dumps({k: ci_info[k] for k in ("images","decoded","deduplicated","duplicates_removed","sampled","unmatched_names","dedup_minutes")}), flush=True)
        save_info()

        def prep(key):
            im, mode, size, fmt = L.open_rgb_bytes(read(key))
            crop, located, side, padded = L.cell_centered_crop_info(im)
            # Record clamped/shifted details using the same default clamped implementation.
            crop2, _, _, clamped, shifted, _ = L.cell_centered_crop_clamped_info(im)
            assert np.array_equal(np.asarray(crop), np.asarray(crop2))
            d = dict(width=size[0], height=size[1], mode=mode, format=fmt, thumbnailed=max(size)>700,
                     located=bool(located), clamped=bool(clamped), shifted=bool(shifted), padded=bool(padded))
            return crop, d

        ns = len(sample)
        idx = sorted(set(int(round(i * (ns-1) / 11)) for i in range(12))) if ns > 1 else [0]
        good = []; unreadable = 0
        for i in idx:
            try: _, d = prep(sample[i]); good.append(d)
            except Exception: unreadable += 1
        med = float(np.median([max(d["width"], d["height"]) for d in good])) if good else None
        stop = []
        if unreadable > 2 or med is None or not (250 <= med <= 900): stop.append("unreadable or unexpected size")
        ci_info["sanity"] = dict(n=len(idx), unreadable=unreadable, located=sum(d["located"] for d in good),
                                 median_longest=med, stop_rules_tripped=stop)
        save_info()
        if stop:
            ci_info["status"]="stopped_at_sanity"
            save_cross_cache()
            print("SANITY STOP", cname, stop, flush=True)
            save_info(); return

        BS=16
        cumulative=copy.deepcopy(leftover["summary"]) if leftover else copy.deepcopy(EMPTY)
        failed=int(leftover["failed"]) if leftover else 0
        committed_failed=failed
        cursor=int(leftover["cursor"]) if leftover else 0
        prior_scoring=float(leftover.get("scoring_minutes",0.0)) if leftover else 0.0
        TS=time.time();last_saved=time.time()
        batch=[];bmeta=[];batch_end=cursor

        def preprocess(data):
            try:
                if isinstance(data,Exception):raise data
                im,mode,size,fmt=L.open_rgb_bytes(data)
                assert L.DEFAULT_CROP_MODE=="clamped"
                crop,located,side,clamped,shifted,_=L.cell_centered_crop_clamped_info(im)
                d=dict(thumbnailed=max(size)>700,located=bool(located),clamped=bool(clamped),
                       shifted=bool(shifted),padded=False)
                return L.to_tensor(L.jpeg92(crop),STAIN),d
            except Exception:
                return None

        def checkpoint():
            info.setdefault("partial",{})[cname]=dict(sample_sha256=sample_sha,cursor=cursor,
                failed=committed_failed,summary=cumulative,scoring_minutes=prior_scoring+(time.time()-TS)/60)
            ci_info["status"]="partial"
            save_info()

        def run():
            nonlocal batch,bmeta,cumulative,cursor,last_saved,committed_failed
            if not batch:return
            x=torch.stack(batch).to(DEVICE,dtype=torch.float32)
            with torch.no_grad():
                lg=MODEL.head(MODEL.features(x))
            P=torch.softmax(lg.float(),1).cpu().numpy()
            flag,blast=L.flag_rule(P)
            ab=P[:,L.ABN].sum(1)>=L.ABN_CUT
            rows=[]
            for d,p,fl,bl,a in zip(bmeta,P,flag,blast,ab):
                rows.append(dict(flagged=bool(fl),blast=bool(bl),abnormal=bool(a),argmax=int(p.argmax()),
                    located=d["located"],clamped=d["clamped"],shifted=d["shifted"],
                    padded=d["padded"],thumbnailed=d["thumbnailed"]))
            cumulative=merge(cumulative,summarize(rows))
            cursor=batch_end;committed_failed=failed
            batch=[];bmeta=[]
            if time.time()-last_saved>=60:
                checkpoint();last_saved=time.time()

        start_cursor=cursor
        try:
            for chunk_start in range(start_cursor,len(sample),16):
                indices=list(range(chunk_start,min(chunk_start+16,len(sample))))
                data=[]
                for i in indices:
                    try:data.append(read(sample[i]))
                    except Exception as e:data.append(e)
                for i,result in zip(indices,POOL.map(preprocess,data)):
                    if result is None:failed+=1
                    else:
                        tensor,d=result;batch.append(tensor);bmeta.append(d)
                    batch_end=i+1
                    if len(batch)==BS:run()
                    if (i+1)%250==0:
                        el=time.time()-TS
                        print(f"  {cname}: scored {i+1}/{len(sample)} images | {el/60:.1f} min this session | {(i+1-start_cursor)/max(el,.001):.2f} images/s",flush=True)
            run()
            cursor=len(sample);committed_failed=failed
            ci_info.update(status="complete",scoring_failures=failed,results=cumulative,
                scoring_minutes=round(prior_scoring+(time.time()-TS)/60,2),
                class_minutes=round((time.time()-start)/60,2))
            class_summaries[cname]=cumulative
        except BaseException:
            checkpoint()
            raise

        save_cross_cache()
        info.get("partial",{}).pop(cname,None)
        save_info()
        print(f"[{ci+1}/{len(CLASSES)}] CLASS COMPLETE {cname}: {cumulative['n']} scored and saved | {(time.time()-start)/60:.1f} min",flush=True)
    finally:
        for z in zips: z.close()
        # Remove only this kernel's temporary downloaded archives.
        for p in paths:
            if p.exists(): p.unlink()
        for fname in c["files"]:
            leftover_file=TMP/fname
            if leftover_file.exists():leftover_file.unlink()
        gc.collect()


if not FINISHED_BEFORE:
    POOL=ThreadPoolExecutor(max_workers=WORKERS)
    try:
        restore()
        for ci,c in enumerate(CLASSES):
            process_class(ci,c)
        strata={}
        for st in ("normal","separate"):
            total=copy.deepcopy(EMPTY)
            for c in CLASSES:
                if c["stratum"]==st and c["name"] in class_summaries:
                    total=merge(total,class_summaries[c["name"]])
            strata[st]=total
        cross=dict(unique_pixel_images_in_multiple_classes=len(cross_hashes),
            sampled_images_affected={n:sum(h in cross_hashes for h in hs) for n,hs in sampled_hashes.items()},
            class_combinations=dict(Counter(" + ".join(CLASSES[i]["name"] for i in sorted(v)) for v in cross_hashes.values())),
            note="reported only, not removed")
        info["complete"]=all(info["classes"].get(c["name"],{}).get("status")=="complete" for c in CLASSES)
        aggregate=dict(disclaimer=DISCLAIMER,prereg_sha=info["prereg_sha"],amendment_sha=info["amendment_sha"],
            run_key=RUN_KEY,finished=True,complete=info["complete"],strata=strata,cross_class_exact_duplicates=cross)
        atomic_json(OUT/"spec_aggregate.json",aggregate)
        info.pop("partial",None)
        info["finished"]=True
        save_info()
        print(f"Outputs saved in {OUT}")
        print("spec_run_info.json, spec_aggregate.json, spec_progress.log")
        print(f"Total active runtime: {info['total_minutes']:.1f} minutes")
        print("DONE.",DISCLAIMER)
    except BaseException as e:
        print(f"STOPPED: {type(e).__name__}: {e}. Rerun this notebook from the top to resume from saved progress.")
        raise
    finally:
        POOL.shutdown(wait=True)

# Credit: Wang et al., ALSNet dataset, Zenodo 16901779, CC BY-SA 4.0.
# For research and education use only — not for diagnosis.
