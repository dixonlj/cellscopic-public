# ======== Cellscopic head-only retrain (PREREG sha e46edf3e): R1 features for secondary sets; crop code = crowded-crop R1. Local intermediate outputs only. ========
# For research and education use only — not for diagnosis.
import struct, zlib, gzip, base64, zipfile
from concurrent.futures import ThreadPoolExecutor
print("MODE", MODE, "SETS", SETS, "CONFIG", CONFIG, flush=True)
__CROPS__
def geom_row(rec, arr, box, split, real_box=True, new_fb=None):
    po = old_params(arr); pn = new_params_r1(arr, box, split, (po[2] if (not real_box and MODE != "feat") else None)); blong = max(box[2] - box[0], box[3] - box[1]); bcx, bcy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    rec.update(win_w=arr.shape[1], win_h=arr.shape[0], blong=blong,
               old_cx=po[0], old_cy=po[1], old_side=po[2], old_located=po[3], new_cx=pn[0], new_cy=pn[1], new_side=pn[2], new_candidate=pn[3],
               old_hit=hit(po, box), new_hit=hit(pn, box), old_dist=((po[0] - bcx) ** 2 + (po[1] - bcy) ** 2) ** 0.5 / blong,
               new_dist=((pn[0] - bcx) ** 2 + (pn[1] - bcy) ** 2) ** 0.5 / blong, old_side_ratio=po[2] / blong, new_side_ratio=pn[2] / blong, real_box=real_box)
    return po, pn
UNIQ, UIDX = [], {}
def add_tens(b):
    h = hashlib.md5(b).hexdigest()
    if h not in UIDX: UIDX[h] = len(UNIQ); UNIQ.append(b)
    return UIDX[h]
def process(rec, arr, box, split, real_box=True, new_fb=None):
    po, pn = geom_row(rec, arr, box, split, real_box, new_fb)
    if MODE == "score":
        rec["ti_old"] = add_tens(jbytes(crop_from(arr, po, old=True))); rec["ti_new"] = add_tens(jbytes(crop_from(arr, pn)))
        rec["same_crop"] = rec["ti_old"] == rec["ti_new"]
    if MODE == "feat":
        rec["ti_new"] = add_tens(jbytes(crop_from(arr, pn)))
    return rec
def finish(name, rows):
    meta = pd.DataFrame(rows)
    if MODE == "score":
        global UNIQ, UIDX
        def mk(i):
            with Image.open(io.BytesIO(UNIQ[i])) as c2: return to_tensor(c2.convert("RGB"))
        feats, probs, ok = extract(len(UNIQ), mk, name)
        for j in range(10):
            meta[f"po_{j}"] = probs[meta.ti_old.values, j]; meta[f"pn_{j}"] = probs[meta.ti_new.values, j]
        meta["ok"] = ok[meta.ti_old.values] & ok[meta.ti_new.values]
        print(f"[{name}] unique crops {len(UNIQ)} for {len(meta)} cells; identical old/new {float(meta.same_crop.mean()):.3f}; failed {int((~ok).sum())}", flush=True)
        UNIQ, UIDX = [], {}
    if MODE == "feat":
        def mk(i):
            with Image.open(io.BytesIO(UNIQ[i])) as c2: return to_tensor(c2.convert("RGB"))
        feats, probs, ok = extract(len(UNIQ), mk, name)
        F16 = feats[meta.ti_new.values].astype(np.float16); np.save(OUT / f"{name}_r1feats_PRIVATE.npy", F16)
        for j in range(10): meta[f"pn_{j}"] = probs[meta.ti_new.values, j]
        meta["ok"] = ok[meta.ti_new.values]
        print(f"[{name}] R1 feats saved {F16.shape}; failed {int((~meta.ok).sum())}", flush=True)
    meta.to_csv(OUT / f"{name}_{MODE}_PRIVATE.csv", index=False)
    rb = meta[meta.real_box] if "real_box" in meta else meta
    if len(rb):
        grp = ["group"] if "group" in rb else []
        s = rb.groupby(grp or (lambda _: "all")).agg(n=("old_hit", "size"), old_hit=("old_hit", "mean"), new_hit=("new_hit", "mean"),
                                                   new_fallback=("new_candidate", lambda x: 1 - x.mean()), new_dist_med=("new_dist", "median"),
                                                   old_dist_med=("old_dist", "median"), new_side_med=("new_side_ratio", "median"), old_side_med=("old_side_ratio", "median"))
        print(f"HIT SUMMARY {name}:\n" + s.round(4).to_string(), flush=True); s.to_csv(OUT / f"{name}_hit_summary.csv")
    open(OUT / "README_PRIVATE.txt", "a").write(f"{name}: local intermediate per-cell crop geometry{' and 2d probabilities' if MODE=='score' else ''}. Do not redistribute. {DISCLAIMER}\n")

def stream_cytologia(need):
    CURL = "https://oos.eu-west-2.outscale.com/hdh-cytolog/cytologia_images.zip"; SEP, LH = b"PK\x07\x08", b"PK\x03\x04"; imgs = {}
    def handle_member(m):
        if m[:4] != LH: return
        method = struct.unpack("<H", m[8:10])[0]; nlen, elen = struct.unpack("<HH", m[26:30]); nm = m[30:30 + nlen].decode("utf-8", "replace").split("/")[-1]
        if nm not in need: return
        d = m[30 + nlen + elen:]
        if method == 8: d = zlib.decompress(d, -15)
        elif method != 0: return
        imgs[nm] = d
    for attempt in range(4):
        try:
            imgs.clear(); buf = b""
            resp = urllib.request.urlopen(urllib.request.Request(CURL, headers={"User-Agent": "Mozilla/5.0 cellscopic"}), timeout=180)
            while True:
                ch = resp.read(1 << 20)
                if not ch: break
                buf += ch
                while True:
                    i = buf.find(SEP); found = -1
                    while i != -1:
                        if len(buf) - i < 20: i = -2; break
                        if buf[i + 16:i + 20] == LH: found = i; break
                        i = buf.find(SEP, i + 1)
                    if found == -1: break
                    handle_member(buf[:found]); buf = buf[found + 16:]
            j = buf.find(b"PK\x01\x02"); k2 = buf.find(SEP); handle_member(buf[:min([x for x in (j, k2) if x != -1], default=len(buf))]); break
        except Exception as e: print("stream failed:", e, flush=True); time.sleep(10 * (attempt + 1))
    print("cytologia images kept", len(imgs), "of", len(need), flush=True); assert len(imgs) >= 0.99 * len(need)
    return imgs

try:
    if "cytologia" in SETS:
        sel = pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(CYTO_B64))))
        imgs = stream_cytologia(set(sel.NAME))
        def arr_of(nm):
            with Image.open(io.BytesIO(imgs[nm])) as im: return np.array(im.convert("RGB"))
        if CONFIG is None:   # choose A/B on the dev slice (classes not evaluated)
            dev = sel[sel.role == "dev"]; hA = []; hB = []
            for r in dev.itertuples():
                if r.NAME not in imgs: continue
                a = arr_of(r.NAME); box = (r.x1, r.y1, r.x2, r.y2)
                hA.append(hit(new_params(a, box, False), box)); hB.append(hit(new_params(a, box, True), box))
            rA, rB = float(np.mean(hA)), float(np.mean(hB)); CONFIG = "B" if rB - rA >= 0.01 else "A"
            dev_rows = []
            for r in dev.itertuples():
                if r.NAME not in imgs: continue
                rec = dict(NAME=r.NAME, cls=r._6, group=("dev_single" if r.single else "dev_multi"), cluster=r.NAME)
                geom_row(rec, arr_of(r.NAME), (r.x1, r.y1, r.x2, r.y2), CONFIG == "B"); dev_rows.append(rec)
            json.dump(dict(dev_hit_A=rA, dev_hit_B=rB, n=len(hA), chosen=CONFIG, rule="B only if >= 1.0 pt better than A"), open(OUT / "config_choice.json", "w"), indent=1)
            print("DEV CHOICE", dict(A=rA, B=rB, chosen=CONFIG), flush=True)
            dm = pd.DataFrame(dev_rows); dm.to_csv(OUT / "cytologia_dev_geom_PRIVATE.csv", index=False)
            print("DEV hit by group\n", dm.groupby("group")[["old_hit", "new_hit", "new_candidate"]].mean().round(4).to_string(), flush=True)
        SPLIT = CONFIG == "B"
        dv = sel[sel.role == "dev"]; hv = [hit(new_params_r1(arr_of(r.NAME), (r.x1, r.y1, r.x2, r.y2), SPLIT), (r.x1, r.y1, r.x2, r.y2)) for r in dv.itertuples() if r.NAME in imgs]
        print("R1 DEV HIT", float(np.mean(hv)), len(hv), flush=True); json.dump(dict(r1_dev_hit=float(np.mean(hv)), n=len(hv)), open(OUT / "r1_dev_hit.json", "w"))
        rows = []
        for r in sel[sel.role == "eval"].itertuples():
            if r.NAME not in imgs: continue
            rec = dict(NAME=r.NAME, cls=r._6, single=bool(r.single), group=f"{r._6}_{'single' if r.single else 'multi'}", cluster=r.NAME)
            rows.append(process(rec, arr_of(r.NAME), (r.x1, r.y1, r.x2, r.y2), SPLIT))
        del imgs; finish("cytologia", rows)
    SPLIT = CONFIG == "B"
    if "lld" in SETS:
        (TMP / "img").mkdir(parents=True, exist_ok=True)
        def gdl(fid, dest, check_png=False, tries=5):
            url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"; last = None
            for i in range(tries):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 cellscopic"})
                    with urllib.request.urlopen(req, timeout=120) as r: data = r.read()
                    if check_png and not data.startswith(b"\x89PNG"): raise ValueError("not a PNG")
                    Path(dest).write_bytes(data); return True
                except Exception as e: time.sleep(3 * (i + 1)); last = e
            print("  FAILED", dest, last, flush=True); return False
        for n_, fid in LABEL_IDS.items(): assert gdl(fid, TMP / n_), n_
        plan = []
        for split in ("train", "test"):
            d = json.load(open(TMP / f"{split}.json"))
            cat = {c["id"]: c["name"] for c in d["categories"]}; ims = {i["id"]: i for i in d["images"]}; by_img = {}
            for a in d["annotations"]: by_img.setdefault(a["image_id"], []).append(a)
            for iid, anns in by_img.items():
                info = ims[iid]; fn = info["file_name"]; W, H = info["width"], info["height"]; keep = []
                for a in anns:
                    x, y, w, h = a["bbox"]; c = cat[a["category_id"]]
                    if c == "none" or x / W < 0.003 or y / H < 0.003 or (x + w) / W > 0.997 or (y + h) / H > 0.997: continue
                    keep.append((a, c))
                if keep: plan.append((split, fn, W, H, keep))
        need = sorted({p[1] for p in plan}); t0 = time.time()
        with ThreadPoolExecutor(8) as ex:
            okd = list(ex.map(lambda fn: gdl(MANIFEST[fn], TMP / "img" / fn, True) if fn in MANIFEST else False, need))
        print(f"LLD images {sum(okd)}/{len(need)} in {(time.time()-t0)/60:.1f} min", flush=True)
        rows = []
        for split, fn, W, H, keep in plan:
            m = re.match(r"(\d+)_.*_([A-Z]+)\.png$", fn); p = TMP / "img" / fn
            if not p.exists(): continue
            with Image.open(p) as im: arr = np.array(im.convert("RGB"))
            Hr, Wr = arr.shape[:2]; sx, sy = Wr / W, Hr / H
            for a, c in keep:
                x, y, w, h = a["bbox"]; box = (x * sx, y * sy, (x + w) * sx, (y + h) * sy)
                win, wb = window(arr, box, 3.0)
                rec = dict(cell_id=f"{split}_{a['id']}", file=fn, patient=int(m.group(1)), dx=m.group(2), lld_class=c, group=c, cluster=int(m.group(1)))
                rows.append(process(rec, win, wb, SPLIT))
        shutil.rmtree(TMP / "img", ignore_errors=True)
        print("LLD cells", len(rows), flush=True); finish("lld", rows)
    if "asan" in SETS:
        URL = "https://ndownloader.figshare.com/files/48650791"; EXPECT_MD5 = "b6b50b97e594b3b6f4974477aa60d0a2"; Z = TMP / "mf.zip"
        for attempt in range(3):
            try:
                req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 cellscopic"})
                with urllib.request.urlopen(req, timeout=300) as r, open(Z, "wb") as f: shutil.copyfileobj(r, f, length=8 << 20)
                break
            except Exception as e: print("download failed", e, flush=True); time.sleep(20)
        hm = hashlib.md5()
        with open(Z, "rb") as f:
            for c in iter(lambda: f.read(1 << 24), b""): hm.update(c)
        print("asan zip md5", "MATCH" if hm.hexdigest() == EXPECT_MD5 else "MISMATCH", flush=True); assert hm.hexdigest() == EXPECT_MD5
        zf = zipfile.ZipFile(Z); R = "multi-focus-wbc-dataset/"
        lab = pd.read_csv(io.BytesIO(zf.read(R + "labels.csv"))).merge(pd.read_csv(io.BytesIO(zf.read(R + "slide_number.csv"))), on="img_num")
        A = lab[lab.label.isin(["lymphocyte", "abnormal_lymphocyte", "blast"])].reset_index(drop=True)
        print("asan cells", len(A), dict(A.label.value_counts()), flush=True)
        rows = []; t0 = time.time()
        for k, r in enumerate(A.itertuples()):
            best, bs, bz = None, -1, -1
            for z in range(10):
                a = np.array(Image.open(io.BytesIO(zf.read(f"{R}{r.img_num}_{z}.jpg"))).convert("RGB"))
                g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)[max(0, r.rel_y):r.rel_y + r.cell_roi_h, max(0, r.rel_x):r.rel_x + r.cell_roi_w]
                sc = float(cv2.Laplacian(g, cv2.CV_64F).var()) if g.size > 100 else 0.0
                if sc > bs: best, bs, bz = a, sc, z
            rec = dict(img_num=int(r.img_num), label=r.label, group=r.label, cluster=int(r.slide_num), best_z=bz)
            rows.append(process(rec, best, (r.rel_x, r.rel_y, r.rel_x + r.cell_roi_w, r.rel_y + r.cell_roi_h), SPLIT))
            if k % 1000 == 0: print("asan", k, round(time.time() - t0), "s", flush=True)
        zf.close(); os.remove(Z); finish("asan", rows)
    if "ku" in SETS:
        ZENODO_KU = 17333317
        def download(url, dest, tries=4):
            last = None
            for i in range(1, tries + 1):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 cellscopic"})
                    with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f: shutil.copyfileobj(r, f, length=8 << 20)
                    return dest
                except Exception as e: last = e; print("  failed:", e, flush=True); time.sleep(5 * i)
            raise RuntimeError(f"Download failed: {last}")
        with urllib.request.urlopen(f"https://zenodo.org/api/records/{ZENODO_KU}", timeout=60) as r: rec0 = json.loads(r.read().decode())
        print("KU license:", (rec0.get("metadata") or {}).get("license"), flush=True)
        kf = {f["key"]: (f.get("links") or {}).get("self") for f in rec0.get("files", [])}
        meta_p = download(kf["metadata_with_patient_level_splits.csv"], TMP / "meta.csv"); zip_p = download(kf["dataset.zip"], TMP / "dataset.zip")
        with zipfile.ZipFile(zip_p) as zz: zz.extractall(TMP / "images")
        os.remove(zip_p)
        idx = {}
        for pth in (TMP / "images").rglob("*"):
            if pth.is_file() and pth.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}: idx.setdefault(pth.name, str(pth))
        KU_L2 = {"segmented_neutrophil": "neutrophil_segmented", "band_neutrophil": "neutrophil_band", "lymphocyte": "lymphocyte",
                 "reactive_lymphocyte": "reactive_lymphocyte", "monocyte": "monocyte", "eosinophil": "eosinophil", "basophil": "basophil",
                 "blast": "blast", "myelocyte": "immature_granulocyte", "metamyelocyte": "immature_granulocyte", "erythroblast": "erythroblast"}
        ku = pd.read_csv(meta_p); ku = ku.loc[:, ~pd.Index(ku.columns).duplicated()].copy(); ku = ku.drop(columns=[c for c in ["path"] if c in ku.columns])
        ku["path"] = ku["image_name"].map(idx); ku = ku[ku["path"].notna()].copy(); ku["level2"] = ku["cell_type"].map(KU_L2)
        ku = ku[(ku["split"] == "test") & ku["level2"].notna()].reset_index(drop=True); assert len(ku) == 5035 + 74, len(ku)
        rows = []
        for r in ku.itertuples():
            with Image.open(r.path) as im: im = im.convert("RGB")
            if max(im.size) > 700: im.thumbnail((600, 600), Image.Resampling.BILINEAR)
            arr = np.array(im); H, W = arr.shape[:2]; s = 0.5 * min(H, W); box = (W / 2 - s / 2, H / 2 - s / 2, W / 2 + s / 2, H / 2 + s / 2)
            rec = dict(image_name=r.image_name, patient_id=str(r.patient_id), cell_type=r.cell_type, level2=r.level2, group=r.level2, cluster=str(r.patient_id))
            rows.append(process(rec, arr, box, SPLIT, real_box=False, new_fb=int(min(H, W) * 0.92)))
        shutil.rmtree(TMP / "images", ignore_errors=True); finish("ku", rows)
    json.dump(dict(mode=MODE, sets=SETS, config=CONFIG, ckpt_sha=CK_SHA, runtime_min=round((time.time() - T0) / 60, 1), disclaimer=DISCLAIMER), open(OUT / f"run_info_{MODE}.json", "w"), indent=1)
    print("DONE.", DISCLAIMER, flush=True)
except Exception:
    traceback.print_exc()
    open(OUT / "ERROR.txt", "w").write(traceback.format_exc()); raise
