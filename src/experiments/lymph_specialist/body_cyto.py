
# ======== Cellscopic CEL-32 lymph specialist (PREREG sha ddbc6acc, Amendment 1): CytologIA single-box LY / LH_lyAct / LGL / LyB / B,
# original 2d automatic crop on the field -> JPEG q92 -> 2d eval path. CytologIA: Licence Ouverte 2.0 / CC BY, credit GFHC (doi 10.60597/9st8-xe88).
import struct, zlib, gzip, base64
try:
    def auto_crop(pil, out=256, margin=1.35):
        arr = np.array(pil.convert("RGB")); H, W = arr.shape[:2]; loc = locate_cell(arr)
        if loc is None:
            side = int(min(H, W) * 0.92); x0 = (W - side) // 2; y0 = (H - side) // 2
            crop = arr[y0:y0 + side, x0:x0 + side]
        else:
            cx, cy, rad = loc; side = int(max(2 * rad * margin, 32))
            x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2)); x1, y1 = x0 + side, y0 + side
            pl, pt, pr, pb = max(0, -x0), max(0, -y0), max(0, x1 - W), max(0, y1 - H)
            if pl or pt or pr or pb:
                ap = cv2.copyMakeBorder(arr, pt, pb, pl, pr, cv2.BORDER_REFLECT); crop = ap[y0 + pt:y0 + pt + side, x0 + pl:x0 + pl + side]
            else: crop = arr[y0:y1, x0:x1]
        return Image.fromarray(crop).resize((out, out), Image.Resampling.BILINEAR), loc
    def jbytes(pil):
        b = io.BytesIO(); pil.save(b, "JPEG", quality=92); return b.getvalue()
    NAME = "lsp_cyto"
    sel = pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(SEL_B64)))); need = set(sel.NAME)
    print("selection", len(sel), sel["class"].value_counts().to_dict(), flush=True)
    CURL = "https://oos.eu-west-2.outscale.com/hdh-cytolog/cytologia_images.zip"; SEP, LH = b"PK\x07\x08", b"PK\x03\x04"; imgs = {}
    def handle_member(m):
        if m[:4] != LH: return
        method = struct.unpack("<H", m[8:10])[0]; nlen, elen = struct.unpack("<HH", m[26:30]); nm = m[30:30 + nlen].decode("utf-8", "replace").split("/")[-1]
        if nm not in need: return
        d = m[30 + nlen + elen:]
        if method == 8: d = zlib.decompress(d, -15)
        elif method != 0: return
        imgs[nm] = d
    t0 = time.time()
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
    print("streamed in", round(time.time() - t0), "s; images kept", len(imgs), "of", len(need), flush=True); assert len(imgs) >= 0.99 * len(need)
    ROWS, TENS = [], {}
    for r in sel.itertuples():
        if r.NAME not in imgs: continue
        with Image.open(io.BytesIO(imgs[r.NAME])) as im: im = im.convert("RGB")
        crop, loc = auto_crop(im)
        TENS[len(ROWS)] = jbytes(crop)
        ROWS.append(dict(NAME=r.NAME, label=sel.loc[r.Index, "class"], mode="auto", located=loc is not None))
    del imgs
    meta = pd.DataFrame(ROWS); N = len(meta)
    def mk(i):
        with Image.open(io.BytesIO(TENS[i])) as c2: return to_tensor(c2.convert("RGB"))
    feats, probs, ok = extract(N, mk, NAME, bs=16, workers=3)
    save_outputs(NAME, feats, probs, ok, meta, dict(preprocessing="original 2d automatic crop on the CytologIA field -> resize256 -> JPEG q92 -> 2d eval path", role="CEL-32 specialist training (CytologIA)"))
    print("DONE.", DISCLAIMER, flush=True)
except Exception:
    traceback.print_exc()
    open(OUT / "ERROR.txt", "w").write(traceback.format_exc()); raise
