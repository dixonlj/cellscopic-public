
# ======== Cellscopic backbone-L (CEL-31) multi-backbone patch. Local intermediate outputs only. ========
# For research and education use only — not for diagnosis.
# Adds FROZEN public DinoBloom backbones (MarrLab/DinoBloom on Hugging Face, Apache-2.0, pinned commit, sha256-checked)
# next to the 2d model already loaded above. Same crop tensor -> every backbone. 2d MODEL is still used for its stain reference + 2d features.
BB_COMMIT = "e025b6824330fc57b3b9dfe1f66ec5141c1bc4ff"
BB_SPECS = {"Bpub": ("pytorch_model_b.bin", "vit_base_patch14_dinov2", "fdd8e51fd9831858c96cb241a694dd9d64cc28941ec2a923f1fa1e9b5c610a3f"),
            "L": ("pytorch_model_l.bin", "vit_large_patch14_dinov2", "3963b60942e18e1f66fc77340700f4d408c69ca6d6617c0f94feedbad7caa88f"),
            "G": ("pytorch_model_g.bin", "vit_giant_patch14_dinov2", "16bff9c85eabb2628e8c741701b6eb23a6ebd61699de85777af99750d6415a39")}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("bbL device:", DEV, torch.cuda.get_device_name(0) if DEV.type == "cuda" else "", "| backbones", BB_USE, flush=True)
if DEV.type != "cuda" and "G" in BB_USE: raise SystemExit("G is GPU-only by PREREG; refusing CPU run")
def _bb_download(fn, sha):
    dest = TMP / fn
    if not dest.exists():
        url = f"https://huggingface.co/MarrLab/DinoBloom/resolve/{BB_COMMIT}/{fn}"
        for t in range(4):
            try:
                with urllib.request.urlopen(url, timeout=600) as r, open(dest, "wb") as f: shutil.copyfileobj(r, f, 1 << 22)
                break
            except Exception as e:
                print("download retry", fn, t, e, flush=True); time.sleep(20 * (t + 1))
    got = sha256(dest); assert got == sha, f"{fn} sha256 mismatch {got}"
    print("VERIFIED", fn, sha[:12], flush=True); return dest
def _bb_build(key):
    fn, arch, sha = BB_SPECS[key]
    m = timm.create_model(arch, pretrained=False, img_size=IMG, num_classes=0)
    sd = torch.load(_bb_download(fn, sha), map_location="cpu")
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict): sd = sd["model"]
    sd = {k.replace("module.", "").replace("backbone.", "").replace(".mlp.w12.", ".mlp.fc1.").replace(".mlp.w3.", ".mlp.fc2."): v for k, v in sd.items()}; sd.pop("mask_token", None)   # G: DINOv2 SwiGLU names -> timm
    mi, un = m.load_state_dict(sd, strict=False); assert not mi and not un, (key, mi[:5], un[:5])
    m.eval().to(DEV)
    if DEV.type == "cuda": m.half()
    print(f"{key}: {sum(p.numel() for p in m.parameters())/1e6:.1f}M params, dim {m.num_features}, load clean", flush=True); return m
PUB = {k: _bb_build(k) for k in BB_USE}
SAVE_2D_FEATS = globals().get("SAVE_2D_FEATS", False)
MODEL.to(DEV)
def _pool(f, m):
    npre = getattr(m, "num_prefix_tokens", 1); return torch.cat([f[:, 0], f[:, npre:].mean(1)], dim=1)
def extract(n, make_tensor, name, bs=16, workers=2):
    """2d feats/probs as before (returned) + frozen public backbone feats saved as {name}_{key}_feats_PRIVATE.npy (fp16)."""
    if DEV.type == "cuda": bs = 64; workers = max(workers, min(4, NCPU))
    feats = np.zeros((n, 1536), np.float32); probs = np.zeros((n, 10), np.float32); ok = np.zeros(n, bool)
    ext = {k: np.zeros((n, 2 * PUB[k].num_features), np.float16) for k in PUB}
    dl = torch.utils.data.DataLoader(_DS(n, make_tensor), batch_size=bs, shuffle=False, num_workers=workers)
    i0, t0 = 0, time.time()
    with torch.no_grad():
        for bi, (x, o) in enumerate(dl):
            xg = x.to(DEV, non_blocking=True); f = MODEL.features(xg); lg = MODEL.head(f); k_ = x.shape[0]
            feats[i0:i0 + k_] = f.float().cpu().numpy(); probs[i0:i0 + k_] = torch.softmax(lg.float(), 1).cpu().numpy(); ok[i0:i0 + k_] = o.numpy()
            for key, m in PUB.items():
                xi = xg.half() if DEV.type == "cuda" else xg
                ext[key][i0:i0 + k_] = _pool(m.forward_features(xi), m).float().cpu().numpy().astype(np.float16)
            i0 += k_
            if bi % 20 == 0:
                el = time.time() - t0; print(f"  [{name}] {i0}/{n} {el:.0f}s ({i0/max(el,1e-9):.2f}/s)", flush=True)
    if SAVE_2D_FEATS: np.save(OUT / f"{name}_B2d_feats_PRIVATE.npy", feats[:i0].astype(np.float16))   # Amendment 2
    for key in PUB:
        assert np.isfinite(ext[key][:i0].astype(np.float32)).all(), key
        np.save(OUT / f"{name}_{key}_feats_PRIVATE.npy", ext[key])
    print(f"[{name}] {n} items in {(time.time()-t0)/60:.1f} min; failed {int((~ok).sum())}", flush=True)
    return feats, probs, ok
