# ======== Cellscopic CEL-32 lymph specialist (PREREG sha ddbc6acc, Amendment 1): OLD automatic-crop 2d features of 2d's val_in + test_internal rows,
# classes lymphocyte / reactive_lymphocyte / blast only; DeepAPL AML-diagnosis patients only; no Raabin. Local intermediate outputs only. ========
# For research and education use only — not for diagnosis.
KEEP = ["lymphocyte", "reactive_lymphocyte", "blast"]
sel = df[df.source.isin(SHARD_SOURCES) & df.split.isin(["val_in", "test_internal"]) & df.level2.isin(KEEP)].copy()
sel = sel[(sel.source != "DeepAPL") | sel.detail.astype(str).str.startswith("AML ")].reset_index(drop=True)
assert not (sel.source == "Raabin").any()
if "precropped" not in sel: sel["precropped"] = False
sel["precropped"] = sel["precropped"].fillna(False).astype(bool)
print("COUNTS (source, level2, split):\n", sel.groupby(["source", "level2", "split"]).size().to_string(), flush=True)
sel[["path", "source", "patient_id", "level2", "detail", "split", "precropped"]].to_csv(OUT / f"{SHARD_NAME}_meta_PRIVATE.csv", index=False)

def old_single(path):   # original 2d automatic crop: cell_centered_crop -> JPEG q92 (2d cache path) -> 2d eval transform
    c, located = cell_centered_crop(open_rgb(path)); return jpeg92(c), located
PATHS = sel.path.tolist()
def mk(i): return to_tensor(old_single(PATHS[i])[0])
feats, probs, ok = extract(len(sel), mk, SHARD_NAME, bs=16, workers=3)
np.save(OUT / f"{SHARD_NAME}_feats_PRIVATE.npy", feats.astype(np.float16)); np.save(OUT / f"{SHARD_NAME}_probs2d_PRIVATE.npy", probs.astype(np.float32)); np.save(OUT / f"{SHARD_NAME}_ok.npy", ok)
json.dump(dict(shard=SHARD_NAME, sources=SHARD_SOURCES, n=len(sel), n_failed=int((~ok).sum()), ckpt_sha=CK_SHA, runtime_min=round((time.time() - T0) / 60, 1),
               crop="OLD original 2d automatic crop (cell_centered_crop margin 1.35, 256) -> JPEG q92; BCDD = 2d 1.3x box crop then cell_centered_crop (2d cache path)",
               disclaimer=DISCLAIMER), open(OUT / f"{SHARD_NAME}_run_info.json", "w"), indent=1)
open(OUT / "README_PRIVATE.txt", "a").write(f"{SHARD_NAME}: local intermediate features for CEL-32 lymph specialist; do not redistribute. {DISCLAIMER}\n")
print("DONE.", DISCLAIMER, flush=True)
