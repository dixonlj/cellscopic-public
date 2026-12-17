
# ======== CEL-31 backbone-L Arm 1: frozen-feature pass on 2d's own rows (train, val_in) + 2d selection trays (MultiFocus 'shift', Raabin Test-B 'shift_normal'). Local intermediate outputs only. ========
# For research and education use only — not for diagnosis.
sel = df[df.source.isin(SHARD_SOURCES) & df.split.isin(SHARD_SPLITS)].reset_index(drop=True)
if "precropped" not in sel: sel["precropped"] = False
sel["precropped"] = sel["precropped"].fillna(False).astype(bool)
ref = pd.read_csv(sorted(INPUT_ROOT.rglob("data_counts.csv"))[0])
mine = sel.groupby(["source", "level2", "split"]).size().rename("n_rebuilt").reset_index()
refl = ref.melt(id_vars=["source", "level2"], var_name="split", value_name="n_2d")
refl = refl[refl.source.isin(SHARD_SOURCES) & refl.split.isin(SHARD_SPLITS)]
cmp_ = refl.merge(mine, how="outer", on=["source", "level2", "split"]).fillna(0)
cmp_["diff"] = cmp_.n_rebuilt - cmp_.n_2d; cmp_.to_csv(OUT / "count_check.csv", index=False)
print("COUNT CHECK vs 2d data_counts (rebuilt - 2d):\n", cmp_[cmp_["diff"] != 0].to_string() if (cmp_["diff"] != 0).any() else "ALL MATCH", flush=True)
sel[["path", "source", "patient_id", "level2", "detail", "split", "y", "precropped"]].to_csv(OUT / f"{SHARD_NAME}_meta_PRIVATE.csv", index=False)
print("shard rows", len(sel), sel.groupby(["source", "split"]).size().to_dict(), flush=True)
def old_single(path):   # original 2d automatic crop: cell_centered_crop -> JPEG q92 -> 2d eval transform (unchanged from CEL-30 oldfeat)
    c, located = cell_centered_crop(open_rgb(path)); return jpeg92(c), located
PATHS = sel.path.tolist()
def mk(i): return to_tensor(old_single(PATHS[i])[0])
INCOMPLETE = False
CH = 2000; nch = (len(sel) + CH - 1) // CH; t0 = time.time()
for k in range(nch):
    fo = OUT / f"{SHARD_NAME}_feats_{k:03d}_PRIVATE.npy"
    if fo.exists(): continue
    if (time.time() - T0) / 60 > TIME_GUARD_MIN:
        print(f'*** TIME GUARD: stopping before chunk {k} at {(time.time()-T0)/60:.1f} min (cap {TIME_GUARD_MIN} min); output INCOMPLETE', flush=True); INCOMPLETE = True; break
    idx = list(range(k * CH, min(len(sel), (k + 1) * CH)))
    feats, probs, ok = extract(len(idx), lambda j, idx=idx: mk(idx[j]), f"{SHARD_NAME}_{k:03d}", bs=16, workers=3)
    np.save(OUT / f"{SHARD_NAME}_probs2d_{k:03d}_PRIVATE.npy", probs.astype(np.float16)); np.save(OUT / f"{SHARD_NAME}_ok_{k:03d}.npy", ok)
    np.save(fo, feats.astype(np.float16))
    print(f"CHUNK {k+1}/{nch} saved; elapsed {(time.time()-t0)/60:.1f} min", flush=True)
json.dump(dict(incomplete=INCOMPLETE, shard=SHARD_NAME, sources=SHARD_SOURCES, splits=SHARD_SPLITS, n=len(sel), chunks=nch, ckpt_sha=CK_SHA, backbones=BB_USE, bb_commit=BB_COMMIT,
               bb_sha={k: BB_SPECS[k][2] for k in BB_USE}, device=str(DEV), runtime_min=round((time.time() - T0) / 60, 1),
               crop="OLD original 2d automatic crop: cell_centered_crop(margin 1.35, 256) -> JPEG q92 -> Reinhard(2d stain ref) -> Resize224+CenterCrop", disclaimer=DISCLAIMER),
          open(OUT / f"{SHARD_NAME}_run_info.json", "w"), indent=1)
open(OUT / "README_PRIVATE.txt", "a").write(f"{SHARD_NAME}: local intermediate frozen-backbone features for CEL-31; do not redistribute. {DISCLAIMER}\n")
print("DONE.", DISCLAIMER, flush=True)
