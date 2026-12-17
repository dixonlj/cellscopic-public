# ======== Cellscopic head-only retrain (PREREG sha e46edf3e): R1-crop features of 2d's train + val_in rows. Local intermediate outputs only. ========
# For research and education use only — not for diagnosis.
sel = df[df.source.isin(SHARD_SOURCES) & df.split.isin(["train", "val_in"])].reset_index(drop=True)
if "precropped" not in sel: sel["precropped"] = False
sel["precropped"] = sel["precropped"].fillna(False).astype(bool)
ref = pd.read_csv(sorted(INPUT_ROOT.rglob("data_counts.csv"))[0])
mine = sel.groupby(["source", "level2", "split"]).size().rename("n_rebuilt").reset_index()
refl = ref.melt(id_vars=["source", "level2"], var_name="split", value_name="n_2d")
refl = refl[refl.source.isin(SHARD_SOURCES) & refl.split.isin(["train", "val_in"])]
cmp_ = refl.merge(mine, how="outer", on=["source", "level2", "split"]).fillna(0)
cmp_["diff"] = cmp_.n_rebuilt - cmp_.n_2d; cmp_.to_csv(OUT / "count_check.csv", index=False)
print("COUNT CHECK vs 2d data_counts (rebuilt - 2d):\n", cmp_[cmp_["diff"] != 0].to_string() if (cmp_["diff"] != 0).any() else "ALL MATCH", flush=True)
sel[["path", "source", "patient_id", "level2", "detail", "split", "y", "precropped"]].to_csv(OUT / f"{SHARD_NAME}_meta_PRIVATE.csv", index=False)
print("shard rows", len(sel), sel.groupby(["source", "split"]).size().to_dict(), flush=True)

def r1_single(path):
    im = open_rgb(path); arr = np.array(im); H, W = arr.shape[:2]; s = 0.5 * min(H, W)
    box = (W / 2 - s / 2, H / 2 - s / 2, W / 2 + s / 2, H / 2 + s / 2)
    p = new_params_r1(arr, box, True)
    return jpeg92(square(arr, p[0], p[1], p[2])), p[3]

PATHS, PRE = sel.path.tolist(), sel.precropped.values
def mk(i):
    if PRE[i]:
        with Image.open(PATHS[i]) as c2: return to_tensor(c2.convert("RGB"))
    return to_tensor(r1_single(PATHS[i])[0])

# geometry audit on a fixed sample (candidate vs fallback rate)
rs = np.random.RandomState(0); smp = [i for i in rs.permutation(len(sel))[:300] if not PRE[i]]
cand = [r1_single(PATHS[i])[1] for i in smp]
print("R1 candidate rate on 300-sample:", float(np.mean(cand)) if cand else None, flush=True)

CH = 2000; nch = (len(sel) + CH - 1) // CH; t0 = time.time()
for k in range(nch):
    fo = OUT / f"{SHARD_NAME}_feats_{k:03d}_PRIVATE.npy"
    if fo.exists(): continue
    idx = list(range(k * CH, min(len(sel), (k + 1) * CH)))
    feats, probs, ok = extract(len(idx), lambda j, idx=idx: mk(idx[j]), f"{SHARD_NAME}_{k:03d}", bs=16, workers=3)
    np.save(OUT / f"{SHARD_NAME}_probs2d_{k:03d}_PRIVATE.npy", probs.astype(np.float16)); np.save(OUT / f"{SHARD_NAME}_ok_{k:03d}.npy", ok)
    np.save(fo, feats.astype(np.float16))
    print(f"CHUNK {k+1}/{nch} saved; elapsed {(time.time()-t0)/60:.1f} min", flush=True)
json.dump(dict(shard=SHARD_NAME, sources=SHARD_SOURCES, n=len(sel), chunks=nch, ckpt_sha=CK_SHA, r1_candidate_rate_sample=float(np.mean(cand)) if cand else None,
               runtime_min=round((time.time() - T0) / 60, 1), crop="R1 (CEL-24 REVISION1, watershed B); pseudo-box 0.5*min(H,W) for single-cell; BCDD real box in 3x window",
               disclaimer=DISCLAIMER), open(OUT / f"{SHARD_NAME}_run_info.json", "w"), indent=1)
open(OUT / "README_PRIVATE.txt", "a").write(f"{SHARD_NAME}: local intermediate features/labels for head retraining; do not redistribute. {DISCLAIMER}\n")
print("DONE.", DISCLAIMER, flush=True)
