**For research and education use only — not for diagnosis.**

# SPEC Amendment 1: hardware change to Google Colab (public sanitized copy)

This is a sanitized public copy. The SHA-256 **13faa100f208674a6014f5d7cba088e3604a9b0ddd1a2c08a335c0484b0393f0** is the hash of the original frozen document, written before any image in this normal-cell test was scored. Historical statements are retained as written.

Written Jan 1, 2027, after the run was changed to a free Google Colab T4 GPU at 12:04 PM ET. **No image from the classes in this test has been scored.** The Kaggle launcher was stopped before launching, and no Kaggle kernel for this test was pushed.

This amends `SPEC_PLAN.md` (SHA-256 `6865763a5d139b09a888b9c19eca71ebfac22d20e9f6df94721ad53c0841b793`).

**Change:** run the test on a free Google Colab T4 GPU instead of a Kaggle CPU kernel. Model inference uses CUDA with float32. Small numerical differences between GPU and CPU floating-point results are expected; they could rarely change a decision for a cell very close to a cutoff. Checkpoint, plans, code and configuration are read from a Google Drive folder, and aggregate outputs are written back there. The notebook saves aggregate results per completed class and per batch so it can resume after a disconnect without changing the sample.

**Unchanged:** sample, classes, deduplication, thresholds, clamped crop and preprocessing, and the single analysis pass remain identical to `SPEC_PLAN.md`. Nothing is retuned.

Credit: Wang et al., ALSNet dataset, [Zenodo 16901779](https://zenodo.org/records/16901779), CC BY-SA 4.0.

**For research and education use only — not for diagnosis.**
