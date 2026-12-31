# cAItomorph evaluation code

**For research and education use only — not for diagnosis.**

Scripts for the [cAItomorph test of frozen Model 2d](../../results/caitomorph.md). For this repository, the scripts were adapted to use separate modules and configurable paths; the scoring, duplicate-check and analysis methods are unchanged. The reported test ran on CPU. The Model 2d checkpoint is not distributed.

- `lib_2d.py`: locked Model 2d inference, crop and flag rule. The checkpoint directory defaults to `/kaggle/input`; set `CELLSCOPIC_MODEL_DIR` to change it. The checkpoint hash is verified on loading.
- `score_caitomorph.py`: downloads the public dataset from its official record and scores one shard. Set `CAITOMORPH_SHARD` (0–3) and `CAITOMORPH_N_SHARDS` (default 4).
- `dupcheck_caitomorph.py`: compares cAItomorph with MLL23 from Zenodo.
- `analyze_final.py`: computes aggregate AUROCs and bootstrap confidence intervals.

Run from the repository root after installing `requirements.txt` and `certifi`:

```bash
CAITOMORPH_SHARD=0 python src/caitomorph/score_caitomorph.py   # repeat for shards 1, 2 and 3
python src/caitomorph/dupcheck_caitomorph.py
python src/caitomorph/analyze_final.py runs_local/caitomorph data_local/caitomorph/metadata.csv
```

Downloads go to `CAITOMORPH_TMP` (default `data_local/caitomorph`) and outputs to `CAITOMORPH_OUT` (default `runs_local/caitomorph`). Each scoring or duplicate-check run downloads the 8.7 GB archive again, and the duplicate check needs a large amount of memory. If the dataset server sends an incomplete certificate chain, `CAITOMORPH_EXTRA_CA` can point to its public intermediate certificate; TLS verification remains enabled.

The per-patient and duplicate output files are local intermediates. Do not commit them. The machine-readable aggregate results are in [`results/caitomorph/RESULTS_caitomorph.json`](../../results/caitomorph/RESULTS_caitomorph.json).

Credit: cAItomorph test set, Dasdelen et al., Leukemia 2026, doi 10.1038/s41375-026-02934-1, CC BY 4.0. Record: https://nefeli.helmholtz-munich.de/records/9bv4e-3ag16

**For research and education use only — not for diagnosis.**
