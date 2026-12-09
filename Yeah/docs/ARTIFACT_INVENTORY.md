# Research artifact inventory

See the [2026-12-09 delivery audit](V1_ARTIFACT_HANDOFF.md) for the historical V1 audit. Do not delete the ignored paths below: some are the only local copies of serialized attack images and diagnostic outputs. `git ls-files` and `git status --ignored --short` are the inventory commands. The v2 splits/calibration and Momentum records were committed in `4fc9265`; third-party binaries remain outside Git.

| Class | Current Git status | Rebuild / backup contract |
| --- | --- | --- |
| LFW manifest, official pair CSVs, v1 splits | Tracked, including image checksum manifest | Frozen inputs; per-image SHA-256 in `data/datasets/lfw/images_sha256.txt` |
| V2 Development 100 / OOS 228 split and audit | Tracked with exact CSV bytes | Frozen protocol; `.gitattributes` preserves CSV line endings and hashes |
| V1 ArcFace/FaceNet calibration JSON/CSV | Tracked | Frozen authority for v3; no recalibration to rewrite results |
| V2 five-model calibration JSON/CSV | Tracked thresholds, metadata and pair scores | Embedding arrays remain outside Git |
| Model provenance/checksums | `models/checkpoint_manifest.json` tracked | Weights and author source copies remain ignored; re-download or reacquire with terms |
| V3 formal 20-person summary, per-identity CSV and JSON records | Tracked | Primary frozen numerical evidence; keep their source artifact hashes |
| Momentum ablation summary/records | Tracked small JSON/CSV | Do not merge into v3; PNGs remain local-only |
| Five-model clean eligibility/preflight JSON | Tracked in the Development 100 result directory | Gate and clean eligibility evidence |
| Development 100 Baseline V2 | 372 generated PNGs, 93 masks, metadata, evaluations, robustness records and analysis tracked | [Formal acceptance and verification](BASELINE_V2.md#正式驗收與交付). Logs and locks are local. |
| Development 100 Baseline V1 | 372 generated PNGs and formal evaluations tracked | Historical comparison. See the [formal report and checksums](../results/transfer/lfw_dev_100_five_model_v1/analysis_2026_11_14/REPORT.md). |
| LFW raw images, model weights, author code, embedding arrays, caches | Ignored | Reacquire from documented upstream; verify hashes; never commit third-party binaries without license review |
| Historical Dev20 v2/v3 manifest PNGs | 80 canonical paths missing in the 2026-12-09 audit | `docs/FORMAL_PNG_SHA256.txt` records 40 paths per version. Two tracked report aliases match the same v3 image hash. See the delivery audit for recovery status. |
| Historical v1 raw PNGs and other ignored images | Ignored; local copies only | Back up privately with checksums if exact visual/perceptual re-evaluation is required; formal summary values remain tracked |
| Perceptual and robustness result directories; diagnostic trajectories/checkpoints | Ignored | Historical evidence and diagnostics; private backup recommended before cleanup. Rebuild only with the original protocol, weights and images; do not overwrite the sole copy |
| Report figures and curated analysis JSON/CSV | Mostly tracked under `docs/reports` | Keep curated figures and their source commands; historical report PDF may have separate rights |

Before a new machine is considered reproducible, compare the clone's `git ls-files` to this inventory; install assets with the manifest; run the environment check, calibration consistency tests, specification `--check`, import/CLI tests and a small non-formal smoke. A formal 100-person benchmark or OOS attack is outside this recovery procedure.
