# Repository Collaboration, Submission & README Rules

> **MANDATORY**: Every contributor (**Hongyao Yang**, **Qinghan Yang**) and any **AI coding agent** acting on their behalf **MUST read this entire document before creating, editing, uploading, or committing any file** in `Benchmarking_Brain_Anomaly_Detection`.

---

## 1. Mandatory Pre-Edit Workflow

1. **Sync First**: Always run `git pull --rebase origin main` before making any edits so you never overwrite your co-author's updates.
2. **Never Force-Push `main`**: Direct pushes to `main` are allowed for small, clean additions (`methods/`, `results/`, `docs/`); for large restructures or README table overhauls, prefer a feature branch (`feat/<method-or-topic>`) and Pull Request.
3. **Verify Ownership**: Do not delete, rename, or overwrite your co-author's existing method folders, scripts, or verified benchmark rows without explicit agreement.

---

## 2. Strict Directory & File Placement Rules

Place every new file strictly in its designated folder:

| Folder | What Belongs Here | What Is Strictly Forbidden |
|---|---|---|
| `methods/<method_slug>/` | Lightweight adaptation scripts (`*_runner.py`), Slurm `.sbatch`/`.sh` pipelines, small patches, minimal method-specific `README.md` | Model checkpoints (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, `*.bin`), pretrained weights, raw MRI `.npz`/`.nii` files, Slurm `.out`/`.err` logs |
| `results/` | Latest central evaluator summary outputs ONLY (`method_summary_matrix.csv`, `performance_matrix.csv`, `paired_primary_comparisons.csv`, `analysis_manifest.json`) — **always update in place**; do not create new `results_<N>way/` folders | Unverified ad-hoc local metric scripts, raw per-patient `.npz` volumes, duplicate versioned result folders |
| `docs/` | Experiment logs (`Experiment_Log_and_Protocol.md`), protocol notes, audit reports | Credentials, private API keys, SSH configs, raw chat dumps |
| `rules/` | Shared repo governance rules & templates | Anything unrelated to repo standards |

- **Hard File Size Limit**: Never commit any single file larger than **5 MB** to Git. Keep all datasets, checkpoints, and pretrained weights on local/HPC storage outside Git, and adapt data paths, GPU devices, and batch sizes to your own environment.

---

## 3. Rules for Editing `README.md`

1. **Preserve Authorship Header**: Always keep **`Co-Authors: Hongyao Yang & Qinghan Yang`** intact at the top of `README.md`.
2. **Central-Evaluator-Only Benchmark Table**:
   - Every metric added to the main Benchmark Table in `README.md` **MUST** come directly from the central SHA256-verified evaluator (`evaluate_benchmark_predictions.py`) using the exact frozen split.
   - Never mix ad-hoc single-fold scores, unverified local numbers, or test-set-tuned Dice scores into the main table.
   - Clearly label **Native Track** (`paper_native`) vs. **Residual Track** (`harmonized_residual`); if a method has no pixel-space MRI decoder (e.g., feature-reconstruction methods like Dinomaly), explicitly mark Residual AUPRC and IXI Healthy MAE as `*N/A*`.
3. **Update All 3 Places Together When Adding a New Method**:
   - Add the method's folder under `methods/<method_slug>/`
   - Update the Benchmark Table and Pinned Upstream Repositories Table in `README.md` (use [`rules/README_UPDATE_TEMPLATE.md`](README_UPDATE_TEMPLATE.md))
   - Append the Slurm execution ledger & verified metrics to `docs/Experiment_Log_and_Protocol.md`

---

## 4. Frozen Scientific & Anti-Leakage Protocol (Non-Negotiable)

Every method added to this benchmark must satisfy all 5 requirements:
1. **Frozen 5-Fold Split**: Train exclusively on the 420-patient IXI T2 5-fold patient-level split (`ixi-npz-audit-and-folds.json`, SHA256 `3017f5b180cac6afe0fb354f6e6c5c4db58edb39a5994b8211270bdc7cfb84ed`).
2. **Zero Test Leakage**: Never use the 158 IXI healthy holdout or 369 BraTS2020 test subjects for training, validation, hyperparameter tuning, or checkpoint selection.
3. **No Test-Set Thresholding**: Never tune anomaly thresholds or report Dice optimized on BraTS2020 test labels.
4. **Standardized Handoff Schema**: Package all 527 patient predictions (`(50, 96, 96)` `float32` `.npz` with `patient_id`, `slice_indices`, `reconstruction`, `anomaly_map`) plus:
   - `submission_manifest.json`
   - `01_training_evidence/` (config, manifest, `selected_checkpoint.json` with `checkpoint_sha256`, `training_loss_steps.csv`, `training_loss_epochs.csv`)
   - `03_inference_evidence/inference_manifest.json` and `03_inference_evidence/inference_timing.csv` *(exact singular filename!)*
   - `integrity/SHA256SUMS` covering every file in the handoff
5. **Pinned Reproducibility**: Record the exact upstream GitHub URL, commit SHA, Python/PyTorch environment, random seed, and Slurm Job IDs.

---

## 5. Commit Message Convention

Use a clear prefix on every commit:
- `[method]` — adding or updating a model's adaptation code or Slurm scripts
- `[results]` — adding verified central evaluator CSV/JSON tables
- `[docs]` — updating `README.md`, `docs/Experiment_Log_and_Protocol.md`, or `rules/`
- `[fix]` — bug fixes to scripts or metadata formatting

Example:
```bash
git commit -m "[method] Add THOR (MICCAI 2024) 5-fold MRI runner and Slurm scripts"
git commit -m "[results] Sync 6-way central paired evaluation tables (Job 3301234)"
```

---

## 6. Pre-Push Checklist (Run Before Every `git push`)

- [ ] Ran `git pull --rebase origin main` cleanly with no unresolved conflicts
- [ ] Ran `git status` and confirmed **no** `.pt`/`.pth`/`.ckpt`/`.npz`/`.nii`/log files or secrets are staged
- [ ] Verified every number added to `README.md` matches the committed `results/method_summary_matrix.csv`
- [ ] Kept `Co-Authors: Hongyao Yang & Qinghan Yang` and existing co-author rows intact
- [ ] Logged Slurm Job IDs, upstream commit SHA, and seed in `docs/Experiment_Log_and_Protocol.md`
