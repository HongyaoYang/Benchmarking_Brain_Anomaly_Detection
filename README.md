# Benchmarking Brain Anomaly Detection

**Co-Authors:** Hongyao Yang & Qinghan Yang  
**Scope:** Joint research benchmark on **Unsupervised Anomaly Detection (UAD) in Brain MRI** (`IXI T2 → BraTS2020 T2`), providing a unified, leakage-free, SHA256-verified 5-fold cross-validation harness, reproducible HPC workflows, and centralized paired evaluation across pixel-space diffusion, latent diffusion, and vision foundation-model paradigms.

> [!IMPORTANT]
> **Mandatory Rule for All Contributors & AI Agents:** Before uploading files, editing `README.md`, or committing changes to this repository, you **MUST** read and follow [`rules/COLLABORATION_AND_SUBMISSION_RULES.md`](rules/COLLABORATION_AND_SUBMISSION_RULES.md) (and use [`rules/README_UPDATE_TEMPLATE.md`](rules/README_UPDATE_TEMPLATE.md) when adding a new method).

---

## 1. Unified 5-Way Benchmark Results (Central Evaluator Job `3299242`)

All five methods were trained exclusively on the **identical 420-patient IXI T2 5-fold patient-level split** (336 train / 84 val per fold), evaluated on the **identical 158 IXI healthy holdout + 369 BraTS2020 external lesion test volumes** (`(50, 96, 96)`, `z=15..64`), and scored simultaneously by `/gpfs/work/bio/hongyaoyang23/SURF/Code/evaluate_benchmark_predictions.py` (539–541 files SHA256-verified per handoff, 1,000-repeat patient bootstrap).

| Rank (Native Track) | Method | Paradigm | **Native Macro AUPRC ↑** | **Native Pooled AUPRC ↑** | **Native Macro AUROC ↑** | Residual Macro AUPRC ↑ | IXI Healthy MAE ↓ | Infer (s/pat) ↓ |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| **1** | **E: DiffusionAD** (TPAMI, seed 3141) | Cross-domain pixel-space 1-step DDPM + SegSubNet | **0.6823** | **0.5849** | 0.9061 | 0.2351 | 0.06343 | **2.09** |
| **2** | **F: Dinomaly** (CVPR 2025, seed 3141) | Cross-domain DINOv2 feature reconstruction (zero synthetic anomalies) | **0.6209** | 0.5731 | **0.9398** | *N/A* (no pixel decoder) | *N/A* | 4.39 |
| **3** | **A: SparK-cDDPM** (SURF Baseline, seed 2026) | Domain-native pixel-space conditional Simplex DDPM | 0.5947 | 0.4711 | 0.8673 | **0.5947** | **0.01763** | 5.41 |
| **4** | **B: Contrastive-cDDPM** (arXiv:2406, seed 3141) | Domain-native pixel-space contrastive cDDPM | 0.5681 | 0.4821 | 0.8589 | 0.5681 | 0.02080 | 2.17 |
| **5** | **D: GLAD** (ECCV 2024, seed 3141) | Cross-domain frozen SD-1.4 latent diffusion + DINO SFF | 0.3252 | 0.3199 | 0.8184 | 0.0867 | 0.07093 | 71.65 |
| *Ref* | *MAEDiff-FP32Context* (Teammate, seed 2027) | Domain-native MAE-cDDPM | 0.5530 | 0.4879 | 0.8487 | 0.5530 | 0.02075 | 108.68 |

Full verified CSV/JSON tables are in [`results_5way/`](results_5way/):
- `results_5way/method_summary_matrix.csv`
- `results_5way/performance_matrix.csv`
- `results_5way/paired_primary_comparisons.csv`
- `results_5way/analysis_manifest.json`

---

## 2. Repository Layout

```text
.
├── README.md                                  # Overview, 5-way benchmark table & quickstart
├── rules/                                     # MANDATORY collaboration, submission & README rules
│   ├── COLLABORATION_AND_SUBMISSION_RULES.md  # Read before ANY edit or commit (humans & AI agents)
│   └── README_UPDATE_TEMPLATE.md              # Standard template for adding new methods
├── docs/
│   └── Experiment_Log_and_Protocol.md         # Full Slurm execution ledger & frozen protocol
├── results_5way/                              # Verified 5-way central evaluator CSVs & manifest
└── methods/
    ├── contrastive_cddpm/                     # Method B: EpsInfoNCE patch, RAM dataset, 5-fold packaging & Slurm scripts
    ├── glad_eccv2024/                         # Method D: GLAD 5-fold MRI runner & Slurm scripts
    ├── diffusionad/                           # Method E: DiffusionAD 96x96 pixel-space 5-fold runner & Slurm scripts
    └── dinomaly_cvpr2025/                     # Method F: Dinomaly DINOv2 5-fold runner, Slurm & 5-way CPU eval script
```

*(Large model checkpoints, pretrained weights, and MRI `.npz` datasets remain on XJTLU HPC and are excluded from Git.)*

---

## 3. Pinned Upstream Repositories & HPC Provenance

| Method | Paper | Upstream Repo & Pinned Commit | HPC Isolated Directory |
|---|---|---|---|
| **A: SparK-cDDPM** | SURF 2026 Baseline | Internal SURF (`cDDPM_Spark_5FoldEnsemble`) | `/gpfs/work/bio/hongyaoyang23/SURF/output/handoff_cDDPM_Spark_5FoldEnsemble_seed_2026` |
| **B: Contrastive-cDDPM** | Patrício et al. ([arXiv:2406.00772](https://arxiv.org/abs/2406.00772)) | `CristianoPatricio/unsupervised-contrastive-cond-diff` @ `a14f764c` | `/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/contrastive-cond-diff-isolated` |
| **D: GLAD** | Yao et al., ECCV 2024 ([arXiv:2406.07487](https://arxiv.org/abs/2406.07487)) | `hyao1/GLAD` @ `7fef283d` | `/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/` |
| **E: DiffusionAD** | Zhang et al., IEEE TPAMI ([arXiv:2303.08730](https://arxiv.org/abs/2303.08730)) | `HuiZhang0812/DiffusionAD` @ `8a64c035` | `/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/diffusionad/` |
| **F: Dinomaly** | Guo et al., CVPR 2025 ([arXiv:2405.14325](https://arxiv.org/abs/2405.14325)) | `guojiajeremy/Dinomaly` @ `1f252be0` | `/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/dinomaly/` |

---

## 4. Frozen Benchmark Protocol & Anti-Leakage Rules

1. **Data Split Manifest**: `ixi-npz-audit-and-folds.json` (SHA256 `3017f5b180cac6afe0fb354f6e6c5c4db58edb39a5994b8211270bdc7cfb84ed`), 420 IXI T2 subjects → 5 patient-level folds (336 train / 84 val).
2. **Strict Anti-Leakage**: Neither the 158 IXI healthy holdout nor the 369 BraTS2020 test subjects are ever used for training, validation, hyperparameter tuning, or checkpoint selection. Test-set threshold tuning / Dice optimization is strictly prohibited.
3. **Standardized Volume Schema**: Every model outputs `(50, 96, 96)` `float32` `.npz` files per patient (`patient_id`, `slice_indices`, `reconstruction`, `anomaly_map`) under `02_test_predictions/{ixi_test,brats2020_test}/`.
4. **Required Handoff Metadata**:
   - `submission_manifest.json`
   - `01_training_evidence/{training_config.json, training_manifest.json, selected_checkpoint.json, training_loss_steps.csv, training_loss_epochs.csv, environment.txt, slurm_job.json, training.log}`
   - `03_inference_evidence/{inference_manifest.json, inference_timing.csv}`
   - `integrity/SHA256SUMS` (SHA256 hash of every file in the handoff directory)

---

## 5. How to Reproduce or Add a New Teammate Method

### Running Any Reproduced Method (Example: DiffusionAD or Dinomaly)
```bash
# 1. Smoke test on gpudebug (10 steps + 4 patients + schema check)
python methods/diffusionad/diffusionad_mri_runner.py --mode smoke --fold 1 --output-dir ./smoke_out --batch-size 16

# 2. Formal 5-fold training & inference on gpua800
sbatch methods/diffusionad/train_f123.sbatch
sbatch --dependency=afterok:<J1> methods/diffusionad/train_f45_eval4way.sbatch

# Or for Dinomaly (single A800 job, ~4h total for 5 folds + 527-patient inference)
sbatch methods/dinomaly_cvpr2025/train_infer_eval_5fold.sbatch
```

### Running Central Paired Evaluation on Any New Submission
See [`methods/dinomaly_cvpr2025/eval_5way_cpu.sbatch`](methods/dinomaly_cvpr2025/eval_5way_cpu.sbatch):
```bash
python /gpfs/work/bio/hongyaoyang23/SURF/Code/evaluate_benchmark_predictions.py \
  --benchmark-root /gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data \
  --submission-root <HANDOFF_A> \
  --submission-root <HANDOFF_NEW_METHOD> \
  --output-dir <EVAL_OUT_DIR> \
  --bootstrap-repeats 1000 \
  --bootstrap-seed 2026 \
  --overwrite
```
*(Note: On XJTLU HPC `cpudebug`, request `--cpus-per-task=4` to stay within `QOSMaxCpuPerUserLimit`.)*
