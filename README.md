# Benchmarking Brain Anomaly Detection

**Co-Authors:** Hongyao Yang & Qinghan Yang  
**Task:** Unsupervised Anomaly Detection (UAD) in Brain MRI (`IXI T2 → BraTS2020 T2`)

> [!IMPORTANT]
> **Read Before Editing or Uploading (Humans & AI Agents):**  
> Before modifying any file, uploading new model code, or updating this README, you **MUST** read [`rules/COLLABORATION_AND_SUBMISSION_RULES.md`](rules/COLLABORATION_AND_SUBMISSION_RULES.md) and follow [`rules/README_UPDATE_TEMPLATE.md`](rules/README_UPDATE_TEMPLATE.md).

---

## 1. End-to-End Workflow (At a Glance)

Every model in this benchmark follows the exact same **5-stage, leakage-free pipeline**:

![End-to-End Leakage-Free Benchmark Pipeline](assets/workflow_pipeline.svg)

**Core Protocol Rules (Frozen):**
- **Training Data**: IXI T2 training pool (`420` healthy subjects, 5 patient-level folds, manifest SHA256 `3017f5b1...`).
- **Evaluation Data**: IXI T2 healthy holdout (`158` subjects) + BraTS2020 T2 external lesion test (`369` subjects), standardized to `(50, 96, 96)` (`z=15..64`).
- **Anti-Leakage**: Test sets are never used for training, validation, checkpoint selection, or threshold/Dice tuning.
- **Dual Scoring Tracks**:
  - **Native Track (`paper_native`)**: Each method's own anomaly map (`anomaly_map`).
  - **Residual Track (`harmonized_residual`)**: Pure pixel reconstruction residual `|x − x̂|` inside the brain mask (only applicable to pixel-reconstructing models).

---

## 2. Current 7-Way Benchmark Leaderboard

All results below were generated centrally by `evaluate_benchmark_predictions.py` (Slurm Job `3299913`, SHA256-verified across all 7 submissions, full tables in [`results_7way/`](results_7way/)).

| Rank (Native) | Method | Paradigm | Native Macro AUPRC ↑ | Native Pooled AUPRC ↑ | Native Macro AUROC ↑ | Native Pooled AUROC ↑ | Residual Macro AUPRC ↑ | IXI Healthy MAE ↓ | Infer (s/pat) ↓ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **G: INP-Former** (CVPR 2025, seed 3141) | DINOv2 + Single-Image Intrinsic Normal Prototypes (zero synthetic anomalies) | **0.6954** | **0.7049** | **0.9483** | **0.9526** | *N/A* | *N/A* | 4.13 |
| **2** | **E: DiffusionAD** (TPAMI, seed 3141) | Pixel-space 1-step DDPM + SegSubNet | 0.6823 | 0.5849 | 0.9061 | 0.9009 | 0.2351 | 0.06343 | **2.09** |
| **3** | **F: Dinomaly** (CVPR 2025, seed 3141) | DINOv2 global feature reconstruction (zero synthetic anomalies) | 0.6209 | 0.5731 | 0.9398 | 0.9387 | *N/A* | *N/A* | 4.39 |
| **4** | **A: SparK-cDDPM** (SURF Baseline, seed 2026) | Domain-native pixel-space Simplex cDDPM | 0.5947 | 0.4711 | 0.8673 | 0.8567 | **0.5947** | **0.01763** | 5.41 |
| **5** | **H: GLASS** (ECCV 2024, seed 3141) | CNN (WideResNet-50) + Gradient Ascent GAS/LAS Discriminator | 0.5894 | 0.4080 | 0.8976 | 0.8887 | *N/A* | *N/A* | 2.98 |
| **6** | **B: Contrastive-cDDPM** (arXiv:2406, seed 3141) | Domain-native contrastive Simplex cDDPM | 0.5681 | 0.4821 | 0.8589 | 0.8516 | 0.5681 | 0.02080 | 2.17 |
| **7** | **D: GLAD** (ECCV 2024, seed 3141) | Frozen SD-1.4 latent diffusion + DINO SFF | 0.3252 | 0.3199 | 0.8184 | 0.8291 | 0.0867 | 0.07093 | 71.65 |
| *Ref* | *MAEDiff-FP32Context* (seed 2027) | Domain-native MAE-cDDPM | 0.5530 | 0.4879 | 0.8487 | 0.8415 | 0.5530 | 0.02075 | 108.68 |

![7-Way Brain MRI UAD Benchmark Performance](assets/leaderboard_dumbbell_7way.svg)

**Key Takeaways:**
- **Overall Champion (Anti-Domain-Shift)**: **INP-Former** (`0.6954` Macro AUPRC, `0.7049` Pooled AUPRC, `0.9483` Macro AUROC, `0.9526` Pooled AUROC) outperforms Dinomaly by `+0.0745` Macro / `+0.1318` Pooled AUPRC under the exact same DINOv2 backbone and zero synthetic anomalies, proving single-image normal prototypes mitigate cross-center IXI→BraTS2020 domain shift.
- **Fastest High-Accuracy Diffusion**: **DiffusionAD** (`0.6823` Macro AUPRC, `2.09 s/pat`) dominates the speed–accuracy Pareto frontier by operating natively in `96×96` pixel space without frozen VAE distortion.
- **Strong CNN Discriminator**: **GLASS** (`0.5894` Macro AUPRC, `0.8976` AUROC, `2.98 s/pat`) surpasses domain-native cDDPMs in AUROC with a lightweight WideResNet-50 backbone.
- **Best Healthy MRI Reconstruction**: **SparK-cDDPM** (`0.01763` IXI MAE / `32.34 dB` PSNR) remains #1 on pure pixel-residual localization (`0.5947`).

---

## 3. Repository Structure

```text
Benchmarking_Brain_Anomaly_Detection/
├── README.md                                  # Project overview, leaderboard & step-by-step workflow
├── AGENTS.md                                  # Auto-loaded rules pointer for AI coding agents
├── assets/
│   ├── workflow_pipeline.svg                  # Visual overview of the 5-stage benchmark pipeline
│   └── leaderboard_dumbbell_7way.svg          # 7-way Macro/Pooled AUPRC & AUROC dumbbell chart
├── rules/                                     # MANDATORY collaboration & submission rules
│   ├── COLLABORATION_AND_SUBMISSION_RULES.md  # Read before any edit, upload, or commit
│   └── README_UPDATE_TEMPLATE.md              # Standard template for adding a new method
├── results_5way/                              # Verified 5-way central evaluator CSVs & manifest
├── results_7way/                              # Verified 7-way central evaluator CSVs & manifest (latest)
├── docs/
│   └── Experiment_Log_and_Protocol.md         # Complete Slurm job ledger & protocol record
└── methods/                                   # Lightweight adaptation code & Slurm pipelines (no weights/data)
    ├── contrastive_cddpm/                     # Method B: patches, 5-fold packaging & Slurm scripts
    ├── glad_eccv2024/                         # Method D: GLAD 5-fold MRI runner & Slurm scripts
    ├── diffusionad/                           # Method E: DiffusionAD 96×96 pixel-space runner & Slurm scripts
    ├── dinomaly_cvpr2025/                     # Method F: Dinomaly DINOv2 runner, Slurm & 5-way CPU eval script
    ├── inp_former_cvpr2025/                   # Method G: INP-Former DINOv2 prototype runner & Slurm scripts
    └── glass_eccv2024/                        # Method H: GLASS WideResNet-50 runner, Slurm & 7-way CPU eval script
```

---

## 4. Step-by-Step Guide for Teammates

### Step 1 — Clone & Sync
```bash
git clone https://github.com/HongyaoYang/Benchmarking_Brain_Anomaly_Detection.git
cd Benchmarking_Brain_Anomaly_Detection
git pull --rebase origin main
```
*(If using an AI coding agent, tell it to read `rules/COLLABORATION_AND_SUBMISSION_RULES.md` first.)*

### Step 2 — Prepare Paths & Compute Environment (What Is NOT in Git)
Large files stay on your local machine or HPC storage and are excluded by `.gitignore`. Before running any script in `methods/<method>/`, update the top-of-file paths to match your environment:
1. **MRI Data**: Point to your `benchmark_data/{ixi,brats2020}` directory + fold manifest `ixi-npz-audit-and-folds.json`.
2. **Upstream Repo**: Clone the method's official repo and checkout the exact pinned commit in Section 5.
3. **Python & Compute Settings**: Point `PY=...` to your conda/venv Python. If using Slurm, update `#SBATCH --partition`, `--account`, `--qos`, and `--gres` to match your own cluster (or run the underlying `python` commands directly on any CUDA workstation).
4. **Pretrained Weights** *(only needed for D, F, G, H)*:
   - **DiffusionAD (E)**: None required (trains from scratch).
   - **Dinomaly (F) & INP-Former (G)**: `dinov2_vitb14_reg4_pretrain.pth` (330 MB).
   - **GLASS (H)**: `wide_resnet50_2-95faca4d.pth` (132 MB, torchvision standard).
   - **GLAD (D)**: `CompVis/stable-diffusion-v1-4` (`fp16`) + `dino_vitbase8_pretrain.pth`.

### Step 3 — Run Smoke Test First, Then Formal 5-Fold Training
Always run a quick smoke test (10 steps + 4 patients) before launching a full 5-fold run. **All models are GPU-agnostic** — our reference Slurm scripts were run on 1×A800 (80 GB), but they work on any CUDA GPU (e.g., 24 GB RTX 3090/4090 or 40/80 GB A100/A800) by adjusting `--batch-size` (e.g., `16` for 24 GB VRAM, `32` for 40–80 GB VRAM):

| Method | Quick Smoke Test (Any 1 GPU) | Formal 5-Fold Pipeline (Reference Slurm / CLI) |
|---|---|---|
| **B: Contrastive-cDDPM** | `bash methods/contrastive_cddpm/run_stage1_fold.sh` | `run_batch_a_f1s2_f2.sh` → `run_batch_b_f3_f4_f5_eval.sh` |
| **D: GLAD** | `python methods/glad_eccv2024/glad_mri_runner.py --mode smoke --fold 1 --output-dir ./smoke` | `run_glad_train_5fold.sh` → `run_glad_infer_and_eval3way.sh` |
| **E: DiffusionAD** | `python methods/diffusionad/diffusionad_mri_runner.py --mode smoke --fold 1 --output-dir ./smoke --batch-size 16` | `sbatch methods/diffusionad/train_f123.sbatch` → `train_f45_eval4way.sbatch` |
| **F: Dinomaly** | `python methods/dinomaly_cvpr2025/dinomaly_mri_runner.py --mode smoke --fold 1 --output-dir ./smoke` | `sbatch methods/dinomaly_cvpr2025/train_infer_eval_5fold.sbatch` |
| **G: INP-Former** | `python methods/inp_former_cvpr2025/inp_former_mri_runner.py --mode smoke --fold 1 --output-dir ./smoke` | `sbatch methods/inp_former_cvpr2025/train_infer_5fold.sbatch` |
| **H: GLASS** | `python methods/glass_eccv2024/glass_mri_runner.py --mode smoke --fold 1 --output-dir ./smoke` | `sbatch methods/glass_eccv2024/train_infer_5fold.sbatch` |

### Step 4 — Package Handoff & Run Central Paired Evaluation
Every method must produce a SHA256-verified handoff folder containing:
- `submission_manifest.json`
- `01_training_evidence/` (`training_config.json`, `training_manifest.json`, `selected_checkpoint.json`, `training_loss_steps.csv`, `training_loss_epochs.csv`)
- `02_test_predictions/{ixi_test,brats2020_test}/*.npz` (527 volumes, shape `(50, 96, 96)`, keys `patient_id`, `slice_indices`, `reconstruction`, `anomaly_map`)
- `03_inference_evidence/inference_manifest.json` and `03_inference_evidence/inference_timing.csv` *(exact singular filename)*
- `integrity/SHA256SUMS`

Then run the central evaluator (CPU-only, no GPU needed; reference Slurm script in [`methods/dinomaly_cvpr2025/eval_5way_cpu.sbatch`](methods/dinomaly_cvpr2025/eval_5way_cpu.sbatch) — adjust `--cpus-per-task` and partition to your cluster):
```bash
python <PATH_TO>/evaluate_benchmark_predictions.py \
  --benchmark-root <PATH_TO>/benchmark_data \
  --submission-root <HANDOFF_BASELINE_A> \
  --submission-root <HANDOFF_YOUR_NEW_METHOD> \
  --output-dir <EVAL_OUTPUT_DIR> \
  --bootstrap-repeats 1000 \
  --bootstrap-seed 2026 \
  --overwrite
```

### Step 5 — Push Your New Method & Results Back to GitHub
1. Put your runner & Slurm scripts in `methods/<your_method_slug>/`.
2. Put the central evaluator's 4 summary files in `results_<N>way/`.
3. Update the Leaderboard (Section 2), Provenance Table (Section 5), and `docs/Experiment_Log_and_Protocol.md` using [`rules/README_UPDATE_TEMPLATE.md`](rules/README_UPDATE_TEMPLATE.md).
4. Run the Pre-Push Checklist in [`rules/COLLABORATION_AND_SUBMISSION_RULES.md`](rules/COLLABORATION_AND_SUBMISSION_RULES.md), then commit & push with `[method]`, `[results]`, or `[docs]` prefix.

---

## 5. Pinned Upstream Repositories & References

| Method | Paper | Official Repo & Pinned Commit |
|---|---|---|
| **A: SparK-cDDPM** | SURF 2026 Baseline | Internal SURF (`cDDPM_Spark_5FoldEnsemble`) |
| **B: Contrastive-cDDPM** | Patrício et al. ([arXiv:2406.00772](https://arxiv.org/abs/2406.00772)) | `CristianoPatricio/unsupervised-contrastive-cond-diff` @ `a14f764c` |
| **D: GLAD** | Yao et al., ECCV 2024 ([arXiv:2406.07487](https://arxiv.org/abs/2406.07487)) | `hyao1/GLAD` @ `7fef283d` |
| **E: DiffusionAD** | Zhang et al., IEEE TPAMI ([arXiv:2303.08730](https://arxiv.org/abs/2303.08730)) | `HuiZhang0812/DiffusionAD` @ `8a64c035` |
| **F: Dinomaly** | Guo et al., CVPR 2025 ([arXiv:2405.14325](https://arxiv.org/abs/2405.14325)) | `guojiajeremy/Dinomaly` @ `1f252be0` |
| **G: INP-Former** | Luo et al., CVPR 2025 ([arXiv:2503.02424](https://arxiv.org/abs/2503.02424)) | `luow23/INP-Former` @ `650eb512` |
| **H: GLASS** | Chen et al., ECCV 2024 ([arXiv:2407.09359](https://arxiv.org/abs/2407.09359)) | `cqylunlun/GLASS` @ `f788d567` |
