# Benchmarking Brain Anomaly Detection

**Co-Authors:** Hongyao Yang & Qinghan Yang  
**Task:** Unsupervised Anomaly Detection (UAD) in Brain MRI (`IXI T2 → BraTS2020 T2`)

[![Study: Benchmark](https://img.shields.io/badge/Study-Benchmark-254463?style=flat-square)](#2-current-9-way-benchmark-leaderboard) [![Methods: 9](https://img.shields.io/badge/Methods-9-08776F?style=flat-square)](methods/) [![Protocol: 5 folds](https://img.shields.io/badge/Protocol-5%20folds-525968?style=flat-square)](docs/Experiment_Log_and_Protocol.md)

How well do models trained on healthy IXI scans localise tumours in BraTS 2020? We compare nine methods using the same patient splits and evaluation masks. **INP-Former** ranks first on patient-macro AUPRC (0.6954) using each method’s own anomaly map. [SparK-cDDPM](https://github.com/HongyaoYang/SparK-cDDPM) leads the smaller set of methods scored by reconstruction residuals.

[Leaderboard](#2-current-9-way-benchmark-leaderboard) · [Data](#data-sources-and-unified-preprocessing) · [Results](results/) · [Protocol](docs/Experiment_Log_and_Protocol.md)

> [!IMPORTANT]
> **Read Before Editing or Uploading (Humans & AI Agents):**  
> Before modifying any file, uploading new model code, or updating this README, you **MUST** read [`rules/COLLABORATION_AND_SUBMISSION_RULES.md`](rules/COLLABORATION_AND_SUBMISSION_RULES.md) and follow [`rules/README_UPDATE_TEMPLATE.md`](rules/README_UPDATE_TEMPLATE.md).

---

## 1. End-to-End Workflow (At a Glance)

The five stages below separate model development from held-out evaluation.

![End-to-End Leakage-Free Benchmark Pipeline](assets/workflow_pipeline.svg)

**Core Protocol Rules (Frozen):**
- **Training Data**: IXI T2 training pool (`420` healthy subjects, 5 patient-level folds, manifest SHA256 `3017f5b1...`).
- **Evaluation Data**: IXI T2 healthy holdout (`158` subjects) + BraTS2020 T2 external lesion test (`369` subjects), standardized to `(50, 96, 96)` (`z=15..64`).
- **Anti-Leakage**: Test sets are never used for training, validation, checkpoint selection, or threshold/Dice tuning.
- **Dual Scoring Tracks**:
  - **Native Track (`paper_native`)**: Each method's own anomaly map (`anomaly_map`).
  - **Residual Track (`harmonized_residual`)**: Pure pixel reconstruction residual `|x − x̂|` inside the brain mask (only applicable to pixel-reconstructing models).


### Data sources and unified preprocessing

- **IXI T2 (healthy reference scans):** [IXI — Information eXtraction from Images](https://brain-development.org/ixi-dataset/), an EPSRC-funded project (GR/S21533/02), with T2 downloads hosted by Imperial College London. Scans were acquired at Hammersmith Hospital, Guy’s Hospital and the Institute of Psychiatry in London. The source dataset is distributed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
- **BraTS 2020 T2 (glioma scans and tumour annotations):** [MICCAI BraTS 2020 — official data page](https://www.med.upenn.edu/cbica/brats2020/data.html), hosted by the Center for Biomedical Image Computing and Analytics (CBICA) at the University of Pennsylvania. The scans and annotations come from multiple contributing institutions.

**BraTS citations:** [Menze et al., 2015](https://doi.org/10.1109/TMI.2014.2377694); [Bakas et al., 2017](https://doi.org/10.1038/sdata.2017.117); [Bakas et al., 2018](https://arxiv.org/abs/1811.02629). The official data page also lists the [TCGA-GBM](https://doi.org/10.7937/K9/TCIA.2017.KLXWJJ1Q) and [TCGA-LGG](https://doi.org/10.7937/K9/TCIA.2017.GJQ7R0EF) data citations. We thank the dataset teams and contributing acquisition sites.

**Our benchmark preprocessing:** We standardised the IXI and BraTS 2020 T2 inputs into a common per-subject volume and slice representation (`(50, 96, 96)`, `z=15..64`, as above). The benchmark uses brain masks for harmonised residual scoring and BraTS tumour annotations as evaluation references. This standardisation is separate from the co-registration, resampling and skull stripping already applied by the BraTS release. Shared preprocessed inputs and frozen patient-level splits are used for comparison; methods may still apply model-specific input transforms. The BraTS cohort is a test set **for this benchmark**, not the official BraTS challenge test split. See the [experiment log and protocol](docs/Experiment_Log_and_Protocol.md) for cohort and quality-control details. Obtain the original datasets from their providers; this repository does not redistribute the input volumes.

---

## 2. Current 9-Way Benchmark Leaderboard

All results below were generated centrally by `evaluate_benchmark_predictions.py` (Slurm Job `3323780`, SHA256-verified across all 9 submissions, full tables in [`results/`](results/)).

| Rank (Native) | Method | Paradigm | Native Macro AUPRC ↑ | Native Pooled AUPRC ↑ | Native Macro AUROC ↑ | Native Pooled AUROC ↑ | Residual Macro AUPRC ↑ | IXI Healthy MAE ↓ | Infer (s/pat) ↓ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **G: INP-Former** (CVPR 2025, seed 3141) | DINOv2 + Single-Image Intrinsic Normal Prototypes (zero synthetic anomalies) | **0.6954** | **0.7049** | **0.9483** | **0.9526** | *N/A* | *N/A* | 4.13 |
| **2** | **E: DiffusionAD** (TPAMI, seed 3141) | Pixel-space 1-step DDPM + SegSubNet | 0.6823 | 0.5849 | 0.9061 | 0.9009 | 0.2351 | 0.06343 | 2.09 |
| **3** | **F: Dinomaly** (CVPR 2025, seed 3141) | DINOv2 global feature reconstruction (zero synthetic anomalies) | 0.6209 | 0.5731 | 0.9398 | 0.9387 | *N/A* | *N/A* | 4.39 |
| **4** | **A: SparK-cDDPM** (SURF Baseline, seed 2026) | Domain-native pixel-space Simplex cDDPM | 0.5947 | 0.4711 | 0.8673 | 0.8567 | **0.5947** | **0.01763** | 5.41 |
| **5** | **H: GLASS** (ECCV 2024, seed 3141) | CNN (WideResNet-50) + Gradient Ascent GAS/LAS Discriminator | 0.5894 | 0.4080 | 0.8976 | 0.8887 | *N/A* | *N/A* | 2.98 |
| **6** | **B: Contrastive-cDDPM** (arXiv:2406, seed 3141) | Domain-native contrastive Simplex cDDPM | 0.5681 | 0.4821 | 0.8589 | 0.8516 | 0.5681 | 0.02080 | 2.17 |
| **7** | **I: RD++** (CVPR 2023, seed 3141) | CNN (WideResNet-50) Reverse Distillation + Simplex Projection | 0.4182 | 0.4292 | 0.8833 | 0.8917 | *N/A* | *N/A* | **1.03** |
| **8** | **D: GLAD** (ECCV 2024, seed 3141) | Frozen SD-1.4 latent diffusion + DINO SFF | 0.3252 | 0.3199 | 0.8184 | 0.8291 | 0.0867 | 0.07093 | 71.65 |
| **9** | **J: THOR** (MICCAI 2024, seed 3141) | Unconditional medical DDPM + LPIPS implicit harmonization | 0.2904 | 0.2745 | 0.7768 | 0.7755 | 0.1622 | 0.04548 | 17.43 |
| *Ref* | *MAEDiff-FP32Context* (seed 2027) | Domain-native MAE-cDDPM | 0.5530 | 0.4879 | 0.8487 | 0.8415 | 0.5530 | 0.02075 | 108.68 |

![9-Way Brain MRI UAD Benchmark Performance](assets/leaderboard_dumbbell_9way.svg)

**Reading the comparison**

- **Detection:** INP-Former leads on native macro AUPRC, followed by DiffusionAD. Macro scores weight patients equally; pooled scores combine pixels across patients.
- **Reconstruction:** SparK-cDDPM has the lowest reported healthy IXI MAE among methods with comparable reconstructions. A missing residual score means that track does not apply, not that the method scored zero.
- **Runtime:** RD++ has the shortest recorded inference time. Hardware and implementation affect timing, so these are run-specific measurements.
- **Limits:** The rows differ in architecture, training and scoring. These comparisons alone cannot isolate the effect of a backbone or conditioning mechanism on scanner shift.

---

## 3. Repository Structure

```text
Benchmarking_Brain_Anomaly_Detection/
├── README.md                                  # Project overview, leaderboard & step-by-step workflow
├── AGENTS.md                                  # Auto-loaded rules pointer for AI coding agents
├── assets/
│   ├── workflow_pipeline.svg                  # Visual overview of the 5-stage benchmark pipeline
│   └── leaderboard_dumbbell_9way.svg          # 9-way Macro/Pooled AUPRC & AUROC dumbbell chart
├── rules/                                     # MANDATORY collaboration & submission rules
│   ├── COLLABORATION_AND_SUBMISSION_RULES.md  # Read before any edit, upload, or commit
│   └── README_UPDATE_TEMPLATE.md              # Standard template for adding a new method
├── results/                                   # Latest verified central evaluator CSVs & manifest (updated in place)
├── docs/
│   └── Experiment_Log_and_Protocol.md         # Complete Slurm job ledger & protocol record
└── methods/                                   # Lightweight adaptation code & Slurm pipelines (no weights/data)
    ├── contrastive_cddpm/                     # Method B: patches, 5-fold packaging & Slurm scripts
    ├── glad_eccv2024/                         # Method D: GLAD 5-fold MRI runner & Slurm scripts
    ├── diffusionad/                           # Method E: DiffusionAD 96×96 pixel-space runner & Slurm scripts
    ├── dinomaly_cvpr2025/                     # Method F: Dinomaly DINOv2 runner, Slurm & 5-way CPU eval script
    ├── inp_former_cvpr2025/                   # Method G: INP-Former DINOv2 prototype runner & Slurm scripts
    ├── glass_eccv2024/                        # Method H: GLASS WideResNet-50 runner, Slurm & 7-way CPU eval script
    ├── rdpp_cvpr2023/                         # Method I: RD++ WideResNet-50 reverse distillation runner & Slurm script
    └── thor_miccai2024/                       # Method J: THOR implicit-guided DDPM runner, Slurm & 9-way CPU eval script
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
4. **Pretrained Weights** *(only needed for D, F, G, H, I, J)*:
   - **DiffusionAD (E)**: None required (trains from scratch).
   - **Dinomaly (F) & INP-Former (G)**: `dinov2_vitb14_reg4_pretrain.pth` (330 MB).
   - **GLASS (H) & RD++ (I)**: `wide_resnet50_2-95faca4d.pth` (132 MB, torchvision standard).
   - **THOR (J)**: `squeezenet1_1-b8a52dc0.pth` (4.7 MB, torchvision standard for LPIPS perceptual guidance).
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
| **I: RD++** | `python methods/rdpp_cvpr2023/rdpp_mri_runner.py --run_dir ./smoke --folds 1 --max_steps 10 --val_every 5 --smoke` | `sbatch methods/rdpp_cvpr2023/train_infer_5fold.sbatch` |
| **J: THOR** | `python methods/thor_miccai2024/thor_mri_runner.py --run_dir ./smoke --folds 1 --max_steps 10 --val_every 5 --smoke` | `sbatch methods/thor_miccai2024/train_infer_5fold.sbatch` |

### Step 4 — Package Handoff & Run Central Paired Evaluation
Every method must produce a SHA256-verified handoff folder containing:
- `submission_manifest.json`
- `01_training_evidence/` (`training_config.json`, `training_manifest.json`, `selected_checkpoint.json`, `training_loss_steps.csv`, `training_loss_epochs.csv`)
- `02_test_predictions/{ixi_test,brats2020_test}/*.npz` (527 volumes, shape `(50, 96, 96)`, keys `patient_id`, `slice_indices`, `reconstruction`, `anomaly_map`)
- `03_inference_evidence/inference_manifest.json` and `03_inference_evidence/inference_timing.csv` *(exact singular filename)*
- `integrity/SHA256SUMS`

Then run the central evaluator (CPU-only, no GPU needed; reference Slurm script in [`methods/thor_miccai2024/eval_9way_cpu.sbatch`](methods/thor_miccai2024/eval_9way_cpu.sbatch) — adjust `--cpus-per-task` and partition to your cluster):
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
2. Update the central evaluator's 4 summary files in place inside `results/` (do not create new `results_<N>way/` folders; Git history preserves earlier snapshots).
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
| **I: RD++** | Tien et al., CVPR 2023 ([arXiv:2303.14535](https://arxiv.org/abs/2303.14535)) | `tientrandinh/Revisiting-Reverse-Distillation` @ `7f2ceb7c` |
| **J: THOR** | Bercea et al., MICCAI 2024 ([arXiv:2403.08464](https://arxiv.org/abs/2403.08464)) | `ci-ber/THOR_DDPM` @ `bf807c00` |
