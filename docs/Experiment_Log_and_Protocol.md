# Experiment Log & Frozen Protocol: 7-Way Brain MRI UAD Benchmark

- **Last Updated**: 2026-12-07
- **HPC Boundary**: `/gpfs/work/bio/hongyaoyang23/SURF` (`xpszlogin1`, user `hongyaoyang23`)
- **Isolated Code Copy**: `/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/contrastive-cond-diff-isolated` (original `Models/contrastive-cDDPM` preserved untouched)
- **Pinned Upstream Commit**: `a14f764c7d63698ff3f1d0785f09ee1921ea366d` ([CristianoPatricio/unsupervised-contrastive-cond-diff](https://github.com/CristianoPatricio/unsupervised-contrastive-cond-diff/tree/a14f764c7d63698ff3f1d0785f09ee1921ea366d))
- **Isolated Python Environment**: `/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/contrastive-cddpm/bin/python` (Python 3.9, PyTorch 1.10.0)

---

## 1. Frozen Data & Split Provenance

| Cohort | Path (Read-Only on HPC) | Patients | Shape / Slices | QC Summary |
|---|---|---:|---|---|
| IXI T2 Train Pool | `/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/ixi/train` | 420 | `(50, 96, 96)`, `z=15..64` | 0 duplicates, 0 overlap with test; 5 patient-level folds (336 train / 84 val per fold) |
| IXI T2 Healthy Holdout | `/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/ixi/test` | 158 | `(50, 96, 96)`, `z=15..64` | Strictly excluded from training, validation, and checkpoint selection |
| BraTS2020 T2 Test | `/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/brats2020/test` | 369 | `(50, 96, 96)`, `z=15..64` | 0 shape errors, 0 zero-tumor cases; 26,342 / 4,847,877 (0.543%) tumor voxels outside HD-BET brain mask across 108/369 patients (max outlier: `BraTS20_Training_175`, 54.63%) |

- **Fold Manifest**: `/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/contrastive-cond-diff/reproduction/ixi-npz-audit-and-folds.json`
- **Fold Manifest SHA256**: `3017f5b180cac6afe0fb354f6e6c5c4db58edb39a5994b8211270bdc7cfb84ed`
- **BraTS2020 QC Artifact**: `/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/runs/protocol-freeze/brats2020_mask_qc.json`

---

## 2. Code-to-Paper Audit & Isolated Patches

1. **Symlink Isolation**: `/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/contrastive-cond-diff` was verified to be a symlink to `../Models/contrastive-cDDPM`. A true isolated directory `contrastive-cond-diff-isolated` was created via `rsync` (excluding `reproduction/runs`).
2. **Contrastive Loss (`EpsInfoNCE`)**: Supplied by `src/models/modules/contrastive/losses.py` following Eq. (7) of Patrício et al. (arXiv:2406.00772v3) and `EIDOSLAB/unbiased-contrastive-learning`. Verified on RTX 3090 (Job `3239735`): `loss_recon = 0.0490`, `EpsInfoNCE = 2.5087`, `total_loss = 2.5577`, and `EpsInfoNCE`-only encoder gradient norm = `13.8117` across 47 parameter tensors.
3. **View Construction**: In pinned commit `a14f764` (`src/models/modules/spark/Spark_2D.py` L246–273), `end2end` contrasts unmasked `orig` vs. 65% SparK-masked features; `augmented` (`RandomErasingBrain`) is not consumed. Reported explicitly as **official-code-faithful adaptation**.
4. **Diffusion Objective & Inference**: Official code defaults to `objective=pred_x0`, `loss=l1`, `noisetype=simplex`, `noise_ensemble=True` (`step_ensemble=[250, 500, 750]`), and internal `normalize_to_neg_one_to_one` (`2*image - 1`) — matching Baseline A's inference protocol.
5. **Isolated Patches**:
   - `src/train.py`: Conditionally pass `fold=fold` via `inspect.signature` so both `Spark_2D` (no `fold` arg) and `DDPM_2D` (requires `fold` for `get_checkpoint_encoder`) instantiate cleanly.
   - `src/datamodules/ixinpz.py`: Added in-RAM patient cache (`~620 MB` for 336 patients, `num_workers=0`) to avoid 400k GPFS `.npz` opens across 1200 epochs without altering data values or sampling.
   - `pc_environment.env`: Pointed `DATA_DIR`/`LOG_DIR` strictly into `cddpm-repro/`.

---

## 3. Slurm Execution Ledger

| Job ID | Name | Partition / Account / QOS | Purpose | Status | Elapsed | Key Artifact / Outcome |
|---|---|---|---|---|---:|---|
| `3203050` | `python` | `gpudebug` / `zhenwei01_bio214` | Stage-1 1-epoch smoke (pre-handoff) | `COMPLETED (0:0)` | `00:00:31` | `last_fold-1.ckpt` (436 MB), `val/Loss_comb=3.9417` |
| `3239735` | `cddpm_stage2_verify` | `gpudebug` / `zhenwei01_bio214` | Stage-1 grad probe + Stage-2 ckpt load (318/320 keys) + 2-step train + 4-patient inference schema check | `COMPLETED (0:0)` | `00:00:27` | `runs/stage2-verify-smoke/stage2_verify_report.json` (ALL PASS, determinism diff `0.0`) |
| `3239783` | `ccddpm_s1_f1` | `gpua800` / `zhenwei01_bio214` / `1a800` | Formal Fold 1 Stage-1 Encoder (1200 epochs) | `COMPLETED (0:0)` | `00:45:42` | `train=-0.4897`, `val=-0.4887`, `epoch-1103...ckpt` (436 MB) |
| `3239784` | `ccddpm_s2_f1` | `gpua800` / `zhenwei01_bio214` / `1a800` | Formal Fold 1 Stage-2 (pre-fix `utils.py` `IndexError`) | `FAILED (1:0)` | `00:00:28` | Fixed in isolated `src/utils/utils.py`; resubmitted as `3248322` |
| `3248322`–`3248331` | `ccddpm_*` | `gpua800` + `gpu3090` | Replaced by consolidated A800 batch jobs to free `shuihuawang_fyp` (`1gpu`) for FYP | `CANCELLED` | — | Consolidated into `3248370` → `3248371` |
| `3248370` | `ccddpm_f1_f2` | `gpua800` / `zhenwei01_bio214` / `1a800` | Resumable Batch A: Fold 1 S2 → Fold 2 S1 & S2 | `COMPLETED (0:0)` | `04:00:44` | All Fold 1–2 S1 & S2 ckpts (`best` + `last`) |
| `3248371` | `ccddpm_f345_ev` | `gpua800` / `zhenwei01_bio214` / `1a800` | Resumable Batch B: Folds 3–5 S1 & S2 + 527-patient 5-fold ensemble inference | `FAILED (1:0)` at final log line | `07:45:25` | All Fold 3–5 ckpts + all 527 `.npz` predictions completed cleanly; fixed quote & finalized 539-file `SHA256SUMS` |
| `3250748` | `ccddpm_eval_cpu` | `cpudebug` / `zhenwei01_bio214` / `cpudebug` | Central paired evaluator (`evaluate_benchmark_predictions.py`) on A vs B (1000-repeat bootstrap) | `COMPLETED (0:0)` | `00:09:32` | `paired_evaluation_A_vs_B/` (539-file SHA256 PASS) |

---

## 4. Final Verified Benchmark Comparison (Job `3250748`)

| Method | Seed | Macro Pixel AUPRC (Primary, 95% CI) | Pooled Pixel AUPRC | Macro Pixel AUROC (95% CI) | Pooled Pixel AUROC | IXI Healthy MAE (PSNR) | Inference (s/pat) | Evidence Source |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A: SparK-cDDPM (SURF 5-Fold Baseline)** | 2026 | **0.5947** `[0.5735, 0.6160]` | 0.4711 | **0.8673** `[0.8606, 0.8747]` | **0.8567** | **0.01763** (`32.34 dB`) | 5.41 | `results_contrastive_cddpm_v1/data/performance_matrix.csv` |
| **B: Contrastive-cDDPM (Official-Code 5-Fold)** | 3141 | 0.5681 `[0.5457, 0.5902]` | **0.4821** | 0.8589 `[0.8518, 0.8666]` | 0.8516 | 0.02080 (`30.87 dB`) | **2.17** (A800) | `results_contrastive_cddpm_v1/data/performance_matrix.csv` |
| **Paired Diff ($\Delta = \text{B} - \text{A}$, 1000-repeat Bootstrap)** | — | **−0.0266** `[−0.0308, −0.0221]`, $p<0.001$ (B wins 90/369) | **+0.0110** | **−0.0084** `[−0.0105, −0.0064]` | −0.0051 | **+0.00317** `[+0.00311, +0.00324]` | — | `paired_primary_comparisons.csv` & `paired_bootstrap_summary.json` |
| *External Ref: MAEDiff-FP32Context (Teammate)* | 2027 | 0.5530 | 0.4879 | 0.8487 | 0.8415 | 0.02075 | 108.68 | `evaluation_results/phase1-cddpm-spark-maediff-fp32context-seed-2027/` |

- **Generated Figures & Script (v1, A vs. B)**: `results_contrastive_cddpm_v1/plot_paper_figures.py` → `figures/fig1_training_convergence.{png,pdf}`, `fig2_pooled_pr_roc.{png,pdf}`, `fig3_paired_patient_analysis.{png,pdf}`, `fig4_qualitative_mri.{png,pdf}`.

---

## 5. Method D: GLAD (ECCV 2024) Cross-Domain 5-Fold Adaptation

- **Isolated Code Copy**: `/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/GLAD`
- **Pinned Upstream Commit**: `7fef283d09921bb194657b20669607d41c0b0a51` ([hyao1/GLAD](https://github.com/hyao1/GLAD/tree/7fef283d09921bb194657b20669607d41c0b0a51))
- **Isolated Python Environment**: `/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/glad/bin/python` (Python 3.10, `torch 2.0.1+cu118`, `diffusers 0.20.2`, `transformers 4.31.0`, `accelerate 0.21.0`, `kornia 0.6.12`, `timm 0.9.7`)
- **Staged Pretrained Weights (Offline on HPC)**: `dino_vitbase8_pretrain.pth` (327 MB) + `CompVis/stable-diffusion-v1-4` `fp16` (`vae` 160M, `text_encoder` 235M, `unet` 1.7G)
- **Runner Script**: `/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/scripts/glad_mri_runner.py`
  - **Training**: Brain-masked Perlin anomaly synthesis, SD-1.4 UNet `predict_eps` fine-tuning at `res=256`, 4,000 steps/fold, `batch_size=16`, `lr=5e-6`, frozen SD-1.4 VAE & CLIP text encoder.
  - **Inference**: Adaptive-step DDIM reconstruction (ADP) + frozen DINO ViT-Base/8 spatial-adaptive feature fusion (SFF), outputting both `reconstruction` in `[0, 1]` (harmonized residual track) and paper-native DINO+pixel `anomaly_map` (native track).
  - **Patch**: Passed `feature_extractor=None` to `StableDiffusionPipeline.from_pretrained` (fixing missing `preprocessor_config.json` in `3257981`).

### 5.1 GLAD Slurm Execution Ledger

| Job ID | Name | Partition / Account / QOS | Purpose | Status | Elapsed | Key Artifact / Outcome |
|---|---|---|---|---|---:|---|
| `3257981` | `glad_smoke` | `gpudebug` / `zhenwei01_bio214` | Initial GLAD smoke test | `FAILED (1:0)` | `00:00:18` | Missing `preprocessor_config.json`; fixed via `feature_extractor=None` |
| `3258016` | `glad_smoke` | `gpudebug` / `zhenwei01_bio214` | End-to-end GLAD smoke + NPZ schema verify | `COMPLETED (0:0)` | `00:02:07` | `SMOKE_NPZ_SCHEMA_ALL_PASS` |
| `3258022` | `glad_train_5f` | `gpua800` / `zhenwei01_bio214` / `1a800` | Formal 5-fold GLAD SD-1.4 UNet training (4000 steps/fold, seed 3141) | `COMPLETED (0:0)` | `02:06:38` | `unet_step4000_fold-{1..5}.pt` (3.3 GB/fold), final MSE `0.0727` |
| `3258023` | `glad_inf_eval` | `gpua800` / `zhenwei01_bio214` / `1a800` | 527-patient 5-fold ensemble inference + 539-file SHA256 handoff + 3-way central paired evaluation (A vs B vs GLAD) | `COMPLETED (0:0)` | `10:41:59` | `paired_evaluation_3way_A_B_GLAD/` (539-file SHA256 PASS, peak VRAM `8.91 GB`, `71.65 s/pat`) |

### 5.2 Final Verified 3-Way Benchmark Matrix (Job `3258023`)

| Rank | Method | Residual Macro AUPRC (Primary, 95% CI) | Residual Pooled AUPRC | Residual Macro AUROC | Native Macro AUPRC (95% CI) | Native Macro AUROC (95% CI) | IXI Healthy MAE ↓ (PSNR ↑) | Inference (s/pat) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **A: SparK-cDDPM** (seed 2026) | **0.5947** `[0.5735, 0.6160]` | 0.4711 | **0.8673** | 0.5947 | 0.8673 | **0.01763** (`32.34 dB`) | 5.41 |
| **2** | **B: Contrastive-cDDPM** (seed 3141) | 0.5681 `[0.5457, 0.5902]` | **0.4821** | 0.8589 | 0.5681 | 0.8589 | 0.02080 (`30.87 dB`) | **2.17** |
| **3** | **D: GLAD (ECCV 2024)** (seed 3141) | 0.0867 `[0.0820, 0.0914]` | 0.0830 | 0.5700 | **0.3252** `[0.3082, 0.3430]` | **0.8184** `[0.8068, 0.8292]` | 0.07093 (`19.84 dB`) | 71.65 |
| *Ref* | *MAEDiff-FP32Context* (teammate, seed 2027) | 0.5530 | 0.4879 | 0.8487 | 0.5530 | 0.8487 | 0.02075 | 108.68 |

- **3-Way Paired Differences (1,000-repeat patient bootstrap, $n=369$ BraTS2020)**:
  - `B − A (Residual)`: `-0.0266` (`95% CI [-0.0304, -0.0225]`, $p<0.001$; B wins `90/369`)
  - `D − A (Residual)`: `-0.5080` (`95% CI [-0.5276, -0.4895]`, $p<0.001$; D wins `0/369`)
  - `D(Native) − A`: `-0.2695` (`95% CI [-0.2882, -0.2494]`, $p<0.001$; D wins `19/369`)
  - `B − D (Residual)`: `+0.4814` (`95% CI [+0.4599, +0.5012]`, $p<0.001$)
- **Generated Figures & Script (v2, 3-Way A vs. B vs. GLAD)**: `results_3way_A_B_GLAD/plot_paper_figures_v2.py` → `figures/fig1_training_convergence_3way.{png,pdf}`, `fig2_pooled_pr_roc_3way.{png,pdf}`, `fig3_3way_patient_benchmark.{png,pdf}`, `fig4_qualitative_mri_3way.{png,pdf}`.

---

## 6. Method E: DiffusionAD (IEEE TPAMI) Pixel-Space 5-Fold Adaptation

- **Isolated Code Copy**: `/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/diffusionad/DiffusionAD`
- **Pinned Upstream Commit**: `8a64c035bdbce4c438594b30c6a3dea74fea1af6` ([HuiZhang0812/DiffusionAD](https://github.com/HuiZhang0812/DiffusionAD))
- **Runner Script**: `/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/diffusionad/scripts/diffusionad_mri_runner.py`
  - Native `96×96` 1-channel grayscale pixel space (`UNetModel` `channel_mults=(1,2,3,4)`, `attention_resolutions="24,12"` + `SegmentationSubNetwork` `in_channels=2`, `base_channels=64`).
  - Brain-masked Perlin intensity anomaly synthesis (`p=0.5`), official norm-guided one-step denoising (`eval_normal_t=200`, `eval_noisier_t=400`, `condition_w=1.0`), `12,000 steps/fold × batch_size=32` (`seed=3141`).
- **Slurm Execution Ledger**:
  - `3281501` (`diffad_smoke`, `gpudebug`, `COMPLETED 0:0`, `00:00:26`): `DIFFUSIONAD_SMOKE_NPZ_SCHEMA_ALL_PASS`.
  - `3281524` (`diffad_f123`, `gpua800`, `COMPLETED 0:0`, `06:56:26`): Folds 1–3 trained (`~2h 18m/fold`, peak VRAM `35.6 GB`).
  - `3281525` (`diffad_f45_ev`, `gpua800`, `05:07:23`): Folds 4–5 trained + all 527 patients inferred (`2.09 s/pat`, `5.64 GB` VRAM); fixed 2 inference metadata filenames (`inference_timing.csv`, `inference_manifest.json`) & re-hashed 541 files.

---

## 7. Method F: Dinomaly (CVPR 2025) & Final 5-Way Central Paired Evaluation

- **Isolated Code Copy**: `/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/dinomaly/Dinomaly`
- **Pinned Upstream Commit**: `1f252be03a918789b19848f0ca37166e7c28dada` ([guojiajeremy/Dinomaly](https://github.com/guojiajeremy/Dinomaly))
- **Staged Pretrained Weights (Offline on HPC)**: `dinov2_vitb14_reg4_pretrain.pth` (330 MB)
- **Runner Script**: `/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/dinomaly/scripts/dinomaly_mri_runner.py`
  - Frozen DINOv2 ViT-B/14-reg encoder + `bMlp` noisy bottleneck (`drop=0.2`) + 8-layer `LinearAttention2` decoder, `image_size=392`, `5,000 steps/fold × batch_size=16`, `StableAdamW (lr=2e-3)`, `global_cosine_hm_percent`, pure healthy IXI slices (zero synthetic anomalies), evaluated strictly on `paper_native` track.
- **Slurm Execution Ledger**:
  - `3282376` (`dino_smoke`, `gpudebug`, `00:00:37`): end-to-end train + infer passed (`peak VRAM 9.18 GB`, `DINOMALY_SMOKE_NPZ_SCHEMA_ALL_PASS`).
  - `3282399` (`dino_5f_ev`, `gpua800`, `04:16:44`): All 5 folds trained + all 527 patients inferred (`4.39 s/pat`, `5.37 GB` VRAM); fixed 2 inference metadata filenames & re-hashed 541 files.
  - `3299242` (`eval_5way_cpu`, `cpudebug`, `COMPLETED 0:0`, `00:23:04`): **5-Way Central Paired Evaluation (A vs B vs GLAD vs DiffusionAD vs Dinomaly)**, all 5 handoffs SHA256 PASS.

### 7.1 Final Verified 5-Way Benchmark Matrix (Job `3299242`)

| Rank (Native) | Method | Native Macro AUPRC ↑ | Native Pooled AUPRC ↑ | Native Macro AUROC ↑ | Residual Macro AUPRC ↑ | IXI Healthy MAE ↓ | Infer (s/pat) ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|
| **1** | **E: DiffusionAD** (seed 3141) | **0.6823** | **0.5849** | 0.9061 | 0.2351 | 0.06343 | **2.09** |
| **2** | **F: Dinomaly** (CVPR 2025, seed 3141) | **0.6209** | 0.5731 | **0.9398** | *N/A* | *N/A* | 4.39 |
| **3** | **A: SparK-cDDPM** (seed 2026) | 0.5947 | 0.4711 | 0.8673 | **0.5947** | **0.01763** | 5.41 |
| **4** | **B: Contrastive-cDDPM** (seed 3141) | 0.5681 | 0.4821 | 0.8589 | 0.5681 | 0.02080 | 2.17 |
| **5** | **D: GLAD** (ECCV 2024, seed 3141) | 0.3252 | 0.3199 | 0.8184 | 0.0867 | 0.07093 | 71.65 |
| *Ref* | *MAEDiff-FP32Context* (teammate, seed 2027) | 0.5530 | 0.4879 | 0.8487 | 0.5530 | 0.02075 | 108.68 |

---

## 8. Method G: INP-Former (CVPR 2025) & Method H: GLASS (ECCV 2024) — 7-Way Benchmark

### 8.1 Method G: INP-Former (CVPR 2025)
- **Author / Owner**: Hongyao Yang
- **Pinned Upstream Commit**: `650eb5125edab87a692067585836794aebbefb83` ([luow23/INP-Former](https://github.com/luow23/INP-Former))
- **Key Adaptation Notes**: Frozen DINOv2 ViT-B/14-reg (`392×392`), `INP_num=6` single-image Intrinsic Normal Prototypes (`Aggregation_Block` + 8× `Prototype_Block`), `global_cosine_hm_adaptive(y=3) + 0.2 * g_loss`, `5,000 steps/fold × bs=16`, `StableAdamW (lr=1e-3)`, pure healthy IXI slices (zero synthetic anomalies), `paper_native` track.
- **Execution Ledger**:
  - `3299853` (`inp_smoke`, `gpudebug`, `COMPLETED 0:0`, `00:00:22`): `INP_FORMER_SMOKE_NPZ_SCHEMA_ALL_PASS` (`peak VRAM 7.86 GB`).
  - `3299886` (`inp_5f_inf`, `gpua800`, `COMPLETED 0:0`, `03:45:56`): All 5 folds trained + 527 patients inferred (`4.13 s/pat`).

### 8.2 Method H: GLASS (ECCV 2024)
- **Author / Owner**: Hongyao Yang
- **Pinned Upstream Commit**: `f788d567db552820d744ca2d93e989265aad8c45` ([cqylunlun/GLASS](https://github.com/cqylunlun/GLASS))
- **Key Adaptation Notes**: Frozen `WideResNet-50` (`layer2`, `layer3`, `288×288`), `pre_proj=1`, `dsc_layers=2`, `dsc_hidden=1024`, GAS (`mining=20`, `noise=0.015`, `radius=0.75`) + brain-masked Perlin LAS, `3,000 steps/fold × bs=8`, `paper_native` track.
- **Execution Ledger**:
  - `3299904` (`glass_smoke`, `gpudebug`, `COMPLETED 0:0`, `00:00:32`): `GLASS_SMOKE_NPZ_SCHEMA_ALL_PASS` (`peak VRAM 2.22 GB`).
  - `3299912` (`glass_5f_inf`, `gpua800`, `COMPLETED 0:0`, `02:28:04`): All 5 folds trained + 527 patients inferred (`2.98 s/pat`).

### 8.3 Final Verified 7-Way Central Paired Evaluation (Job `3299913`, `cpudebug`, `00:30:22`, ALL 7 SHA256 PASS)

| Rank (Native) | Method | Native Macro AUPRC ↑ | Native Pooled AUPRC ↑ | Native Macro AUROC ↑ | Native Pooled AUROC ↑ | Residual Macro AUPRC ↑ | IXI MAE ↓ | Infer (s/pat) ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **G: INP-Former** (CVPR 2025, seed 3141) | **0.6954** | **0.7049** | **0.9483** | **0.9526** | *N/A* | *N/A* | 4.13 |
| **2** | **E: DiffusionAD** (TPAMI, seed 3141) | 0.6823 | 0.5849 | 0.9061 | 0.9009 | 0.2351 | 0.06343 | **2.09** |
| **3** | **F: Dinomaly** (CVPR 2025, seed 3141) | 0.6209 | 0.5731 | 0.9398 | 0.9387 | *N/A* | *N/A* | 4.39 |
| **4** | **A: SparK-cDDPM** (SURF Baseline, seed 2026) | 0.5947 | 0.4711 | 0.8673 | 0.8567 | **0.5947** | **0.01763** | 5.41 |
| **5** | **H: GLASS** (ECCV 2024, seed 3141) | 0.5894 | 0.4080 | 0.8976 | 0.8887 | *N/A* | *N/A* | 2.98 |
| **6** | **B: Contrastive-cDDPM** (arXiv:2406, seed 3141) | 0.5681 | 0.4821 | 0.8589 | 0.8516 | 0.5681 | 0.02080 | 2.17 |
| **7** | **D: GLAD** (ECCV 2024, seed 3141) | 0.3252 | 0.3199 | 0.8184 | 0.8291 | 0.0867 | 0.07093 | 71.65 |

- **Generated Figures & Script (v3, 7-Way)**: `results_7way/plot_paper_figures_7way.py` → `figures/fig1_7way_pooled_pr_roc.{png,pdf}`, `fig2_7way_patient_benchmark.{png,pdf}`, `fig3_paired_bootstrap_vs_spark.{png,pdf}`, `fig4_qualitative_mri_7way.{png,pdf}`.


---

## 9-Way Expansion: Method I (RD++, CVPR 2023) & Method J (THOR, MICCAI 2024) — 2026-12-07 to 2026-12-11

- **Method I — RD++ (CVPR 2023)**: `tientrandinh/Revisiting-Reverse-Distillation` @ `7f2ceb7c87e602617b8600e1a498f7ef7f5247d6`
  - Smoke (`gpudebug`): Slurm `3306061` (`RDPP_SMOKE_NPZ_SCHEMA_ALL_PASS`).
  - Formal 5-fold (`gpua800`, `1a800`): Slurm `3306099` (`COMPLETED 0:0`, `04:58:01`, `5,000 steps/fold × bs=16 × accum=2`, `wide_resnet50_2`, `256×256`, `paper_native` track).
  - Verified 9-Way Results (`3323780`): Native Macro AUPRC **`0.4182`** `[0.3964, 0.4401]`, Pooled AUPRC **`0.4292`**, Macro AUROC **`0.8833`**, Pooled AUROC **`0.8917`**, **`1.03 s/pat`** (fastest across all 9 methods).
- **Method J — THOR (MICCAI 2024)**: `ci-ber/THOR_DDPM` @ `bf807c000ae41ee3a91cdb45d2b0264f5b2e213f`
  - Smoke (`gpudebug`): Slurm `3306067` (350-step DDPM) & `3306076` (100-step DDIM, `t_harmonization=[300, 150, 50]`, `THOR_SMOKE_NPZ_SCHEMA_ALL_PASS`).
  - Formal 5-fold (`gpua800`, `1a800`): Slurm `3306100` (`COMPLETED 0:0`, `05:43:16`, `15,000 steps/fold × bs=32`, native `96×96`, dual-track output: `reconstruction` + THOR harmonic-mean LPIPS-residual `anomaly_map`).
  - Verified 9-Way Results (`3323780`): Native Macro AUPRC **`0.2904`** `[0.2726, 0.3086]`, Pooled AUPRC **`0.2745`**, Macro AUROC **`0.7768`**, Residual Macro AUPRC **`0.1622`**, IXI Healthy MAE **`0.04548`** (`22.97 dB`), `17.43 s/pat`.
- **9-Way Central Paired Evaluation (`cpudebug`, `4 CPU`, `24G`)**: Slurm `3323780` (`COMPLETED 0:0`, `00:36:59`, all 9 handoffs SHA256-verified; summary tables updated in place in `results/`).
