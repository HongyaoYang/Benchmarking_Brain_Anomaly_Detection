#!/usr/bin/env python3
"""5-fold ensemble inference and SURF-evaluator-compliant handoff packager
for Contrastive_cDDPM_OfficialCode_5FoldEnsemble (seed 3141).
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir

ISO = Path("/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/contrastive-cond-diff-isolated")
BENCH_ROOT = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data")
sys.path.insert(0, str(ISO))
os.chdir(ISO)

from src.models.DDPM_2D import DDPM_2D
from src.utils.generate_noise import gen_noise


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def find_fold_checkpoint(fold_dir: Path, which: str = "best") -> Path:
    ckpt_dir = fold_dir / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints in {ckpt_dir}")
    if which == "last":
        matches = [c for c in ckpts if "last" in c.name]
    else:
        matches = [c for c in ckpts if "last" not in c.name]
    if not matches:
        matches = ckpts
    return matches[0]


def load_ddpm_fold(ckpt_path: Path, fold_idx: int, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    hparams = ckpt.get("hyper_parameters", {})
    cfg = hparams["cfg"]
    # Disable re-loading stage-1 encoder from disk since state_dict already has fine-tuned weights
    cfg.pretrained_encoder = False
    model = DDPM_2D(cfg, prefix=f"{fold_idx+1}/", fold=fold_idx)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    if missing or unexpected:
        print(f"[WARN] fold {fold_idx+1} load_state_dict missing={len(missing)} unexpected={len(unexpected)}")
    model = model.to(device).eval()
    return model, cfg


def aggregate_training_losses(runs_root: Path, out_dir: Path):
    """Aggregate per-epoch loss CSVs across folds into evaluator-required CSVs."""
    epoch_rows = {}
    for fold_num in range(1, 6):
        csv_candidates = list((runs_root / "stage2_cddpm" / f"fold_{fold_num}").glob("csv/**/metrics.csv"))
        if not csv_candidates:
            csv_candidates = list((runs_root / "stage2_cddpm" / f"fold_{fold_num}").glob("csv/metrics.csv"))
        if not csv_candidates:
            continue
        with csv_candidates[0].open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ep_raw = row.get("epoch", "")
                if ep_raw == "":
                    continue
                ep = int(float(ep_raw))
                step = int(float(row.get("step", ep)))
                t_key = f"{fold_num}/train/Loss"
                v_key = f"{fold_num}/val/Loss_comb"
                entry = epoch_rows.setdefault(ep, {"steps": [], "train": [], "val": []})
                entry["steps"].append(step)
                if row.get(t_key, "") != "":
                    entry["train"].append(float(row[t_key]))
                if row.get(v_key, "") != "":
                    entry["val"].append(float(row[v_key]))

    sorted_eps = sorted(epoch_rows.keys())
    ep_out = []
    step_out = []
    for ep in sorted_eps:
        e = epoch_rows[ep]
        tr = e["train"]
        va = e["val"]
        gstep = max(e["steps"]) if e["steps"] else ep
        tr_mean = float(np.mean(tr)) if tr else ""
        tr_std = float(np.std(tr)) if len(tr) > 1 else ""
        va_mean = float(np.mean(va)) if va else ""
        va_std = float(np.std(va)) if len(va) > 1 else ""
        ep_out.append({
            "epoch": ep,
            "global_step": gstep,
            "total_loss": tr_mean,
            "train_loss_mean": tr_mean,
            "train_loss_std": tr_std,
            "val_loss_mean": va_mean,
            "val_loss_std": va_std,
            "n_folds": max(len(tr), len(va)),
        })
        step_out.append({
            "step": gstep,
            "epoch": ep,
            "loss": tr_mean,
        })

    with (out_dir / "training_loss_epochs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["epoch", "global_step", "total_loss", "train_loss_mean", "train_loss_std", "val_loss_mean", "val_loss_std", "n_folds"])
        w.writeheader()
        w.writerows(ep_out)

    with (out_dir / "training_loss_steps.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["step", "epoch", "loss"])
        w.writeheader()
        w.writerows(step_out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--handoff-dir", type=Path, required=True)
    parser.add_argument("--method-name", type=str, default="Contrastive_cDDPM_OfficialCode_5FoldEnsemble")
    parser.add_argument("--seed", type=int, default=3141)
    parser.add_argument("--ckpt-which", choices=["best", "last"], default="best")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started_utc = datetime.now(timezone.utc).isoformat()

    # Prepare handoff directory layout
    hdir = args.handoff_dir
    for sub in [
        "01_training_evidence",
        "02_test_predictions/ixi_test",
        "02_test_predictions/brats2020_test",
        "03_inference_evidence",
        "integrity",
    ]:
        (hdir / sub).mkdir(parents=True, exist_ok=True)

    # Load all 5 fold models
    fold_models = []
    fold_ckpts_meta = []
    for fold_idx in range(5):
        fold_num = fold_idx + 1
        ckpt_path = find_fold_checkpoint(args.runs_root / "stage2_cddpm" / f"fold_{fold_num}", args.ckpt_which)
        model, cfg = load_ddpm_fold(ckpt_path, fold_idx, device)
        fold_models.append((model, cfg))
        fold_ckpts_meta.append({
            "fold": fold_num,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_filename": ckpt_path.name,
            "checkpoint_sha256": sha256_file(ckpt_path),
        })

    # Run 5-fold ensemble inference on IXI test (158) + BraTS2020 test (369)
    timing_rows = []
    counts = {}
    for split_name, subdir in [("ixi_test", BENCH_ROOT / "ixi" / "test"), ("brats2020_test", BENCH_ROOT / "brats2020" / "test")]:
        files = sorted(subdir.glob("*.npz"))
        counts[split_name] = len(files)
        for fpath in files:
            with np.load(fpath, allow_pickle=False) as arc:
                img = np.asarray(arc["image"], dtype=np.float32)
                mask = np.asarray(arc["brain_mask"], dtype=np.float32)
                pid = str(np.asarray(arc["patient_id"]).squeeze().item())
                sidx = np.asarray(arc["slice_indices"], dtype=np.int16)

            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.time()
            x = torch.from_numpy(img).unsqueeze(1).to(device)
            ens_sum = np.zeros_like(img, dtype=np.float64)

            for fold_idx, (model, cfg) in enumerate(fold_models):
                set_seed(args.seed + fold_idx)
                with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
                    feats = model(x)
                    timesteps = list(cfg.get("step_ensemble", [250, 500, 750]))
                    reco_sum = torch.zeros_like(x, dtype=torch.float32)
                    for t in timesteps:
                        noise = gen_noise(cfg, x.shape).to(device)
                        _, reco_t = model.diffusion(x, cond=feats, t=t - 1, noise=noise)
                        reco_sum += reco_t.float()
                    reco_fold = (reco_sum / len(timesteps)).squeeze(1).cpu().numpy()
                ens_sum += reco_fold

            reco_ens = np.clip((ens_sum / len(fold_models)), 0.0, 1.0).astype(np.float32)
            anom_map = (np.abs(img - reco_ens) * mask).astype(np.float32)
            elapsed = time.time() - t0
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

            np.savez_compressed(
                hdir / "02_test_predictions" / split_name / f"{pid}.npz",
                patient_id=np.array(pid),
                slice_indices=sidx.astype(np.int16),
                reconstruction=reco_ens,
                anomaly_map=anom_map,
            )
            timing_rows.append({
                "dataset": split_name,
                "patient_id": pid,
                "wall_time_seconds": f"{elapsed:.6f}",
                "peak_gpu_memory_mb": f"{peak_mb:.2f}",
            })

    finished_utc = datetime.now(timezone.utc).isoformat()

    # Write 03_inference_evidence
    with (hdir / "03_inference_evidence/inference_timing.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "patient_id", "wall_time_seconds", "peak_gpu_memory_mb"])
        w.writeheader()
        w.writerows(timing_rows)

    inf_manifest = {
        "method_name": args.method_name,
        "seed": args.seed,
        "checkpoint_type": "five_fold_ensemble",
        "fold_checkpoints": fold_ckpts_meta,
        "selection_rule": f"Per-fold Stage-2 {args.ckpt_which} checkpoint selected strictly on IXI fold validation (84 patients); no test data used.",
        "code_repository": str(ISO),
        "git_commit": "a14f764c7d63698ff3f1d0785f09ee1921ea366d",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "started_at_utc": started_utc,
        "finished_at_utc": finished_utc,
        "sampling": {
            "within_fold_timestep_ensemble": {"noise_ensemble": True, "step_ensemble": [250, 500, 750], "noisetype": "simplex"},
            "cross_fold_ensemble": "Mean of five fold reconstructions, clamped to [0, 1].",
        },
        "coverage": {
            "ixi_prediction_count": counts["ixi_test"],
            "brats_prediction_count": counts["brats2020_test"],
            "total_prediction_count": counts["ixi_test"] + counts["brats2020_test"],
            "missing_prediction_count": 0,
        },
    }
    (hdir / "03_inference_evidence/inference_manifest.json").write_text(json.dumps(inf_manifest, indent=2), encoding="utf-8")

    # Write 01_training_evidence
    tr_dir = hdir / "01_training_evidence"
    proto = json.loads((args.runs_root / "protocol_v1.json").read_text(encoding="utf-8"))
    (tr_dir / "training_config.json").write_text(json.dumps(proto, indent=2), encoding="utf-8")
    (tr_dir / "training_manifest.json").write_text(json.dumps({
        "created_utc": finished_utc,
        "method_name": args.method_name,
        "seed": args.seed,
        "stage2_checkpoints": fold_ckpts_meta,
        "test_data_used_for_training_or_checkpoint_selection": False,
    }, indent=2), encoding="utf-8")
    (tr_dir / "selected_checkpoint.json").write_text(json.dumps({
        "checkpoint_type": "five_fold_ensemble",
        "selection_rule": args.ckpt_which,
        "cddpm_checkpoints": fold_ckpts_meta,
    }, indent=2), encoding="utf-8")
    aggregate_training_losses(args.runs_root, tr_dir)
    (tr_dir / "environment.txt").write_text(f"python={sys.executable}\ntorch={torch.__version__}\ncuda={torch.version.cuda}\n", encoding="utf-8")
    (tr_dir / "slurm_job.json").write_text(json.dumps({"inference_slurm_job_id": os.environ.get("SLURM_JOB_ID", "local")}, indent=2), encoding="utf-8")
    (tr_dir / "training.log").write_text(f"See Slurm logs in {args.runs_root / "slurm_logs"}\n", encoding="utf-8")

    # Write submission_manifest.json & README.md
    sub_manifest = {
        "method_name": args.method_name,
        "seed": args.seed,
        "benchmark_version": "v1.0",
        "ixi_prediction_count": counts["ixi_test"],
        "brats_prediction_count": counts["brats2020_test"],
        "total_prediction_count": counts["ixi_test"] + counts["brats2020_test"],
        "training_data": "IXI train420 only",
        "test_data": "IXI test158 + BraTS2020 test369",
        "contains_test_metrics": False,
        "contains_test_visualizations": False,
        "ensemble": "mean reconstruction over five CV fold models",
        "run_type": "full_benchmark",
    }
    (hdir / "submission_manifest.json").write_text(json.dumps(sub_manifest, indent=2), encoding="utf-8")
    (hdir / "README.md").write_text(
        f"# {args.method_name} (seed {args.seed})\n\n"
        f"Official-code adaptation of Patricio et al. (arXiv:2406.00772, commit a14f764) on SURF IXI T2 -> BraTS2020 T2 benchmark.\n",
        encoding="utf-8",
    )

    # Generate integrity/SHA256SUMS (relative paths)
    sha_lines = []
    for fpath in sorted(hdir.rglob("*")):
        if fpath.is_file() and fpath.name != "SHA256SUMS":
            rel = fpath.relative_to(hdir).as_posix()
            sha_lines.append(f"{sha256_file(fpath)}  {rel}")
    (hdir / "integrity/SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"Handoff packaged cleanly at {hdir} ({len(sha_lines)} files hashed).")


if __name__ == "__main__":
    main()
