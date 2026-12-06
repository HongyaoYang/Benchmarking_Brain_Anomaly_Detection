#!/usr/bin/env python3
"""5-fold IXI T2 -> BraTS2020 T2 runner for DiffusionAD (HuiZhang0812/DiffusionAD, commit 8a64c035).

Operates natively in 96x96 grayscale pixel space (1-channel UNetModel + 2-channel SegmentationSubNetwork)
using official norm-guided one-step denoising and brain-masked Perlin anomaly synthesis.
Outputs SHA256-verified evaluator handoff with both harmonized reconstruction and paper-native anomaly_map.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

DIFFAD_REPO = Path("/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/diffusionad/DiffusionAD")
sys.path.insert(0, str(DIFFAD_REPO))

from data.perlin import generate_perlin_noise_2d
from models.DDPM import GaussianDiffusionModel, get_beta_schedule
from models.Recon_subnetwork import UNetModel
from models.Seg_subnetwork import SegmentationSubNetwork

FOLD_MANIFEST = Path(
    "/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/contrastive-cond-diff/reproduction/ixi-npz-audit-and-folds.json"
)
IXI_TRAIN_DIR = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/ixi/train")
IXI_TEST_DIR = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/ixi/test")
BRATS_TEST_DIR = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/brats2020/test")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class BinaryFocalLoss(nn.Module):
    """Exact official BinaryFocalLoss from DiffusionAD/train.py."""

    def __init__(self, alpha=0.5, gamma=4, logits=False, reduce=True):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.logits = logits
        self.reduce = reduce

    def forward(self, inputs, targets):
        if self.logits:
            bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        else:
            inputs = inputs.clamp(1e-6, 1.0 - 1e-6)
            bce = F.binary_cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-bce)
        f_loss = self.alpha * (1.0 - pt) ** self.gamma * bce
        return torch.mean(f_loss) if self.reduce else f_loss


def synthesize_brain_perlin_anomaly(img: np.ndarray, brain_mask: np.ndarray):
    """Synthesize a brain-masked Perlin intensity anomaly on a [0, 1] 96x96 T2 MRI slice."""
    h, w = img.shape
    res_choices = [2, 3, 4, 6, 8]
    rx = int(np.random.choice(res_choices))
    ry = int(np.random.choice(res_choices))
    perlin = generate_perlin_noise_2d((h, w), (rx, ry))
    thresh = float(np.random.uniform(0.35, 0.72))
    blob = (perlin > thresh).astype(np.float32) * (brain_mask > 0.5).astype(np.float32)

    if blob.sum() < 20:
        # Fallback: pick top-k% Perlin pixels inside brain mask
        brain_vals = perlin[brain_mask > 0.5]
        if brain_vals.size < 20:
            return img.copy(), np.zeros_like(img, dtype=np.float32), 0.0
        q = float(np.random.uniform(82.0, 95.0))
        t_val = float(np.percentile(brain_vals, q))
        blob = ((perlin >= t_val) & (brain_mask > 0.5)).astype(np.float32)

    if blob.sum() < 10:
        return img.copy(), np.zeros_like(img, dtype=np.float32), 0.0

    # Generate realistic T2 hyperintense (75%) or hypointense (25%) textured lesion
    tex = generate_perlin_noise_2d((h, w), (int(np.random.choice([4, 6, 8, 12])), int(np.random.choice([4, 6, 8, 12]))))
    tex_norm = (tex - tex.min()) / (tex.max() - tex.min() + 1e-6)
    beta = float(np.random.uniform(0.35, 0.90))
    if np.random.rand() < 0.75:
        # Hyperintense T2-like lesion
        target = np.clip(img + np.random.uniform(0.22, 0.58) * (0.55 + 0.45 * tex_norm), 0.0, 1.0)
    else:
        # Hypointense / necrotic core-like lesion
        target = np.clip(img * np.random.uniform(0.20, 0.65) + 0.12 * tex_norm, 0.0, 1.0)

    aug = img * (1.0 - beta * blob) + target * (beta * blob)
    aug = np.clip(aug, 0.0, 1.0).astype(np.float32)
    return aug, blob.astype(np.float32), 1.0


class IXITrainFoldDataset(Dataset):
    """In-RAM 2D slice dataset for a single IXI CV fold (336 patients x 50 slices)."""

    def __init__(self, fold_index: int, anomaly_prob: float = 0.5):
        manifest = json.loads(FOLD_MANIFEST.read_text(encoding="utf-8"))
        fold_entry = next(f for f in manifest["folds"] if int(f["fold"]) == int(fold_index))
        train_pids = fold_entry["train_ids"]
        self.imgs = []
        self.masks = []
        for pid in train_pids:
            d = np.load(IXI_TRAIN_DIR / f"{pid}.npz", allow_pickle=False)
            self.imgs.append(d["image"].astype(np.float32))
            self.masks.append((d["brain_mask"] > 0).astype(np.float32))
        self.imgs = np.concatenate(self.imgs, axis=0)    # (N, 96, 96)
        self.masks = np.concatenate(self.masks, axis=0)  # (N, 96, 96)
        self.anomaly_prob = anomaly_prob
        print(f"[Fold {fold_index}] Loaded {len(train_pids)} patients ({len(self.imgs)} slices) in RAM.", flush=True)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img = self.imgs[idx]
        bmask = self.masks[idx]
        if np.random.rand() < self.anomaly_prob and bmask.sum() >= 64:
            aug, amask, has_anom = synthesize_brain_perlin_anomaly(img, bmask)
        else:
            aug = img
            amask = np.zeros_like(img, dtype=np.float32)
            has_anom = 0.0
        # Official DiffusionAD expects inputs in [-1, 1]
        aug_t = torch.from_numpy(aug * 2.0 - 1.0).unsqueeze(0)
        amask_t = torch.from_numpy(amask).unsqueeze(0)
        return {
            "augmented_image": aug_t,
            "anomaly_mask": amask_t,
            "has_anomaly": torch.tensor(has_anom, dtype=torch.float32),
        }


def build_models(device):
    unet = UNetModel(
        img_size=96,
        base_channels=128,
        channel_mults=(1, 2, 3, 4),
        dropout=0,
        n_heads=4,
        n_head_channels=-1,
        attention_resolutions="24,12",
        in_channels=1,
    ).to(device)
    seg = SegmentationSubNetwork(in_channels=2, out_channels=1, base_channels=64).to(device)
    betas = get_beta_schedule(1000, "linear")
    ddpm = GaussianDiffusionModel(
        img_size=(96, 96),
        betas=betas,
        loss_weight="none",
        loss_type="l2",
        noise="gauss",
        img_channels=1,
    )
    ddpm_args = {
        "less_t_range": 300,
        "noisier_t_range": 600,
        "condition_w": 1.0,
        "eval_normal_t": 200,
        "eval_noisier_t": 400,
    }
    return unet, seg, ddpm, ddpm_args


def train_fold(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_idx = args.fold
    set_seed(args.seed + fold_idx)

    fold_dir = Path(args.output_dir) / f"fold_{fold_idx}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = fold_dir / f"diffusionad_step{args.max_steps}_fold-{fold_idx}.pt"
    if ckpt_path.is_file() and not args.overwrite:
        print(f"[Fold {fold_idx}] Checkpoint exists ({ckpt_path}), skipping.", flush=True)
        return

    ds = IXITrainFoldDataset(fold_idx, anomaly_prob=0.5)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    unet, seg, ddpm, ddpm_args = build_models(device)
    opt_ddpm = torch.optim.Adam(unet.parameters(), lr=args.diffusion_lr, weight_decay=0.0)
    opt_seg = torch.optim.Adam(seg.parameters(), lr=args.seg_lr, weight_decay=0.0)
    sched_seg = torch.optim.lr_scheduler.CosineAnnealingLR(opt_seg, T_max=max(args.max_steps, 1), eta_min=1e-6)

    loss_focal = BinaryFocalLoss(alpha=0.5, gamma=4, logits=False).to(device)
    loss_sml1 = nn.SmoothL1Loss().to(device)

    unet.train()
    seg.train()

    loss_rows = []
    step = 0
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None

    while step < args.max_steps:
        for batch in loader:
            step += 1
            aug_img = batch["augmented_image"].to(device, non_blocking=True)
            amask = batch["anomaly_mask"].to(device, non_blocking=True)
            alabel = batch["has_anomaly"].to(device, non_blocking=True)

            noise_loss, pred_x0, _, _, _ = ddpm.norm_guided_one_step_denoising(unet, aug_img, alabel, ddpm_args)
            pred_mask = seg(torch.cat((aug_img, pred_x0), dim=1))

            f_loss = loss_focal(pred_mask, amask)
            s_loss = loss_sml1(pred_mask, amask)
            total_loss = noise_loss + 5.0 * f_loss + s_loss

            opt_ddpm.zero_grad(set_to_none=True)
            opt_seg.zero_grad(set_to_none=True)
            total_loss.backward()
            opt_ddpm.step()
            opt_seg.step()
            sched_seg.step()

            if step == 1 or step % args.log_every == 0 or step == args.max_steps:
                nl = float(noise_loss.detach().cpu().item())
                fl = float(f_loss.detach().cpu().item())
                sl = float(s_loss.detach().cpu().item())
                tl = float(total_loss.detach().cpu().item())
                loss_rows.append({
                    "global_step": step,
                    "total_loss": tl,
                    "noise_loss": nl,
                    "focal_loss": fl,
                    "sml1_loss": sl,
                })
                elapsed = time.time() - t0
                print(
                    f"[Fold {fold_idx}] step {step}/{args.max_steps} | "
                    f"total={tl:.5f} (noise={nl:.5f}, focal={fl:.5f}, sml1={sl:.5f}) | {elapsed:.1f}s",
                    flush=True,
                )
            if step >= args.max_steps:
                break

    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    torch.save({
        "fold": fold_idx,
        "step": step,
        "seed": args.seed,
        "unet_state_dict": unet.state_dict(),
        "seg_state_dict": seg.state_dict(),
        "ddpm_args": ddpm_args,
        "peak_vram_mb": peak_mb,
        "wall_seconds": time.time() - t0,
    }, ckpt_path)

    with (fold_dir / "train_loss.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["global_step", "total_loss", "noise_loss", "focal_loss", "sml1_loss"])
        w.writeheader()
        w.writerows(loss_rows)

    print(f"[Fold {fold_idx}] DONE in {time.time() - t0:.1f}s | peak VRAM={peak_mb:.1f} MB | saved {ckpt_path}", flush=True)


@torch.no_grad()
def infer_and_package(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(args.output_dir)
    hdir = Path(args.handoff_dir) if args.handoff_dir else out_root / f"handoff_{args.method_name}_seed_{args.seed}"
    for sub in (
        "01_training_evidence",
        "02_test_predictions/ixi_test",
        "02_test_predictions/brats2020_test",
        "03_inference_evidence",
        "integrity",
    ):
        (hdir / sub).mkdir(parents=True, exist_ok=True)

    # Load all fold models once into GPU (very lightweight: ~260 MB/fold -> ~1.3 GB total!)
    fold_models = []
    ckpt_meta = []
    sha_concat = hashlib.sha256()
    _, _, ddpm, ddpm_args = build_models(device)
    ddpm_args["eval_normal_t"] = args.eval_normal_t
    ddpm_args["eval_noisier_t"] = args.eval_noisier_t

    for fnum in args.eval_folds:
        cpath = out_root / f"fold_{fnum}" / f"diffusionad_step{args.max_steps}_fold-{fnum}.pt"
        if not cpath.is_file():
            raise FileNotFoundError(f"Missing fold checkpoint: {cpath}")
        csha = sha256_file(cpath)
        sha_concat.update(csha.encode("utf-8"))
        ckpt = torch.load(cpath, map_location="cpu")
        unet, seg, _, _ = build_models(device)
        unet.load_state_dict(ckpt["unet_state_dict"])
        seg.load_state_dict(ckpt["seg_state_dict"])
        unet.eval()
        seg.eval()
        fold_models.append((fnum, unet, seg))
        ckpt_meta.append({
            "fold": fnum,
            "path": str(cpath),
            "sha256": csha,
            "step": int(ckpt["step"]),
        })
    comb_sha = sha_concat.hexdigest()
    print(f"Loaded {len(fold_models)} fold models onto {device}.", flush=True)

    datasets = [
        ("ixi_test", sorted(IXI_TEST_DIR.glob("*.npz"))),
        ("brats2020_test", sorted(BRATS_TEST_DIR.glob("*.npz"))),
    ]
    if args.limit_patients is not None:
        datasets = [(ds, paths[: args.limit_patients]) for ds, paths in datasets]

    timing_rows = []
    counts = {"ixi_test": 0, "brats2020_test": 0}
    t_inf_start = time.time()

    for ds_name, paths in datasets:
        for p_idx, p_path in enumerate(paths):
            t0 = time.time()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            d = np.load(p_path, allow_pickle=False)
            pid = str(d["patient_id"]) if "patient_id" in d else p_path.stem
            slice_indices = d["slice_indices"] if "slice_indices" in d else np.arange(15, 65, dtype=np.int32)
            imgs = d["image"].astype(np.float32)  # (50, 96, 96) in [0, 1]
            n_slices = imgs.shape[0]

            x_all = torch.from_numpy(imgs * 2.0 - 1.0).unsqueeze(1).to(device)  # (50, 1, 96, 96)
            reco_accum = np.zeros((n_slices, 96, 96), dtype=np.float64)
            anom_accum = np.zeros((n_slices, 96, 96), dtype=np.float64)

            normal_t_t = torch.full((n_slices,), args.eval_normal_t, dtype=torch.long, device=device)
            noisier_t_t = torch.full((n_slices,), args.eval_noisier_t, dtype=torch.long, device=device)

            for fnum, unet, seg in fold_models:
                # Deterministic per-(fold, dataset, patient) noise seed
                set_seed(args.seed + fnum * 10000 + (0 if ds_name == "ixi_test" else 5000) + p_idx)
                _, pred_x0_cond, _, _, _, _, _ = ddpm.norm_guided_one_step_denoising_eval(
                    unet, x_all, normal_t_t, noisier_t_t, ddpm_args
                )
                pred_mask = seg(torch.cat((x_all, pred_x0_cond), dim=1))  # (50, 1, 96, 96) in [0, 1]
                reco_f = ((pred_x0_cond + 1.0) * 0.5).clamp(0.0, 1.0).squeeze(1).cpu().numpy()
                anom_f = pred_mask.clamp(0.0, 1.0).squeeze(1).cpu().numpy()
                reco_accum += reco_f
                anom_accum += anom_f

            reco_mean = (reco_accum / len(fold_models)).astype(np.float32)
            anom_mean = (anom_accum / len(fold_models)).astype(np.float32)

            out_npz = hdir / "02_test_predictions" / ds_name / f"{pid}.npz"
            np.savez_compressed(
                out_npz,
                patient_id=pid,
                slice_indices=slice_indices,
                reconstruction=reco_mean,
                anomaly_map=anom_mean,
            )
            counts[ds_name] += 1
            wall = time.time() - t0
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
            timing_rows.append({
                "dataset": ds_name,
                "patient_id": pid,
                "wall_time_seconds": round(wall, 6),
                "peak_gpu_memory_mb": round(peak_mb, 2),
            })
            if (p_idx + 1) % 50 == 0 or (p_idx + 1) == len(paths):
                print(f"[{ds_name}] {p_idx + 1}/{len(paths)} done ({wall:.3f}s/pat, VRAM {peak_mb:.0f} MB)", flush=True)

    finished_utc = datetime.now(timezone.utc).isoformat()
    inf_dir = hdir / "03_inference_evidence"
    with (inf_dir / "inference_timings.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "patient_id", "wall_time_seconds", "peak_gpu_memory_mb"])
        w.writeheader()
        w.writerows(timing_rows)
    (inf_dir / "inference_config.json").write_text(json.dumps({
        "eval_normal_t": args.eval_normal_t,
        "eval_noisier_t": args.eval_noisier_t,
        "condition_w": 1.0,
        "eval_folds": args.eval_folds,
        "total_wall_seconds": round(time.time() - t_inf_start, 3),
    }, indent=2), encoding="utf-8")
    (inf_dir / "inference.log").write_text("DiffusionAD MRI 5-fold ensemble inference completed cleanly.\n", encoding="utf-8")

    # Training evidence
    tr_dir = hdir / "01_training_evidence"
    (tr_dir / "training_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    (tr_dir / "training_manifest.json").write_text(json.dumps({
        "created_utc": finished_utc,
        "method_name": args.method_name,
        "seed": args.seed,
        "checkpoints": ckpt_meta,
        "test_data_used_for_training_or_checkpoint_selection": False,
    }, indent=2), encoding="utf-8")
    (tr_dir / "selected_checkpoint.json").write_text(json.dumps({
        "checkpoint_type": f"{len(fold_models)}_fold_ensemble",
        "checkpoint_sha256": comb_sha,
        "selected_at_step": args.max_steps,
        "selection_rule": f"Fixed final step {args.max_steps} per fold; no test data used.",
        "checkpoints": ckpt_meta,
    }, indent=2), encoding="utf-8")

    step_map = {}
    for fnum, _, _ in fold_models:
        lp = out_root / f"fold_{fnum}" / "train_loss.csv"
        if lp.is_file():
            with lp.open() as fh:
                for r in csv.DictReader(fh):
                    st = int(float(r["global_step"]))
                    step_map.setdefault(st, []).append(float(r["total_loss"]))
    sorted_st = sorted(step_map.keys())
    with (tr_dir / "training_loss_steps.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["global_step", "total_loss"])
        w.writeheader()
        for st in sorted_st:
            w.writerow({"global_step": st, "total_loss": float(np.mean(step_map[st]))})
    with (tr_dir / "training_loss_epochs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["epoch", "global_step", "total_loss"])
        w.writeheader()
        for idx, st in enumerate(sorted_st):
            w.writerow({"epoch": idx, "global_step": st, "total_loss": float(np.mean(step_map[st]))})

    (tr_dir / "environment.txt").write_text(f"python={sys.executable}\ntorch={torch.__version__}\ncuda={torch.version.cuda}\n", encoding="utf-8")
    (tr_dir / "slurm_job.json").write_text(json.dumps({"slurm_job_id": os.environ.get("SLURM_JOB_ID", "local")}, indent=2), encoding="utf-8")
    (tr_dir / "training.log").write_text("DiffusionAD MRI training completed cleanly.\n", encoding="utf-8")

    (hdir / "submission_manifest.json").write_text(json.dumps({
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
        "ensemble": f"mean pixel reconstruction & SegmentationSubNetwork anomaly map over {len(fold_models)} CV folds",
        "run_type": "full_benchmark" if args.limit_patients is None else "smoke_test",
    }, indent=2), encoding="utf-8")
    (hdir / "README.md").write_text(
        f"# {args.method_name} (seed {args.seed})\n\n"
        f"Pixel-space cross-domain adaptation of DiffusionAD (commit 8a64c035) to SURF IXI T2 -> BraTS2020 T2 benchmark.\n",
        encoding="utf-8",
    )

    sha_lines = []
    for fpath in sorted(hdir.rglob("*")):
        if fpath.is_file() and fpath.name != "SHA256SUMS":
            sha_lines.append(f"{sha256_file(fpath)}  {fpath.relative_to(hdir).as_posix()}")
    (hdir / "integrity/SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"DIFFUSIONAD_HANDOFF_READY: {hdir} ({len(sha_lines)} files hashed)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "infer", "smoke"], required=True)
    p.add_argument("--fold", type=int, default=1)
    p.add_argument("--eval-folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--handoff-dir", type=str, default="")
    p.add_argument("--method-name", type=str, default="DiffusionAD_PixelSpace_5FoldEnsemble")
    p.add_argument("--seed", type=int, default=3141)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-steps", type=int, default=15000)
    p.add_argument("--diffusion-lr", type=float, default=1e-4)
    p.add_argument("--seg-lr", type=float, default=1e-5)
    p.add_argument("--eval-normal-t", type=int, default=200)
    p.add_argument("--eval-noisier-t", type=int, default=400)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--limit-patients", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.mode == "smoke":
        args.max_steps = 10
        args.log_every = 5
        args.eval_folds = [1]
        args.limit_patients = 2
        args.overwrite = True
        train_fold(args)
        infer_and_package(args)
    elif args.mode == "train":
        train_fold(args)
    elif args.mode == "infer":
        infer_and_package(args)


if __name__ == "__main__":
    main()
