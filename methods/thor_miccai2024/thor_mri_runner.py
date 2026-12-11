#!/usr/bin/env python3
"""Unified 5-Fold IXI T2 -> BraTS2020 T2 Runner for THOR (MICCAI 2024).

Official repository: ci-ber/THOR_DDPM
Pinned commit: bf807c000ae41ee3a91cdb45d2b0264f5b2e213f
Paper: Bercea et al., "Diffusion Models with Implicit Guidance for Medical Anomaly Detection", MICCAI 2024.

Protocol:
  - Train pool: IXI T2 420 healthy patients, 5 patient-level folds (336 train / 84 val)
  - Slices: (50, 96, 96) z=15..64 in [0,1] -> scaled to [-1,1] for DDPM
  - Architecture: Official THOR DiffusionModelUNet (num_channels=(128,256,256),
    attention_levels=(False,True,True), num_res_blocks=1, num_head_channels=256),
    DDPMScheduler (T=1000, Gaussian noise, epsilon prediction)
  - Inference: Official THOR implicit-guided harmonization (noise_level=350,
    t_harmonization=[300, 150, 50], SqueezeNet LPIPS + pixel residual mask +
    morphological region dilation + harmonic-mean multi-timestep anomaly map)
  - Outputs BOTH:
      * reconstruction (50, 96, 96) in [0,1] -> Harmonized Pixel-Residual track
      * anomaly_map    (50, 96, 96) >= 0     -> THOR paper_native track
  - Handoff: SHA256-verified evaluator contract
"""

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

# Stub unused wandb before importing official THOR DDPM module
_wandb_stub = types.ModuleType("wandb")
_wandb_stub.log = lambda *a, **kw: None
_wandb_stub.Image = lambda *a, **kw: None
sys.modules["wandb"] = _wandb_stub

THOR_REPO = Path("/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/thor/THOR_DDPM")
sys.path.insert(0, str(THOR_REPO))
from model_zoo.ddpm import DDPM
from net_utils.simplex_noise import generate_noise

# Exact unified benchmark paths
FOLD_MANIFEST = Path(
    "/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/contrastive-cond-diff/reproduction/ixi-npz-audit-and-folds.json"
)
IXI_TRAIN_DIR = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/ixi/train")
IXI_TEST_DIR = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/ixi/test")
BRATS_TEST_DIR = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/brats2020/test")
NATIVE_HW = 96


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_fold_pids(fold: int) -> tuple[list[str], list[str]]:
    manifest = json.loads(FOLD_MANIFEST.read_text(encoding="utf-8"))
    fold_entry = next(f for f in manifest["folds"] if int(f["fold"]) == int(fold))
    return list(fold_entry["train_ids"]), list(fold_entry["val_ids"])


class IXISliceDataset(Dataset):
    """Healthy IXI T2 2D slices (1, 96, 96) in [0, 1]."""

    def __init__(self, patient_ids: list[str]):
        imgs = []
        for pid in patient_ids:
            d = np.load(IXI_TRAIN_DIR / f"{pid}.npz", allow_pickle=False)
            imgs.append(d["image"].astype(np.float32))
        self.slices = np.concatenate(imgs, axis=0)  # (N, 96, 96)

    def __len__(self) -> int:
        return len(self.slices)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(self.slices[idx]).unsqueeze(0)  # (1, 96, 96)


def build_thor_model(
    device: torch.device,
    noise_level: int = 350,
    t_harm: list[int] | None = None,
    inference_scheduler: str = "ddim",
    inference_steps: int = 100,
) -> DDPM:
    if t_harm is None:
        t_harm = [300, 150, 50]
    model = DDPM(
        spatial_dims=2,
        in_channels=1,
        out_channels=1,
        num_channels=(128, 256, 256),
        attention_levels=(False, True, True),
        num_res_blocks=1,
        num_head_channels=256,
        train_scheduler="ddpm",
        inference_scheduler=inference_scheduler,
        inference_steps=inference_steps,
        noise_level_recon=noise_level,
        noise_type="gaussian",
        prediction_type="epsilon",
        inference_type="thor",
        t_harmonization=t_harm,
        t_visualization=[350, 300, 250, 200, 150, 100, 50, 0],
    )
    model = model.to(device)
    model.device = device
    model.l_pips_sq = model.l_pips_sq.to(device).eval()
    model.inference_scheduler.set_timesteps(inference_steps)
    return model


@torch.no_grad()
def evaluate_val_mse(model: DDPM, val_loader: DataLoader, device: torch.device, seed: int) -> float:
    model.unet.eval()
    rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(seed + 9999)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + 9999)

    losses = []
    for imgs in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        imgs_m11 = imgs * 2.0 - 1.0
        timesteps = torch.randint(
            0, model.train_scheduler.num_train_timesteps, (imgs_m11.shape[0],), device=device
        ).long()
        noise = torch.randn_like(imgs_m11)
        with autocast(enabled=True):
            pred = model(inputs=imgs_m11, noise=noise, timesteps=timesteps)
            loss = F.mse_loss(pred.float(), noise.float())
        losses.append(float(loss.item()))

    torch.set_rng_state(rng_state)
    if cuda_rng_state is not None:
        torch.cuda.set_rng_state(cuda_rng_state, device)
    return float(np.mean(losses)) if losses else float("inf")


def train_one_fold(fold: int, args, run_dir: Path, device: torch.device) -> dict:
    fold_seed = args.seed + fold * 100
    seed_everything(fold_seed)
    t0 = time.time()

    train_pids, val_pids = get_fold_pids(fold)
    if args.smoke:
        train_pids = train_pids[:4]
        val_pids = val_pids[:2]

    print(f"[THOR Fold {fold}] Loading {len(train_pids)} train / {len(val_pids)} val IXI patients...", flush=True)
    train_ds = IXISliceDataset(train_pids)
    val_ds = IXISliceDataset(val_pids)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=args.num_workers,
        pin_memory=True, drop_last=False,
    )

    model = build_thor_model(
        device,
        noise_level=args.noise_level,
        t_harm=args.t_harmonization,
        inference_scheduler=args.inference_scheduler,
        inference_steps=args.inference_steps,
    )
    # Freeze LPIPS perceptual network parameters during DDPM training
    for p in model.l_pips_sq.parameters():
        p.requires_grad = False

    optimizer = torch.optim.Adam(model.unet.parameters(), lr=args.lr)
    scaler = GradScaler()

    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"fold_{fold}_best.pt"

    best_val_loss = float("inf")
    best_step = 0
    step = 0
    running_loss = 0.0
    log_count = 0

    data_iter = iter(train_loader)
    while step < args.max_steps:
        try:
            imgs = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            imgs = next(data_iter)

        model.unet.train()
        imgs = imgs.to(device, non_blocking=True)
        imgs_m11 = imgs * 2.0 - 1.0

        optimizer.zero_grad(set_to_none=True)
        timesteps = torch.randint(
            0, model.train_scheduler.num_train_timesteps, (imgs_m11.shape[0],), device=device
        ).long()
        noise = torch.randn_like(imgs_m11)

        with autocast(enabled=True):
            pred = model(inputs=imgs_m11, noise=noise, timesteps=timesteps)
            loss = F.mse_loss(pred.float(), noise.float())

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        step += 1
        running_loss += float(loss.item())
        log_count += 1

        if step % args.val_every == 0 or step == args.max_steps:
            val_loss = evaluate_val_mse(model, val_loader, device, fold_seed)
            avg_tr = running_loss / max(log_count, 1)
            running_loss = 0.0
            log_count = 0
            improved = ""
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_step = step
                torch.save(
                    {
                        "fold": fold,
                        "step": step,
                        "val_loss": val_loss,
                        "unet": model.unet.state_dict(),
                    },
                    best_ckpt,
                )
                improved = " *BEST*"
            print(
                f"[THOR Fold {fold}] step={step}/{args.max_steps} "
                f"train_mse={avg_tr:.5f} val_mse={val_loss:.5f}{improved}",
                flush=True,
            )

    elapsed = time.time() - t0
    return {
        "fold": fold,
        "seed": fold_seed,
        "train_patients": len(train_pids),
        "val_patients": len(val_pids),
        "max_steps": args.max_steps,
        "best_step": best_step,
        "best_val_loss": round(best_val_loss, 6),
        "train_seconds": round(elapsed, 2),
        "checkpoint": str(best_ckpt),
    }


@torch.no_grad()
def thor_infer_volume(
    model: DDPM,
    vol_01: torch.Tensor,
    noise_level: int,
    t_harmonization: list[int],
    eval_steps: set[int],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run THOR implicit-guided harmonization on a batch of 50 slices (50, 1, 96, 96) in [0,1].

    Fixes the upstream PR #7 [-1,1] clamp typo (clamp(-1,1) instead of clamp(0,1))
    while preserving THOR's exact LPIPS + residual mask, morphological region mask,
    harmonization re-noising, and harmonic-mean anomaly aggregation.
    """
    inputs_m11 = vol_01 * 2.0 - 1.0
    noise = generate_noise(model.train_scheduler.noise_type, inputs_m11, noise_level)
    t_init = torch.full((inputs_m11.shape[0],), noise_level, device=device).long()
    image = model.train_scheduler.add_noise(original_samples=inputs_m11, noise=noise, timesteps=t_init)

    timesteps = model.inference_scheduler.get_timesteps(noise_level)
    intermediates_res = []
    t_harm_set = set(t_harmonization)

    for t in timesteps:
        t_int = int(t.item()) if torch.is_tensor(t) else int(t)
        with autocast(enabled=True):
            model_output = model.unet(
                image, timesteps=torch.tensor((t_int,), device=device, dtype=torch.long), context=None
            )
        image, orig_image = model.inference_scheduler.step(model_output.float(), t_int, image.float())

        if t_int in t_harm_set or t_int in eval_steps:
            orig_01 = torch.clamp((orig_image + 1.0) / 2.0, 0.0, 1.0)
            inp_01 = torch.clamp((inputs_m11 + 1.0) / 2.0, 0.0, 1.0)
            res_thor = model.get_anomaly_mask(orig_01, inp_01, hist_eq=False)[0]  # (B, 1, H, W) in [0,1]
            res_np = res_thor.detach().cpu().numpy()
            intermediates_res.append(np.clip(res_np, 1e-6, 1.0))

            if t_int in t_harm_set:
                region_map = model.get_region_anomaly_mask(res_np)
                res_reg = torch.from_numpy(region_map).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
                orig_m11 = torch.clamp(orig_image, -1.0, 1.0)
                image_0 = torch.clamp(res_reg * orig_m11 + (1.0 - res_reg) * inputs_m11, -1.0, 1.0)
                t_vec = torch.full((inputs_m11.shape[0],), t_int, device=device).long()
                image = model.train_scheduler.add_noise(original_samples=image_0, noise=noise, timesteps=t_vec)

    x_rec_01 = torch.clamp((image + 1.0) / 2.0, 0.0, 1.0).squeeze(1).detach().cpu().numpy().astype(np.float32)
    hmean = stats.hmean(np.stack(intermediates_res, axis=0), axis=0)  # (B, 1, H, W)
    amap = np.clip(hmean[:, 0, :, :], 0.0, 1.0).astype(np.float32)
    return x_rec_01, amap


@torch.no_grad()
def run_ensemble_inference(folds: list[int], args, run_dir: Path, handoff_dir: Path, device: torch.device) -> None:
    fold_models = []
    for fold in folds:
        m = build_thor_model(
            device,
            noise_level=args.noise_level,
            t_harm=args.t_harmonization,
            inference_scheduler=args.inference_scheduler,
            inference_steps=args.inference_steps,
        )
        ckpt = torch.load(run_dir / "checkpoints" / f"fold_{fold}_best.pt", map_location=device)
        m.unet.load_state_dict(ckpt["unet"])
        m.unet.eval()
        m.l_pips_sq.eval()
        fold_models.append(m)

    ixi_files = sorted(IXI_TEST_DIR.glob("*.npz"))
    brats_files = sorted(BRATS_TEST_DIR.glob("*.npz"))
    if args.smoke:
        ixi_files = ixi_files[:2]
        brats_files = brats_files[:2]

    pred_root = handoff_dir / "04_predictions"
    ixi_out = pred_root / "ixi_test158"
    brats_out = pred_root / "brats2020_test369"
    ixi_out.mkdir(parents=True, exist_ok=True)
    brats_out.mkdir(parents=True, exist_ok=True)

    eval_steps = {300, 250, 200, 150, 100, 50, 0}
    timing_rows = []
    all_jobs = [("ixi_test158", ixi_out, ixi_files), ("brats2020_test369", brats_out, brats_files)]
    t_inf_start = time.time()

    for split_name, out_dir, flist in all_jobs:
        print(f"[THOR Infer] Running {split_name} ({len(flist)} patients, {len(fold_models)}-fold ensemble)...", flush=True)
        for idx, npz_path in enumerate(flist):
            t0 = time.time()
            pid = npz_path.stem
            # Deterministic per-patient inference seed for reproducibility
            seed_everything(args.seed + idx)
            d = np.load(npz_path, allow_pickle=False)
            vol = d["image"].astype(np.float32)  # (50, 96, 96)
            slice_indices = d["slice_indices"].astype(np.int32) if "slice_indices" in d else np.arange(15, 65, dtype=np.int16)
            vol_t = torch.from_numpy(vol).unsqueeze(1).to(device, non_blocking=True)

            rec_sum = np.zeros_like(vol, dtype=np.float32)
            amap_sum = np.zeros_like(vol, dtype=np.float32)
            for m in fold_models:
                rec_f, amap_f = thor_infer_volume(
                    m, vol_t, args.noise_level, args.t_harmonization, eval_steps, device
                )
                rec_sum += rec_f
                amap_sum += amap_f

            rec = np.clip(rec_sum / len(fold_models), 0.0, 1.0).astype(np.float32)
            amap = np.maximum(amap_sum / len(fold_models), 0.0).astype(np.float32)
            assert rec.shape == (50, NATIVE_HW, NATIVE_HW)
            assert amap.shape == (50, NATIVE_HW, NATIVE_HW)
            assert np.all(np.isfinite(rec)) and np.all(np.isfinite(amap))

            np.savez_compressed(
                out_dir / f"{pid}.npz",
                patient_id=str(pid),
                slice_indices=slice_indices,
                reconstruction=rec,
                anomaly_map=amap,
            )
            dt = time.time() - t0
            timing_rows.append({
                "split": split_name,
                "patient_id": pid,
                "num_slices": int(vol.shape[0]),
                "inference_seconds": round(dt, 4),
            })
            if (idx + 1) % 25 == 0 or (idx + 1) == len(flist):
                print(f"  [{split_name}] {idx + 1}/{len(flist)} done (last={dt:.3f}s)", flush=True)

    total_inf_sec = time.time() - t_inf_start
    inf_dir = handoff_dir / "03_inference_evidence"
    inf_dir.mkdir(parents=True, exist_ok=True)
    with open(inf_dir / "inference_timing.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "patient_id", "num_slices", "inference_seconds"])
        writer.writeheader()
        writer.writerows(timing_rows)

    mean_sec = float(np.mean([r["inference_seconds"] for r in timing_rows])) if timing_rows else 0.0
    manifest = {
        "method_name": "THOR_MICCAI2024",
        "paper": "Bercea et al., Diffusion Models with Implicit Guidance for Medical Anomaly Detection, MICCAI 2024",
        "repo": "https://github.com/ci-ber/THOR_DDPM",
        "commit": "bf807c000ae41ee3a91cdb45d2b0264f5b2e213f",
        "track": "both_residual_and_paper_native",
        "has_pixel_reconstruction": True,
        "folds": folds,
        "seed": args.seed,
        "noise_level_recon": args.noise_level,
        "t_harmonization": args.t_harmonization,
        "image_size": NATIVE_HW,
        "ixi_test158_count": len(ixi_files),
        "brats2020_test369_count": len(brats_files),
        "total_patients": len(timing_rows),
        "mean_seconds_per_patient": round(mean_sec, 4),
        "total_inference_seconds": round(total_inf_sec, 2),
    }
    (inf_dir / "inference_manifest.json").write_text(json.dumps(manifest, indent=2))


def write_checksums_and_summary(handoff_dir: Path, fold_results: list[dict], args) -> None:
    code_dir = handoff_dir / "01_code_snapshot"
    code_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(__file__, code_dir / Path(__file__).name)

    train_dir = handoff_dir / "02_training_evidence"
    train_dir.mkdir(parents=True, exist_ok=True)
    if fold_results:
        with open(train_dir / "fold_metrics.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(fold_results[0].keys()))
            writer.writeheader()
            writer.writerows(fold_results)
    (train_dir / "training_summary.json").write_text(
        json.dumps({"method": "THOR_MICCAI2024", "args": vars(args), "folds": fold_results}, indent=2)
    )

    man_dir = handoff_dir / "00_manifest"
    man_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "method": "THOR_MICCAI2024",
        "track": "both_residual_and_paper_native",
        "seed": args.seed,
        "smoke": args.smoke,
        "folds": [r["fold"] for r in fold_results],
    }
    (man_dir / "handoff_summary.json").write_text(json.dumps(summary, indent=2))

    checksum_file = man_dir / "checksums.sha256"
    lines = []
    for p in sorted(handoff_dir.rglob("*")):
        if p.is_file() and p != checksum_file:
            h = sha256_file(p)
            rel = p.relative_to(handoff_dir).as_posix()
            lines.append(f"{h}  {rel}")
    checksum_file.write_text("\n".join(lines) + "\n")
    print(f"[THOR Handoff] Wrote {len(lines)} SHA256 entries to {checksum_file}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--seed", type=int, default=3141)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_steps", type=int, default=15000)
    parser.add_argument("--val_every", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--noise_level", type=int, default=350)
    parser.add_argument("--t_harmonization", type=int, nargs="+", default=[300, 150, 50])
    parser.add_argument("--inference_scheduler", type=str, default="ddim", choices=["ddpm", "ddim"])
    parser.add_argument("--inference_steps", type=int, default=100)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip_train", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    handoff_name = (
        f"handoff_THOR_MICCAI2024_Smoke_seed_{args.seed}"
        if args.smoke
        else f"handoff_THOR_MICCAI2024_5FoldEnsemble_seed_{args.seed}"
    )
    handoff_dir = run_dir / handoff_name
    handoff_dir.mkdir(parents=True, exist_ok=True)

    fold_results = []
    if not args.skip_train:
        for fold in args.folds:
            res = train_one_fold(fold, args, run_dir, device)
            fold_results.append(res)

    run_ensemble_inference(args.folds, args, run_dir, handoff_dir, device)
    write_checksums_and_summary(handoff_dir, fold_results, args)
    if args.smoke:
        print("THOR_SMOKE_NPZ_SCHEMA_ALL_PASS", flush=True)
    else:
        print("THOR_FORMAL_5FOLD_HANDOFF_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
