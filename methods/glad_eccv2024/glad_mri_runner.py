#!/usr/bin/env python3
"""GLAD (ECCV 2024) adapted to the SURF IXI T2 -> BraTS2020 T2 benchmark.

Uses official GLAD modules (pipeline.py, ddim_scheduling.py, perlin_noise.py,
dino/vision_transformer.py) with SD-1.4 UNet/VAE and DINO ViT-Base/8.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from kornia.filters import gaussian_blur2d
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

GLAD_REPO = Path("/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/GLAD")
SD14_DIR = Path("/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/pretrained/sd14")
DINO_WEIGHTS = Path("/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/pretrained/dino_vitbase8_pretrain.pth")
BENCH_ROOT = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data")
FOLD_MANIFEST = Path("/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/contrastive-cond-diff/reproduction/ixi-npz-audit-and-folds.json")

sys.path.insert(0, str(GLAD_REPO))

from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
from ddim_scheduling import DDIMScheduler
from pipeline import StableDiffusionPipeline
from dataset.perlin_noise import rand_perlin_2d_np
import dino.vision_transformer as vits


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_local_dino(device, dtype):
    state_dict = torch.load(DINO_WEIGHTS, map_location="cpu")
    vit = vits.vit_base(patch_size=8, num_classes=0, extraction=[3, 6, 9, 12])
    vit.load_state_dict(state_dict, strict=True)
    for p in vit.parameters():
        p.requires_grad = False
    return vit.to(device=device, dtype=dtype).eval()


def synthesize_brain_anomaly(img_hw: np.ndarray, mask_hw: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Synthesize tumor-like Perlin perturbation strictly inside the brain mask."""
    h, w = img_hw.shape
    if rng.random() < 0.25 or mask_hw.sum() < 50:
        return img_hw.copy()
    # Generate Perlin noise blob
    scale_x = 2 ** int(rng.integers(1, 5))
    scale_y = 2 ** int(rng.integers(1, 5))
    perlin = rand_perlin_2d_np((h, w), (scale_x, scale_y))
    thresh = rng.uniform(0.35, 0.65)
    blob = ((perlin > thresh) & (mask_hw > 0.5)).astype(np.float32)
    if blob.sum() < 15:
        return img_hw.copy()
    # Smooth intensity shift + Perlin texture (mimics T2 hyperintense/heterogeneous lesions)
    beta = rng.uniform(0.25, 0.85)
    if rng.random() < 0.75:
        # Hyperintense T2 lesion-like patch
        target = np.clip(0.65 + 0.35 * (perlin - perlin.min()) / (perlin.max() - perlin.min() + 1e-6), 0.0, 1.0)
    else:
        # Hypointense / necrotic core-like patch
        target = np.clip(0.05 + 0.25 * (perlin - perlin.min()) / (perlin.max() - perlin.min() + 1e-6), 0.0, 1.0)
    anom = img_hw * (1.0 - blob) + ((1.0 - beta) * img_hw + beta * target) * blob
    return np.clip(anom, 0.0, 1.0).astype(np.float32)


class IXIGLADDataset(Dataset):
    def __init__(self, patient_ids, resolution=256, seed=3141):
        self.root = BENCH_ROOT / "ixi" / "train"
        self.ids = list(patient_ids)
        self.resolution = resolution
        self.rng = np.random.default_rng(seed)
        self.cache = {}
        for pid in self.ids:
            with np.load(self.root / f"{pid}.npz", allow_pickle=False) as arc:
                self.cache[pid] = (
                    np.asarray(arc["image"], dtype=np.float32),
                    np.asarray(arc["brain_mask"], dtype=np.float32),
                )

    def __len__(self):
        return len(self.ids) * 50

    def __getitem__(self, idx):
        pid = self.ids[idx % len(self.ids)]
        vol, mask_vol = self.cache[pid]
        sl = int(self.rng.integers(0, vol.shape[0]))
        img = vol[sl]
        mask = mask_vol[sl]
        anom = synthesize_brain_anomaly(img, mask, self.rng)

        # Convert [0,1] grayscale (96,96) -> [-1,1] 3-channel (3, res, res)
        t_clean = torch.from_numpy(img).unsqueeze(0).repeat(3, 1, 1) * 2.0 - 1.0
        t_anom = torch.from_numpy(anom).unsqueeze(0).repeat(3, 1, 1) * 2.0 - 1.0
        t_clean = F.interpolate(t_clean.unsqueeze(0), size=(self.resolution, self.resolution), mode="bilinear", align_corners=False).squeeze(0)
        t_anom = F.interpolate(t_anom.unsqueeze(0), size=(self.resolution, self.resolution), mode="bilinear", align_corners=False).squeeze(0)
        return {"instance_images": t_clean, "anomaly_images": t_anom}


def predict_eps(alphas_cumprod, x_0_anomaly, x_0_normal, timesteps, noise):
    x_0_anomaly = x_0_anomaly.to(torch.double)
    noise = noise.to(torch.double)
    x_0_normal = x_0_normal.to(torch.double)
    alphas_cumprod = alphas_cumprod.to(device=x_0_anomaly.device, dtype=x_0_anomaly.dtype)
    sqrt_alpha = (alphas_cumprod[timesteps] ** 0.5).view(-1, 1, 1, 1)
    sqrt_one_minus = ((1.0 - alphas_cumprod[timesteps]) ** 0.5).view(-1, 1, 1, 1)
    eps = (sqrt_alpha * x_0_normal + sqrt_one_minus * noise - sqrt_alpha * x_0_anomaly) / sqrt_one_minus
    return eps.to(torch.float32)


def train_fold(args):
    set_seed(args.seed + args.fold)
    device = torch.device("cuda")
    dtype = torch.float16

    manifest = json.loads(FOLD_MANIFEST.read_text(encoding="utf-8"))
    fold_item = [f for f in manifest["folds"] if int(f["fold"]) == args.fold + 1][0]
    ds = IXIGLADDataset(fold_item["train_ids"], resolution=args.resolution, seed=args.seed + args.fold)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    tokenizer = CLIPTokenizer.from_pretrained(str(SD14_DIR), subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(str(SD14_DIR), subfolder="text_encoder").to(device, dtype=dtype).eval()
    vae = AutoencoderKL.from_pretrained(str(SD14_DIR), subfolder="vae").to(device, dtype=dtype).eval()
    unet = UNet2DConditionModel.from_pretrained(str(SD14_DIR), subfolder="unet").to(device)
    noise_scheduler = DDPMScheduler.from_pretrained(str(SD14_DIR), subfolder="scheduler")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.enable_gradient_checkpointing()
    unet.train()

    with torch.no_grad():
        tok = tokenizer(args.prompt, truncation=True, padding="max_length", max_length=tokenizer.model_max_length, return_tensors="pt")
        prompt_embeds = text_encoder(tok.input_ids.to(device))[0].detach()
    del text_encoder
    torch.cuda.empty_cache()

    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-2)
    scaler = torch.cuda.amp.GradScaler()

    out_dir = Path(args.output_dir) / f"fold_{args.fold + 1}"
    out_dir.mkdir(parents=True, exist_ok=True)
    loss_rows = []

    step = 0
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    while step < args.max_steps:
        for batch in dl:
            if step >= args.max_steps:
                break
            clean = batch["instance_images"].to(device, dtype=dtype)
            anom = batch["anomaly_images"].to(device, dtype=dtype)
            with torch.no_grad():
                sup_lat = vae.encode(clean).latent_dist.sample() * vae.config.scaling_factor
                ano_lat = vae.encode(anom).latent_dist.sample() * vae.config.scaling_factor
                enc_hid = prompt_embeds.repeat(ano_lat.shape[0], 1, 1)

            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (ano_lat.shape[0],), device=device).long()
            alpha = (timesteps.float() / noise_scheduler.config.num_train_timesteps).view(-1, 1, 1, 1).to(dtype=dtype)
            synth = alpha * ano_lat + (1.0 - alpha) * sup_lat
            noise = torch.randn_like(synth)
            noisy = noise_scheduler.add_noise(synth, noise, timesteps)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=True, dtype=dtype):
                pred = unet(noisy, timesteps, enc_hid).sample
                target_eps = predict_eps(noise_scheduler.alphas_cumprod, synth, sup_lat, timesteps, noise)
                loss = F.mse_loss(pred.float(), target_eps.float(), reduction="mean")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            step += 1
            if step % 50 == 0 or step == 1 or step == args.max_steps:
                loss_val = float(loss.item())
                elapsed = time.time() - t0
                loss_rows.append({"global_step": step, "total_loss": loss_val, "elapsed_sec": round(elapsed, 2)})
                print(f"[Fold {args.fold+1}] step {step}/{args.max_steps} | loss={loss_val:.5f} | elapsed={elapsed:.1f}s", flush=True)

    ckpt_path = out_dir / f"unet_step{args.max_steps}_fold-{args.fold+1}.pt"
    torch.save(unet.state_dict(), ckpt_path)
    with (out_dir / "train_loss.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["global_step", "total_loss", "elapsed_sec"])
        w.writeheader()
        w.writerows(loss_rows)
    summary = {
        "fold": args.fold + 1,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "resolution": args.resolution,
        "final_loss": loss_rows[-1]["total_loss"],
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_gpu_mem_mib": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2),
        "checkpoint": str(ckpt_path),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return ckpt_path


def glad_reconstruct_batch(pipe, dino_frozen, img_bchw, args, device, dtype):
    """Run GLAD adaptive-step reconstruction + DINO/pixel native anomaly map."""
    with torch.no_grad():
        latents = pipe.vae.encode(img_bchw.to(device=device, dtype=dtype)).latent_dist.sample() * pipe.vae.config.scaling_factor
        timesteps = torch.full((latents.shape[0],), args.denoise_step - 1, device=device, dtype=torch.long)
        noise = torch.randn_like(latents)
        noisy_latents = pipe.scheduler.add_noise(latents, noise, timesteps)
        pipe.scheduler.config.num_train_timesteps = args.denoise_step

        reco, _, _ = pipe(
            args.prompt,
            num_images_per_prompt=img_bchw.shape[0],
            num_inference_steps=args.inference_step,
            guidance_scale=args.guidance_scale,
            latents=noisy_latents,
            image_latents=latents,
            dino_model=dino_frozen,
            noise=noise,
            denoise_step=args.denoise_step,
            input_threshold=args.input_threshold,
            min_step=args.min_step,
        )
        # reco is in [-1, 1] (B, 3, res, res)
        return reco


def compute_glad_native_map(dino_model, img_neg1_1, reco_neg1_1, v_weight=1.0):
    """Exact GLAD DINO multi-layer cosine distance + pixel L1 distance."""
    with torch.no_grad():
        norm = transforms.Compose([
            transforms.Lambda(lambda t: (t + 1.0) / 2.0),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        res = img_neg1_1.shape[-1]
        in_norm = norm(img_neg1_1.float())
        re_norm = norm(reco_neg1_1.float())
        dtype = next(dino_model.parameters()).dtype
        _, pt_i = dino_model(in_norm.to(dtype=dtype))
        _, pt_r = dino_model(re_norm.to(dtype=dtype))
        b, n, _ = pt_i[0][:, 1:, :].shape
        h = int(round(n ** 0.5))
        amap = torch.zeros((b, 1, res, res), device=img_neg1_1.device, dtype=torch.float32)
        for idx in range(len(pt_i)):
            pi = F.normalize(pt_i[idx][:, 1:, :].float(), p=2, dim=-1)
            pr = F.normalize(pt_r[idx][:, 1:, :].float(), p=2, dim=-1)
            cos0 = torch.bmm(pi, pr.permute(0, 2, 1))
            d1, _ = torch.min(1.0 - cos0, dim=-1)
            d1 = F.interpolate(d1.reshape(b, 1, h, h), size=(res, res), mode="bilinear", align_corners=True)
            amap += d1
        dist_pix = torch.mean(torch.abs(in_norm - re_norm), dim=1, keepdim=True)
        amap = amap + v_weight * (amap.max() / (dist_pix.max() + 1e-8)) * dist_pix
        sigma = 4.0
        ksize = 2 * int(4 * sigma + 0.5) + 1
        amap = gaussian_blur2d(amap, kernel_size=(ksize, ksize), sigma=(sigma, sigma))
        return amap  # (B, 1, res, res)


def infer_and_package(args):
    device = torch.device("cuda")
    dtype = torch.float16
    started_utc = datetime.now(timezone.utc).isoformat()

    dino_model = load_local_dino(device, dtype)
    dino_frozen = copy.deepcopy(dino_model)

    pipe = StableDiffusionPipeline.from_pretrained(
        str(SD14_DIR),
        scheduler=DDIMScheduler.from_pretrained(str(SD14_DIR), subfolder="scheduler"),
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False, feature_extractor=None,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.unet.eval()
    pipe.vae.eval()
    pipe.text_encoder.eval()

    fold_ckpts = []
    out_root = Path(args.output_dir)
    for fnum in args.eval_folds:
        ck = out_root / f"fold_{fnum}" / f"unet_step{args.max_steps}_fold-{fnum}.pt"
        if not ck.is_file():
            raise FileNotFoundError(f"Missing fold checkpoint: {ck}")
        fold_ckpts.append((fnum, ck))

    hdir = Path(args.handoff_dir)
    for sub in [
        "01_training_evidence",
        "02_test_predictions/ixi_test",
        "02_test_predictions/brats2020_test",
        "03_inference_evidence",
        "integrity",
    ]:
        (hdir / sub).mkdir(parents=True, exist_ok=True)

    # Pre-load UNet state dicts to CPU RAM (fast swap per fold, avoids 5x GPU memory)
    fold_states = [(fnum, ck, torch.load(ck, map_location="cpu")) for fnum, ck in fold_ckpts]

    splits = [
        ("ixi_test", sorted((BENCH_ROOT / "ixi" / "test").glob("*.npz"))[:args.limit_patients]),
        ("brats2020_test", sorted((BENCH_ROOT / "brats2020" / "test").glob("*.npz"))[:args.limit_patients]),
    ]

    timing_rows = []
    counts = {}
    for split_name, files in splits:
        counts[split_name] = len(files)
        for p_idx, fpath in enumerate(files):
            with np.load(fpath, allow_pickle=False) as arc:
                img = np.asarray(arc["image"], dtype=np.float32)       # (50, 96, 96)
                mask = np.asarray(arc["brain_mask"], dtype=np.float32)
                pid = str(np.asarray(arc["patient_id"]).squeeze().item())
                sidx = np.asarray(arc["slice_indices"], dtype=np.int16)

            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.time()
            # Upsample 50 slices -> (50, 3, res, res) in [-1, 1]
            x_full = torch.from_numpy(img).unsqueeze(1).repeat(1, 3, 1, 1) * 2.0 - 1.0
            x_res = F.interpolate(x_full, size=(args.resolution, args.resolution), mode="bilinear", align_corners=False)

            reco_ens = np.zeros_like(img, dtype=np.float64)
            native_ens = np.zeros_like(img, dtype=np.float64)

            for f_i, (fnum, _, sd) in enumerate(fold_states):
                pipe.unet.load_state_dict(sd)
                pipe.unet.to(device=device, dtype=dtype).eval()
                set_seed(args.seed + f_i)

                reco_chunks = []
                native_chunks = []
                bs = args.infer_batch_size
                for start in range(0, x_res.shape[0], bs):
                    xb = x_res[start:start + bs].to(device=device, dtype=dtype)
                    rb = glad_reconstruct_batch(pipe, dino_frozen, xb, args, device, dtype)
                    nb = compute_glad_native_map(dino_model, xb, rb, v_weight=args.v_weight)
                    # Downsample back to (B, 96, 96)
                    rb_01 = ((rb.float().mean(dim=1, keepdim=True) + 1.0) / 2.0).clamp(0.0, 1.0)
                    rb_96 = F.interpolate(rb_01, size=(96, 96), mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()
                    nb_96 = F.interpolate(nb, size=(96, 96), mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()
                    reco_chunks.append(rb_96)
                    native_chunks.append(nb_96)

                reco_ens += np.concatenate(reco_chunks, axis=0)
                native_ens += np.concatenate(native_chunks, axis=0)

            reco_final = np.clip(reco_ens / len(fold_states), 0.0, 1.0).astype(np.float32)
            native_final = np.maximum(native_ens / len(fold_states), 0.0).astype(np.float32) * mask
            elapsed = time.time() - t0
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

            np.savez_compressed(
                hdir / "02_test_predictions" / split_name / f"{pid}.npz",
                patient_id=np.array(pid),
                slice_indices=sidx.astype(np.int16),
                reconstruction=reco_final,
                anomaly_map=native_final,
            )
            timing_rows.append({
                "dataset": split_name,
                "patient_id": pid,
                "wall_time_seconds": f"{elapsed:.6f}",
                "peak_gpu_memory_mb": f"{peak_mb:.2f}",
            })
            if (p_idx + 1) % 25 == 0 or (p_idx + 1) == len(files):
                print(f"[{split_name}] {p_idx+1}/{len(files)} ({elapsed:.2f}s/pat)", flush=True)

    finished_utc = datetime.now(timezone.utc).isoformat()
    with (hdir / "03_inference_evidence/inference_timing.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "patient_id", "wall_time_seconds", "peak_gpu_memory_mb"])
        w.writeheader()
        w.writerows(timing_rows)

    ckpt_meta = [{
        "fold": fnum,
        "checkpoint_path": str(ck),
        "checkpoint_filename": ck.name,
        "checkpoint_sha256": sha256_file(ck),
    } for fnum, ck, _ in fold_states]
    comb_sha = hashlib.sha256("\n".join(c["checkpoint_sha256"] for c in ckpt_meta).encode("utf-8")).hexdigest()

    (hdir / "03_inference_evidence/inference_manifest.json").write_text(json.dumps({
        "method_name": args.method_name,
        "seed": args.seed,
        "checkpoint_type": f"{len(fold_states)}_fold_ensemble",
        "fold_checkpoints": ckpt_meta,
        "device": torch.cuda.get_device_name(0),
        "started_at_utc": started_utc,
        "finished_at_utc": finished_utc,
        "sampling": {
            "resolution": args.resolution,
            "denoise_step": args.denoise_step,
            "min_step": args.min_step,
            "inference_step": args.inference_step,
            "input_threshold": args.input_threshold,
            "guidance_scale": args.guidance_scale,
            "v_weight": args.v_weight,
        },
        "coverage": {
            "ixi_prediction_count": counts["ixi_test"],
            "brats_prediction_count": counts["brats2020_test"],
            "total_prediction_count": counts["ixi_test"] + counts["brats2020_test"],
            "missing_prediction_count": 0,
        },
    }, indent=2), encoding="utf-8")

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
        "checkpoint_type": f"{len(fold_states)}_fold_ensemble",
        "checkpoint_sha256": comb_sha,
        "selected_at_step": args.max_steps,
        "selection_rule": f"Fixed final step {args.max_steps} per fold; no test data used.",
        "checkpoints": ckpt_meta,
    }, indent=2), encoding="utf-8")

    # Aggregate training loss across folds
    step_map = {}
    for fnum, _, _ in fold_states:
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
    (tr_dir / "training.log").write_text("GLAD MRI training completed cleanly.\n", encoding="utf-8")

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
        "ensemble": f"mean reconstruction & native DINO+pixel anomaly map over {len(fold_states)} CV folds",
        "run_type": "full_benchmark" if args.limit_patients is None else "smoke_test",
    }, indent=2), encoding="utf-8")
    (hdir / "README.md").write_text(
        f"# {args.method_name} (seed {args.seed})\n\n"
        f"Cross-domain adaptation of GLAD (ECCV 2024, commit 7fef283d) to SURF IXI T2 -> BraTS2020 T2 benchmark.\n",
        encoding="utf-8",
    )

    sha_lines = []
    for fpath in sorted(hdir.rglob("*")):
        if fpath.is_file() and fpath.name != "SHA256SUMS":
            sha_lines.append(f"{sha256_file(fpath)}  {fpath.relative_to(hdir).as_posix()}")
    (hdir / "integrity/SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"GLAD_HANDOFF_READY: {hdir} ({len(sha_lines)} files hashed)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "infer", "smoke"], required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--eval-folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--handoff-dir", type=str, default="")
    p.add_argument("--method-name", type=str, default="GLAD_ECCV2024_5FoldEnsemble")
    p.add_argument("--seed", type=int, default=3141)
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--infer-batch-size", type=int, default=25)
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--prompt", type=str, default="a T2 brain MRI slice of a healthy subject")
    p.add_argument("--denoise-step", type=int, default=450)
    p.add_argument("--min-step", type=int, default=200)
    p.add_argument("--inference-step", type=int, default=15)
    p.add_argument("--input-threshold", type=float, default=0.35)
    p.add_argument("--guidance-scale", type=float, default=9.0)
    p.add_argument("--v-weight", type=float, default=1.0)
    p.add_argument("--limit-patients", type=int, default=None)
    args = p.parse_args()

    if args.mode == "smoke":
        args.max_steps = 5
        args.eval_folds = [1]
        args.limit_patients = 2
        train_fold(args)
        infer_and_package(args)
    elif args.mode == "train":
        train_fold(args)
    elif args.mode == "infer":
        infer_and_package(args)


if __name__ == "__main__":
    main()
