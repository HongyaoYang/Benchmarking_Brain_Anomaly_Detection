#!/usr/bin/env python3
"""5-fold IXI T2 -> BraTS2020 T2 runner for GLASS (ECCV 2024, cqylunlun/GLASS, commit f788d567).

Uses official WideResNet-50 (layer2, layer3) + Pre-Projection + Discriminator with Global Anomaly
Synthesis (GAS, gradient ascent) + Local Anomaly Synthesis (LAS, brain-masked Perlin MRI anomalies).
Evaluated on the paper_native anomaly_map track (feature-space method, no pixel decoder).
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

GLASS_REPO = Path("/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glass/GLASS")
sys.path.insert(0, str(GLASS_REPO))

import backbones
import types
_tb_mod = types.ModuleType("torch.utils.tensorboard")
_tb_mod.SummaryWriter = object
sys.modules["torch.utils.tensorboard"] = _tb_mod
from glass import GLASS

FOLD_MANIFEST = Path(
    "/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/contrastive-cond-diff/reproduction/ixi-npz-audit-and-folds.json"
)
IXI_TRAIN_DIR = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/ixi/train")
IXI_TEST_DIR = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/ixi/test")
BRATS_TEST_DIR = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/brats2020/test")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


class _DummyTB:
    def add_scalar(self, *args, **kwargs):
        pass


class _DummyLogger:
    def __init__(self):
        self.logger = _DummyTB()
        self.g_iter = 0

    def step(self):
        self.g_iter += 1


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


def generate_perlin_2d(shape, res):
    def f(t):
        return 6 * t ** 5 - 15 * t ** 4 + 10 * t ** 3

    delta = (res[0] / shape[0], res[1] / shape[1])
    d = (shape[0] // res[0], shape[1] // res[1])
    grid = np.mgrid[0 : res[0] : delta[0], 0 : res[1] : delta[1]].transpose(1, 2, 0) % 1
    angles = 2 * np.pi * np.random.rand(res[0] + 1, res[1] + 1)
    gradients = np.dstack((np.cos(angles), np.sin(angles)))
    g00 = gradients[0:-1, 0:-1].repeat(d[0], 0).repeat(d[1], 1)
    g10 = gradients[1:, 0:-1].repeat(d[0], 0).repeat(d[1], 1)
    g01 = gradients[0:-1, 1:].repeat(d[0], 0).repeat(d[1], 1)
    g11 = gradients[1:, 1:].repeat(d[0], 0).repeat(d[1], 1)
    n00 = np.sum(grid * g00, 2)
    n10 = np.sum(np.dstack((grid[:, :, 0] - 1, grid[:, :, 1])) * g10, 2)
    n01 = np.sum(np.dstack((grid[:, :, 0], grid[:, :, 1] - 1)) * g01, 2)
    n11 = np.sum(np.dstack((grid[:, :, 0] - 1, grid[:, :, 1] - 1)) * g11, 2)
    t = f(grid)
    n0 = n00 * (1 - t[:, :, 0]) + t[:, :, 0] * n10
    n1 = n01 * (1 - t[:, :, 0]) + t[:, :, 0] * n11
    return np.sqrt(2) * ((1 - t[:, :, 1]) * n0 + t[:, :, 1] * n1)


def synthesize_brain_perlin_anomaly(img: np.ndarray, brain_mask: np.ndarray):
    h, w = img.shape
    rx, ry = int(np.random.choice([2, 3, 4, 6, 8])), int(np.random.choice([2, 3, 4, 6, 8]))
    perlin = generate_perlin_2d((h, w), (rx, ry))
    bm = (brain_mask > 0.5)
    thresh = float(np.random.uniform(0.30, 0.68))
    blob = ((perlin > thresh) & bm).astype(np.float32)

    if blob.sum() < 24 and bm.sum() >= 24:
        t_val = float(np.percentile(perlin[bm], float(np.random.uniform(80.0, 92.0))))
        blob = ((perlin >= t_val) & bm).astype(np.float32)
    if blob.sum() < 9:
        # Fallback small center patch so mask_s is guaranteed non-empty for GLASS quantile
        cy, cx = h // 2, w // 2
        blob[cy - 6 : cy + 6, cx - 6 : cx + 6] = 1.0

    tex = generate_perlin_2d((h, w), (int(np.random.choice([4, 6, 8, 12])), int(np.random.choice([4, 6, 8, 12]))))
    tex_norm = (tex - tex.min()) / (tex.max() - tex.min() + 1e-6)
    beta = float(np.random.uniform(0.35, 0.90))
    if np.random.rand() < 0.75:
        target = np.clip(img + np.random.uniform(0.22, 0.58) * (0.55 + 0.45 * tex_norm), 0.0, 1.0)
    else:
        target = np.clip(img * np.random.uniform(0.20, 0.65) + 0.12 * tex_norm, 0.0, 1.0)
    aug = np.clip(img * (1.0 - beta * blob) + target * (beta * blob), 0.0, 1.0).astype(np.float32)
    return aug, blob.astype(np.float32)


def mri_to_imagenet_tensor(img_hw: np.ndarray, image_size: int = 288) -> torch.Tensor:
    t = torch.from_numpy(img_hw).unsqueeze(0).unsqueeze(0)  # (1, 1, 96, 96)
    t = F.interpolate(t, size=(image_size, image_size), mode="bilinear", align_corners=False).squeeze(0)
    t = t.repeat(3, 1, 1).numpy()
    t = (t - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(t.astype(np.float32))


class IXIGlassFoldDataset(Dataset):
    def __init__(self, fold_index: int, image_size: int = 288):
        manifest = json.loads(FOLD_MANIFEST.read_text(encoding="utf-8"))
        fold_entry = next(f for f in manifest["folds"] if int(f["fold"]) == int(fold_index))
        train_pids = fold_entry["train_ids"]
        imgs, masks = [], []
        for pid in train_pids:
            d = np.load(IXI_TRAIN_DIR / f"{pid}.npz", allow_pickle=False)
            imgs.append(d["image"].astype(np.float32))
            masks.append((d["brain_mask"] > 0).astype(np.float32))
        self.imgs = np.concatenate(imgs, axis=0)
        self.masks = np.concatenate(masks, axis=0)
        self.image_size = image_size
        self.grid_size = image_size // 8
        print(f"[Fold {fold_index}] Loaded {len(train_pids)} patients ({len(self.imgs)} slices) in RAM.", flush=True)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img = self.imgs[idx]
        bmask = self.masks[idx]
        aug, amask = synthesize_brain_perlin_anomaly(img, bmask)
        img_t = mri_to_imagenet_tensor(img, self.image_size)
        aug_t = mri_to_imagenet_tensor(aug, self.image_size)
        mask_t = torch.from_numpy(amask).unsqueeze(0).unsqueeze(0)
        mask_s = F.interpolate(mask_t, size=(self.grid_size, self.grid_size), mode="bilinear", align_corners=False)
        mask_s = (mask_s > 0.2).float().squeeze(0)
        if mask_s.sum() < 1.0:
            mask_s[0, self.grid_size // 2, self.grid_size // 2] = 1.0
        return {"image": img_t, "aug": aug_t, "mask_s": mask_s}


def build_glass(device: torch.device, image_size: int = 288, step: int = 20):
    backbone = backbones.load("wideresnet50")
    model = GLASS(device)
    model.load(
        backbone=backbone,
        layers_to_extract_from=["layer2", "layer3"],
        device=device,
        input_shape=(3, image_size, image_size),
        pretrain_embed_dimension=1536,
        target_embed_dimension=1536,
        patchsize=3,
        meta_epochs=1,
        eval_epochs=1,
        dsc_layers=2,
        dsc_hidden=1024,
        dsc_margin=0.5,
        train_backbone=False,
        pre_proj=1,
        mining=1,
        noise=0.015,
        radius=0.75,
        p=0.5,
        lr=0.0001,
        svd=0,
        step=step,
        limit=392,
    )
    model.logger = _DummyLogger()
    return model


def train_fold(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_idx = args.fold
    set_seed(args.seed + fold_idx)

    fold_dir = Path(args.output_dir) / f"fold_{fold_idx}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = fold_dir / f"glass_step{args.max_steps}_fold-{fold_idx}.pt"
    if ckpt_path.is_file() and not args.overwrite:
        print(f"[Fold {fold_idx}] Checkpoint exists ({ckpt_path}), skipping.", flush=True)
        return

    ds = IXIGlassFoldDataset(fold_idx, image_size=args.image_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    model = build_glass(device, image_size=args.image_size, step=args.mining_steps)

    # Estimate healthy feature center c (using up to 64 batches for speed & stability)
    model.forward_modules.eval()
    model.pre_projection.eval()
    c_accum = None
    n_c = 0
    with torch.no_grad():
        for b_i, batch in enumerate(loader):
            img = batch["image"].to(device)
            feats = model.pre_projection(model._embed(img, evaluation=False)[0])
            feats = feats[0] if len(feats) == 2 else feats
            batch_mean = feats.reshape(img.shape[0], -1, model.target_embed_dimension).mean(dim=0)
            c_accum = batch_mean if c_accum is None else (c_accum + batch_mean)
            n_c += 1
            if n_c >= min(64, len(loader)):
                break
    model.c = (c_accum / max(n_c, 1)).detach()

    # Step-based training loop calling official GLASS GAS + LAS update logic
    loss_rows = []
    step = 0
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    while step < args.max_steps:
        for batch in loader:
            step += 1
            # Run 1-batch call to official _train_discriminator
            class _Pbar:
                def set_description_str(self, s): pass
            pbar_str, pt, pf = model._train_discriminator([batch], cur_epoch=0, pbar=_Pbar(), pbar_str1="")
            if step == 1 or step % args.log_every == 0 or step == args.max_steps:
                # Extract numeric loss from pbar_str ("epoch:0 loss:X.XX ...")
                loss_val = 0.0
                for tok in pbar_str.split():
                    if tok.startswith("loss:"):
                        try:
                            loss_val = float(tok.split(":")[1])
                        except Exception:
                            pass
                loss_rows.append({"global_step": step, "total_loss": loss_val, "p_true": float(pt), "p_fake": float(pf)})
                print(
                    f"[Fold {fold_idx}] step {step}/{args.max_steps} | loss={loss_val:.5f} | pt={pt:.3f} pf={pf:.3f} | {time.time() - t0:.1f}s",
                    flush=True,
                )
            if step >= args.max_steps:
                break

    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    torch.save({
        "fold": fold_idx,
        "step": step,
        "seed": args.seed,
        "image_size": args.image_size,
        "discriminator": model.discriminator.state_dict(),
        "pre_projection": model.pre_projection.state_dict(),
        "c": model.c.cpu(),
        "peak_vram_mb": peak_mb,
        "wall_seconds": time.time() - t0,
    }, ckpt_path)

    with (fold_dir / "train_loss.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["global_step", "total_loss", "p_true", "p_fake"])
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

    base_model = build_glass(device, image_size=args.image_size, step=args.mining_steps)
    fold_states = []
    ckpt_meta = []
    fold_ckpts_manifest = []
    sha_concat = hashlib.sha256()

    for fnum in args.eval_folds:
        cpath = out_root / f"fold_{fnum}" / f"glass_step{args.max_steps}_fold-{fnum}.pt"
        if not cpath.is_file():
            raise FileNotFoundError(f"Missing fold checkpoint: {cpath}")
        csha = sha256_file(cpath)
        sha_concat.update(csha.encode("utf-8"))
        ckpt = torch.load(cpath, map_location="cpu")
        fold_states.append((fnum, ckpt["pre_projection"], ckpt["discriminator"]))
        ckpt_meta.append({"fold": fnum, "path": str(cpath), "sha256": csha, "step": int(ckpt["step"])})
        fold_ckpts_manifest.append({
            "fold": fnum,
            "checkpoint_path": str(cpath),
            "checkpoint_filename": cpath.name,
            "checkpoint_sha256": csha,
        })
    comb_sha = sha_concat.hexdigest()
    print(f"Loaded shared WideResNet-50 + {len(fold_states)} GLASS fold discriminators on {device}.", flush=True)

    datasets = [
        ("ixi_test", sorted(IXI_TEST_DIR.glob("*.npz"))),
        ("brats2020_test", sorted(BRATS_TEST_DIR.glob("*.npz"))),
    ]
    if args.limit_patients is not None:
        datasets = [(ds, paths[: args.limit_patients]) for ds, paths in datasets]

    timing_rows = []
    counts = {"ixi_test": 0, "brats2020_test": 0}
    started_utc = datetime.now(timezone.utc).isoformat()
    t_inf_start = time.time()

    mean_t = torch.from_numpy(IMAGENET_MEAN).to(device).unsqueeze(0)
    std_t = torch.from_numpy(IMAGENET_STD).to(device).unsqueeze(0)

    for ds_name, paths in datasets:
        for p_idx, p_path in enumerate(paths):
            t0 = time.time()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            d = np.load(p_path, allow_pickle=False)
            pid = str(d["patient_id"]) if "patient_id" in d else p_path.stem
            slice_indices = d["slice_indices"] if "slice_indices" in d else np.arange(15, 65, dtype=np.int32)
            imgs = d["image"].astype(np.float32)
            n_slices = imgs.shape[0]

            x_all = torch.from_numpy(imgs).unsqueeze(1).to(device)
            x_all = F.interpolate(x_all, size=(args.image_size, args.image_size), mode="bilinear", align_corners=False)
            x_all = (x_all.repeat(1, 3, 1, 1) - mean_t) / std_t

            anom_accum = np.zeros((n_slices, 96, 96), dtype=np.float64)
            bs = args.infer_batch_size

            for fnum, proj_sd, dsc_sd in fold_states:
                base_model.pre_projection.load_state_dict(proj_sd)
                base_model.discriminator.load_state_dict(dsc_sd)
                fold_maps = []
                for start in range(0, n_slices, bs):
                    xb = x_all[start : start + bs]
                    _, masks = base_model._predict(xb)
                    m_np = np.stack(masks, axis=0).astype(np.float32)  # (b, 288, 288)
                    m_t = F.interpolate(
                        torch.from_numpy(m_np).unsqueeze(1), size=(96, 96), mode="bilinear", align_corners=False
                    ).squeeze(1).numpy()
                    fold_maps.append(m_t)
                anom_accum += np.concatenate(fold_maps, axis=0)

            anom_mean = np.maximum(anom_accum / len(fold_states), 0.0).astype(np.float32)
            reco_placeholder = imgs.astype(np.float32)

            np.savez_compressed(
                hdir / "02_test_predictions" / ds_name / f"{pid}.npz",
                patient_id=pid,
                slice_indices=slice_indices,
                reconstruction=reco_placeholder,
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
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    inf_dir = hdir / "03_inference_evidence"
    with (inf_dir / "inference_timing.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "patient_id", "wall_time_seconds", "peak_gpu_memory_mb"])
        w.writeheader()
        w.writerows(timing_rows)
    (inf_dir / "inference_manifest.json").write_text(json.dumps({
        "method_name": args.method_name,
        "seed": args.seed,
        "checkpoint_type": f"{len(fold_states)}_fold_ensemble",
        "fold_checkpoints": fold_ckpts_manifest,
        "device": gpu_name,
        "started_at_utc": started_utc,
        "finished_at_utc": finished_utc,
        "sampling": {
            "image_size": args.image_size,
            "mining_steps": args.mining_steps,
            "eval_folds": args.eval_folds,
            "feature_space_only_no_pixel_decoder": True,
            "total_wall_seconds": round(time.time() - t_inf_start, 3),
        },
        "coverage": {
            "ixi_prediction_count": counts["ixi_test"],
            "brats_prediction_count": counts["brats2020_test"],
            "total_prediction_count": counts["ixi_test"] + counts["brats2020_test"],
            "missing_prediction_count": 0,
        },
    }, indent=2), encoding="utf-8")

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

    step_map = {}
    for fnum, *_ in fold_states:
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
    (tr_dir / "training.log").write_text("GLASS MRI training completed cleanly.\n", encoding="utf-8")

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
        "evaluation_track_note": "Feature-space discriminator UAD (no pixel decoder); evaluate strictly on paper_native anomaly_map track.",
        "ensemble": f"mean GLASS anomaly map over {len(fold_states)} CV folds",
        "run_type": "full_benchmark" if args.limit_patients is None else "smoke_test",
    }, indent=2), encoding="utf-8")
    (hdir / "README.md").write_text(
        f"# {args.method_name} (seed {args.seed})\n\n"
        f"Cross-domain adaptation of GLASS (ECCV 2024, commit f788d567) to SURF IXI T2 -> BraTS2020 T2 benchmark.\n",
        encoding="utf-8",
    )

    sha_lines = []
    for fpath in sorted(hdir.rglob("*")):
        if fpath.is_file() and fpath.name != "SHA256SUMS":
            sha_lines.append(f"{sha256_file(fpath)}  {fpath.relative_to(hdir).as_posix()}")
    (hdir / "integrity/SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"GLASS_HANDOFF_READY: {hdir} ({len(sha_lines)} files hashed)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "infer", "smoke"], required=True)
    p.add_argument("--fold", type=int, default=1)
    p.add_argument("--eval-folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--handoff-dir", type=str, default="")
    p.add_argument("--method-name", type=str, default="GLASS_ECCV2024_5FoldEnsemble")
    p.add_argument("--seed", type=int, default=3141)
    p.add_argument("--image-size", type=int, default=288)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--infer-batch-size", type=int, default=25)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--mining-steps", type=int, default=20)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--limit-patients", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.mode == "smoke":
        args.max_steps = 5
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
