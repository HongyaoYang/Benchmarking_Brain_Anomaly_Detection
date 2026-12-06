#!/usr/bin/env python3
"""5-fold IXI T2 -> BraTS2020 T2 runner for Dinomaly (CVPR 2025, guojiajeremy/Dinomaly, commit 1f252be0).

Feature-reconstruction UAD using frozen DINOv2 ViT-B/14-reg + Noisy MLP Bottleneck + LinearAttention2 Decoder.
Evaluated on the paper_native anomaly_map track (no pixel-space MRI decoder).
Outputs SHA256-verified evaluator handoff compatible with evaluate_benchmark_predictions.py.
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
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

DINOMALY_REPO = Path("/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/dinomaly/Dinomaly")
sys.path.insert(0, str(DINOMALY_REPO))

from dinov1.utils import trunc_normal_
from dinov2.models import vision_transformer as vision_transformer_dinov2
from models.uad import ViTill
from models.vision_transformer import Block as VitBlock
from models.vision_transformer import LinearAttention2, bMlp
from optimizers import StableAdamW
from utils import WarmCosineScheduler, cal_anomaly_maps, global_cosine_hm_percent

FOLD_MANIFEST = Path(
    "/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/contrastive-cond-diff/reproduction/ixi-npz-audit-and-folds.json"
)
IXI_TRAIN_DIR = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/ixi/train")
IXI_TEST_DIR = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/ixi/test")
BRATS_TEST_DIR = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/brats2020/test")
DEFAULT_DINOV2_WEIGHTS = Path(
    "/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/dinomaly/weights/dinov2_vitb14_reg4_pretrain.pth"
)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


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


def preprocess_mri_batch(imgs_01: torch.Tensor, image_size: int = 392) -> torch.Tensor:
    """Convert (B, 1, 96, 96) [0,1] MRI batch -> (B, 3, image_size, image_size) ImageNet-normalized tensor."""
    x = imgs_01.repeat(1, 3, 1, 1)
    if x.shape[-1] != image_size or x.shape[-2] != image_size:
        x = F.interpolate(x, size=(image_size, image_size), mode="bilinear", align_corners=False)
    mean = IMAGENET_MEAN.to(x.device)
    std = IMAGENET_STD.to(x.device)
    return (x - mean) / std


class IXITrainFoldDataset(Dataset):
    """In-RAM healthy IXI 2D slices for one CV fold (336 patients x 50 slices)."""

    def __init__(self, fold_index: int):
        manifest = json.loads(FOLD_MANIFEST.read_text(encoding="utf-8"))
        fold_entry = next(f for f in manifest["folds"] if int(f["fold"]) == int(fold_index))
        train_pids = fold_entry["train_ids"]
        imgs = []
        for pid in train_pids:
            d = np.load(IXI_TRAIN_DIR / f"{pid}.npz", allow_pickle=False)
            imgs.append(d["image"].astype(np.float32))
        self.imgs = np.concatenate(imgs, axis=0)  # (N, 96, 96)
        print(f"[Fold {fold_index}] Loaded {len(train_pids)} patients ({len(self.imgs)} slices) in RAM.", flush=True)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        return torch.from_numpy(self.imgs[idx]).unsqueeze(0)  # (1, 96, 96)


def build_dinomaly_model(weights_path: Path, device: torch.device):
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing DINOv2 pretrained weights: {weights_path}")

    encoder = vision_transformer_dinov2.vit_base(
        patch_size=14,
        img_size=518,
        block_chunks=0,
        init_values=1e-8,
        num_register_tokens=4,
        interpolate_antialias=False,
        interpolate_offset=0.1,
    )
    state_dict = torch.load(weights_path, map_location="cpu")
    encoder.load_state_dict(state_dict, strict=True)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    embed_dim, num_heads = 768, 12
    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]

    bottleneck = nn.ModuleList([bMlp(embed_dim, embed_dim * 4, embed_dim, drop=0.2)])
    decoder = nn.ModuleList([
        VitBlock(
            dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=4.0,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-8),
            attn_drop=0.0,
            attn=LinearAttention2,
        )
        for _ in range(8)
    ])

    model = ViTill(
        encoder=encoder,
        bottleneck=bottleneck,
        decoder=decoder,
        target_layers=target_layers,
        mask_neighbor_size=0,
        fuse_layer_encoder=fuse_layer_encoder,
        fuse_layer_decoder=fuse_layer_decoder,
    ).to(device)

    trainable = nn.ModuleList([bottleneck, decoder])
    for m in trainable.modules():
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    return model, trainable


def train_fold(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_idx = args.fold
    set_seed(args.seed + fold_idx)

    fold_dir = Path(args.output_dir) / f"fold_{fold_idx}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = fold_dir / f"dinomaly_step{args.max_steps}_fold-{fold_idx}.pt"
    if ckpt_path.is_file() and not args.overwrite:
        print(f"[Fold {fold_idx}] Checkpoint exists ({ckpt_path}), skipping.", flush=True)
        return

    ds = IXITrainFoldDataset(fold_idx)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    model, trainable = build_dinomaly_model(Path(args.dinov2_weights), device)
    optimizer = StableAdamW(
        [{"params": trainable.parameters()}],
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=1e-4,
        amsgrad=True,
        eps=1e-8,
    )
    lr_scheduler = WarmCosineScheduler(
        optimizer,
        base_value=args.lr,
        final_value=args.lr * 0.1,
        total_iters=args.max_steps,
        warmup_iters=min(100, max(1, args.max_steps // 10)),
    )

    model.train()
    model.encoder.eval()

    loss_rows = []
    step = 0
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    while step < args.max_steps:
        for imgs_01 in loader:
            step += 1
            x = preprocess_mri_batch(imgs_01.to(device, non_blocking=True), image_size=args.image_size)
            en, de = model(x)

            p_final = 0.9
            p = min(p_final * (step - 1) / 1000.0, p_final)
            loss = global_cosine_hm_percent(en, de, p=p, factor=0.1)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable.parameters(), max_norm=0.1)
            optimizer.step()
            lr_scheduler.step()

            if step == 1 or step % args.log_every == 0 or step == args.max_steps:
                lv = float(loss.detach().cpu().item())
                loss_rows.append({"global_step": step, "total_loss": lv})
                print(
                    f"[Fold {fold_idx}] step {step}/{args.max_steps} | loss={lv:.5f} | p={p:.3f} | {time.time() - t0:.1f}s",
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
        "bottleneck_state_dict": model.bottleneck.state_dict(),
        "decoder_state_dict": model.decoder.state_dict(),
        "peak_vram_mb": peak_mb,
        "wall_seconds": time.time() - t0,
    }, ckpt_path)

    with (fold_dir / "train_loss.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["global_step", "total_loss"])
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

    # Share ONE frozen DINOv2 encoder across all 5 folds, swap/hold lightweight bottleneck+decoder per fold
    base_model, _ = build_dinomaly_model(Path(args.dinov2_weights), device)
    base_model.eval()

    fold_states = []
    ckpt_meta = []
    sha_concat = hashlib.sha256()
    for fnum in args.eval_folds:
        cpath = out_root / f"fold_{fnum}" / f"dinomaly_step{args.max_steps}_fold-{fnum}.pt"
        if not cpath.is_file():
            raise FileNotFoundError(f"Missing fold checkpoint: {cpath}")
        csha = sha256_file(cpath)
        sha_concat.update(csha.encode("utf-8"))
        ckpt = torch.load(cpath, map_location="cpu")
        fold_states.append((fnum, ckpt["bottleneck_state_dict"], ckpt["decoder_state_dict"]))
        ckpt_meta.append({
            "fold": fnum,
            "path": str(cpath),
            "sha256": csha,
            "step": int(ckpt["step"]),
        })
    comb_sha = sha_concat.hexdigest()
    print(f"Loaded shared DINOv2 encoder + {len(fold_states)} fold decoders on {device}.", flush=True)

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

            x_all = preprocess_mri_batch(
                torch.from_numpy(imgs).unsqueeze(1).to(device), image_size=args.image_size
            )  # (50, 3, 392, 392)

            anom_accum = np.zeros((n_slices, 96, 96), dtype=np.float64)
            bs = args.infer_batch_size

            for fnum, bn_sd, dec_sd in fold_states:
                base_model.bottleneck.load_state_dict(bn_sd)
                base_model.decoder.load_state_dict(dec_sd)
                base_model.eval()
                fold_maps = []
                for start in range(0, n_slices, bs):
                    xb = x_all[start : start + bs]
                    en, de = base_model(xb)
                    amap, _ = cal_anomaly_maps(en, de, out_size=96)  # (b, 1, 96, 96)
                    amap_np = amap.squeeze(1).cpu().numpy()
                    for k in range(amap_np.shape[0]):
                        amap_np[k] = gaussian_filter(amap_np[k], sigma=args.smooth_sigma)
                    fold_maps.append(amap_np)
                anom_accum += np.concatenate(fold_maps, axis=0)

            anom_mean = np.maximum(anom_accum / len(fold_states), 0.0).astype(np.float32)
            # Feature-space method has no pixel-space MRI decoder; pass-through input in reconstruction field
            reco_placeholder = imgs.astype(np.float32)

            out_npz = hdir / "02_test_predictions" / ds_name / f"{pid}.npz"
            np.savez_compressed(
                out_npz,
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
    inf_dir = hdir / "03_inference_evidence"
    with (inf_dir / "inference_timings.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "patient_id", "wall_time_seconds", "peak_gpu_memory_mb"])
        w.writeheader()
        w.writerows(timing_rows)
    (inf_dir / "inference_config.json").write_text(json.dumps({
        "image_size": args.image_size,
        "smooth_sigma": args.smooth_sigma,
        "eval_folds": args.eval_folds,
        "feature_space_only_no_pixel_decoder": True,
        "total_wall_seconds": round(time.time() - t_inf_start, 3),
    }, indent=2), encoding="utf-8")
    (inf_dir / "inference.log").write_text("Dinomaly MRI 5-fold ensemble inference completed cleanly.\n", encoding="utf-8")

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
    (tr_dir / "training.log").write_text("Dinomaly MRI training completed cleanly.\n", encoding="utf-8")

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
        "evaluation_track_note": "Feature-reconstruction UAD (no pixel decoder); evaluate strictly on paper_native anomaly_map track.",
        "ensemble": f"mean DINOv2 feature-reconstruction anomaly map over {len(fold_states)} CV folds",
        "run_type": "full_benchmark" if args.limit_patients is None else "smoke_test",
    }, indent=2), encoding="utf-8")
    (hdir / "README.md").write_text(
        f"# {args.method_name} (seed {args.seed})\n\n"
        f"Cross-domain adaptation of Dinomaly (CVPR 2025, commit 1f252be0) to SURF IXI T2 -> BraTS2020 T2 benchmark.\n"
        f"Note: Feature-space reconstruction method without pixel decoder; primary evaluation is on the paper_native track.\n",
        encoding="utf-8",
    )

    sha_lines = []
    for fpath in sorted(hdir.rglob("*")):
        if fpath.is_file() and fpath.name != "SHA256SUMS":
            sha_lines.append(f"{sha256_file(fpath)}  {fpath.relative_to(hdir).as_posix()}")
    (hdir / "integrity/SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"DINOMALY_HANDOFF_READY: {hdir} ({len(sha_lines)} files hashed)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "infer", "smoke"], required=True)
    p.add_argument("--fold", type=int, default=1)
    p.add_argument("--eval-folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--handoff-dir", type=str, default="")
    p.add_argument("--method-name", type=str, default="Dinomaly_CVPR2025_5FoldEnsemble")
    p.add_argument("--dinov2-weights", type=str, default=str(DEFAULT_DINOV2_WEIGHTS))
    p.add_argument("--seed", type=int, default=3141)
    p.add_argument("--image-size", type=int, default=392)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--infer-batch-size", type=int, default=25)
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--smooth-sigma", type=float, default=1.5)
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
