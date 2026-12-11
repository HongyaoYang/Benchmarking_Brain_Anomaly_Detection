#!/usr/bin/env python3
"""Unified 5-Fold IXI T2 -> BraTS2020 T2 Runner for RD++ (CVPR 2023).

Official repository: tientrandinh/Revisiting-Reverse-Distillation
Pinned commit: 7f2ceb7c87e602617b8600e1a498f7ef7f5247d6
Protocol:
  - Train pool: IXI T2 420 healthy patients, 5 patient-level folds (336 train / 84 val)
  - Slices: (50, 96, 96) z=15..64 in [0,1], resized to 256x256 3-ch ImageNet-normalized
  - Training: Frozen WideResNet-50 encoder + MultiProjectionLayer (official Simplex noise
    corruption, Revisit_RDLoss, weight_proj=0.2) + BN + de_wide_resnet50_2 decoder
  - Validation selection: Lowest validation distillation loss on fold's 84 healthy IXI patients
  - Inference: 5-fold ensemble on IXI test158 (158) + BraTS2020 test369 (369) = 527 patients
  - Handoff: SHA256-verified evaluator contract (paper_native track)
"""

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader, Dataset

# Exact unified benchmark paths
FOLD_MANIFEST = Path(
    "/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/contrastive-cond-diff/reproduction/ixi-npz-audit-and-folds.json"
)
IXI_TRAIN_DIR = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/ixi/train")
IXI_TEST_DIR = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/ixi/test")
BRATS_TEST_DIR = Path("/gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data/brats2020/test")
RDPP_REPO = Path("/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/rdpp/Revisiting-Reverse-Distillation")

NATIVE_HW = 96
IMG_SIZE = 256
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Add official RD++ repo to sys.path
sys.path.insert(0, str(RDPP_REPO))
from dataset.noise import Simplex_CLASS
from model.de_resnet import de_wide_resnet50_2
from model.resnet import wide_resnet50_2
from utils.utils_train import MultiProjectionLayer, Revisit_RDLoss, loss_fucntion


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def slice_to_rgb256(slc: np.ndarray) -> np.ndarray:
    resized = cv2.resize(slc, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    return np.stack([resized, resized, resized], axis=-1).astype(np.float32)


def normalize_rgb(rgb: np.ndarray) -> torch.Tensor:
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm.transpose(2, 0, 1).copy()).float()


class RDPPMRISliceDataset(Dataset):
    """Healthy IXI slice dataset with official RD++ Simplex noise corruption."""

    def __init__(self, patient_ids: list[str], add_noise: bool = True):
        self.add_noise = add_noise
        self.simplex = Simplex_CLASS()
        imgs = []
        for pid in patient_ids:
            d = np.load(IXI_TRAIN_DIR / f"{pid}.npz", allow_pickle=False)
            imgs.append(d["image"].astype(np.float32))
        self.slices = np.concatenate(imgs, axis=0)  # (N_slices, 96, 96)

    def __len__(self) -> int:
        return len(self.slices)

    def __getitem__(self, idx: int):
        slc = self.slices[idx]
        rgb = slice_to_rgb256(slc)
        img_normal = normalize_rgb(rgb)
        if not self.add_noise:
            return img_normal
        # Official RD++ Simplex noise corruption (dataset/dataset.py)
        size = IMG_SIZE
        h_noise = np.random.randint(10, int(size // 8))
        w_noise = np.random.randint(10, int(size // 8))
        start_h = np.random.randint(1, size - h_noise)
        start_w = np.random.randint(1, size - w_noise)
        simplex_noise = self.simplex.rand_3d_octaves((3, h_noise, w_noise), 6, 0.6)
        init_zero = np.zeros((size, size, 3), dtype=np.float32)
        init_zero[start_h:start_h + h_noise, start_w:start_w + w_noise, :] = (
            0.2 * simplex_noise.transpose(1, 2, 0).astype(np.float32)
        )
        img_noise = normalize_rgb(rgb + init_zero)
        return img_normal, img_noise


def get_fold_pids(fold: int) -> tuple[list[str], list[str]]:
    manifest = json.loads(FOLD_MANIFEST.read_text(encoding="utf-8"))
    fold_entry = next(f for f in manifest["folds"] if int(f["fold"]) == int(fold))
    return list(fold_entry["train_ids"]), list(fold_entry["val_ids"])


def cal_anomaly_map_batch(fs_list: list[torch.Tensor], ft_list: list[torch.Tensor], out_size: int = 256) -> np.ndarray:
    """Batched exact RD++ cosine distance map (amap_mode='a', gaussian_filter sigma=4)."""
    bsz = fs_list[0].shape[0]
    anomaly_map = torch.zeros((bsz, 1, out_size, out_size), device=fs_list[0].device, dtype=torch.float32)
    for fs, ft in zip(fs_list, ft_list):
        a_map = 1.0 - F.cosine_similarity(fs, ft, dim=1).unsqueeze(1)
        a_map = F.interpolate(a_map, size=(out_size, out_size), mode="bilinear", align_corners=True)
        anomaly_map += a_map
    amap_np = anomaly_map.squeeze(1).detach().cpu().numpy()  # (B, 256, 256)
    out = np.zeros((bsz, NATIVE_HW, NATIVE_HW), dtype=np.float32)
    for i in range(bsz):
        sm = gaussian_filter(amap_np[i], sigma=4)
        out[i] = cv2.resize(sm.astype(np.float32), (NATIVE_HW, NATIVE_HW), interpolation=cv2.INTER_LINEAR)
    return np.maximum(out, 0.0)


@torch.no_grad()
def evaluate_val_loss(encoder, proj_layer, bn, decoder, val_loader, device) -> float:
    proj_layer.eval()
    bn.eval()
    decoder.eval()
    losses = []
    for imgs in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        inputs = encoder(imgs)
        features = proj_layer(inputs)
        outputs = decoder(bn(features))
        loss = loss_fucntion(inputs, outputs)
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else float("inf")


def train_one_fold(fold: int, args, run_dir: Path, device: torch.device) -> dict:
    fold_seed = args.seed + fold * 100
    seed_everything(fold_seed)
    t0 = time.time()

    train_pids, val_pids = get_fold_pids(fold)
    if args.smoke:
        train_pids = train_pids[:4]
        val_pids = val_pids[:2]

    print(f"[RD++ Fold {fold}] Loading {len(train_pids)} train / {len(val_pids)} val IXI patients...", flush=True)
    train_ds = RDPPMRISliceDataset(train_pids, add_noise=True)
    val_ds = RDPPMRISliceDataset(val_pids, add_noise=False)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=args.num_workers,
        pin_memory=True, drop_last=False,
    )

    encoder, bn = wide_resnet50_2(pretrained=True)
    encoder = encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False
    bn = bn.to(device)
    decoder = de_wide_resnet50_2(pretrained=False).to(device)
    proj_layer = MultiProjectionLayer(base=64).to(device)
    proj_loss_fn = Revisit_RDLoss()

    optimizer_proj = torch.optim.Adam(proj_layer.parameters(), lr=args.proj_lr, betas=(0.5, 0.999))
    optimizer_distill = torch.optim.Adam(
        list(decoder.parameters()) + list(bn.parameters()), lr=args.distill_lr, betas=(0.5, 0.999)
    )
    optimizer_proj.zero_grad()
    optimizer_distill.zero_grad()

    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"fold_{fold}_best.pt"

    best_val_loss = float("inf")
    best_step = 0
    step = 0
    accum = args.accum_steps
    running_distill = 0.0
    running_proj = 0.0
    log_count = 0

    data_iter = iter(train_loader)
    while step < args.max_steps:
        try:
            img, img_noise = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            img, img_noise = next(data_iter)

        proj_layer.train()
        bn.train()
        decoder.train()

        img = img.to(device, non_blocking=True)
        img_noise = img_noise.to(device, non_blocking=True)

        with torch.no_grad():
            inputs = encoder(img)
            inputs_noise = encoder(img_noise)

        feature_space_noise, feature_space = proj_layer(inputs, features_noise=inputs_noise)
        l_proj = proj_loss_fn(inputs_noise, feature_space_noise, feature_space)
        outputs = decoder(bn(feature_space))
        l_distill = loss_fucntion(inputs, outputs)
        loss = (l_distill + args.weight_proj * l_proj) / accum
        loss.backward()

        step += 1
        running_distill += float(l_distill.item())
        running_proj += float(l_proj.item())
        log_count += 1

        if step % accum == 0 or step == args.max_steps:
            optimizer_proj.step()
            optimizer_distill.step()
            optimizer_proj.zero_grad()
            optimizer_distill.zero_grad()

        if step % args.val_every == 0 or step == args.max_steps:
            val_loss = evaluate_val_loss(encoder, proj_layer, bn, decoder, val_loader, device)
            avg_d = running_distill / max(log_count, 1)
            avg_p = running_proj / max(log_count, 1)
            running_distill = 0.0
            running_proj = 0.0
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
                        "bn": bn.state_dict(),
                        "decoder": decoder.state_dict(),
                        "proj_layer": proj_layer.state_dict(),
                    },
                    best_ckpt,
                )
                improved = " *BEST*"
            print(
                f"[RD++ Fold {fold}] step={step}/{args.max_steps} "
                f"train_distill={avg_d:.5f} train_proj={avg_p:.5f} val_distill={val_loss:.5f}{improved}",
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
def run_ensemble_inference(folds: list[int], args, run_dir: Path, handoff_dir: Path, device: torch.device) -> None:
    encoder, _ = wide_resnet50_2(pretrained=True)
    encoder = encoder.to(device).eval()

    fold_models = []
    for fold in folds:
        ckpt = torch.load(run_dir / "checkpoints" / f"fold_{fold}_best.pt", map_location=device)
        _, bn = wide_resnet50_2(pretrained=False)
        bn = bn.to(device).eval()
        bn.load_state_dict(ckpt["bn"])
        decoder = de_wide_resnet50_2(pretrained=False).to(device).eval()
        decoder.load_state_dict(ckpt["decoder"])
        proj_layer = MultiProjectionLayer(base=64).to(device).eval()
        proj_layer.load_state_dict(ckpt["proj_layer"])
        fold_models.append((proj_layer, bn, decoder))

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

    timing_rows = []
    zeros_rec = np.zeros((50, NATIVE_HW, NATIVE_HW), dtype=np.float32)

    all_jobs = [("ixi_test158", ixi_out, ixi_files), ("brats2020_test369", brats_out, brats_files)]
    t_inf_start = time.time()
    for split_name, out_dir, flist in all_jobs:
        print(f"[RD++ Infer] Running {split_name} ({len(flist)} patients, {len(fold_models)}-fold ensemble)...", flush=True)
        for idx, npz_path in enumerate(flist):
            t0 = time.time()
            pid = npz_path.stem
            d = np.load(npz_path, allow_pickle=False)
            vol = d["image"].astype(np.float32)  # (50, 96, 96)
            slice_indices = d["slice_indices"].astype(np.int32) if "slice_indices" in d else np.arange(15, 65, dtype=np.int16)

            batch_tensors = torch.stack([normalize_rgb(slice_to_rgb256(vol[i])) for i in range(vol.shape[0])], dim=0)
            batch_tensors = batch_tensors.to(device, non_blocking=True)

            inputs = encoder(batch_tensors)
            amap_sum = np.zeros((vol.shape[0], NATIVE_HW, NATIVE_HW), dtype=np.float32)
            for proj_layer, bn, decoder in fold_models:
                features = proj_layer(inputs)
                outputs = decoder(bn(features))
                amap_sum += cal_anomaly_map_batch(inputs, outputs, out_size=IMG_SIZE)
            amap = (amap_sum / len(fold_models)).astype(np.float32)
            assert amap.shape == (50, NATIVE_HW, NATIVE_HW), f"Unexpected shape {amap.shape}"
            assert np.all(np.isfinite(amap)), f"Non-finite anomaly_map for {pid}"

            np.savez_compressed(
                out_dir / f"{pid}.npz",
                patient_id=str(pid),
                slice_indices=slice_indices,
                reconstruction=zeros_rec,
                anomaly_map=amap,
            )
            dt = time.time() - t0
            timing_rows.append({
                "split": split_name,
                "patient_id": pid,
                "num_slices": int(vol.shape[0]),
                "inference_seconds": round(dt, 4),
            })
            if (idx + 1) % 50 == 0 or (idx + 1) == len(flist):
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
        "method_name": "RDpp_CVPR2023",
        "paper": "Tien et al., Revisiting Reverse Distillation for Anomaly Detection, CVPR 2023",
        "repo": "https://github.com/tientrandinh/Revisiting-Reverse-Distillation",
        "commit": "7f2ceb7c87e602617b8600e1a498f7ef7f5247d6",
        "track": "paper_native",
        "has_pixel_reconstruction": False,
        "folds": folds,
        "seed": args.seed,
        "backbone": "wide_resnet50_2",
        "image_size": IMG_SIZE,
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
        json.dumps({"method": "RDpp_CVPR2023", "args": vars(args), "folds": fold_results}, indent=2)
    )

    man_dir = handoff_dir / "00_manifest"
    man_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "method": "RDpp_CVPR2023",
        "track": "paper_native",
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
    print(f"[RD++ Handoff] Wrote {len(lines)} SHA256 entries to {checksum_file}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--seed", type=int, default=3141)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--accum_steps", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=5000)
    parser.add_argument("--val_every", type=int, default=500)
    parser.add_argument("--proj_lr", type=float, default=0.001)
    parser.add_argument("--distill_lr", type=float, default=0.005)
    parser.add_argument("--weight_proj", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip_train", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    handoff_name = (
        f"handoff_RDpp_CVPR2023_Smoke_seed_{args.seed}"
        if args.smoke
        else f"handoff_RDpp_CVPR2023_5FoldEnsemble_seed_{args.seed}"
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
        print("RDPP_SMOKE_NPZ_SCHEMA_ALL_PASS", flush=True)
    else:
        print("RDPP_FORMAL_5FOLD_HANDOFF_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
