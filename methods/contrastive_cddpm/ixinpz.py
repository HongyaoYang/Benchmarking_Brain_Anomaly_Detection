from pathlib import Path
import json

import numpy as np
import torch
import torchio as tio
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset


class IXINPZDataset(Dataset):
    def __init__(self, root, ids, slice_mode, split, random_slice=True):
        self.root = Path(root)
        self.ids = [str(item) for item in ids]
        self.slice_mode = bool(slice_mode)
        self.split = split
        self.random_slice = bool(random_slice)
        self._cache = {}

    def __len__(self):
        return len(self.ids)

    def _load(self, patient_id):
        if patient_id in self._cache:
            return self._cache[patient_id]
        path = self.root / (patient_id + ".npz")
        with np.load(path, allow_pickle=False) as archive:
            image = np.asarray(archive["image"], dtype=np.float32)
            brain_mask = np.asarray(archive["brain_mask"], dtype=np.float32)
            stored_id = np.asarray(archive["patient_id"]).squeeze().item()
            slice_indices = np.asarray(archive["slice_indices"], dtype=np.int64)
        if str(stored_id) != patient_id:
            raise ValueError(f"Patient ID mismatch: {path.name} vs {stored_id}")
        if image.shape != (50, 96, 96) or brain_mask.shape != image.shape:
            raise ValueError(f"Unexpected image or mask shape in {path}: {image.shape}")
        if slice_indices.shape != (image.shape[0],):
            raise ValueError(f"Unexpected slice index shape in {path}: {slice_indices.shape}")
        if not np.isfinite(image).all() or not np.isfinite(brain_mask).all():
            raise ValueError(f"Non-finite values found in {path}")
        if image.min() < -1e-6 or image.max() > 1.000001:
            raise ValueError(f"Image intensity outside [0, 1] in {path}")
        if not np.isin(brain_mask, (0, 1)).all():
            raise ValueError(f"Brain mask is not binary in {path}")
        image = torch.from_numpy(image.transpose(1, 2, 0).copy()).unsqueeze(0)
        brain_mask = torch.from_numpy(brain_mask.transpose(1, 2, 0).copy()).unsqueeze(0)
        result = (image, brain_mask, slice_indices)
        self._cache[patient_id] = result
        return result

    def __getitem__(self, index):
        patient_id = self.ids[index]
        volume, brain_mask, slice_indices = self._load(patient_id)
        if self.slice_mode:
            if self.random_slice:
                slice_index = int(torch.randint(volume.shape[-1], (1,)).item())
            else:
                slice_index = volume.shape[-1] // 2
            volume = volume[..., slice_index:slice_index + 1]
            brain_mask = brain_mask[..., slice_index:slice_index + 1]
            original = volume[..., 0]
            source_slice = int(slice_indices[slice_index])
        else:
            original = volume
            source_slice = -1
        sample = {
            "vol": {tio.DATA: volume},
            "mask": {tio.DATA: brain_mask},
            "orig": original,
            "ID": patient_id,
            "ind": torch.tensor([source_slice], dtype=torch.long),
        }
        if self.split in ("val_eval", "test_eval"):
            sample.update({
                "Dataset": "IXI",
                "stage": self.split.split("_")[0],
                "age": torch.tensor(-1.0),
                "label": torch.tensor(0, dtype=torch.long),
                "seg_available": torch.tensor(False),
                "vol_orig": {tio.DATA: volume},
                "mask_orig": {tio.DATA: brain_mask},
                "seg_orig": {tio.DATA: torch.zeros_like(volume)},
            })
        return sample


class IXINPZ(LightningDataModule):
    def __init__(self, cfg, fold=None):
        super().__init__()
        self.cfg = cfg
        self.root = Path(cfg.data_root).expanduser()
        self.manifest_path = Path(cfg.fold_manifest).expanduser()
        self.fold_index = int(0 if fold is None else fold) + 1
        self.batch_size = int(cfg.get("batch_size", 8))
        self.num_workers = int(cfg.get("num_workers", 4))
        with self.manifest_path.open() as handle:
            self.manifest = json.load(handle)
        if self.manifest.get("status") != "PASS":
            raise ValueError(f"IXI manifest is not PASS: {self.manifest_path}")
        if Path(self.manifest["data_root"]).resolve() != self.root.resolve():
            raise ValueError("Configured IXI root does not match audited manifest")
        selected = [
            item for item in self.manifest["folds"]
            if int(item["fold"]) == self.fold_index
        ]
        if len(selected) != 1:
            raise ValueError(f"Fold {self.fold_index} is not in the manifest")
        self.train_ids = selected[0]["train_ids"]
        self.val_ids = selected[0]["val_ids"]
        self.slice_mode = cfg.get("spatialDims", "2D") == "2D"
        self.random_slice = bool(cfg.get("random_slice", True))

    def setup(self, stage=None):
        if hasattr(self, "train"):
            return
        train_root = self.root / "train"
        test_root = self.root / "test"
        self.train = IXINPZDataset(
            train_root, self.train_ids, self.slice_mode, "train", self.random_slice
        )
        self.val = IXINPZDataset(
            train_root, self.val_ids, self.slice_mode, "val", self.random_slice
        )
        self.val_eval = IXINPZDataset(
            train_root, self.val_ids, False, "val_eval", False
        )
        self.test_eval = IXINPZDataset(
            test_root, [path.stem for path in sorted(test_root.glob("*.npz"))], False, "test_eval", False
        )

    def _loader(self, dataset, batch_size, shuffle=False, drop_last=False):
        return DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            shuffle=shuffle,
            drop_last=drop_last,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self):
        return self._loader(
            self.train,
            self.batch_size,
            shuffle=True,
            drop_last=bool(self.cfg.get("droplast", False)),
        )

    def val_dataloader(self):
        return self._loader(self.val, self.batch_size)

    def val_eval_dataloader(self):
        return self._loader(self.val_eval, batch_size=1)

    def test_eval_dataloader(self):
        return self._loader(self.test_eval, batch_size=1)
