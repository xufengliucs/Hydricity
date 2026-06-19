import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytorch_lightning as pl
import torch
from torch_geometric.loader import DataLoader

from hydricity.data.data_io import load_all_dicts
from hydricity.data.datasets import HydricityPairDataset, QM9Dataset, collate_pair


class QM9DataModule(pl.LightningDataModule):
    """Lightning data module for QM9."""

    def __init__(self, data_config: Dict[str, Any]):
        super().__init__()
        self.data_config = data_config
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.target_stats = {"mean": 0.0, "std": 1.0}

    def setup(self, stage=None):
        common = {
            "root": self.data_config.get(
                "qm9_root",
                os.environ.get("HYDRICITY_QM9_ROOT", "data/qm9"),
            ),
            "target": self.data_config.get("target", "mu"),
            "train_split": self.data_config.get("train_split", 0.8),
            "val_split": self.data_config.get("val_split", 0.1),
            "test_split": self.data_config.get("test_split", 0.1),
            "seed": self.data_config.get("seed", 42),
        }
        self.train_dataset = QM9Dataset(split="train", **common)
        self.val_dataset = QM9Dataset(split="val", **common)
        self.test_dataset = QM9Dataset(split="test", **common)
        self.target_stats = (
            self.train_dataset.get_target_stats()
            if self.data_config.get("normalize_targets", False)
            else {"mean": 0.0, "std": 1.0}
        )

    def train_dataloader(self):
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val_dataset)

    def test_dataloader(self):
        return self._loader(self.test_dataset)

    def _loader(self, dataset, shuffle: bool = False):
        return DataLoader(
            dataset,
            batch_size=self.data_config.get("batch_size", 32),
            shuffle=shuffle,
            num_workers=self.data_config.get("num_workers", 4),
        )


class HydricityDataModule(pl.LightningDataModule):
    """Lightning data module for paired hydricity data."""

    def __init__(self, data_config: Dict[str, Any]):
        super().__init__()
        self.data_config = data_config
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.target_stats = {"mean": 0.0, "std": 1.0}

    def setup(self, stage=None):
        all_datasets = self._load_datasets()
        combined_dicts = self._combine_datasets(all_datasets)
        train_keys, val_keys, test_keys = self._split_molecules(all_datasets, combined_dicts)

        target_method = self.data_config.get("target_method", "wB97MV")
        base_method = self.data_config.get("base_method", "Freq")
        task_type = self.data_config.get("task_type", "hydricity")
        normalize = self.data_config.get("normalize_targets", False)

        stats_dataset = HydricityPairDataset(
            combined_dicts,
            target_method=target_method,
            base_method=base_method,
            task_type=task_type,
            split="train",
            split_keys=train_keys,
            normalize_targets=False,
        )
        self.target_stats = self._target_stats(stats_dataset) if normalize else {"mean": 0.0, "std": 1.0}

        dataset_kwargs = {
            "all_dicts": combined_dicts,
            "target_method": target_method,
            "base_method": base_method,
            "task_type": task_type,
            "normalize_targets": normalize,
            "target_stats": self.target_stats,
            "center_on_first_atom": self.data_config.get("center_on_first_atom", False),
        }
        self.train_dataset = HydricityPairDataset(split="train", split_keys=train_keys, **dataset_kwargs)
        self.val_dataset = HydricityPairDataset(split="val", split_keys=val_keys, **dataset_kwargs)
        self.test_dataset = HydricityPairDataset(split="test", split_keys=test_keys, **dataset_kwargs)

    def _load_datasets(self):
        paths = self.data_config.get("data_paths", [])
        if not paths:
            raise ValueError("No data paths specified")

        all_datasets = {}
        for path in paths:
            loaded = load_all_dicts(path)
            all_datasets.update(_as_dataset_map(loaded, Path(path).stem))

        selected = self.data_config.get("datasets")
        if selected:
            all_datasets = {key: value for key, value in all_datasets.items() if key in selected}
        return all_datasets

    @staticmethod
    def _combine_datasets(all_datasets):
        combined = {}
        for dataset_data in all_datasets.values():
            for folder, folder_data in dataset_data.items():
                combined.setdefault(folder, {}).update(folder_data)
        return combined

    def _split_molecules(self, all_datasets, combined_dicts):
        entries = _dataset_entries(all_datasets)
        strategy = self.data_config.get("split_strategy", "random")
        seed = self.data_config.get("seed", 42)

        if strategy == "sample":
            train_keys, test_keys = _sample_by_dataset(entries, self.data_config.get("mix_ratio", 0.1), seed)
            return _split_train_val(train_keys, self.data_config.get("val_split", 0.1), seed, test_keys)

        if strategy == "size":
            train_keys, test_keys = _split_by_size(
                entries,
                self.data_config.get("size_threshold", 12),
                self.data_config.get("mix_ratio", 0.1),
                seed,
            )
            return _split_train_val(train_keys, self.data_config.get("val_split", 0.1), seed, test_keys)

        if strategy == "scaffold":
            train_keys, test_keys = _split_by_scaffold(
                entries,
                self.data_config.get("primary_dataset", "toluene"),
                self.data_config.get("primary_fraction", self.data_config.get("toluene_frac", 1.0)),
                self.data_config.get("mix_ratio", 0.1),
                seed,
            )
            return _split_train_val(train_keys, self.data_config.get("val_split", 0.1), seed, test_keys)

        train_datasets = self.data_config.get("train_datasets")
        val_datasets = self.data_config.get("val_datasets")
        test_datasets = self.data_config.get("test_datasets")

        if train_datasets or val_datasets or test_datasets:
            return (
                self._keys_for_datasets(all_datasets, train_datasets),
                self._keys_for_datasets(all_datasets, val_datasets),
                self._keys_for_datasets(all_datasets, test_datasets),
            )

        rng = np.random.default_rng(seed)
        keys = sorted({(folder, mol) for folder, folder_data in combined_dicts.items() for mol in folder_data})
        rng.shuffle(keys)
        n_total = len(keys)
        n_train = int(self.data_config.get("train_split", 0.8) * n_total)
        n_val = int(self.data_config.get("val_split", 0.1) * n_total)
        return (
            set(keys[:n_train]),
            set(keys[n_train:n_train + n_val]),
            set(keys[n_train + n_val:]),
        )

    @staticmethod
    def _keys_for_datasets(all_datasets, dataset_names):
        keys = set()
        for dataset_name in dataset_names or []:
            if dataset_name not in all_datasets:
                continue
            for folder, folder_data in all_datasets[dataset_name].items():
                keys.update((folder, mol) for mol in folder_data)
        return keys

    @staticmethod
    def _target_stats(dataset):
        if len(dataset) == 0:
            return {"mean": 0.0, "std": 1.0}
        values = torch.stack([data.y.squeeze() for data in dataset.data_list])
        return {"mean": values.mean().item(), "std": values.std(unbiased=False).item() or 1.0}

    def train_dataloader(self):
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val_dataset)

    def test_dataloader(self):
        return self._loader(self.test_dataset)

    def _loader(self, dataset, shuffle: bool = False):
        return DataLoader(
            dataset,
            batch_size=self.data_config.get("batch_size", 32),
            shuffle=shuffle,
            collate_fn=collate_pair,
            num_workers=self.data_config.get("num_workers", 4),
        )


def _as_dataset_map(data: Dict[str, Any], fallback_name: str) -> Dict[str, Dict[str, Any]]:
    if _looks_like_folder_map(data):
        return {_clean_dataset_name(fallback_name): data}
    return data


def _looks_like_folder_map(data: Dict[str, Any]) -> bool:
    if not data:
        return False
    first_value = next(iter(data.values()))
    if not isinstance(first_value, dict) or not first_value:
        return False
    first_molecule = next(iter(first_value.values()))
    return isinstance(first_molecule, dict) and (
        "geometry" in first_molecule
        or any(method in first_molecule for method in ("Freq", "CPCMX", "wB97MV"))
    )


def _clean_dataset_name(name: str) -> str:
    name = name.replace(".pkl", "")
    for prefix in ("all_dicts_",):
        if name.startswith(prefix):
            name = name[len(prefix):]
    for suffix in ("_with_geometry", "_processed"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    return name


def _dataset_entries(all_datasets: Dict[str, Any]) -> List[Dict[str, Any]]:
    entries = []
    for dataset, folders in all_datasets.items():
        for folder, molecules in folders.items():
            for molecule, mol_data in molecules.items():
                entries.append(
                    {
                        "dataset": dataset,
                        "key": (folder, molecule),
                        "num_atoms": _num_atoms(mol_data),
                    }
                )
    return entries


def _num_atoms(mol_data: Dict[str, Any]) -> int:
    geometry = mol_data.get("geometry")
    if not geometry:
        for method in ("wB97MV", "CPCMX", "Freq"):
            if method in mol_data:
                geometry = mol_data[method]
                break
    hydride = geometry.get("hydride", {}) if geometry else {}
    return len(hydride.get("atoms", []))


def _sample_by_dataset(entries: List[Dict[str, Any]], fraction: float, seed: int):
    rng = np.random.default_rng(seed)
    train_keys = set()
    test_keys = set()
    for dataset in sorted({entry["dataset"] for entry in entries}):
        dataset_entries = [entry for entry in entries if entry["dataset"] == dataset]
        indices = np.arange(len(dataset_entries))
        rng.shuffle(indices)
        n_train = min(len(indices), max(1, int(round(len(indices) * fraction)))) if len(indices) else 0
        train_idx = set(indices[:n_train])
        for index, entry in enumerate(dataset_entries):
            (train_keys if index in train_idx else test_keys).add(entry["key"])
    return train_keys, test_keys


def _split_by_size(entries: List[Dict[str, Any]], threshold: int, mix_ratio: float, seed: int):
    rng = np.random.default_rng(seed)
    small = [entry["key"] for entry in entries if entry["num_atoms"] <= threshold]
    large_entries = [entry for entry in entries if entry["num_atoms"] > threshold]
    indices = np.arange(len(large_entries))
    rng.shuffle(indices)
    n_mix = int(len(indices) * mix_ratio)
    mixed = {large_entries[index]["key"] for index in indices[:n_mix]}
    train_keys = set(small) | mixed
    all_keys = {entry["key"] for entry in entries}
    return train_keys, all_keys - train_keys


def _split_by_scaffold(entries: List[Dict[str, Any]], primary_dataset: str, primary_fraction: float, mix_ratio: float, seed: int):
    rng = np.random.default_rng(seed)
    primary = primary_dataset.lower()
    train_keys = set()
    all_keys = {entry["key"] for entry in entries}
    for dataset in sorted({entry["dataset"] for entry in entries}):
        dataset_entries = [entry for entry in entries if entry["dataset"] == dataset]
        fraction = primary_fraction if dataset.lower() == primary else mix_ratio
        indices = np.arange(len(dataset_entries))
        rng.shuffle(indices)
        n_pick = min(len(indices), int(round(len(indices) * fraction)))
        train_keys.update(dataset_entries[index]["key"] for index in indices[:n_pick])
    return train_keys, all_keys - train_keys


def _split_train_val(train_keys, val_fraction: float, seed: int, test_keys):
    train_keys = sorted(train_keys)
    rng = np.random.default_rng(seed)
    rng.shuffle(train_keys)
    n_val = int(len(train_keys) * val_fraction)
    val_keys = set(train_keys[:n_val])
    final_train_keys = set(train_keys[n_val:])
    return final_train_keys, val_keys, set(test_keys)
