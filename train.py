"""
Train one OrbLearn model on QM9 and evaluate the best-validation checkpoint on the test split.

    python train.py --config config.json [--set optim.max_epochs=5 model.delta=true ...] [--time_budget_hours 45]

Resumes from save_dir/checkpoint.pt if present. If the time budget runs out first, exits with code 3
(no test evaluation) so the job script can resubmit; a run with results.json is not repeated.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from orblearn.models.wrappers import OrbLearnModel, build_backbone
from orblearn.modules.graph_loader import edge_shells
from orblearn.modules.input_norm import InputNormalizer
from orblearn.util.config import TrainConfig
from orblearn.util.dataset import QM9Orbital, load_split
from orblearn.util.trainer import Trainer, fit_element_shifts


def parse_overrides(items):
    overrides = {}
    for item in items:
        key, value = item.split("=", 1)
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
        overrides[key] = value
    return overrides


def input_normalizer(train_set, data, save_dir, seed):
    """Fit on unique training molecules, or reload the statistics of an earlier start of this run."""
    path = os.path.join(save_dir, "input_norm.pt")
    if os.path.exists(path):
        return InputNormalizer.from_state_dict(torch.load(path))
    unique = np.unique(train_set.rows, return_index=True)[1]
    if data.input_norm_molecules is not None:
        unique = np.random.default_rng(seed).permutation(unique)[: data.input_norm_molecules]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train_set, unique.tolist()), batch_size=None,
                                         num_workers=data.num_workers)
    normalizer = InputNormalizer.fit(loader, len(data.matrices))
    os.makedirs(save_dir, exist_ok=True)
    torch.save(normalizer.state_dict(), path)
    return normalizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], help="overrides like optim.max_epochs=5")
    parser.add_argument("--time_budget_hours", type=float, default=None)
    args = parser.parse_args()
    config = TrainConfig.from_json(args.config, parse_overrides(args.set))
    if os.path.exists(os.path.join(config.save_dir, "results.json")):
        print(f"{config.save_dir}/results.json exists; not rerunning")
        return

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")

    data = config.data

    def dataset(part):
        indices = load_split(data.split_path, part)
        if part == "train":
            if data.train_subset_seed is not None:
                indices = np.random.default_rng(data.train_subset_seed).permutation(indices)
            if data.train_size is not None:
                indices = indices[: data.train_size]
            indices = np.tile(indices, data.train_repeat)
        if part != "train" and data.eval_size is not None:
            indices = indices[: data.eval_size]
        return QM9Orbital(data.h5_path, indices, data.target, unit=data.unit, orbital=data.orbital,
                          matrices=data.matrices, edge_log_cutoff=data.edge_log_cutoff, name=part,
                          graph_matrices=data.graph_matrices, basis=data.basis, baseline_group=data.baseline_group)

    train_set, val_set, test_set = dataset("train"), dataset("val"), dataset("test")
    if data.input_norm:
        normalizer = input_normalizer(train_set, data, config.save_dir, config.seed)
        for part in (train_set, val_set, test_set):
            part.normalizer = normalizer
    loader_args = dict(batch_size=data.batch_size, num_workers=data.num_workers, persistent_workers=data.num_workers > 0)
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(val_set, **loader_args)
    test_loader = DataLoader(test_set, **loader_args)

    def build_model():
        backbone = build_backbone(config.model.backbone, n_matrices=len(data.matrices), orbital=data.orbital,
                                  edge_shells=edge_shells(data.basis), **config.model.kwargs)
        return OrbLearnModel(backbone, head=config.model.head, delta=config.model.delta)

    model = build_model()
    fit_element_shifts(model, train_set, normalize=config.model.normalize)

    ema_model = build_model() if config.optim.ema_decay is not None else None
    trainer = Trainer(model, config, device, ema_model=ema_model)
    trainer.log(config.model_dump_json(indent=1))
    trainer.log(f"train/val/test sizes {len(train_set)}/{len(val_set)}/{len(test_set)}, "
                f"parameters {sum(p.numel() for p in model.parameters())}, device {device}")
    time_budget = None if args.time_budget_hours is None else args.time_budget_hours * 3600
    best_val, finished = trainer.fit(train_loader, val_loader, time_budget)
    if not finished:
        sys.exit(3)
    test_mae, best_epoch = trainer.test(test_loader)
    with open(os.path.join(config.save_dir, "results.json"), "w") as f:
        json.dump(dict(best_val_mae=best_val, test_mae=test_mae, best_epoch=best_epoch,
                       unit=data.report_unit, config=config.model_dump()), f, indent=1)


if __name__ == "__main__":
    main()
