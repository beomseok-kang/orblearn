import json
from typing import Dict, List, Optional

from pydantic import BaseModel


class DataConfig(BaseModel):
    h5_path: str
    split_path: str
    target: str = "U0"  # U0, homo, lumo, mu
    unit: str = "mhartree"  # training unit, see util.dataset.UNITS
    report_unit: str = "mev"
    orbital: bool = True
    matrices: List[str] = ["F", "P", "S", "H"]
    graph_matrices: Optional[List[str]] = None  # matrices that define the orbital graph; None = matrices
    edge_log_cutoff: float = 12.0
    basis: str = "gfn1"  # AO basis of the matrices, see modules.graph_loader.BASES
    baseline_group: str = "xtb"  # h5 group with the Delta baselines (energy, homo, lumo, dipole)
    input_norm: bool = False  # per-matrix input scaling fitted on training molecules (modules.input_norm)
    input_norm_molecules: Optional[int] = None  # fit on this many random training molecules (None = all)
    train_size: Optional[int] = None  # first N of the training split (sorted by gdb id unless train_subset_seed is set)
    train_subset_seed: Optional[int] = None  # if set, train_size takes the first N of a random permutation (nested in N)
    train_repeat: int = 1  # passes over the training subset per epoch, so small subsets get full-size epochs
    eval_size: Optional[int] = None  # first N of val and test; for timing and smoke tests only
    batch_size: int = 64
    num_workers: int = 4


class ModelConfig(BaseModel):
    backbone: str = "unite"
    head: str = "sum"  # sum, attention, dipole
    delta: bool = False
    normalize: bool = False  # scale the network output by the std of the training targets (after element shifts)
    kwargs: Dict = {}


class OptimConfig(BaseModel):
    # Defaults: OrbNet-Equi's QM9 recipe. Other backbones set their own (see examples/).
    optimizer: str = "adam"  # adam, adamw
    lr: float = 5e-4
    eps: float = 1e-4
    weight_decay: float = 0.0
    scheduler: str = "warmup_cosine"  # warmup_cosine, plateau
    scheduler_interval: str = "epoch"  # warmup_cosine stepped per "epoch" (OrbNet-Equi) or per "step"
    warmup_epochs: float = 100
    warmup_start_factor: float = 0.0  # per-step warmup starts at this fraction of lr
    lr_min: float = 0.0
    plateau_factor: float = 0.8
    plateau_patience: int = 50
    max_epochs: int = 300
    loss: str = "smoothl1"
    max_grad_norm: Optional[float] = None
    ema_decay: Optional[float] = None  # if set, validation, checkpoints and test use the EMA weights


class TrainConfig(BaseModel):
    run_name: str
    save_dir: str
    seed: int = 0
    device: str = "cuda"
    data: DataConfig
    model: ModelConfig = ModelConfig()
    optim: OptimConfig = OptimConfig()

    @classmethod
    def from_json(cls, path, overrides=None):
        with open(path) as f:
            raw = json.load(f)
        for key, value in (overrides or {}).items():
            node = raw
            *parents, leaf = key.split(".")
            for p in parents:
                node = node.setdefault(p, {})
            node[leaf] = value
        return cls(**raw)
