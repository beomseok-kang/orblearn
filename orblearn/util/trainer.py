import json
import math
import os
import time

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LinearLR, ReduceLROnPlateau, SequentialLR

from .dataset import UNITS

LOSSES = {
    "smoothl1": torch.nn.SmoothL1Loss(),
    "l1": torch.nn.L1Loss(),
    "mse": torch.nn.MSELoss(),
}


def warmup_cosine(optimizer, warmup_epochs, max_epochs, lr_min=0.0):
    """OrbNet-Equi's schedule: linear warmup to the max lr, then cosine annealing; stepped per epoch."""
    warmup_epochs = max(int(warmup_epochs), 1)
    warmup = LinearLR(optimizer, start_factor=1.0 / warmup_epochs, total_iters=warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, max(max_epochs - warmup_epochs, 1), eta_min=lr_min)
    return SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_epochs])


def warmup_cosine_per_step(optimizer, warmup_steps, total_steps, lr_min_ratio=0.0, start_factor=0.0):
    """Linear warmup from start_factor * lr over warmup_steps, then cosine to lr_min; stepped every batch."""
    def factor(step):
        if step < warmup_steps:
            return start_factor + (1 - start_factor) * (step + 1) / warmup_steps
        progress = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
        return lr_min_ratio + (1 - lr_min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, factor)


def fit_element_shifts(model, dataset, normalize=False):
    """
    Initialise the head's per-element biases from a linear fit on the training targets and,
    if normalize, its output scale from the std of what the fit leaves unexplained.
    """
    if model.head_name == "dipole":
        if normalize:
            model.head.scale.fill_(float(np.std(dataset.labels)))
        return
    targets = dataset.labels - (dataset.baselines if model.delta else 0)
    intensive = model.head_name == "attention"
    if getattr(model.head, "charge_shift", None) is not None:
        residual = fit_element_and_charge_shifts(model.head, dataset, targets)
    else:
        residual = model.head.shift.fit(dataset.element_counts, targets, intensive=intensive)
    if normalize:
        model.head.scale.fill_(float(np.std(residual)))


@torch.no_grad()
def fit_element_and_charge_shifts(head, dataset, targets, elements=(1, 6, 7, 8, 9)):
    """Joint least squares of targets on element counts and a one-hot of the charges in the training set."""
    charges = np.unique(dataset.charges)
    onehot = (dataset.charges[:, None] == charges[None, :]).astype(np.float64)
    x = torch.as_tensor(np.concatenate([dataset.element_counts, onehot], axis=1), dtype=torch.float64)
    y = torch.as_tensor(targets, dtype=torch.float64).reshape(-1, 1)
    coef = torch.linalg.lstsq(x, y, driver="gelsd").solution.squeeze(1)
    head.shift.shift.weight[list(elements), 0] = coef[:len(elements)].to(head.shift.shift.weight.dtype)
    weight = head.charge_shift.shift.weight
    weight[torch.as_tensor(charges) + head.charge_shift.max_charge, 0] = coef[len(elements):].to(weight.dtype)
    return (y.squeeze(1) - x @ coef).numpy()


class Trainer:
    def __init__(self, model, config, device, ema_model=None):
        """ema_model: a second instance of the same architecture, required if config.optim.ema_decay is set."""
        self.model = model.to(device)
        self.config = config
        self.device = device
        opt = config.optim
        optimizer_class = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[opt.optimizer]
        params = model.parameters()
        if opt.weight_decay > 0:
            # The fitted per-element shifts are tens of hartree; decoupled decay shrinks them far faster than
            # Adam's ~lr-sized steps can restore them, so the rest of the network ends up chasing a drifting offset.
            fitted = ("head.shift.", "head.charge_shift.")
            shifts = [p for name, p in model.named_parameters() if name.startswith(fitted)]
            others = [p for name, p in model.named_parameters() if not name.startswith(fitted)]
            params = [{"params": others}, {"params": shifts, "weight_decay": 0.0}]
        self.optimizer = optimizer_class(params, lr=opt.lr, eps=opt.eps, weight_decay=opt.weight_decay)
        self.scheduler = None  # built in fit(), once the number of steps per epoch is known
        self.ema = None
        if opt.ema_decay is not None:
            # A separate instance rather than AveragedModel, whose deepcopy fails on NequIP's TorchScript functions
            self.ema = ema_model.to(device)
            self.ema.load_state_dict(self.model.state_dict())
            self.ema.requires_grad_(False)
        self.loss_fn = LOSSES[opt.loss]
        self.report_scale = UNITS[config.data.report_unit] / UNITS[config.data.unit]
        os.makedirs(config.save_dir, exist_ok=True)
        self.log_path = os.path.join(config.save_dir, "train.log")

    def eval_model(self):
        return self.ema if self.ema is not None else self.model

    @torch.no_grad()
    def update_ema(self):
        """Exponential moving average of parameters and floating-point buffers."""
        weight = 1 - self.config.optim.ema_decay
        for ema_value, value in zip(self.ema.state_dict().values(), self.model.state_dict().values()):
            if ema_value.is_floating_point():
                ema_value.lerp_(value, weight)
            else:
                ema_value.copy_(value)

    def build_scheduler(self, steps_per_epoch):
        opt = self.config.optim
        if opt.scheduler == "plateau":
            return ReduceLROnPlateau(self.optimizer, factor=opt.plateau_factor, patience=opt.plateau_patience)
        if opt.scheduler_interval == "epoch":
            return warmup_cosine(self.optimizer, opt.warmup_epochs, opt.max_epochs, opt.lr_min)
        return warmup_cosine_per_step(self.optimizer, max(int(opt.warmup_epochs * steps_per_epoch), 1),
                                      opt.max_epochs * steps_per_epoch, opt.lr_min / opt.lr, opt.warmup_start_factor)

    def log(self, message):
        print(message, flush=True)
        with open(self.log_path, "a") as f:
            f.write(message + "\n")

    def run_epoch(self, loader, train):
        model = self.model if train else self.eval_model()
        model.train(train)
        total_loss, total_abs, n = 0.0, 0.0, 0
        for batch in loader:
            batch = batch.to(self.device)
            with torch.set_grad_enabled(train):
                pred = model(batch)
                loss = self.loss_fn(pred, batch.y)
            if train:
                self.optimizer.zero_grad()
                loss.backward()
                if self.config.optim.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.optim.max_grad_norm)
                self.optimizer.step()
                if self.ema is not None:
                    self.update_ema()
                if self.config.optim.scheduler_interval == "step" and self.config.optim.scheduler != "plateau":
                    self.scheduler.step()
            total_loss += loss.item() * batch.num_graphs
            total_abs += (pred.detach() - batch.y).abs().sum().item()
            n += batch.num_graphs
        return total_loss / n, total_abs / n * self.report_scale

    def save_checkpoint(self, epoch, best_val, history):
        """Everything needed to continue training after the job is stopped; written atomically."""
        state = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                 "scheduler": self.scheduler.state_dict(), "epoch": epoch, "best_val": best_val, "history": history,
                 "torch_rng": torch.get_rng_state()}
        if self.ema is not None:
            state["ema"] = self.ema.state_dict()
        if torch.cuda.is_available():
            state["cuda_rng"] = torch.cuda.get_rng_state_all()
        path = os.path.join(self.config.save_dir, "checkpoint.pt")
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)

    def load_checkpoint(self):
        """Restore from checkpoint.pt if present; returns (first epoch to run, best_val, history)."""
        path = os.path.join(self.config.save_dir, "checkpoint.pt")
        if not os.path.exists(path):
            return 0, math.inf, []
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if self.ema is not None:
            self.ema.load_state_dict(state["ema"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if "cuda_rng" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
        self.log(f"resumed from checkpoint after epoch {state['epoch']}")
        return state["epoch"] + 1, state["best_val"], state["history"]

    def fit(self, train_loader, val_loader, time_budget=None):
        """
        Train to max_epochs, resuming from save_dir/checkpoint.pt if it exists. With time_budget (seconds),
        stop before an epoch that might not finish within it. Returns (best val MAE, whether training finished).
        """
        fit_start = time.time()
        unit = self.config.data.report_unit
        self.scheduler = self.build_scheduler(len(train_loader))
        first_epoch, best_val, history = self.load_checkpoint()
        longest_epoch = 0.0
        epoch = first_epoch - 1
        for epoch in range(first_epoch, self.config.optim.max_epochs):
            if time_budget is not None and time.time() - fit_start + 1.2 * longest_epoch > time_budget:
                self.log(f"time budget reached before epoch {epoch}; resume from checkpoint.pt")
                return best_val, False
            start = time.time()
            train_loss, train_mae = self.run_epoch(train_loader, train=True)
            train_time = time.time() - start
            val_loss, val_mae = self.run_epoch(val_loader, train=False)
            lr = self.optimizer.param_groups[0]["lr"]
            if self.config.optim.scheduler == "plateau":
                self.scheduler.step(val_loss)
            elif self.config.optim.scheduler_interval == "epoch":
                self.scheduler.step()
            if not np.isfinite(train_loss):
                self.log(f"epoch {epoch}: non-finite training loss, stopping")
                break
            if val_mae < best_val:
                best_val = val_mae
                torch.save({"model": self.eval_model().state_dict(), "epoch": epoch},
                           os.path.join(self.config.save_dir, "best.pt"))
            history.append(dict(epoch=epoch, lr=lr, train_loss=train_loss, train_mae=train_mae, val_loss=val_loss,
                                val_mae=val_mae, train_time=train_time))
            self.log(f"epoch {epoch:4d} lr {lr:.2e} train loss {train_loss:.4f} MAE {train_mae:.3f} {unit} | "
                     f"val MAE {val_mae:.3f} {unit} | train {train_time:.1f}s, total {time.time() - start:.1f}s")
            self.save_checkpoint(epoch, best_val, history)
            longest_epoch = max(longest_epoch, time.time() - start)
        torch.save({"model": self.eval_model().state_dict(), "epoch": epoch},
                   os.path.join(self.config.save_dir, "last.pt"))
        with open(os.path.join(self.config.save_dir, "history.json"), "w") as f:
            json.dump(history, f)
        return best_val, True

    def test(self, loader):
        checkpoint = torch.load(os.path.join(self.config.save_dir, "best.pt"), map_location=self.device, weights_only=True)
        self.eval_model().load_state_dict(checkpoint["model"])
        _, test_mae = self.run_epoch(loader, train=False)
        self.log(f"test MAE {test_mae:.4f} {self.config.data.report_unit} (best-val checkpoint, epoch {checkpoint['epoch']})")
        return test_mae, checkpoint["epoch"]
