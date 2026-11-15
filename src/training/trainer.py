"""Generic training loop shared by the MLP-PINN and (later) KAN-PINN: checkpointing,
resume, mixed precision (CUDA only), periodic validation, and console/W&B logging.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import torch


@dataclass
class TrainerConfig:
    max_epochs_adam: int = 20000
    max_iters_lbfgs: int = 2000
    lr_adam: float = 1e-3
    log_every: int = 100
    val_every: int = 500
    checkpoint_every: int = 1000
    checkpoint_dir: str = "results/checkpoints"
    resume_from: Optional[str] = None
    mixed_precision: bool = False
    device: str = "cpu"
    use_wandb: bool = False
    wandb_project: str = "clm-kan-cardiac"
    run_name: str = "mlp_pinn"


class _NoOpScaler:
    """Stand-in for torch.cuda.amp.GradScaler when mixed precision is off or
    there's no CUDA device -- keeps the Adam loop free of device branching.
    """

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        optimizer.step()

    def update(self) -> None:
        pass


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        cfg: TrainerConfig,
        step_fn: Callable[[], dict],
        val_fn: Optional[Callable[[], dict]] = None,
    ):
        """step_fn() runs one training step and returns a dict of scalar-loss
        tensors (with a 'total' key to back-propagate). val_fn(), if given, is
        called every cfg.val_every steps and returns a dict of scalar metrics.
        """
        self.model = model.to(cfg.device)
        self.cfg = cfg
        self.step_fn = step_fn
        self.val_fn = val_fn
        self.global_step = 0
        self.history: list[dict] = []

        self._use_amp = cfg.mixed_precision and cfg.device == "cuda"
        self.scaler = torch.cuda.amp.GradScaler() if self._use_amp else _NoOpScaler()

        self._logger = None
        if cfg.use_wandb:
            import wandb

            self._logger = wandb
            self._logger.init(project=cfg.wandb_project, name=cfg.run_name, config=cfg.__dict__)

        if cfg.resume_from:
            self.load_checkpoint(cfg.resume_from)

    def log(self, metrics: dict, prefix: str = "") -> None:
        if self._logger is not None:
            self._logger.log({f"{prefix}{k}": v for k, v in metrics.items()}, step=self.global_step)

    def save_checkpoint(self, optimizer: Optional[torch.optim.Optimizer] = None, tag: str = "latest") -> Path:
        ckpt_dir = Path(self.cfg.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"{self.cfg.run_name}_{tag}.pt"
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
                "global_step": self.global_step,
            },
            path,
        )
        return path

    def load_checkpoint(self, path: str, optimizer: Optional[torch.optim.Optimizer] = None) -> None:
        ckpt = torch.load(path, map_location=self.cfg.device)
        self.model.load_state_dict(ckpt["model_state"])
        if optimizer is not None and ckpt.get("optimizer_state") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        self.global_step = ckpt.get("global_step", 0)

    def run_adam(self, optimizer: torch.optim.Optimizer) -> None:
        for _ in range(self.cfg.max_epochs_adam):
            t0 = time.time()
            optimizer.zero_grad()

            with torch.autocast(device_type=self.cfg.device, enabled=self._use_amp):
                losses = self.step_fn()

            self.scaler.scale(losses["total"]).backward()
            self.scaler.step(optimizer)
            self.scaler.update()

            self.global_step += 1
            self._after_step(losses, optimizer, dt=time.time() - t0)

    def run_lbfgs(self, optimizer: torch.optim.LBFGS) -> None:
        for _ in range(self.cfg.max_iters_lbfgs):
            t0 = time.time()
            losses_holder: dict = {}

            def closure() -> torch.Tensor:
                optimizer.zero_grad()
                losses = self.step_fn()
                losses_holder["losses"] = losses
                losses["total"].backward()
                return losses["total"]

            optimizer.step(closure)
            self.global_step += 1
            self._after_step(losses_holder["losses"], optimizer, dt=time.time() - t0)

    def _after_step(self, losses: dict, optimizer: torch.optim.Optimizer, dt: float) -> None:
        scalars = {k: float(v.detach()) for k, v in losses.items()}
        self.history.append({"step": self.global_step, **scalars, "dt": dt})

        if self.global_step % self.cfg.log_every == 0:
            self.log(scalars, prefix="train/")
            msg = " ".join(f"{k}={v:.4e}" for k, v in scalars.items())
            print(f"[step {self.global_step}] {msg}")

        if self.val_fn is not None and self.global_step % self.cfg.val_every == 0:
            val_metrics = self.val_fn()
            self.log(val_metrics, prefix="val/")
            print(f"[step {self.global_step}] val: " + " ".join(f"{k}={v:.4e}" for k, v in val_metrics.items()))

        if self.global_step % self.cfg.checkpoint_every == 0:
            self.save_checkpoint(optimizer, tag="latest")
