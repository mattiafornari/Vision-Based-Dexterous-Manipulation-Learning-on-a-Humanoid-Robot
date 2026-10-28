"""misc.py — seeding riproducibile e logger."""

from __future__ import annotations

import logging
import os
import random
import subprocess

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False, env=None):
    """Seed completo. `deterministic=True` rallenta: usalo per le run di tesi.

    Nota: il seed dell'env IsaacLab si passa via `env_cfg.seed`, non da qui —
    IsaacLab lo consuma alla costruzione della scena. `env` e' accettato solo
    per re-seedare un env gia' costruito, se serve.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True
    if env is not None and hasattr(env, "seed"):
        env.seed(seed)


def git_commit_hash(default: str = "unknown") -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:  # noqa: BLE001
        return default


class TensorboardLogger:
    def __init__(self, log_dir: str):
        from torch.utils.tensorboard import SummaryWriter

        self.w = SummaryWriter(log_dir)

    def log(self, d: dict, step: int):
        for k, v in d.items():
            self.w.add_scalar(k, v, step)

    def close(self):
        self.w.close()


class WandbLogger:
    def __init__(self, project: str, run_name: str, config: dict, log_dir: str):
        import wandb

        wandb.init(project=project, name=run_name, config=config, dir=log_dir)
        self.wandb = wandb
        self.tb = TensorboardLogger(log_dir)   # sempre anche TB: sopravvive ai crash

    def log(self, d: dict, step: int):
        self.wandb.log(d, step=step)
        self.tb.log(d, step)

    def close(self):
        self.tb.close()
        self.wandb.finish()


def make_logger(backend: str, log_dir: str, project: str = "g1-student", run_name: str = "",
                config: dict | None = None):
    """Fallback automatico a TensorBoard: W&B ha conflitti protobuf noti con lo
    stack Isaac Sim e non deve far cadere una run di ore."""
    if backend == "wandb":
        try:
            return WandbLogger(project, run_name, config or {}, log_dir)
        except Exception as e:  # noqa: BLE001
            logging.warning(f"W&B init fallita ({e}); fallback TensorBoard.")
    return TensorboardLogger(log_dir)