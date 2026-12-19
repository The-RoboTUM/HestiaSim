# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO that keeps exactly one checkpoint per run, rewritten every N % of the training.

Why the algorithm and not the runner: Isaac Lab's ``isaaclab train --rl_library rsl_rl`` only accepts the runner names
``"OnPolicyRunner"`` and ``"DistillationRunner"`` (``train_rsl_rl.py``), so a custom runner class cannot be selected.
RSL-RL itself resolves the *algorithm* from ``algorithm.class_name`` (``rsl_rl.utils.resolve_callable``), so this
class is selected with ``algorithm.class_name = "<this module>:PercentCheckpointPPO"`` (see ``rsl_rl_ppo_cfg.py``).

Behaviour (``checkpoint_percent_step`` = 10 by default, read from the runner cfg):

* RSL-RL's runner calls :meth:`PPO.update` once per learning iteration; after 10 %, 20 %, ..., 100 % of the runner
  cfg's ``max_iterations`` (the value of ``--max_iterations``) the policy is saved as
  ``<log_dir>/model_<percent>pct.pt`` (for example ``model_10pct.pt``) and the previous one is deleted afterwards,
  so the run folder holds only the latest percent checkpoint;
* the file has the format of ``OnPolicyRunner.save()`` (``alg.save()`` + ``iter`` + ``infos``), so ``play``,
  ``--checkpoint latest`` and resuming work as with RSL-RL's own files;
* RSL-RL's runner still writes its own files: ``model_0.pt`` after the first iteration of a fresh run and the final
  ``model_<last iteration>.pt`` (the same policy as ``model_100pct.pt``). Its periodic ones are switched off with a
  ``save_interval`` larger than any training.

The log directory is the environment cfg's ``log_dir``, which the train script sets to the run folder. Only the
process with GPU rank 0 writes checkpoints, like RSL-RL itself.
"""

from __future__ import annotations

import logging
import os

import torch
from rsl_rl.algorithms import PPO

logger = logging.getLogger(__name__)


def completed_percent(completed_iterations: int, total_iterations: int, step: int) -> int:
    """Largest multiple of ``step`` percent that ``completed_iterations`` of ``total_iterations`` reached (0 = none).

    Milestone ``p`` is reached after ``ceil(p * total / 100)`` iterations, e.g. 10 % of 8000 after 800.
    """
    if total_iterations <= 0 or completed_iterations <= 0:
        return 0
    percent = min(100, (100 * int(completed_iterations)) // int(total_iterations))
    return (percent // int(step)) * int(step)


def percent_checkpoint_name(percent: int) -> str:
    """File name of the checkpoint written at ``percent`` % of the training."""
    return f"model_{int(percent)}pct.pt"


def check_percent_step(step: int) -> int:
    """Return ``step`` if it divides 100, else raise."""
    step = int(step)
    if not 1 <= step <= 100 or 100 % step != 0:
        raise ValueError(f"checkpoint_percent_step must divide 100 (1, 2, 4, 5, 10, 20, 25, 50, 100), got {step}.")
    return step


class PercentCheckpointPPO(PPO):
    """:class:`rsl_rl.algorithms.PPO` that saves one checkpoint, rewritten every ``checkpoint_percent_step`` %."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._percent_log_dir: str | None = None
        self._percent_total = 0
        self._percent_step = 10
        self._completed_updates = 0
        self._start_iteration = 0
        self._saved_percent = 0
        self._percent_checkpoint: str | None = None

    @staticmethod
    def construct_algorithm(obs, env, cfg: dict, device: str) -> PercentCheckpointPPO:
        """Build the algorithm like PPO does, then read the checkpoint settings from the runner cfg and the env."""
        # PPO.construct_algorithm instantiates cfg["algorithm"]["class_name"], i.e. this class
        alg = PPO.construct_algorithm(obs, env, cfg, device)
        if not isinstance(alg, PercentCheckpointPPO):
            raise TypeError(f"algorithm.class_name must select PercentCheckpointPPO, got {type(alg).__name__}.")
        alg.configure_percent_checkpoints(
            log_dir=getattr(env.cfg, "log_dir", None),
            total_iterations=int(cfg["max_iterations"]),
            step=int(cfg.get("checkpoint_percent_step", 10)),
        )
        return alg

    def configure_percent_checkpoints(self, log_dir: str | None, total_iterations: int, step: int = 10) -> None:
        """Set where and how often checkpoints are written (``log_dir`` None: none are written)."""
        self._percent_step = check_percent_step(step)
        self._percent_log_dir = log_dir
        self._percent_total = int(total_iterations)

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        # the runner resumes at the loaded iteration; keep the saved "iter" consistent with its counter
        if load_iteration:
            self._start_iteration = int(loaded_dict.get("iter", 0))
        return load_iteration

    def update(self) -> dict[str, float]:
        loss_dict = super().update()
        self._completed_updates += 1
        percent = completed_percent(self._completed_updates, self._percent_total, self._percent_step)
        if percent > self._saved_percent:
            self._save_percent_checkpoint(percent)
            self._saved_percent = percent
        return loss_dict

    def _save_percent_checkpoint(self, percent: int) -> None:
        if self._percent_log_dir is None or self.gpu_global_rank != 0:
            return
        os.makedirs(self._percent_log_dir, exist_ok=True)
        path = os.path.join(self._percent_log_dir, percent_checkpoint_name(percent))
        iteration = self._start_iteration + self._completed_updates - 1
        # same content as OnPolicyRunner.save()
        torch.save({**self.save(), "iter": iteration, "infos": None}, path)
        previous, self._percent_checkpoint = self._percent_checkpoint, path
        # delete the previous checkpoint only after the new one is written
        if previous is not None and previous != path and os.path.isfile(previous):
            os.remove(previous)
        logger.info("Saved checkpoint %s (iteration %d).", path, iteration)
        print(f"[checkpoint] {percent}% of the training done: saved {path}")
