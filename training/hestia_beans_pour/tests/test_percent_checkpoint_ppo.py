# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Percent checkpoints of the kitchen pour PPO (runs without Isaac Sim and without rsl_rl).

The module is loaded by path on top of a stand-in ``rsl_rl.algorithms.PPO`` that follows rsl-rl-lib 5.5.1:
``construct_algorithm`` instantiates ``cfg["algorithm"]["class_name"]``, the runner calls ``update()`` once per
learning iteration and ``load(loaded_dict, load_cfg, strict)`` when resuming.
"""

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest
import torch

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

PPO_PY = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "hestia_beans_pour"
    / "tasks"
    / "kitchen_pour"
    / "config"
    / "franka"
    / "agents"
    / "percent_checkpoint_ppo.py"
)


class _PPO:
    def __init__(self, *args, multi_gpu_cfg=None, **kwargs):
        self.gpu_global_rank = 0 if multi_gpu_cfg is None else multi_gpu_cfg["global_rank"]
        self.updates = 0

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        return cfg["algorithm"]["class_name"](multi_gpu_cfg=cfg["multi_gpu"])

    def update(self):
        self.updates += 1
        return {"loss": 0.0}

    def save(self):
        return {"updates": self.updates}

    def load(self, loaded_dict, load_cfg, strict):
        return True


@pytest.fixture
def ppo_module(monkeypatch):
    rsl_rl = types.ModuleType("rsl_rl")
    algorithms = types.ModuleType("rsl_rl.algorithms")
    algorithms.PPO = _PPO
    rsl_rl.algorithms = algorithms
    monkeypatch.setitem(sys.modules, "rsl_rl", rsl_rl)
    monkeypatch.setitem(sys.modules, "rsl_rl.algorithms", algorithms)
    spec = importlib.util.spec_from_file_location("percent_checkpoint_ppo_under_test", PPO_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _alg(module, log_dir, max_iterations, step=10, rank=0):
    env = types.SimpleNamespace(cfg=types.SimpleNamespace(log_dir=None if log_dir is None else str(log_dir)))
    cfg = {
        "algorithm": {"class_name": module.PercentCheckpointPPO},
        "max_iterations": max_iterations,
        "checkpoint_percent_step": step,
        "multi_gpu": None if rank == 0 else {"global_rank": rank},
    }
    return module.PercentCheckpointPPO.construct_algorithm(None, env, cfg, "cpu")


def _train(alg, log_dir, iterations):
    """Runner loop: one update per iteration; returns the checkpoint files present after each iteration."""
    seen = []
    for _ in range(iterations):
        alg.update()
        seen.append(sorted(os.listdir(log_dir)) if log_dir is not None and os.path.isdir(log_dir) else [])
    return seen


def _load(path):
    return torch.load(path, weights_only=False)


def test_completed_percent(ppo_module):
    cp = ppo_module.completed_percent
    completed = (0, 1, 799, 800, 801, 1599, 1600, 7999, 8000)
    assert [cp(c, 8000, 10) for c in completed] == [0, 0, 0, 10, 10, 10, 20, 90, 100]
    assert [cp(c, 7, 10) for c in range(1, 8)] == [10, 20, 40, 50, 70, 80, 100]
    assert ppo_module.percent_checkpoint_name(20) == "model_20pct.pt"


def test_one_checkpoint_rewritten_every_10_percent(ppo_module, tmp_path):
    alg = _alg(ppo_module, tmp_path, 800)
    seen = _train(alg, tmp_path, 800)
    # never more than one checkpoint in the run folder, and only the 100 % one at the end
    assert all(len(files) <= 1 for files in seen)
    assert sorted(os.listdir(tmp_path)) == ["model_100pct.pt"]
    # the run folder held 10 %, 20 %, ... in turn, each written after 80, 160, ... iterations
    assert list(dict.fromkeys(files[0] for files in seen if files)) == [
        f"model_{10 * k}pct.pt" for k in range(1, 11)
    ]
    assert [i + 1 for i, files in enumerate(seen) if files and (i == 0 or seen[i - 1] != files)] == [
        80 * k for k in range(1, 11)
    ]
    # runner checkpoint format: algorithm state + iteration index + infos
    final = _load(tmp_path / "model_100pct.pt")
    assert final == {"updates": 800, "iter": 799, "infos": None}


def test_short_and_resumed_training(ppo_module, tmp_path):
    short = tmp_path / "short"
    alg = _alg(ppo_module, short, 7)
    seen = _train(alg, short, 7)
    assert [files[0] for files in seen] == [f"model_{p}pct.pt" for p in (10, 20, 40, 50, 70, 80, 100)]
    assert os.listdir(short) == ["model_100pct.pt"]

    # resumed from iteration 500: the percentages refer to this run's 100 iterations, "iter" continues from 500
    resumed = tmp_path / "resumed"
    alg = _alg(ppo_module, resumed, 100, step=25)
    alg.load({"iter": 500, "infos": None}, None, True)
    seen = _train(alg, resumed, 100)
    assert list(dict.fromkeys(files[0] for files in seen if files)) == [
        f"model_{p}pct.pt" for p in (25, 50, 75, 100)
    ]
    assert os.listdir(resumed) == ["model_100pct.pt"]
    assert _load(resumed / "model_100pct.pt")["iter"] == 599


def test_no_log_dir_and_other_ranks(ppo_module, tmp_path):
    alg = _alg(ppo_module, None, 20)
    _train(alg, None, 20)  # nothing to write to, no error
    # only GPU rank 0 writes checkpoints
    alg = _alg(ppo_module, tmp_path, 20, rank=1)
    _train(alg, tmp_path, 20)
    assert os.listdir(tmp_path) == []


def test_invalid_step(ppo_module, tmp_path):
    with pytest.raises(ValueError):
        _alg(ppo_module, tmp_path, 100, step=30)
