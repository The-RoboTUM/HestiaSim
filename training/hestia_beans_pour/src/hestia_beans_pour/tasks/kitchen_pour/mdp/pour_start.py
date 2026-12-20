"""Level rewards of the pour subtask (``HestiaBeansPour-Franka-Kitchen-PourFromStart``).

The first run with Jakub's rewards as differences (staged potential, delivered / spilled fractions) learned to hold
the container still until the timeout: tilting risks the spill penalty at once, the delivery reward needs the exact
tilt over the chute, so "do nothing" won (2026-12-20, 100 iterations, 0 beans delivered, 97 % timeouts). As in the
grasp task (``grasp_env_cfg.GraspRewardsCfg``), these terms pay every step for the state reached, so each later stage
pays more per second than holding the previous one. Same stage qualities as Jakub's potential
(:func:`..rewards.kitchen_pour_potential_terms`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .rewards import kitchen_pour_potential_terms

if TYPE_CHECKING:
    from ..kitchen_env import FrankaKitchenPourEnv


def pour_stage_level(
    env: FrankaKitchenPourEnv, stage: str = "pour", potential_params: dict | None = None
) -> torch.Tensor:
    """One stage quality of Jakub's staged potential in ``[0, 1]`` as a per-step reward: ``"lift"`` (held and
    lifted), ``"transport"`` (pouring lip at the pour target above the chute) or ``"pour"`` (held, lip over the
    chute, above it, tilted towards 110 deg). ``potential_params`` overrides Jakub's parameters
    (``rewards.DEFAULT_POTENTIAL_PARAMS``), e.g. ``pour_radius``."""
    return kitchen_pour_potential_terms(env, **(potential_params or {}))[stage]


def bean_fraction_level(env: FrankaKitchenPourEnv, which: str = "delivered") -> torch.Tensor:
    """Fraction of the beans ``"delivered"`` (in the mixer) or ``"spilled"``, as a per-step reward: delivering
    earlier pays for longer."""
    index = {"delivered": 1, "spilled": 2}[which]
    return torch.nan_to_num(env.bean_fractions()[:, index])


__all__ = ["bean_fraction_level", "pour_stage_level"]
