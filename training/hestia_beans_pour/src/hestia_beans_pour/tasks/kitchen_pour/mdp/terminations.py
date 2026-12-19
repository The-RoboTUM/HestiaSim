# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terminations of the kitchen pour task that the pour task does not have.

The kitchen env exposes the same state helpers as the pour env, so the pour task's ``nonfinite_failure``,
``extreme_rigid_state``, ``bean_out_of_bounds``, ``excessive_spill``, ``immediate_pour_success`` and
``unsuccessful_time_out`` are reused directly (see ``kitchen_env_cfg.TerminationsCfg``).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from hestia_beans_pour.tasks.pour.mdp.terminations import immediate_pour_success

from .rewards import grasp_quality, kitchen_pour_potential_terms

if TYPE_CHECKING:
    from ..kitchen_env import FrankaKitchenPourEnv


def cup_dropped(
    env: FrankaKitchenPourEnv,
    fall_depth: float = 0.05,
    topple_angle_deg: float = 60.0,
    topple_height: float = 0.03,
) -> torch.Tensor:
    """The container fell off the table, or lies toppled on it while not held."""
    height = env.cup_pose_e()[:, 2] - env.support_top
    fell = height < -float(fall_depth)
    toppled = (
        (env.cup_tilt() > math.radians(float(topple_angle_deg)))
        & (height < float(topple_height))
        & (grasp_quality(env) < 0.1)
    )
    return fell | toppled


def kitchen_nonfinite_failure(env: FrankaKitchenPourEnv) -> torch.Tensor:
    """Non-finite simulation state (instability guard); the pour task's check, also valid without beans."""
    cup_velocity = env._source_cup.data.root_link_vel_w.torch
    finite = (
        torch.isfinite(env._robot.data.joint_pos.torch).all(dim=-1)
        & torch.isfinite(env._robot.data.joint_vel.torch).all(dim=-1)
        & torch.isfinite(env._robot.data.body_link_pose_w.torch[:, env._tcp_body_idx]).all(dim=-1)
        & torch.isfinite(env._source_cup.data.root_link_pose_w.torch).all(dim=-1)
        & torch.isfinite(cup_velocity).all(dim=-1)
    )
    if env._beans is not None:
        finite &= torch.isfinite(env._beans.data.body_link_pose_w.torch).all(dim=(1, 2))
    return ~finite


def kitchen_pour_success(env: FrankaKitchenPourEnv) -> torch.Tensor:
    """Success of either training phase (failures run before it and take precedence).

    * With beans: the pour task's immediate success (delivered fraction >= ``pour_target_frac``).
    * Motion phase (no beans): the staged potential's ``pour`` quality (grasp held, pouring lip over the chute and
      above it, container tilted) stays >= ``motion_success_pour_quality`` for ``motion_success_dwell_s``.
    """
    if env.cfg.beans_enabled:
        return immediate_pour_success(env)
    pouring = kitchen_pour_potential_terms(env)["pour"] >= float(env.cfg.motion_success_pour_quality)
    pouring &= ~env.termination_manager.terminated
    env._success_dwell_count[:] = torch.where(
        pouring, env._success_dwell_count + 1, torch.zeros_like(env._success_dwell_count)
    )
    dwell_steps = max(1, math.ceil(float(env.cfg.motion_success_dwell_s) / float(env.step_dt)))
    success = env._success_dwell_count >= dwell_steps
    env.episode_succeeded |= success
    return success
