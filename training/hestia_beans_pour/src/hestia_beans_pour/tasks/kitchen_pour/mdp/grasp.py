"""MDP terms of the grasp task (``HestiaBeansPour-Franka-Kitchen-Grasp``).

The grasp task starts from a fixed staging pose above the container and ends once the container is held by its handle,
lifted off the board and upright. Its staged potential reuses the pour task's approach and grasp qualities
(:mod:`.rewards`); only the lift stage differs: it also asks for the container to stay upright, so tipping the container
up does not count as lifting it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg

from .rewards import grasp_quality, tcp_handle_grasp_pose_tanh

if TYPE_CHECKING:
    from ..kitchen_env import FrankaKitchenPourEnv

GRASP_POTENTIAL_TERMS = ("approach", "grasp", "lift")

DEFAULT_GRASP_POTENTIAL_PARAMS = {
    # stage weights (sum to one); proposed values for the first training, not tuned
    "weights": {"approach": 0.4, "grasp": 0.35, "lift": 0.25},
    "approach_position_std": 0.10,
    "approach_orientation_std": 0.75,
    "approach_open_hand_fraction": 0.15,
    "grasp_reach": 0.025,
    "grasp_preload_position": 0.006,
    # lift credit rises to full at lift_height, stays full up to lift_full_max_height and falls linearly to zero at
    # lift_zero_height [m above the board]: no reason to keep lifting once lifted (the 4th smoke run lifted to 0.30 m
    # and drove joint 5 into its limit). The success height (0.05 m) lies just below lift_height.
    "lift_height": 0.06,
    "lift_full_max_height": 0.10,
    "lift_zero_height": 0.20,
    # lift credit falls linearly to zero at this tilt of the container [deg]
    "lift_max_tilt_deg": 20.0,
}


def grasp_lift_potential_terms(env: FrankaKitchenPourEnv, **params) -> dict[str, torch.Tensor]:
    """Stage qualities in ``[0, 1]`` (approach, grasp, lift) and their weighted sum ``"potential"``."""
    p = {**DEFAULT_GRASP_POTENTIAL_PARAMS, **params}
    approach = tcp_handle_grasp_pose_tanh(
        env,
        position_std=p["approach_position_std"],
        orientation_std=p["approach_orientation_std"],
        open_hand_fraction=p["approach_open_hand_fraction"],
    )
    grasp = grasp_quality(env, p["grasp_reach"], p["grasp_preload_position"])
    height = env.cup_pose_e()[:, 2] - env.support_top
    upright = (1.0 - env.cup_tilt() / math.radians(float(p["lift_max_tilt_deg"]))).clamp(0.0, 1.0)
    rise = (height / float(p["lift_height"])).clamp(0.0, 1.0)
    full_max, zero = float(p["lift_full_max_height"]), float(p["lift_zero_height"])
    fall = (1.0 - (height - full_max) / (zero - full_max)).clamp(0.0, 1.0)
    lift = grasp * upright * rise * fall
    terms = {"approach": approach, "grasp": grasp, "lift": lift}
    weights = p["weights"]
    potential = sum(float(weights[name]) * terms[name] for name in GRASP_POTENTIAL_TERMS)
    terms["potential"] = torch.nan_to_num(potential, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    return terms


class GraspPotentialDelta(ManagerTermBase):
    """Potential-based shaping ``gamma * Phi(s') - Phi(s)`` of the grasp task's potential (divided by ``step_dt``).

    ``gamma`` must be the PPO discount. With the plain difference ``Phi(s') - Phi(s)`` (``gamma = 1``) a potential
    gained early is worth more than the same potential lost later, so "reach the handle, then leave" pays: the first
    smoke run learned exactly that. The first step after a reset only records the potential.
    """

    def __init__(self, cfg: RewardTermCfg, env: FrankaKitchenPourEnv):
        super().__init__(cfg, env)
        self._previous = torch.zeros(env.num_envs, device=env.device)
        self._fresh = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        self._fresh[slice(None) if env_ids is None else env_ids] = True

    def __call__(
        self, env: FrankaKitchenPourEnv, gamma: float = 1.0, potential_params: dict | None = None
    ) -> torch.Tensor:
        value = torch.nan_to_num(grasp_lift_potential_terms(env, **(potential_params or {}))["potential"])
        shaped = float(gamma) * value - self._previous
        delta = torch.where(self._fresh, torch.zeros_like(value), shaped)
        self._previous.copy_(value)
        self._fresh.zero_()
        return delta / max(float(env.step_dt), 1.0e-6)


def container_slide_before_grasp(env: FrankaKitchenPourEnv, grasp_threshold: float = 0.5) -> torch.Tensor:
    """Horizontal speed of the container [m/s] while it is not yet grasped (grasp quality below ``grasp_threshold``):
    pushing the container across the board instead of closing the hand first (the 4th smoke run dragged it ~6 cm)."""
    velocity = torch.nan_to_num(env._source_cup.data.root_link_vel_w.torch[:, :2], nan=0.0, posinf=0.0, neginf=0.0)
    speed = torch.linalg.vector_norm(velocity, dim=-1)
    return speed * (grasp_quality(env) < float(grasp_threshold)).float()


def tcp_far_from_handle(env: FrankaKitchenPourEnv, max_distance: float = 0.3) -> torch.Tensor:
    """Failure: the TCP is farther than ``max_distance`` [m] from the handle's grasp point (the policy left the task)."""
    distance = torch.linalg.vector_norm(env.tcp_pose_e()[:, :3] - env.cup_grasp_point_e(), dim=-1)
    return torch.nan_to_num(distance, nan=float("inf")) > float(max_distance)


def joint_limit_proximity(env: FrankaKitchenPourEnv, margin: float = 0.2) -> torch.Tensor:
    """Sum over the arm joints of ``(1 - distance to the nearer limit / margin)^2`` for joints closer than ``margin``
    [rad] to a limit; zero everywhere else. Keeps the policy out of the band the real bridge clamps."""
    q = env._robot.data.joint_pos.torch[:, env._arm_joint_ids]
    limits = env._joint_pos_limits_t[:, env._arm_joint_ids]
    distance = torch.minimum(q - limits[..., 0], limits[..., 1] - q)
    closeness = (1.0 - distance / float(margin)).clamp(0.0, 1.0)
    return torch.nan_to_num(closeness.square().sum(dim=-1))


def container_held_lifted(
    env: FrankaKitchenPourEnv,
    lift_height: float = 0.05,
    max_tilt_deg: float = 10.0,
    min_grasp_quality: float = 0.5,
    dwell_s: float = 0.5,
) -> torch.Tensor:
    """Success: the container held (contact-qualified grasp), at least ``lift_height`` above the board and tilted less
    than ``max_tilt_deg``, without a break for ``dwell_s``."""
    height = env.cup_pose_e()[:, 2] - env.support_top
    holding = (
        (grasp_quality(env) >= float(min_grasp_quality))
        & (height >= float(lift_height))
        & (env.cup_tilt() <= math.radians(float(max_tilt_deg)))
    )
    env._success_dwell_count[:] = torch.where(
        holding, env._success_dwell_count + 1, torch.zeros_like(env._success_dwell_count)
    )
    dwell_steps = max(1, math.ceil(float(dwell_s) / float(env.step_dt)))
    success = env._success_dwell_count >= dwell_steps
    env.episode_succeeded |= success
    return success


def grasp_stage_quality(
    env: FrankaKitchenPourEnv,
    stage: str = "lift",
    approach_position_std: float = DEFAULT_GRASP_POTENTIAL_PARAMS["approach_position_std"],
) -> torch.Tensor:
    """One stage quality of the grasp potential (``"approach"``, ``"grasp"`` or ``"lift"``) in ``[0, 1]``, used as a
    per-step (level) reward."""
    return grasp_lift_potential_terms(env, approach_position_std=approach_position_std)[stage]


def held_lifted_reward(env: FrankaKitchenPourEnv) -> torch.Tensor:
    """1 while :func:`container_held_lifted` holds (after its dwell), else 0: the success as a per-step reward."""
    return container_held_lifted(env).float()


def grasp_stage_obs(env: FrankaKitchenPourEnv) -> torch.Tensor:
    """The grasp task's potential terms (approach, grasp, lift) and their sum (critic only)."""
    terms = grasp_lift_potential_terms(env)
    return torch.stack([terms[name] for name in (*GRASP_POTENTIAL_TERMS, "potential")], dim=-1)


__all__ = [
    "DEFAULT_GRASP_POTENTIAL_PARAMS",
    "GRASP_POTENTIAL_TERMS",
    "GraspPotentialDelta",
    "container_held_lifted",
    "container_slide_before_grasp",
    "grasp_lift_potential_terms",
    "grasp_stage_obs",
    "grasp_stage_quality",
    "held_lifted_reward",
    "joint_limit_proximity",
    "tcp_far_from_handle",
]
