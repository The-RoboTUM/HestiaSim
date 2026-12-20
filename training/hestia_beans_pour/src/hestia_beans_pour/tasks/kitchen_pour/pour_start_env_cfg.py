"""Pour subtask (``HestiaBeansPour-Franka-Kitchen-PourFromStart``): pour the beans into the mixer's chute, starting
at the pour start with the container already in the hand.

On the real cell the grasp policy picks the container up and a planner (cuRobo) carries it to the pour start
``ROBOT_POUR_START`` (``scenes/u_table_layout/u_layout_v3.py``): the container upright, its corner 4.5 cm above the
chute. This task starts there: the arm at ``ROBOT_POUR_START`` (+ joint noise), the hand closed on the handle with the
nominal handle grasp, the container half full of beans (200), the mixer with its placement noise.

Observations and the action space are the full kitchen pour task's. The gripper stays closed: both of its commands
are the closed position, so the action space keeps its size (8) but cannot open the hand.

Rewards: level rewards (per second) on Jakub's stage qualities and the bean fractions, see :class:`PourStartRewardsCfg`.
A first run with Jakub's difference rewards unchanged (staged potential, delivered / spilled fractions, success bonus)
learned to hold still until the timeout (0 beans delivered after 100 iterations).
"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import mdp
from .kitchen_env_cfg import ActionsCfg, FrankaKitchenPourEnvCfg
from .layout import u_layout


@configclass
class PourStartActionsCfg(ActionsCfg):
    """Same actions; the gripper's open command is the closed position (the hand cannot let go)."""

    def __post_init__(self):
        self.gripper_action.neutral_position = 0.0
        self.gripper_action.default_position = 0.0


@configclass
class PourStartEventsCfg:
    reset_scene = EventTerm(func=mdp.reset_pour_start_scene, mode="reset")


@configclass
class PourStartRewardsCfg:
    """Level rewards (weight = reward per second of full quality), as the grasp task's. Each stage pays more than the
    one before: hold up (0.5) < lip at the pour target (1) < tilted over the chute (3) < all beans delivered (6), so
    holding still is worth at most 1.5 per second and pouring up to ~10. Proposed values."""

    # Jakub's stage qualities (rewards.kitchen_pour_potential_terms) as levels
    hold = RewTerm(func=mdp.pour_stage_level, weight=0.5, params={"stage": "lift"})
    over_chute = RewTerm(func=mdp.pour_stage_level, weight=1.0, params={"stage": "transport"})
    # pour radius 15 cm instead of Jakub's 6 cm: at the pour start the lip is 12-16 cm from the chute centre (the
    # definition puts the container's corner 8 cm from it), so with 6 cm tilting there never paid (2nd run, 2026-12-20:
    # pour reward 0 for 78 iterations). Closer still pays more (smoothstep), delivered beans pay the most.
    pour = RewTerm(
        func=mdp.pour_stage_level, weight=3.0, params={"stage": "pour", "potential_params": {"pour_radius": 0.15}}
    )
    # bean fractions as levels: delivered early pays for longer; spilled costs for the rest of the episode
    delivered = RewTerm(func=mdp.bean_fraction_level, weight=6.0, params={"which": "delivered"})
    spilled = RewTerm(func=mdp.bean_fraction_level, weight=-3.0, params={"which": "spilled"})
    # one-time penalty on a failure end (dropped, > 15 % spilled, beans out of bounds, unstable state)
    failure = RewTerm(func=mdp.terminal_failure, weight=-1.0, params={"include_time_out": False})
    # Jakub's regularizers, unchanged
    action_magnitude = RewTerm(func=mdp.action_l2, weight=-1.0e-4)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-5.0e-4)
    mixer_contact = RewTerm(func=mdp.mixer_contact_penalty, weight=-2.0, params={"force_scale": 20.0})
    joint_velocity = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"])},
    )


@configclass
class PourStartTerminationsCfg:
    """Failures, then the timeout. No success termination: with level rewards ending at success would pay less than
    pouring on until the timeout (same reason as the grasp task)."""

    failure = DoneTerm(func=mdp.kitchen_nonfinite_failure)
    extreme_rigid_state = DoneTerm(func=mdp.extreme_rigid_state)
    cup_dropped = DoneTerm(func=mdp.cup_dropped)
    spill = DoneTerm(func=mdp.excessive_spill, params={"terminate": True})
    bean_out_of_bounds = DoneTerm(func=mdp.bean_out_of_bounds)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class FrankaKitchenPourFromStartEnvCfg(FrankaKitchenPourEnvCfg):
    """Pour the beans from the pour start, container in the hand (with beans)."""

    actions: PourStartActionsCfg = PourStartActionsCfg()
    events: PourStartEventsCfg = PourStartEventsCfg()
    rewards: PourStartRewardsCfg = PourStartRewardsCfg()
    terminations: PourStartTerminationsCfg = PourStartTerminationsCfg()

    pour_start_joint_pos: tuple[float, ...] = tuple(float(q) for q in u_layout().ROBOT_POUR_START)
    """Arm start [rad]: ROBOT_POUR_START of the layout."""
    pour_start_joint_noise: float = 0.02
    """Uniform +- noise on every arm joint at the start [rad] (the planner's end pose is not exact). Small: at the pour
    start the container is only a few millimetres from the mixer lid."""

    def __post_init__(self):
        super().__post_init__()
        # 10 s: tilting and emptying the container from the pour start (no grasp, lift or carry)
        self.episode_length_s = 10.0

    def validate_config(self) -> None:
        super().validate_config()
        if len(self.pour_start_joint_pos) != 7:
            raise ValueError("pour_start_joint_pos must have 7 arm joints.")
        if not 0.0 <= float(self.pour_start_joint_noise) <= 0.2:
            raise ValueError("pour_start_joint_noise must lie in [0, 0.2] rad.")
