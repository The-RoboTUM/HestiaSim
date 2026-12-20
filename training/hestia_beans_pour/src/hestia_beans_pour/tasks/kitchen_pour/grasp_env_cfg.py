"""Grasp task (``HestiaBeansPour-Franka-Kitchen-Grasp``): from a fixed staging pose, grasp the container by its handle
and lift it, with the container placed within the range the perception has to tolerate.

On the real cell a planner (MoveIt) brings the arm from home to the staging pose, which does not depend on where the
container is; the policy takes over there and sees the container pose (perceived, in the robot base frame). The
container stands anywhere within +-3 cm / +-15 deg of its nominal pose: the scripted expert grasps only ~half of those
placements (its fixed pregrasp branch runs joint 5 into its limit for positive yaw), while an IK check found a grasp
with >= 0.29 rad joint margin for every one of them.

No beans: the container carries the mass of container + beans as one body.
"""

from __future__ import annotations

import math

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from . import mdp
from .kitchen_env_cfg import (
    _BEAN_MASS,
    _CONTAINER_MASS,
    _NUM_BEANS,
    FrankaKitchenMotionEnvCfg,
    ObservationsCfg,
)
from .mdp import grasp as grasp_mdp

STAGING_POSE = (0.673, 0.621, -1.028, -2.603, -2.646, 1.988, 1.156)
"""Staging joint configuration [rad]: the TCP 10 cm above the nominal handle grasp point, in the grasp orientation
(flip grasp). Computed by IK on this layout (u_layout_v3, container02) as the solution with >= 0.25 rad margin on every
joint (tightest: joint 5) that is closest to the grasp configurations of all +-3 cm / +-15 deg placements (largest
per-joint distance 1.17 rad, median 0.87). Not yet checked: that MoveIt reaches it from home without collision."""


@configclass
class GraspObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        """Actor: proprioception + the container pose (from perception on the real robot), with noise."""

        cup_pose = ObsTerm(func=mdp.cup_pose_b_obs, noise=Unoise(n_min=-0.005, n_max=0.005))
        tcp_to_grasp = ObsTerm(func=mdp.tcp_to_grasp_c_obs, noise=Unoise(n_min=-0.005, n_max=0.005), scale=5.0)
        grasp_to_tcp_quat = ObsTerm(func=mdp.grasp_to_tcp_quat_obs, noise=Unoise(n_min=-0.01, n_max=0.01))

    @configclass
    class CriticCfg(ObservationsCfg.CriticCfg):
        """Privileged state; the pour-only terms (beans, chute) are dropped."""

        mouth_to_target = None
        bean_fractions = None
        task_stage = ObsTerm(func=grasp_mdp.grasp_stage_obs)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class GraspRewardsCfg:
    """Level rewards per stage (as Isaac Lab's Franka lift task), the joint-limit band, regularizers. Weights are proposed
    values (per second of full quality).

    Three smoke runs with the potential as a difference (Jakub's ``DeltaReward`` scheme) did not learn: the plain
    difference paid "reach the handle, then leave" (discounting), the gamma-consistent one left no preference at all.
    Each later stage pays more per step, so hovering at the handle (<= 1) loses to grasping (3) and grasping to lifting.
    """

    reach_coarse = RewTerm(
        func=grasp_mdp.grasp_stage_quality, weight=0.5, params={"stage": "approach", "approach_position_std": 0.10}
    )
    reach_fine = RewTerm(
        func=grasp_mdp.grasp_stage_quality, weight=0.5, params={"stage": "approach", "approach_position_std": 0.02}
    )
    grasp = RewTerm(func=grasp_mdp.grasp_stage_quality, weight=2.0, params={"stage": "grasp"})
    lift = RewTerm(func=grasp_mdp.grasp_stage_quality, weight=4.0, params={"stage": "lift"})
    # success as a level reward: held + >= 5 cm + < 10 deg tilt for 0.5 s. Not a termination: with level rewards a
    # terminating success would pay less than hovering just below the success height until the timeout.
    held_lifted = RewTerm(func=grasp_mdp.held_lifted_reward, weight=2.0)
    failure = RewTerm(func=mdp.terminal_failure, weight=-1.0, params={"include_time_out": False})
    # -2 at the limit: on the scale of the level rewards (at -0.2 the 4th smoke run sat on the joint 5 limit for seconds)
    joint_limit = RewTerm(func=grasp_mdp.joint_limit_proximity, weight=-2.0, params={"margin": 0.1})
    # close the hand first, then move the container: horizontal container speed before the grasp
    container_slide = RewTerm(func=grasp_mdp.container_slide_before_grasp, weight=-2.0)
    action_magnitude = RewTerm(func=mdp.action_l2, weight=-1.0e-4)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-5.0e-4)
    mixer_contact = RewTerm(func=mdp.mixer_contact_penalty, weight=-2.0, params={"force_scale": 20.0})
    joint_velocity = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"])},
    )


@configclass
class GraspTerminationsCfg:
    """Failures, then the timeout. No success termination (see :class:`GraspRewardsCfg`)."""

    failure = DoneTerm(func=mdp.kitchen_nonfinite_failure)
    extreme_rigid_state = DoneTerm(func=mdp.extreme_rigid_state)
    cup_dropped = DoneTerm(func=mdp.cup_dropped)
    # proposed value: the staging pose is 0.10 m from the grasp point, the second smoke run swung the arm 0.7-0.8 m away
    tcp_far = DoneTerm(func=grasp_mdp.tcp_far_from_handle, params={"max_distance": 0.3})
    # plain timeout: the pour task's unsuccessful_time_out never fires once episode_succeeded is set, and here no
    # success termination would end such an episode
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class FrankaKitchenGraspEnvCfg(FrankaKitchenMotionEnvCfg):
    """Grasp the container by its handle and lift it, from the fixed staging pose (no beans)."""

    observations: GraspObservationsCfg = GraspObservationsCfg()
    rewards: GraspRewardsCfg = GraspRewardsCfg()
    terminations: GraspTerminationsCfg = GraspTerminationsCfg()

    container_mass: float = _CONTAINER_MASS + _NUM_BEANS * _BEAN_MASS
    """Container + the training bean load as one body [kg] (both estimated, see ``kitchen_env_cfg``)."""
    cup_pos_noise: float = 0.03
    """Container placement [m]: +-3 cm in x and y (the range the perception has to tolerate, team decision)."""
    cup_yaw_noise: float = math.radians(15.0)
    """Container rotation [rad]: +-15 deg."""

    def __post_init__(self):
        super().__post_init__()
        # 8 s: the expert needs ~4 s from its pregrasp for approach, close and lift
        self.episode_length_s = 8.0
        self.scene.robot.init_state.joint_pos.update(
            {f"panda_joint{i}": q for i, q in enumerate(STAGING_POSE, start=1)}
        )

    def validate_config(self) -> None:
        """As the pour task, except the container placement range: the pour task refuses more than 2 cm because its
        actor does not see the container; here it does."""
        pos_noise = float(self.cup_pos_noise)
        self.cup_pos_noise = min(pos_noise, 0.02)
        try:
            super().validate_config()
        finally:
            self.cup_pos_noise = pos_noise
        if not 0.0 <= pos_noise <= 0.05:
            raise ValueError("cup_pos_noise must lie in [0, 0.05] m (the container must stay on the board).")
