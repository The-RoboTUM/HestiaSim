# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based RL env: the Franka of the pour task pours beans into the mixer of the Hestia kitchen (PhysX).

Scene (env frame = U-layout world frame, see :mod:`.layout`): three aluprofil tables in a U, the Franka Panda on its
adapter plate on the left table in the scene's mounting pose, the wooden board on the left table, the mixer (kinematic,
chute hole open) on the board, and the bean container (``components/container02``, container02 v2) half full of rigid
beans at a fixed spot on the board in front of the mixer, its handle towards the robot. The robot grasps it at
the handle with the gripper horizontal, pointing along the handle into the container (as the real robot does).

Every reset puts the robot in its home pose and the container and mixer at their spots, each with a little noise
(sim-to-real robustness; the policy never observes them). Helper names mirror the pour env (``cup_pose_e``,
``tcp_pose_e``, ``_bean_region_masks``, ...) so its observation, reward and termination terms are reused unchanged.
Unlike in the pour env, ``*_e`` poses are all in the env frame; ``pose_e_to_b`` converts to the robot base frame.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils import index_fill_
from isaaclab.utils import math as math_utils

from ..pour.beans import bean_bounding_radius
from ..pour.geometry import points_inside_box
from .kitchen_env_cfg import FINGER_EXTENSION, beans_local_positions, configure_scene
from .layout import (
    CHUTE_TOP_CENTRE,
    CONTAINER_CAVITY_CENTRE_X,
    CONTAINER_CAVITY_HI,
    CONTAINER_CAVITY_LO,
    HANDLE_GRASP_POINT,
    HANDLE_GRASP_TCP_QUAT,
    HANDLE_WIDTH,
    MIXER_BBOX_REGION,
    MIXER_BOWL_REGION,
    MIXER_CHUTE_REGION,
    POUR_TARGET_ABOVE_CHUTE,
    container_rim_points,
)

POUR_LIP_SOFTMIN_HEIGHT = 0.005
"""Height scale [m] of the soft minimum that picks the lowest rim point as the pouring lip."""

if TYPE_CHECKING:
    from isaaclab.assets import RigidObjectCollection

    from .kitchen_env_cfg import FrankaKitchenPourEnvCfg

logger = logging.getLogger(__name__)

ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["panda_finger_joint1", "panda_finger_joint2"]


class FrankaKitchenPourEnv(ManagerBasedRLEnv):
    """Franka grasping the bean container on the board and pouring the beans into the mixer's chute."""

    cfg: FrankaKitchenPourEnvCfg

    def __init__(self, cfg: FrankaKitchenPourEnvCfg, render_mode: str | None = None, **kwargs):
        # bean count / size and the container mass can be overridden from the command line: apply them first
        configure_scene(cfg)
        super().__init__(cfg, render_mode, **kwargs)

    def load_managers(self) -> None:
        self._setup_task()
        super().load_managers()

    """
    Setup.
    """

    def _setup_task(self) -> None:
        dev = self.device
        cfg = self.cfg
        self._robot = self.scene["robot"]
        self._source_cup = self.scene["source_cup"]
        self._mixer = self.scene["mixer"]
        # motion phase (beans_enabled = False): no beans in the scene; the bean helpers then return empty / neutral values
        self._beans: RigidObjectCollection | None = self.scene["beans"] if cfg.beans_enabled else None
        self.env_origins = self.scene.env_origins.to(device=dev, dtype=torch.float32)

        arm_joint_ids, _ = self._robot.find_joints(ARM_JOINTS, preserve_order=True, as_proxy=True)
        finger_joint_ids, _ = self._robot.find_joints(FINGER_JOINTS, preserve_order=True, as_proxy=True)
        self._arm_joint_ids = arm_joint_ids.torch
        self._finger_joint_ids = finger_joint_ids.torch
        self._joint_pos_limits_t = self._robot.data.joint_pos_limits.torch.clone()

        tcp_body_ids, _ = self._robot.find_bodies(cfg.tcp_body_name)
        if len(tcp_body_ids) != 1:
            raise RuntimeError(f"Expected one TCP parent body named {cfg.tcp_body_name!r}, found {len(tcp_body_ids)}.")
        self._tcp_body_idx = tcp_body_ids[0]
        self._tcp_offset_pos = torch.tensor(cfg.tcp_offset_pos, device=dev).repeat(self.num_envs, 1)
        self._tcp_offset_quat = torch.tensor(cfg.tcp_offset_rot, device=dev).repeat(self.num_envs, 1)
        # handle grasp in the container frame: TCP pointing down, fingers across the handle
        grasp_tcp_quat_c = torch.as_tensor(HANDLE_GRASP_TCP_QUAT, device=dev, dtype=torch.float32)
        self._desired_grasp_tcp_quat_c = math_utils.quat_unique(grasp_tcp_quat_c).repeat(self.num_envs, 1)
        self._handle_grasp_point_c = torch.tensor(HANDLE_GRASP_POINT, device=dev, dtype=torch.float32)

        # robot start pose (home) from the robot cfg, in ARM_JOINTS order
        joint_pos = cfg.scene.robot.init_state.joint_pos
        self._arm_home = torch.tensor([float(joint_pos[name]) for name in ARM_JOINTS], device=dev)
        self._gripper_open_position = float(joint_pos["panda_finger_joint.*"])
        self._gripper_open_width = 2.0 * self._gripper_open_position
        # gripper_width() is the sum of the two finger joints; with the finger extensions (gripper02) the tip pads are
        # 2 * FINGER_EXTENSION["grip_y"] closer than that, so the joint sum when the pads touch the handle is larger
        # than the handle's width
        self._gripper_grasp_width = 2.0 * (0.5 * HANDLE_WIDTH - FINGER_EXTENSION["grip_y"])

        # nominal container and mixer poses (env frame), the table height and the board top (container / mixer stand)
        self.table_top = float(cfg.table_top)
        self.support_top = float(cfg.support_top)
        self._cup_reset_height = float(cfg.scene.source_cup.init_state.pos[2])
        self._cup_nominal_pos = torch.tensor(cfg.scene.source_cup.init_state.pos, device=dev, dtype=torch.float32)
        self._cup_nominal_quat = torch.tensor(cfg.scene.source_cup.init_state.rot, device=dev, dtype=torch.float32)
        self._mixer_nominal_pos = torch.tensor(cfg.scene.mixer.init_state.pos, device=dev, dtype=torch.float32)
        self._mixer_nominal_quat = torch.tensor(cfg.scene.mixer.init_state.rot, device=dev, dtype=torch.float32)

        # task geometry in the mixer frame
        def t(values):
            return torch.tensor(values, device=dev, dtype=torch.float32)

        self._chute_top_m = t(CHUTE_TOP_CENTRE)
        cx, cy, cz = CHUTE_TOP_CENTRE
        self._pour_target_m = t((cx, cy, cz + POUR_TARGET_ABOVE_CHUTE))
        self._bowl_lo_t, self._bowl_hi_t = t(MIXER_BOWL_REGION[0]), t(MIXER_BOWL_REGION[1])
        self._chute_lo_t, self._chute_hi_t = t(MIXER_CHUTE_REGION[0]), t(MIXER_CHUTE_REGION[1])
        self._mixer_lo_t, self._mixer_hi_t = t(MIXER_BBOX_REGION[0]), t(MIXER_BBOX_REGION[1])
        self._source_inner_lo_t = t(CONTAINER_CAVITY_LO)
        self._source_inner_hi_t = t(CONTAINER_CAVITY_HI)
        self._mouth_c = t((CONTAINER_CAVITY_CENTRE_X, 0.0, CONTAINER_CAVITY_HI[2]))
        self._rim_points_c = t(container_rim_points())
        self._workspace_lower_t = t(cfg.workspace_lower_bound)
        self._workspace_upper_t = t(cfg.workspace_upper_bound)

        # beans: lattice in the container frame, shared by every reset
        self._num_beans = int(self._beans.num_bodies) if self._beans is not None else 0
        local_positions = torch.tensor(
            beans_local_positions(cfg) if self._beans is not None else [], device=dev, dtype=torch.float32
        ).reshape(-1, 3)
        if local_positions.shape != (self._num_beans, 3):
            raise RuntimeError(
                f"Bean lattice has {local_positions.shape[0]} positions but the scene holds {self._num_beans} beans."
            )
        self._bean_local_position = local_positions
        self._bean_radius = bean_bounding_radius(cfg.bean_shape, cfg.bean_radius, cfg.bean_length)
        logger.info("Kitchen pour: %d beans per container (beans enabled: %s).", self._num_beans, cfg.beans_enabled)

        # episode state used by the (reused) pour-task terms
        self.pour_target_frac = torch.full((self.num_envs,), float(cfg.pour_target_frac), device=dev)
        self.episode_succeeded = torch.zeros(self.num_envs, device=dev, dtype=torch.bool)
        self._success_dwell_count = torch.zeros(self.num_envs, device=dev, dtype=torch.long)
        self._bean_region_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._bean_region_cache_step = -1
        self._bean_pos_e_cache: torch.Tensor | None = None
        self._bean_pos_e_cache_step = -1

    """
    Poses (env frame unless noted).
    """

    def _pose_w_to_e(self, pose_w: torch.Tensor) -> torch.Tensor:
        """World pose -> finite env-frame pose (env frames are translated copies of the world frame)."""
        pos = torch.nan_to_num(pose_w[:, :3], nan=0.0, posinf=0.0, neginf=0.0) - self.env_origins
        raw_quat = pose_w[:, 3:7]
        quat = torch.nan_to_num(raw_quat, nan=0.0, posinf=0.0, neginf=0.0)
        norm = torch.linalg.norm(quat, dim=-1, keepdim=True)
        ident = torch.zeros_like(raw_quat)
        ident[:, 3] = 1.0
        valid = torch.isfinite(raw_quat).all(dim=-1, keepdim=True) & (norm > 1.0e-6)
        quat = torch.where(valid, quat / torch.clamp(norm, min=1.0e-6), ident)
        return torch.cat((pos, quat), dim=-1)

    def robot_root_pose_e(self) -> torch.Tensor:
        return self._pose_w_to_e(self._robot.data.root_link_pose_w.torch)

    def pose_e_to_b(self, pose_e: torch.Tensor) -> torch.Tensor:
        """Env-frame pose -> robot base (link0) frame."""
        root = self.robot_root_pose_e()
        pos, quat = math_utils.subtract_frame_transforms(root[:, :3], root[:, 3:7], pose_e[:, :3], pose_e[:, 3:7])
        return torch.cat((torch.nan_to_num(pos), torch.nan_to_num(quat)), dim=-1)

    def tcp_pose_e(self) -> torch.Tensor:
        """Tool-centre pose in the env frame (``(N, 7)``, position + xyzw quaternion)."""
        hand = self._pose_w_to_e(self._robot.data.body_link_pose_w.torch[:, self._tcp_body_idx])
        pos, quat = math_utils.combine_frame_transforms(
            hand[:, :3], hand[:, 3:7], self._tcp_offset_pos, self._tcp_offset_quat
        )
        return torch.cat((torch.nan_to_num(pos), torch.nan_to_num(quat)), dim=-1)

    def cup_pose_e(self) -> torch.Tensor:
        """Container pose (origin at the bottom centre of its footprint incl. the handle, +x = handle side)."""
        return self._pose_w_to_e(self._source_cup.data.root_link_pose_w.torch)

    def mixer_pose_e(self) -> torch.Tensor:
        """Mixer frame pose (origin at the top of the lid plate, +x = front)."""
        return self._pose_w_to_e(self._mixer.data.root_link_pose_w.torch)

    def _cup_point_e(self, local: torch.Tensor) -> torch.Tensor:
        """A point given in the container frame -> env frame."""
        pose = self.cup_pose_e()
        return pose[:, :3] + math_utils.quat_apply(pose[:, 3:7], local.expand(self.num_envs, -1))

    def cup_grasp_point_e(self) -> torch.Tensor:
        """Grasp point on the handle (where the TCP should be when holding the container)."""
        return self._cup_point_e(self._handle_grasp_point_c)

    def cup_mouth_e(self) -> torch.Tensor:
        """Centre of the container's opening."""
        return self._cup_point_e(self._mouth_c)

    def cup_pour_point_e(self) -> torch.Tensor:
        """Pouring lip: the lowest point of the container's rim (soft minimum over its corners and edge midpoints).

        Upright, all rim points are equally high and this is the centre of the opening; tilted, it moves to the
        edge or corner over which the beans leave the container.
        """
        pose = self.cup_pose_e()
        count = self._rim_points_c.shape[0]
        quat = pose[:, None, 3:7].expand(-1, count, -1)
        rim = pose[:, None, :3] + math_utils.quat_apply(quat, self._rim_points_c.expand(self.num_envs, -1, -1))
        weights = torch.softmax(-rim[..., 2] / POUR_LIP_SOFTMIN_HEIGHT, dim=1)
        return torch.nan_to_num((weights.unsqueeze(-1) * rim).sum(dim=1))

    def _mixer_point_e(self, local: torch.Tensor) -> torch.Tensor:
        pose = self.mixer_pose_e()
        return pose[:, :3] + math_utils.quat_apply(pose[:, 3:7], local.expand(self.num_envs, -1))

    def chute_top_e(self) -> torch.Tensor:
        """Centre of the chute's top opening."""
        return self._mixer_point_e(self._chute_top_m)

    def pour_target_e(self) -> torch.Tensor:
        """Point above the chute that the container's pouring lip is guided to."""
        return self._mixer_point_e(self._pour_target_m)

    def cup_tilt(self) -> torch.Tensor:
        """Angle between the container axis and the vertical [rad]."""
        axis = torch.zeros((self.num_envs, 3), device=self.device)
        axis[:, 2] = 1.0
        up = math_utils.quat_apply(self.cup_pose_e()[:, 3:7], axis)
        return torch.acos(torch.clamp(up[:, 2], -1.0, 1.0))

    def gripper_width(self) -> torch.Tensor:
        """Sum of the two finger joint positions [m] (the finger frames' distance; the gripper02 tip pads are
        ``2 * FINGER_EXTENSION["grip_y"]`` closer, i.e. 7.4 mm less)."""
        finger_pos = self._robot.data.joint_pos.torch[:, self._finger_joint_ids]
        width = finger_pos.sum(dim=-1)
        valid = torch.isfinite(finger_pos).all(dim=-1) & torch.isfinite(width)
        return torch.where(valid, width, torch.full_like(width, self._gripper_open_width))

    def mixer_contact_forces(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Contact force magnitudes with the mixer [N]: ``(robot (N, num robot bodies), container (N,))``."""
        robot = self.scene.sensors["robot_mixer_contact"].data.normal_force_matrix_w.torch  # (N, B, 1, 3)
        cup = self.scene.sensors["cup_mixer_contact"].data.normal_force_matrix_w.torch  # (N, 1, 1, 3)
        robot = torch.nan_to_num(torch.linalg.vector_norm(robot, dim=-1).sum(dim=-1))
        cup = torch.nan_to_num(torch.linalg.vector_norm(cup, dim=-1).sum(dim=(-1, -2)))
        return robot, cup

    """
    Beans.
    """

    def bean_pos_e(self) -> torch.Tensor:
        """Bean centres in the env frame, ``(N, B, 3)``."""
        step = int(getattr(self, "common_step_counter", -1))
        if self._bean_pos_e_cache is None or self._bean_pos_e_cache_step != step:
            if self._beans is None:
                self._bean_pos_e_cache = torch.zeros((self.num_envs, 0, 3), device=self.device)
            else:
                self._bean_pos_e_cache = self._beans.data.body_link_pos_w.torch - self.env_origins[:, None, :]
            self._bean_pos_e_cache_step = step
        return self._bean_pos_e_cache

    def bean_vel_w(self) -> torch.Tensor:
        if self._beans is None:
            return torch.zeros((self.num_envs, 0, 3), device=self.device)
        return self._beans.data.body_link_lin_vel_w.torch

    def _bean_region_masks(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(in container, delivered into the mixer, spilled)`` bean masks, cached within one step.

        Delivered = in the chute (below its top opening) or in the bowl under the lid. Spilled = neither in the
        container nor delivered, and either down at table height (table, adapter, floor) or resting anywhere on
        the mixer (lid, head, base). Beans in the air are neither.
        """
        step = int(getattr(self, "common_step_counter", -1))
        if self._bean_region_cache is not None and self._bean_region_cache_step == step:
            return self._bean_region_cache
        points = self.bean_pos_e()
        margin = float(self.cfg.bean_count_margin)
        source = points_inside_box(points, self.cup_pose_e(), self._source_inner_lo_t, self._source_inner_hi_t, margin)
        mixer = self.mixer_pose_e()
        delivered = points_inside_box(points, mixer, self._bowl_lo_t, self._bowl_hi_t) | points_inside_box(
            points, mixer, self._chute_lo_t, self._chute_hi_t
        )
        delivered &= ~source
        on_mixer = points_inside_box(points, mixer, self._mixer_lo_t, self._mixer_hi_t)
        speed = torch.linalg.vector_norm(torch.nan_to_num(self.bean_vel_w()), dim=-1)
        resting = speed < float(self.cfg.spill_rest_speed)
        low = points[..., 2] <= self.support_top + float(self.cfg.spill_height_above_table)
        spilled = ~(source | delivered) & (low | (on_mixer & resting))
        self._bean_region_cache = (source, delivered, spilled)
        self._bean_region_cache_step = step
        return self._bean_region_cache

    def bean_fractions(self) -> torch.Tensor:
        """``(N, 3)``: fractions of beans in the container, delivered, spilled.

        Without beans (motion phase) this is ``(1, 0, 0)``: everything still in the container, as at the start of a
        pour with beans, so the critic's input keeps its size and meaning for fine-tuning."""
        if self._num_beans == 0:
            fractions = torch.zeros((self.num_envs, 3), device=self.device)
            fractions[:, 0] = 1.0
            return fractions
        scale = max(self._num_beans, 1)
        return torch.stack([mask.sum(dim=1).float() / scale for mask in self._bean_region_masks()], dim=-1)

    def source_bean_fraction(self) -> torch.Tensor:
        return self.bean_fractions()[:, 0]

    """
    Reset.
    """

    def _yaw_noise_quat(self, n: int, max_yaw: float) -> torch.Tensor:
        yaw = (torch.rand(n, device=self.device) * 2.0 - 1.0) * float(max_yaw)
        axis = torch.zeros((n, 3), device=self.device)
        axis[:, 2] = 1.0
        return math_utils.quat_from_angle_axis(yaw, axis)

    def _noisy_pose(self, n, nominal_pos, nominal_quat, max_xy, max_yaw, env_ids) -> torch.Tensor:
        """Nominal pose + uniform horizontal / yaw noise, in the world frame."""
        pose = torch.zeros((n, 7), device=self.device)
        pose[:, :3] = nominal_pos
        pose[:, :2] += (torch.rand((n, 2), device=self.device) * 2.0 - 1.0) * float(max_xy)
        pose[:, :3] += self.env_origins[env_ids]
        pose[:, 3:7] = math_utils.quat_mul(self._yaw_noise_quat(n, max_yaw), nominal_quat.expand(n, -1))
        return pose

    def reset_kitchen_scene(self, env_ids: torch.Tensor | slice) -> None:
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        n = env_ids.numel()
        if n == 0:
            return
        cfg = self.cfg

        # robot: home pose + noise (inside the joint limits), at rest, gripper open
        limits = self._joint_pos_limits_t[env_ids][:, self._arm_joint_ids]
        arm_q = self._arm_home.expand(n, -1) + (torch.rand((n, 7), device=self.device) * 2.0 - 1.0) * float(
            cfg.reset_joint_noise
        )
        arm_q = torch.minimum(torch.maximum(arm_q, limits[..., 0]), limits[..., 1])
        zeros7 = torch.zeros_like(arm_q)
        finger_q = torch.full((n, 2), self._gripper_open_position, device=self.device)
        zeros2 = torch.zeros_like(finger_q)
        robot = self._robot
        robot.write_joint_position_to_sim_index(position=arm_q, joint_ids=self._arm_joint_ids, env_ids=env_ids)
        robot.write_joint_velocity_to_sim_index(velocity=zeros7, joint_ids=self._arm_joint_ids, env_ids=env_ids)
        robot.set_joint_position_target_index(target=arm_q, joint_ids=self._arm_joint_ids, env_ids=env_ids)
        robot.write_joint_position_to_sim_index(position=finger_q, joint_ids=self._finger_joint_ids, env_ids=env_ids)
        robot.write_joint_velocity_to_sim_index(velocity=zeros2, joint_ids=self._finger_joint_ids, env_ids=env_ids)
        robot.set_joint_position_target_index(target=finger_q, joint_ids=self._finger_joint_ids, env_ids=env_ids)
        self.action_manager.get_term("gripper_action").set_reset_position(finger_q[:, :1], env_ids=env_ids)

        # container and mixer on the board on the left table (both with placement noise)
        cup_pose = self._noisy_pose(
            n, self._cup_nominal_pos, self._cup_nominal_quat, cfg.cup_pos_noise, cfg.cup_yaw_noise, env_ids
        )
        mixer_pose = self._noisy_pose(
            n, self._mixer_nominal_pos, self._mixer_nominal_quat, cfg.mixer_pos_noise, cfg.mixer_yaw_noise, env_ids
        )
        zeros6 = torch.zeros((n, 6), device=self.device)
        self._source_cup.write_root_pose_to_sim_index(root_pose=cup_pose, env_ids=env_ids)
        self._source_cup.write_root_velocity_to_sim_index(root_velocity=zeros6, env_ids=env_ids)
        self._mixer.write_root_pose_to_sim_index(root_pose=mixer_pose, env_ids=env_ids)
        self._mixer.write_root_velocity_to_sim_index(root_velocity=zeros6, env_ids=env_ids)

        self._reset_beans(env_ids, cup_pose)

        self._bean_region_cache = None
        self._bean_region_cache_step = -1
        self._bean_pos_e_cache = None
        self._bean_pos_e_cache_step = -1
        index_fill_(self.pour_target_frac, env_ids, float(cfg.pour_target_frac))
        index_fill_(self.episode_succeeded, env_ids, False)
        index_fill_(self._success_dwell_count, env_ids, 0)

    def reset_pour_start_scene(self, env_ids: torch.Tensor | slice) -> None:
        """Pour subtask: the arm at the pour start (``cfg.pour_start_joint_pos`` + noise), the hand closed on the
        handle with the nominal handle grasp, the container (with its beans) in the hand.

        The mixer keeps the placement noise of :meth:`reset_kitchen_scene`. The container pose follows from the TCP
        pose (forward kinematics right after the joint write) and the handle grasp: of the two equivalent grasps
        (fingers swapped) the one that leaves the container upright.
        """
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        n = env_ids.numel()
        if n == 0:
            return
        self.reset_kitchen_scene(env_ids)
        cfg = self.cfg

        # arm at the pour start + noise (inside the joint limits), at rest; fingers on the handle, commanded closed
        limits = self._joint_pos_limits_t[env_ids][:, self._arm_joint_ids]
        start = torch.tensor(cfg.pour_start_joint_pos, device=self.device, dtype=torch.float32)
        arm_q = start.expand(n, -1) + (torch.rand((n, 7), device=self.device) * 2.0 - 1.0) * float(
            cfg.pour_start_joint_noise
        )
        arm_q = torch.minimum(torch.maximum(arm_q, limits[..., 0]), limits[..., 1])
        finger_q = torch.full((n, 2), 0.5 * self._gripper_grasp_width, device=self.device)
        closed = torch.zeros_like(finger_q)
        robot = self._robot
        robot.write_joint_position_to_sim_index(position=arm_q, joint_ids=self._arm_joint_ids, env_ids=env_ids)
        robot.write_joint_velocity_to_sim_index(
            velocity=torch.zeros_like(arm_q), joint_ids=self._arm_joint_ids, env_ids=env_ids
        )
        robot.set_joint_position_target_index(target=arm_q, joint_ids=self._arm_joint_ids, env_ids=env_ids)
        robot.write_joint_position_to_sim_index(position=finger_q, joint_ids=self._finger_joint_ids, env_ids=env_ids)
        robot.write_joint_velocity_to_sim_index(velocity=closed, joint_ids=self._finger_joint_ids, env_ids=env_ids)
        robot.set_joint_position_target_index(target=closed, joint_ids=self._finger_joint_ids, env_ids=env_ids)
        self.action_manager.get_term("gripper_action").set_reset_position(closed[:, :1], env_ids=env_ids)

        # container from the TCP pose (the joint write invalidates the link poses: this read runs the kinematics)
        tcp = self.tcp_pose_e()[env_ids]
        grasp_q = self._desired_grasp_tcp_quat_c[env_ids]
        flip = torch.zeros_like(grasp_q)
        flip[:, 2] = 1.0  # 180 deg about the TCP z axis (fingers swapped), as in rewards.handle_grasp_to_tcp_quat
        best_quat, best_up = None, None
        for q_c in (grasp_q, math_utils.quat_mul(grasp_q, flip)):
            cup_quat = math_utils.quat_mul(tcp[:, 3:7], math_utils.quat_conjugate(q_c))
            z_axis = torch.zeros((n, 3), device=self.device)
            z_axis[:, 2] = 1.0
            up = math_utils.quat_apply(cup_quat, z_axis)[:, 2]
            if best_quat is None:
                best_quat, best_up = cup_quat, up
            else:
                better = (up > best_up)[:, None]
                best_quat = torch.where(better, cup_quat, best_quat)
                best_up = torch.maximum(up, best_up)
        cup_quat = math_utils.quat_unique(best_quat)
        cup_pos = tcp[:, :3] - math_utils.quat_apply(cup_quat, self._handle_grasp_point_c.expand(n, -1))
        cup_pose = torch.cat((cup_pos + self.env_origins[env_ids], cup_quat), dim=-1)
        self._source_cup.write_root_pose_to_sim_index(root_pose=cup_pose, env_ids=env_ids)
        self._source_cup.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((n, 6), device=self.device), env_ids=env_ids
        )
        self._reset_beans(env_ids, cup_pose)
        self._bean_region_cache = None
        self._bean_region_cache_step = -1
        self._bean_pos_e_cache = None
        self._bean_pos_e_cache_step = -1

    def _reset_beans(self, env_ids: torch.Tensor, cup_pose_w: torch.Tensor) -> None:
        """Bean lattice inside the (restored) container, at rest (same scheme as the pour env)."""
        if self._beans is None:
            return
        n = env_ids.shape[0]
        local = self._bean_local_position[None].expand(n, -1, -1).clone()
        jitter = float(self.cfg.bean_reset_jitter)
        if jitter > 0.0:
            local[..., :2] += (torch.rand_like(local[..., :2]) * 2.0 - 1.0) * jitter
        cup_quat = cup_pose_w[:, None, 3:7].expand(-1, self._num_beans, -1)
        bean_pos = cup_pose_w[:, None, :3] + math_utils.quat_apply(cup_quat, local)
        if self.cfg.bean_shape == "sphere":
            bean_quat = cup_quat
        else:
            yaw = torch.rand((n, self._num_beans), device=self.device) * (2.0 * torch.pi)
            axis = torch.zeros((n, self._num_beans, 3), device=self.device)
            axis[..., 2] = 1.0
            bean_quat = math_utils.quat_mul(cup_quat, math_utils.quat_from_angle_axis(yaw, axis))
        self._beans.write_body_pose_to_sim_index(body_poses=torch.cat((bean_pos, bean_quat), dim=-1), env_ids=env_ids)
        self._beans.write_body_velocity_to_sim_index(
            body_velocities=torch.zeros((n, self._num_beans, 6), device=self.device), env_ids=env_ids
        )
