# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scripted expert of the kitchen pour task: tests whether the task can be solved in the simulation.

It acts through the task's own action space (filtered relative joint deltas + binary gripper), so whatever it does a
policy can do too. It uses privileged state (container, mixer and TCP poses) and differential IK; it is a test tool and
a source of demonstrations / reset states, not something to deploy. Run it with ``scripts/kitchen_pour_expert.py``.

Phases (per environment, vectorized):

0. ``PREGRASP``  TCP 10 cm above the handle grasp point, in the handle grasp orientation, hand open
1. ``DESCEND``   TCP down to the grasp point (the last 3 cm only while centred over the handle)
2. ``CLOSE``     close the hand on the handle and wait until the fingers press
3. ``LIFT``      lift the container straight up, kept upright
4. ``RAISE``     raise it until its bottom is ``raise_clearance`` above the chute top, turning it so that its handle
                 points to the mixer's front (the hand then stays in front of the mixer, away from its head)
5. ``CARRY``     carry it at that height until its pouring point is above the chute (a straight move from the board
                 would clip the chute's walls)
6. ``LOWER``     lower it until its bottom is ``wall_clearance`` above the chute top
7. ``TILT``      tilt to ``tilt_deg`` over its -y long side (away from the robot), biased by ``corner_bias_deg`` towards
                 the back end so the back corner (over the chute) is the lowest rim point; the tilt axis runs along the
                 mixer's front-back axis, so the hand swings sideways over the lid, not into the mixer's head. The
                 pouring point (the task's soft-lowest rim point, ``env.cup_pour_point_e``) is kept over the chute and
                 lowered as the body swings up
8. ``HOLD``      hold the pour pose until the episode ends

Control notes (both matter for any controller of this task, including a learned one):

* The arm action's delta is re-added to the current joint positions on every physics substep, so it acts as a joint
  VELOCITY (~ stiffness / damping x delta); the expert commands a velocity towards the IK solution through it and
  inverts the action's low-pass filter.
* The container can turn in the hand about the finger axis (its weight hangs ~10 cm beside the handle and only the
  pads' friction torque resists). From ``LIFT`` on the hand is therefore steered to put the CONTAINER where it should
  be, with the grasp re-measured every step and integral action on the container's position.

Targets move towards their goals at a limited speed; the IK command each step is the rate-limited target.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.utils import math as math_utils

from .kitchen_env import POUR_LIP_SOFTMIN_HEIGHT
from .layout import CHUTE_TOP_CENTRE, CONTAINER_CAVITY_HI, HANDLE_GRASP_TCP_QUAT, container_rim_points

if TYPE_CHECKING:
    from .kitchen_env import FrankaKitchenPourEnv

PHASES = ("PREGRASP", "DESCEND", "CLOSE", "LIFT", "RAISE", "CARRY", "LOWER", "TILT", "HOLD")
PREGRASP, DESCEND, CLOSE, LIFT, RAISE, CARRY, LOWER, TILT, HOLD = range(len(PHASES))


class KitchenPourExpert:
    """Vectorized scripted expert; call :meth:`act` every step and :meth:`reset` for environments that were reset."""

    def __init__(
        self,
        env: FrankaKitchenPourEnv,
        pregrasp_height: float = 0.10,
        lift_height: float = 0.12,
        carry_height: float = 0.08,
        raise_clearance: float = 0.06,
        wall_clearance: float = 0.04,
        pour_front_offset: float = 0.015,
        lip_above_chute: float = 0.03,
        tilt_deg: float = 75.0,
        corner_bias_deg: float = 20.0,
        tilt_speed_deg: float = 30.0,
        max_speed: float = 0.30,
        descend_speed: float = 0.08,
        max_angular_speed: float = 1.2,
        carry_angular_speed: float = 0.6,
        integral_gain: float = 3.0,
        ik_damping: float = 0.05,
        posture_gain: float = 0.3,
        force_grasp_flip: bool | None = True,  # this grasp leaves joint 7 room for the 90 deg turn (False hit its limit)
        limit_margin: float = 0.6,
        limit_gain: float = 2.0,
        close_steps: int = 25,
        joint_gain: float = 10.0,
        max_joint_speed: float = 1.0,
    ) -> None:
        self.env = env
        self.n = env.num_envs
        self.force_grasp_flip = force_grasp_flip
        self.device = env.device
        self.dt = float(env.step_dt)
        self.pregrasp_height = pregrasp_height
        self.lift_height = lift_height
        self.carry_height = carry_height
        self.raise_clearance = raise_clearance
        cx, cy, cz = CHUTE_TOP_CENTRE
        self._pour_offset_m = torch.tensor((cx + pour_front_offset, cy, cz), device=env.device, dtype=torch.float32)
        self.wall_clearance = wall_clearance
        self.lip_above_chute = lip_above_chute
        self.tilt = math.radians(tilt_deg)
        self.tilt_rate = math.radians(tilt_speed_deg) * self.dt
        self.max_step = max_speed * self.dt
        self.descend_step = descend_speed * self.dt
        self.max_angle_step = max_angular_speed * self.dt
        self.carry_angle_step = carry_angular_speed * self.dt
        self.integral_gain = integral_gain
        self.close_steps = close_steps
        self.joint_gain = joint_gain
        self.max_joint_speed = max_joint_speed

        robot = env._robot
        self._arm_ids = env._arm_joint_ids
        self._hand_idx = env._tcp_body_idx
        self._jacobi_idx = self._hand_idx - 1 if robot.is_fixed_base else self._hand_idx
        arm_cfg = env.cfg.actions.arm_action
        self._action_scale = float(arm_cfg.scale)
        stiffness = robot.data.joint_stiffness.torch[:, self._arm_ids]
        damping = robot.data.joint_damping.torch[:, self._arm_ids]
        self._damping_over_stiffness = damping / stiffness.clamp(min=1e-6)
        self.ik_damping = ik_damping
        self.posture_gain = posture_gain
        self._posture = env._arm_home.expand(self.n, -1).clone()
        self._limits = env._joint_pos_limits_t[:, self._arm_ids].clone()
        self.limit_margin = limit_margin
        self.limit_gain = limit_gain
        dev = self.device
        self._grasp_quat_c = torch.tensor(HANDLE_GRASP_TCP_QUAT, device=dev, dtype=torch.float32)
        flip = torch.tensor((0.0, 0.0, 1.0, 0.0), device=dev)  # 180 deg about the TCP z axis (fingers swapped)
        self._grasp_quat_c_flipped = math_utils.quat_mul(self._grasp_quat_c[None], flip[None])[0]
        # pour direction in the container frame: mostly -y (the long side facing away from the robot at the pour pose),
        # a little -x (the back end, away from the handle) so the back corner is the lowest rim point
        g = math.radians(corner_bias_deg)
        pour_dir = torch.tensor((-math.sin(g), -math.cos(g), 0.0), device=dev)
        self._tilt_axis_c = torch.linalg.cross(torch.tensor((0.0, 0.0, 1.0), device=dev), pour_dir)
        # aim the point the task measures: the soft-lowest rim point (env.cup_pour_point_e) at the final tilt
        rim = torch.tensor(container_rim_points(), device=dev, dtype=torch.float32)
        final = math_utils.quat_from_angle_axis(torch.tensor([self.tilt], device=dev), self._tilt_axis_c[None])
        rim_z = math_utils.quat_apply(final.expand(rim.shape[0], -1), rim)[:, 2]
        weights = torch.softmax(-rim_z / POUR_LIP_SOFTMIN_HEIGHT, dim=0)
        self._lip_c = (weights[:, None] * rim).sum(dim=0)
        self.phase = torch.zeros(self.n, dtype=torch.long, device=dev)
        self.timer = torch.zeros(self.n, dtype=torch.long, device=dev)
        self.tilt_now = torch.zeros(self.n, device=dev)
        self.grasp_flip = torch.zeros(self.n, dtype=torch.bool, device=dev)
        self.tcp_in_cup_pos = torch.zeros((self.n, 3), device=dev)
        self.tcp_in_cup_quat = torch.zeros((self.n, 4), device=dev)
        self.tcp_in_cup_quat[:, 3] = 1.0
        self.cmd_pos = torch.zeros((self.n, 3), device=dev)
        self.cmd_quat = torch.zeros((self.n, 4), device=dev)
        self.cmd_quat[:, 3] = 1.0
        self.lift_cup_z = torch.zeros(self.n, device=dev)
        self.integral = torch.zeros((self.n, 3), device=dev)
        self.last_lip_error_vec = torch.zeros((self.n, 3), device=dev)
        self.max_phase = torch.zeros(self.n, dtype=torch.long, device=dev)
        self.reset(torch.arange(self.n, device=dev))

    # ------------------------------------------------------------------ helpers

    def reset(self, env_ids: torch.Tensor) -> None:
        """Start over (call after the environment reset these ids)."""
        if env_ids.numel() == 0:
            return
        tcp = self.env.tcp_pose_e()
        self.phase[env_ids] = PREGRASP
        self.timer[env_ids] = 0
        self.tilt_now[env_ids] = 0.0
        self.integral[env_ids] = 0.0
        self.cmd_pos[env_ids] = tcp[env_ids, :3]
        self.cmd_quat[env_ids] = tcp[env_ids, 3:7]
        # the nearer of the two equivalent handle grasps (fingers swapped)
        cup_quat = self.env.cup_pose_e()[env_ids, 3:7]
        a = math_utils.quat_mul(cup_quat, self._grasp_quat_c.expand(len(env_ids), -1))
        b = math_utils.quat_mul(cup_quat, self._grasp_quat_c_flipped.expand(len(env_ids), -1))
        if self.force_grasp_flip is None:
            self.grasp_flip[env_ids] = _angle(b, tcp[env_ids, 3:7]) < _angle(a, tcp[env_ids, 3:7])
        else:
            self.grasp_flip[env_ids] = bool(self.force_grasp_flip)

    def _grasp_tcp_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        cup = self.env.cup_pose_e()
        local = torch.where(self.grasp_flip[:, None], self._grasp_quat_c_flipped, self._grasp_quat_c)
        return self.env.cup_grasp_point_e(), math_utils.quat_mul(cup[:, 3:7], local)

    def _lip_height(self, tilt: torch.Tensor) -> torch.Tensor:
        """Lip height above the chute top for a tilt: the far wall's bottom edge (70 mm below the lip when upright,
        swinging under the body as it tilts) stays ``wall_clearance`` above the chute top; never below
        ``lip_above_chute``."""
        wall = (CONTAINER_CAVITY_HI[2] + 0.005) * torch.cos(tilt).clamp(min=0.0)
        return torch.clamp(wall + self.wall_clearance, min=self.lip_above_chute)

    def _pour_cup_pose(self, lip_height, tilt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Container pose with its pouring corner at ``lip_height`` above the chute top, tilted by ``tilt``.

        Heading: the mixer's yaw, i.e. the handle (+x) points to the mixer's front and the hand stays in front of the
        mixer, away from its head. Tilt: about the horizontal axis perpendicular to the pour direction (mostly the
        container's x axis = the mixer's front-back axis, which the fingers hold firmly): the -y long side goes down,
        the body rises on the other side, and the hand swings sideways over the lid, never towards the head. The small
        rest lowers the back (-x) end, so the back corner, over the chute, is the lowest rim point."""
        mixer_quat = self.env.mixer_pose_e()[:, 3:7]
        yaw = 2.0 * torch.atan2(mixer_quat[:, 2], mixer_quat[:, 3])
        z = torch.zeros(self.n, device=self.device)
        yaw_quat = math_utils.quat_from_euler_xyz(z, z, yaw)
        axis = self._tilt_axis_c.expand(self.n, -1)
        tilt_quat = math_utils.quat_from_angle_axis(tilt, axis)
        cup_quat = math_utils.quat_mul(yaw_quat, tilt_quat)
        # pour point: over the chute, shifted towards the mixer's front (away from its head, which overhangs 2 cm behind
        # the chute hole)
        lip = self.env._mixer_point_e(self._pour_offset_m)
        lip[:, 2] = lip[:, 2] + lip_height
        cup_pos = lip - math_utils.quat_apply(cup_quat, self._lip_c.expand(self.n, -1))
        return cup_pos, cup_quat

    def _tcp_from_cup(self, cup_pos: torch.Tensor, cup_quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return math_utils.combine_frame_transforms(cup_pos, cup_quat, self.tcp_in_cup_pos, self.tcp_in_cup_quat)

    # ------------------------------------------------------------------ main

    def act(self) -> torch.Tensor:
        """Actions ``(N, 8)`` for the current state: 7 arm values in [-1, 1] and the gripper (+1 open, -1 close)."""
        env = self.env
        tcp = env.tcp_pose_e()
        tcp_pos, tcp_quat = tcp[:, :3], tcp[:, 3:7]
        grasp_pos, grasp_quat = self._grasp_tcp_pose()
        up = torch.zeros_like(grasp_pos)
        up[:, 2] = 1.0

        goal_pos = tcp_pos.clone()
        goal_quat = tcp_quat.clone()
        ph = self.phase

        m = ph == PREGRASP
        goal_pos[m] = (grasp_pos + self.pregrasp_height * up)[m]
        goal_quat[m] = grasp_quat[m]
        # descend only while the hand is centred over the handle (else the fingertips land on the box's wall)
        m = ph == DESCEND
        side_error = torch.linalg.vector_norm((tcp_pos - grasp_pos)[:, :2], dim=-1)
        hold = m & (side_error > 0.008)
        goal_pos[m] = grasp_pos[m]
        # the last 3 cm only when centred (the handle leaves ~12 mm to the box wall)
        goal_pos[hold, 2] = torch.maximum(
            grasp_pos[hold, 2] + 0.03, torch.minimum(self.cmd_pos[hold, 2], tcp_pos[hold, 2])
        )
        goal_quat[m] = grasp_quat[m]
        m = ph == CLOSE
        goal_pos[m] = grasp_pos[m]
        goal_quat[m] = grasp_quat[m]

        # lift straight up from where the hand closed
        cup = env.cup_pose_e()
        m = ph == LIFT
        if m.any():
            # straight up, container kept upright at its yaw
            upright = _yaw_only(cup[:, 3:7])
            lifted = cup[:, :3].clone()
            lifted[:, 2] = self.lift_cup_z
            pos, quat = self._tcp_from_cup(lifted, upright)
            goal_pos[m] = pos[m]
            goal_quat[m] = quat[m]
        # carried phases: TCP target from the desired container pose and how the hand holds it NOW. The container can turn
        # in the hand about the finger axis (its weight hangs beside the handle); re-measuring every step closes the
        # loop on the container's own pose (the hand tilts to keep it where it should be).
        carried = ph >= LIFT
        if carried.any():
            rel_pos, rel_quat = math_utils.subtract_frame_transforms(cup[:, :3], cup[:, 3:7], tcp_pos, tcp_quat)
            self.tcp_in_cup_pos[carried] = rel_pos[carried]
            self.tcp_in_cup_quat[carried] = rel_quat[carried]
        cup_goal_pos = cup[:, :3].clone()
        cup_goal_quat = cup[:, 3:7].clone()
        m = ph == RAISE
        if m.any():
            _, pour_quat = self._pour_cup_pose(torch.zeros_like(self.tilt_now), torch.zeros_like(self.tilt_now))
            raised = cup[:, :3].clone()
            raised[:, 2] = self.env.chute_top_e()[:, 2] + self.raise_clearance
            pos, quat = self._tcp_from_cup(raised, pour_quat)
            goal_pos[m] = pos[m]
            goal_quat[m] = quat[m]
            cup_goal_pos[m] = raised[m]
            cup_goal_quat[m] = pour_quat[m]
        for phase in (CARRY, LOWER, TILT, HOLD):
            m = ph == phase
            if m.any():
                tilt = self.tilt_now if phase in (TILT, HOLD) else torch.zeros_like(self.tilt_now)
                if phase == CARRY:
                    lip_height = torch.full_like(tilt, self.lip_above_chute + self.carry_height)
                else:
                    lip_height = self._lip_height(tilt)
                cup_pos, cup_quat = self._pour_cup_pose(lip_height, tilt)
                pos, quat = self._tcp_from_cup(cup_pos, cup_quat)
                goal_pos[m] = pos[m]
                goal_quat[m] = quat[m]
                cup_goal_pos[m] = cup_pos[m]
                cup_goal_quat[m] = cup_quat[m]
        # the container's own error (carried phases are judged on the container, not the hand)
        lip_now = cup[:, :3] + math_utils.quat_apply(cup[:, 3:7], self._lip_c.expand(self.n, -1))
        lip_goal = cup_goal_pos + math_utils.quat_apply(cup_goal_quat, self._lip_c.expand(self.n, -1))
        lip_err = torch.linalg.vector_norm(lip_goal - lip_now, dim=-1)
        cup_ang_err = _angle(cup_goal_quat, cup[:, 3:7])

        # rate-limited command towards the goal
        delta = goal_pos - self.cmd_pos
        dist = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
        max_step = torch.where(ph == DESCEND, self.descend_step, self.max_step).unsqueeze(-1)
        max_angle_step = torch.where(ph >= LIFT, self.carry_angle_step, self.max_angle_step).unsqueeze(-1)
        self.cmd_pos += delta * torch.clamp(max_step / dist.clamp(min=1e-9), max=1.0)
        rot = math_utils.quat_mul(goal_quat, math_utils.quat_conjugate(self.cmd_quat))
        axis_angle = math_utils.axis_angle_from_quat(math_utils.quat_unique(rot))
        angle = torch.linalg.vector_norm(axis_angle, dim=-1, keepdim=True)
        step = axis_angle * torch.clamp(max_angle_step / angle.clamp(min=1e-9), max=1.0)
        step_angle = torch.linalg.vector_norm(step, dim=-1)
        step_axis = step / step_angle.clamp(min=1e-9)[:, None]
        self.cmd_quat = math_utils.quat_unique(
            math_utils.quat_mul(math_utils.quat_from_angle_axis(step_angle, step_axis), self.cmd_quat)
        )

        # integral action on the container's position error while it is carried (payload sag, in-hand slip)
        near = torch.linalg.vector_norm(self.last_lip_error_vec, dim=-1) < 0.06
        carried_now = ((ph >= CARRY) & near).unsqueeze(-1)
        keep = (ph >= CARRY).unsqueeze(-1)
        self.integral = torch.where(
            carried_now,
            (self.integral + self.integral_gain * self.dt * self.last_lip_error_vec).clamp(-0.06, 0.06),
            torch.where(keep, self.integral, torch.zeros_like(self.integral)),
        )
        arm = self._ik_actions(self.cmd_pos + self.integral, self.cmd_quat)

        # phase transitions (on the real TCP, not the command)
        pos_err = torch.linalg.vector_norm(goal_pos - tcp_pos, dim=-1)
        ang_err = _angle(goal_quat, tcp_quat)
        cmd_done = torch.linalg.vector_norm(goal_pos - self.cmd_pos, dim=-1) < 1e-4
        reached = cmd_done & (pos_err < 0.01) & (ang_err < 0.08)
        self.last_errors = (
            pos_err,
            ang_err,
            torch.linalg.vector_norm(goal_pos - self.cmd_pos, dim=-1),
            lip_err,
            cup_ang_err,
        )
        self.last_lip_error_vec = lip_goal - lip_now
        self.last_hand_error_vec = goal_pos - tcp_pos
        self.timer += 1
        advance = torch.zeros_like(reached)
        advance |= (ph == PREGRASP) & cmd_done & (pos_err < 0.004) & (ang_err < 0.05)
        at_handle = torch.linalg.vector_norm(grasp_pos - tcp_pos, dim=-1) < 0.008
        advance |= (ph == DESCEND) & at_handle & (ang_err < 0.08)
        advance |= (ph == CLOSE) & (self.timer >= self.close_steps)
        advance |= (ph == LIFT) & reached
        cup_reached = cmd_done & (lip_err < 0.015) & (cup_ang_err < 0.15)
        # RAISE / CARRY are via points above the mixer: looser tolerances (LOWER and TILT are precise)
        advance |= (ph == RAISE) & cmd_done & (lip_err < 0.035) & (cup_ang_err < 0.2)
        advance |= (ph == CARRY) & cmd_done & (lip_err < 0.025) & (cup_ang_err < 0.15)
        advance |= (ph == LOWER) & cup_reached
        self.tilt_now = torch.where(ph == TILT, (self.tilt_now + self.tilt_rate).clamp(max=self.tilt), self.tilt_now)
        advance |= (ph == TILT) & (self.tilt_now >= self.tilt) & (lip_err < 0.02)
        advance &= ph < HOLD

        # leaving CLOSE: remember how the TCP holds the container, and where lifting starts
        closing = advance & (ph == CLOSE)
        if closing.any():
            rel_pos, rel_quat = math_utils.subtract_frame_transforms(cup[:, :3], cup[:, 3:7], tcp_pos, tcp_quat)
            self.tcp_in_cup_pos[closing] = rel_pos[closing]
            self.tcp_in_cup_quat[closing] = rel_quat[closing]
            self.lift_cup_z[closing] = cup[closing, 2] + self.lift_height
        self.phase = torch.where(advance, ph + 1, ph)
        self.timer = torch.where(advance, torch.zeros_like(self.timer), self.timer)
        self.max_phase = torch.maximum(self.max_phase, self.phase)

        gripper = torch.where(self.phase >= CLOSE, -1.0, 1.0).unsqueeze(-1)
        return torch.cat((arm, gripper), dim=-1)

    def _ik_actions(self, tcp_pos_e: torch.Tensor, tcp_quat_e: torch.Tensor) -> torch.Tensor:
        """Arm actions that move the hand towards the commanded TCP pose (differential IK in the robot base frame)."""
        env = self.env
        robot = env._robot
        root = env.robot_root_pose_e()
        hand = env._pose_w_to_e(robot.data.body_link_pose_w.torch[:, self._hand_idx])
        # commanded TCP -> commanded hand (TCP = hand + tcp_offset)
        offset_pos = env._tcp_offset_pos
        offset_quat = env._tcp_offset_quat
        inv_pos, inv_quat = math_utils.subtract_frame_transforms(
            offset_pos, offset_quat, torch.zeros_like(offset_pos), _identity(self.n, self.device)
        )
        hand_cmd_pos, hand_cmd_quat = math_utils.combine_frame_transforms(tcp_pos_e, tcp_quat_e, inv_pos, inv_quat)
        # to the base frame
        cmd_pos_b, cmd_quat_b = math_utils.subtract_frame_transforms(
            root[:, :3], root[:, 3:7], hand_cmd_pos, hand_cmd_quat
        )
        hand_pos_b, hand_quat_b = math_utils.subtract_frame_transforms(
            root[:, :3], root[:, 3:7], hand[:, :3], hand[:, 3:7]
        )
        jacobian = robot.data.body_link_jacobian_w.torch[:, self._jacobi_idx, :, :][:, :, self._arm_ids].clone()
        base_rot = math_utils.matrix_from_quat(math_utils.quat_conjugate(root[:, 3:7]))
        jacobian[:, :3] = torch.bmm(base_rot, jacobian[:, :3])
        jacobian[:, 3:] = torch.bmm(base_rot, jacobian[:, 3:])
        joint_pos = robot.data.joint_pos.torch[:, self._arm_ids]
        # damped least squares for the hand pose + the spare (7th) degree of freedom pulled towards the home posture
        # in the Jacobian's null space (keeps elbow and wrist in sensible poses, away from the mixer and the limits)
        pos_err, rot_err = math_utils.compute_pose_error(
            hand_pos_b, hand_quat_b, cmd_pos_b, cmd_quat_b, rot_error_type="axis_angle"
        )
        error = torch.cat((pos_err, rot_err), dim=-1).unsqueeze(-1)
        jt = jacobian.transpose(1, 2)
        damping = (self.ik_damping**2) * torch.eye(6, device=self.device).expand(self.n, -1, -1)
        j_pinv = jt @ torch.linalg.solve(jacobian @ jt + damping, torch.eye(6, device=self.device).expand(self.n, -1, -1))
        dq_task = (j_pinv @ error).squeeze(-1)
        null = torch.eye(7, device=self.device).expand(self.n, -1, -1) - j_pinv @ jacobian
        # posture + joint-limit avoidance: within limit_margin of a limit, a strong push back towards the centre
        lo, hi = self._limits[:, :, 0], self._limits[:, :, 1]
        margin = torch.minimum(joint_pos - lo, hi - joint_pos)
        near_limit = torch.clamp(1.0 - margin / self.limit_margin, 0.0, 1.0)
        centre = 0.5 * (lo + hi)
        pull = self.posture_gain * (self._posture - joint_pos) + self.limit_gain * near_limit * (centre - joint_pos)
        dq_posture = (null @ pull.unsqueeze(-1)).squeeze(-1)
        joint_des = joint_pos + dq_task + dq_posture
        # The applied delta is added to the CURRENT joint positions on every physics substep (RelativeJointPositionAction
        # .apply_actions), so with the joint drive (stiffness K, damping D, gravity off) it acts as a velocity command:
        # joint velocity ~= K / D * delta. Command a joint velocity towards the IK solution through it.
        velocity = self.joint_gain * (joint_des - joint_pos)
        peak = velocity.abs().amax(dim=-1, keepdim=True)
        velocity = velocity * torch.clamp(self.max_joint_speed / peak.clamp(min=1e-9), max=1.0)  # keep the direction
        desired = velocity * self._damping_over_stiffness
        # The arm action is low-pass filtered (applied = alpha * scale * raw + (1 - alpha) * previous applied): invert
        # the filter so the applied delta is the one wanted now.
        arm_term = env.action_manager.get_term("arm_action")
        alpha = float(arm_term._alpha)
        previous = arm_term._previous_delta
        raw = (desired - (1.0 - alpha) * previous) / (alpha * self._action_scale)
        return torch.clamp(raw, -1.0, 1.0)


def _identity(n: int, device) -> torch.Tensor:
    quat = torch.zeros((n, 4), device=device)
    quat[:, 3] = 1.0
    return quat


def _angle(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Rotation angle between two (x, y, z, w) quaternions [rad]."""
    dot = torch.abs((q1 * q2).sum(dim=-1)).clamp(max=1.0)
    return 2.0 * torch.acos(dot)


def _yaw_only(quat: torch.Tensor) -> torch.Tensor:
    """The yaw part of (x, y, z, w) quaternions (heading of the x axis), as a rotation about z."""
    x_axis = torch.zeros((quat.shape[0], 3), device=quat.device)
    x_axis[:, 0] = 1.0
    heading = math_utils.quat_apply(quat, x_axis)
    yaw = torch.atan2(heading[:, 1], heading[:, 0])
    zero = torch.zeros_like(yaw)
    return math_utils.quat_from_euler_xyz(zero, zero, yaw)
