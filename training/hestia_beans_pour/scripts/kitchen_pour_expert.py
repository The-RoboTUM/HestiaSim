# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the scripted expert on the kitchen pour task and report whether it solves it.

Every environment runs ``--episodes`` episodes (with the task's normal placement / sensor / actuation noise); the
script prints, per episode outcome, how many ended in success, each failure, or time-out, the furthest expert phase
reached, and the bean fractions at the end.

.. code-block:: bash

    cd training/hestia_beans_pour
    PY=~/IsaacLab/.venv/bin/python
    $PY scripts/kitchen_pour_expert.py --num_envs 16                                  # with beans
    $PY scripts/kitchen_pour_expert.py --task HestiaBeansPour-Franka-Kitchen-Motion   # no beans
    $PY scripts/kitchen_pour_expert.py --num_envs 1 --visualizer kit                  # watch it
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from collections import Counter

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import validate

from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import hestia_beans_pour.tasks  # noqa: F401  (registers the tasks)


def _joint_margin(base, i: int) -> list[float]:
    """Distance of each arm joint to its nearer limit [rad]."""
    q = base._robot.data.joint_pos.torch[i, base._arm_joint_ids]
    limits = base._joint_pos_limits_t[i, base._arm_joint_ids]
    return torch.minimum(q - limits[:, 0], limits[:, 1] - q).tolist()


def _in_mixer(base, point_e, i: int):
    from isaaclab.utils import math as math_utils

    mixer = base.mixer_pose_e()[i]
    return math_utils.quat_apply_inverse(mixer[None, 3:7], (point_e - mixer[:3])[None])[0].tolist()


def _min_link_head_gap(base, i: int) -> float:
    """Smallest distance from the robot's link origins (link5..hand, fingers) to the mixer head box (mixer frame
    x -0.296..0.058, |y| <= 0.1115, z 0.052..0.106) [m]; negative = inside."""
    from isaaclab.utils import math as math_utils

    names = base._robot.body_names
    ids = [k for k, name in enumerate(names) if any(t in name for t in ("link5", "link6", "link7", "hand", "finger"))]
    mixer = base.mixer_pose_e()[i]
    gaps = []
    for k in ids:
        p = base._pose_w_to_e(base._robot.data.body_link_pose_w.torch[:, k])[i, :3]
        q = math_utils.quat_apply_inverse(mixer[None, 3:7], (p - mixer[:3])[None])[0]
        lo = torch.tensor((-0.296, -0.1115, 0.052), device=q.device)
        hi = torch.tensor((0.058, 0.1115, 0.106), device=q.device)
        outside = torch.clamp(lo - q, min=0) + torch.clamp(q - hi, min=0)
        gaps.append(float(torch.linalg.vector_norm(outside)) if bool((outside > 0).any()) else -0.01)
    return min(gaps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scripted expert for the kitchen pour task.")
    parser.add_argument("--task", type=str, default="HestiaBeansPour-Franka-Kitchen-Pour")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--episodes", type=int, default=1, help="Episodes per environment.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--debug", action="store_true", help="Print per-environment errors.")
    parser.add_argument(
        "--grasp_flip", choices=("auto", "on", "off"), default="on", help="Which of the two handle grasps to use."
    )
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
    sys.argv = [sys.argv[0]] + hydra_args
    torch.manual_seed(args_cli.seed)

    env_cfg, _ = resolve_task_config(args_cli.task, "")
    apply_env_overrides(args_cli, env_cfg)
    validate(env_cfg)

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        from hestia_beans_pour.tasks.kitchen_pour.expert import PHASES, KitchenPourExpert

        env = gym.make(args_cli.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        base = env.unwrapped
        with torch.inference_mode():
            env.reset()
        # start every environment at the beginning of an episode (the train script staggers them, this does not)
        with torch.inference_mode():
            flip = {"auto": None, "on": True, "off": False}[args_cli.grasp_flip]
            expert = KitchenPourExpert(base, force_grasp_flip=flip)
            last_fractions = base.bean_fractions().clone()
        tm = base.termination_manager
        if args_cli.debug:
            from pxr import Usd, UsdPhysics, UsdShade

            stage = base.sim.stage
            for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/Robot"), Usd.TraverseInstanceProxies()):
                if prim.HasAPI(UsdPhysics.CollisionAPI) and "finger" in str(prim.GetPath()):
                    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
                    print(f"[pads] {prim.GetPath()} -> {mat.GetPath() if mat else None}", flush=True)
        n = base.num_envs
        done_episodes = torch.zeros(n, dtype=torch.long, device=base.device)
        outcomes: Counter[str] = Counter()
        phases: Counter[str] = Counter()
        final_fractions = []
        contact_steps: Counter[tuple[str, str]] = Counter()
        contact_max: dict[tuple[str, str], float] = {}
        body_names = base.scene.sensors["robot_mixer_contact"].body_names
        steps = 0
        sim = base.sim
        while sim.is_running() and bool((done_episodes < args_cli.episodes).any()):
            with torch.inference_mode():
                actions = expert.act()
                _, _, terminated, truncated, _ = env.step(actions)
                steps += 1
                dones = (terminated | truncated).nonzero().flatten()
                for i in dones.tolist():
                    if done_episodes[i] >= args_cli.episodes:
                        continue
                    reason = next((name for name in tm.active_terms if bool(tm.get_term(name)[i])), "unknown")
                    outcomes[reason] += 1
                    phases[PHASES[int(expert.max_phase[i])]] += 1
                    final_fractions.append(last_fractions[i].tolist())
                    done_episodes[i] += 1
                if dones.numel():
                    expert.reset(dones)
                    expert.max_phase[dones] = 0
                last_fractions = base.bean_fractions().clone()
                # contacts with the mixer, per phase and part (robot link or container)
                robot_f, cup_f = base.mixer_contact_forces()
                for i in range(n):
                    phase = PHASES[int(expert.phase[i])]
                    parts = [(body_names[k], float(robot_f[i, k])) for k in range(robot_f.shape[1]) if robot_f[i, k] > 1.0]
                    if cup_f[i] > 1.0:
                        parts.append(("container", float(cup_f[i])))
                    if args_cli.debug and parts and (steps % 10 == 0 or max(f for _, f in parts) > 100.0):
                        from isaaclab.utils import math as math_utils

                        from hestia_beans_pour.tasks.kitchen_pour.layout import container_collider_boxes

                        cup = base.cup_pose_e()[i]
                        corners = torch.tensor(
                            [[c[0] + sx * h[0], c[1] + sy * h[1], c[2] + sz * h[2]] for _, c, h in container_collider_boxes()
                             for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                            device=cup.device,
                        )
                        world = cup[:3] + math_utils.quat_apply(cup[3:7].expand(len(corners), -1), corners)
                        local = torch.stack([torch.tensor(_in_mixer(base, w, i), device=cup.device) for w in world])
                        names = base._robot.body_names
                        link6 = base._pose_w_to_e(base._robot.data.body_link_pose_w.torch[:, names.index("panda_link6")])[i, :3]
                        print(
                            f"      contact env {i} {phase} t={steps * base.step_dt:5.2f}s "
                            + ", ".join(f"{p} {f:.0f} N" for p, f in parts)
                            + f" | container in mixer frame x {local[:, 0].min():+.3f}..{local[:, 0].max():+.3f} "
                            f"y {local[:, 1].min():+.3f}..{local[:, 1].max():+.3f} z {local[:, 2].min():+.3f}..{local[:, 2].max():+.3f}"
                            f" | link6 (mixer frame) " + " ".join(f"{v:+.3f}" for v in _in_mixer(base, link6, i))
                            + f" | tilt {base.cup_tilt()[i] * 57.3:.0f} deg",
                            flush=True,
                        )
                    for part, force in parts:
                        key = (phase, part)
                        contact_steps[key] += 1
                        contact_max[key] = max(contact_max.get(key, 0.0), force)
            if args_cli.debug:
                with torch.inference_mode():
                    in_hand = (expert.phase >= 3).nonzero().flatten()
                    if in_hand.numel():
                        i = int(in_hand[0])
                        if steps % 5 == 0:
                            dist = torch.linalg.vector_norm(base.tcp_pose_e()[i, :3] - base.cup_grasp_point_e()[i])
                            print(
                                f"      trace env {i} {PHASES[int(expert.phase[i])]:6s} t={steps * base.step_dt:5.2f}s "
                                f"TCP-handle {100 * dist:.1f} cm width {100 * base.gripper_width()[i]:.2f} cm "
                                f"tilt {base.cup_tilt()[i] * 57.3:5.1f} deg tilt cmd {expert.tilt_now[i] * 57.3:5.1f} "
                                f"lip err {100 * expert.last_errors[3][i]:.1f} cm cup ang err {expert.last_errors[4][i]:.2f} | hand err "
                                f"{100 * expert.last_errors[0][i]:.1f} cm {expert.last_errors[1][i]:.2f} rad; joint margin "
                                + " ".join(f"{m:.2f}" for m in _joint_margin(base, i))
                                + " | lip goal-now [cm] "
                                + " ".join(f"{100 * v:+.1f}" for v in expert.last_lip_error_vec[i].tolist())
                                + " hand goal-now [cm] "
                                + " ".join(f"{100 * v:+.1f}" for v in expert.last_hand_error_vec[i].tolist())
                                + f" | cup z {base.cup_pose_e()[i, 2]:.3f}"
                                + " | hand (mixer frame) [cm] "
                                + " ".join(
                                    f"{100 * v:+.1f}"
                                    for v in _in_mixer(
                                        base,
                                        base._pose_w_to_e(
                                            base._robot.data.body_link_pose_w.torch[:, base._tcp_body_idx]
                                        )[i, :3],
                                        i,
                                    )
                                )
                                + " links7/hand min dist to head box [cm] "
                                + f"{100 * _min_link_head_gap(base, i):.1f}",
                                flush=True,
                            )
            if steps % 30 == 0:
                counts = Counter(PHASES[int(p)] for p in expert.phase.tolist())
                pos_err, ang_err, cmd_left = (t.mean().item() for t in expert.last_errors[:3])
                print(
                    f"[expert] t={steps * base.step_dt:5.1f}s phases {dict(counts)}  mean TCP error {100 * pos_err:.1f} cm,"
                    f" {ang_err:.2f} rad, command still {100 * cmd_left:.1f} cm from the goal",
                    flush=True,
                )
                if args_cli.debug:
                    from hestia_beans_pour.tasks.kitchen_pour.mdp.rewards import kitchen_pour_potential_terms

                    terms = kitchen_pour_potential_terms(base)
                    mouth, chute = base.cup_pour_point_e(), base.chute_top_e()
                    tcp = base.tcp_pose_e()[:, :3]
                    grasp = base.cup_grasp_point_e()
                    for i in range(min(n, 8)):
                        d = (tcp[i] - grasp[i]).tolist()
                        print(
                            f"    env {i}: {PHASES[int(expert.phase[i])]:8s} TCP err {100 * expert.last_errors[0][i]:.1f} cm "
                            f"{expert.last_errors[1][i]:.2f} rad; TCP - grasp point [cm] "
                            f"({100 * d[0]:+.1f}, {100 * d[1]:+.1f}, {100 * d[2]:+.1f}), "
                            f"gripper width {100 * base.gripper_width()[i]:.1f} cm; cup err {100 * expert.last_errors[3][i]:.1f} cm "
                            f"{expert.last_errors[4][i]:.2f} rad; joint margin "
                            + " ".join(f"{m:.2f}" for m in _joint_margin(base, i))
                            + f"; grasp {terms['grasp'][i]:.2f} "
                            f"pour {terms['pour'][i]:.2f} tilt {base.cup_tilt()[i] * 57.3:.0f} deg, lip - chute [cm] "
                            f"({100 * (mouth[i, 0] - chute[i, 0]):+.1f}, {100 * (mouth[i, 1] - chute[i, 1]):+.1f}, "
                            f"{100 * (mouth[i, 2] - chute[i, 2]):+.1f})",
                            flush=True,
                        )

        total = sum(outcomes.values())
        print("\n========== scripted expert ==========")
        print(f"task {args_cli.task}, {n} envs, {total} episodes, beans per container: {base._num_beans}")
        for reason, count in outcomes.most_common():
            print(f"  ended by {reason:20s} {count:4d}  ({100.0 * count / max(total, 1):.0f} %)")
        print("  furthest expert phase: " + ", ".join(f"{k} {v}" for k, v in phases.most_common()))
        if final_fractions and base._num_beans:
            f = torch.tensor(final_fractions)
            print(
                f"  beans at the end (mean): in container {f[:, 0].mean():.2f}, delivered {f[:, 1].mean():.2f}, "
                f"spilled {f[:, 2].mean():.2f}; delivered min {f[:, 1].min():.2f} / max {f[:, 1].max():.2f}"
            )
        if contact_steps:
            print("  contacts with the mixer (> 1 N), per phase and part: steps (s), max force")
            for (phase, part), count in sorted(contact_steps.items(), key=lambda kv: -kv[1]):
                print(f"    {phase:8s} {part:14s} {count:5d} steps ({count * base.step_dt:5.1f} s)  max {contact_max[(phase, part)]:6.1f} N")
        else:
            print("  no contact with the mixer")
        print("=====================================")


if __name__ == "__main__":
    main()
