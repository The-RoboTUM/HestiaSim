"""Grasp with the RL policy, then carry the container to the pour start along a cuRobo plan, in Isaac Sim.

Phase 1  the RL grasp policy (HestiaBeansPour-Franka-Kitchen-Grasp) runs until the task's success holds
         (container held, >= 5 cm lifted, < 10 deg tilt, for 0.5 s).
Phase 2  cuRobo plans from the arm's joint state at that moment to the pour start, with
         - the kitchen's collision boxes (tables, wooden board, adapter: kitchen_statics_usda()),
         - the mixer's collision boxes (MIXER_COLLIDER_BOXES) at the mixer's live pose,
         - the container (container_collider_boxes()) and the gripper02 finger extensions (finger_extension.py)
           at their live poses, attached to the hand: the planner sees the RL policy's actual grip.
         Goal (default --goal container): the container pose that defines ROBOT_POUR_START (u_layout_v3.py:
         upright, its corner (-0.10, 0.05, 0.08) 4.5 cm above the chute and 8 cm from it towards joint 1). With the
         RL policy's grip ROBOT_POUR_START itself puts the container ~5 mm into the mixer bowl wall, so the hand goal
         compensates the grip; the goal joints come from IK seeded at ROBOT_POUR_START (>= 0.10 rad joint margin),
         reached with plan_cspace (fallback: plan_pose with the container kept upright). --goal joint plans to
         ROBOT_POUR_START itself.
Phase 3  the plan is sent to the arm as joint targets at the policy rate (30 Hz, as the bridge's policy input),
         linearly interpolated over the physics substeps (--slowdown 4: four times slower than cuRobo's time-optimal
         plan); the hand stays closed. Then the pose is held, and a result report is printed.

cuRobo runs in its own process (curobo_planner_service.py, next to this file). It builds and warms up its solvers
(~30 s, CUDA graphs) while Isaac starts; the grasp starts once it is ready, so grasp -> plan (~0.3 s) -> move runs
without a pause. Its own process keeps cuRobo's CUDA-graph recording apart from Isaac's GPU work and random numbers
(in one process the recording failed on the grasp's action noise).

cuRobo is not in uv.lock (adding it there downgrades nvidia-nvvm for everyone). Install it into this project's venv
without changing any installed package (from training/hestia_beans_pour; `uv sync` removes it again):
    git clone --branch v0.9.0 https://github.com/NVlabs/curobo.git ~/curobo
    uv pip freeze --python .venv/bin/python | grep -vE '^-e |@ file:|^#' > /tmp/keep.txt
    echo 'lxml<7' >> /tmp/keep.txt
    uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.nvidia.com \
        -c /tmp/keep.txt ~/curobo

Run from training/hestia_beans_pour (OPENBLAS_NUM_THREADS=1 avoids a crash at Isaac's start-up on this machine):
    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/grasp_to_pour_start.py \
        --checkpoint logs/rsl_rl/franka_kitchen_grasp/<run>/model_299.pt [--visualizer kit --real_time]
"""

from __future__ import annotations

import argparse
import contextlib
import math
import re
import sys
import time

import gymnasium as gym
import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import hestia_beans_pour.tasks  # noqa: F401  (registers the tasks)

POUR_START_CONTAINER_REF = (1.208, 0.897, 0.935)  # u_layout_v3.py comment: scripted grasp reached it here
CONTAINER_GOAL_YAW_DEG = -120.6  # solved from that position and the corner-over-chute definition (env frame)


# planner built before the env exists: these must match the env (checked at the hand-off)
PREBUILD_STEP_DT = 8 / 240  # decimation 8 at 240 Hz physics = the 30 Hz policy rate
PREBUILD_CUBOID_CACHE = 128  # 61 kitchen/mixer boxes + 18 attached boxes, with room to spare
NOMINAL_FINGERS = (0.0115, 0.0115)  # finger opening on the container handle (RL grasp, 2026-12-20 runs)
PREBUILD_POUR_START = (-0.2557, -0.3989, -0.1767, -2.8965, -2.141, 1.9265, 0.209)  # u_layout_v3.ROBOT_POUR_START


def rot_x(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def rot_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def rot_z(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def quat_xyzw_to_R(q):
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(np.asarray(q, dtype=float)).as_matrix()


def R_to_quat_wxyz(R):
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [float(w), float(x), float(y), float(z)]


def kitchen_static_boxes():
    """Parse the collision cubes / cylinder of the generated kitchen statics USD (env frame)."""
    from hestia_beans_pour.tasks.kitchen_pour.layout import kitchen_statics_usda

    text = kitchen_statics_usda()
    boxes = {}
    for m in re.finditer(r'def Cube "(\w+)"(.*?)\n    }', text, re.S):
        name, body = m.group(1), m.group(2)
        t = [float(v) for v in re.search(r"xformOp:translate = \(([^)]*)\)", body).group(1).split(",")]
        yaw = float(re.search(r"xformOp:rotateZ = ([-\d.eE+]+)", body).group(1))
        s = [float(v) for v in re.search(r"xformOp:scale = \(([^)]*)\)", body).group(1).split(",")]
        boxes[f"kitchen_{name}"] = (np.array(t), rot_z(yaw), np.array(s))
    m = re.search(r'def Cylinder "(\w+)"(.*?)\n    }', text, re.S)
    if m:
        body = m.group(2)
        r = float(re.search(r"double radius = ([\d.eE+-]+)", body).group(1))
        h = float(re.search(r"double height = ([\d.eE+-]+)", body).group(1))
        t = [float(v) for v in re.search(r"xformOp:translate = \(([^)]*)\)", body).group(1).split(",")]
        boxes[f"kitchen_{m.group(1)}"] = (np.array(t), np.eye(3), np.array([2 * r, 2 * r, h]))
    return boxes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", default="HestiaBeansPour-Franka-Kitchen-Grasp")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--real_time", action="store_true", help="Pace the run at wall-clock speed (for watching).")
    parser.add_argument("--hold_s", type=float, default=3.0, help="Hold the pour start this long at the end.")
    parser.add_argument(
        "--start_delay",
        type=float,
        default=0.0,
        help="With the window: show the scene this long before the grasp starts.",
    )
    parser.add_argument("--attached_spheres", type=int, default=300)
    parser.add_argument(
        "--slowdown", type=float, default=4.0, help="Play the time-optimal plan this many times slower."
    )
    parser.add_argument(
        "--goal",
        choices=("container", "joint"),
        default="container",
        help="container: the container's pour-start pose (grip-compensated); joint: ROBOT_POUR_START.",
    )
    parser.add_argument("--dump", default=None, help="Write the hand-off state (joints, boxes, goal) to this JSON.")
    parser.add_argument("--plan_only", action="store_true", help="Stop after writing --dump (no planning).")
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
    sys.argv = [sys.argv[0]] + hydra_args

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point", play_mode=True)
    apply_env_overrides(args_cli, env_cfg)
    env_cfg.seed = args_cli.seed

    # cuRobo's one-time set-up (~30 s: robot model, solvers, CUDA-graph warmup) runs in its own process from here
    # on (curobo_planner_service.py), in parallel with Isaac's start-up and the grasp, so the grasp -> plan -> move
    # chain has no pause. Its own process keeps cuRobo's CUDA-graph recording apart from Isaac's GPU work.
    import json
    import os
    import secrets
    import subprocess
    import tempfile

    svc_dir = tempfile.mkdtemp(prefix="curobo_svc_")
    svc_address = os.path.join(svc_dir, "planner.sock")
    svc_key = secrets.token_hex(16)
    svc_cfg = {
        "attached_spheres": int(args_cli.attached_spheres),
        "step_dt": PREBUILD_STEP_DT,
        "fingers": list(NOMINAL_FINGERS),
        "pour_start": list(PREBUILD_POUR_START),
        "cuboid_cache": PREBUILD_CUBOID_CACHE,
    }
    t_svc0 = time.time()
    svc = subprocess.Popen(
        [
            sys.executable,
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "curobo_planner_service.py"),
            svc_address,
            svc_key,
            json.dumps(svc_cfg),
        ],
    )

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        from rsl_rl.runners import OnPolicyRunner

        from isaaclab.utils import to_dict

        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

        from hestia_beans_pour.tasks.kitchen_pour.finger_extension import extension
        from hestia_beans_pour.tasks.kitchen_pour.layout import (
            MIXER_COLLIDER_BOXES,
            container_collider_boxes,
            hestia_sim_root,
            u_layout,
        )

        cleanup.callback(lambda: svc.poll() is None and svc.kill())
        env = gym.make(args_cli.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        base = env.unwrapped
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(wrapped, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=base.device)
        robot = base._robot
        sim = base.sim
        step_dt, physics_dt, decimation = base.step_dt, base.physics_dt, base.cfg.decimation

        def pace(t_start, n_steps):
            if args_cli.real_time:
                wait = t_start + n_steps * step_dt - time.time()
                if wait > 0:
                    time.sleep(wait)

        if sim.is_rendering and args_cli.start_delay > 0:
            print(f"[start] window up; the grasp starts in {args_cli.start_delay:.0f} s", flush=True)
            t_w = time.time()
            while sim.is_running() and time.time() - t_w < args_cli.start_delay:
                sim.render()
                time.sleep(step_dt)

        # the grasp starts once the planner service is ready, so grasp -> plan -> move runs without a break
        if not os.path.exists(svc_address + ".ready"):
            print(
                f"[start] scene loaded after {time.time() - t_svc0:.1f} s; waiting for the planner service "
                "before the grasp",
                flush=True,
            )
        while not os.path.exists(svc_address + ".ready"):
            if svc.poll() is not None:
                raise RuntimeError(f"planner service exited with code {svc.returncode}")
            if sim.is_rendering:
                sim.render()
            time.sleep(step_dt)
        print(
            f"[start] planner service ready, {time.time() - t_svc0:.1f} s after launch: starting the grasp", flush=True
        )

        # ---------------- Phase 1: RL grasp ----------------
        print("\n[phase 1] RL grasp policy", flush=True)
        obs = wrapped.get_observations()
        t0, steps = time.time(), 0
        max_steps = int(base.max_episode_length - 2)
        ok = False
        while sim.is_running() and steps < max_steps:
            with torch.inference_mode():
                obs, _, dones, _ = wrapped.step(policy(obs))
            steps += 1
            pace(t0, steps)
            if bool(dones[0]):
                break
            if bool(base.episode_succeeded[0]):
                ok = True
                break
        if not ok:
            print(f"[phase 1] FAILED: no grasp success within {steps * step_dt:.2f} s", flush=True)
            return
        print(f"[phase 1] grasp success after {steps * step_dt:.2f} s (held, lifted, upright for 0.5 s)", flush=True)

        # ---------------- capture the state at the hand-off ----------------
        arm_ids, finger_ids = base._arm_joint_ids, base._finger_joint_ids
        q_all = robot.data.joint_pos.torch[0].clone()
        q_arm = q_all[arm_ids].clone()
        q_fingers = q_all[finger_ids].clone()
        root = base.robot_root_pose_e()[0].cpu().numpy()
        p_root, R_root = root[:3], quat_xyzw_to_R(root[3:7])
        cup = base.cup_pose_e()[0].cpu().numpy()
        mixer = base.mixer_pose_e()[0].cpu().numpy()
        names = robot.body_names
        fingers = {}
        for link in ("panda_leftfinger", "panda_rightfinger"):
            pose = base._pose_w_to_e(robot.data.body_link_pose_w.torch[:, names.index(link)])[0].cpu().numpy()
            fingers[link] = (pose[:3], quat_xyzw_to_R(pose[3:7]))
        tilt0 = float(base.cup_tilt()[0]) * 57.2958
        print(
            f"[hand-off] arm q = {np.round(q_arm.cpu().numpy(), 3).tolist()}  fingers = "
            f"{np.round(q_fingers.cpu().numpy(), 4).tolist()}  container tilt {tilt0:.1f} deg, "
            f"{100 * (cup[2] - base.support_top):.1f} cm above the board",
            flush=True,
        )

        # ---------------- Phase 2: cuRobo plan ----------------
        print("\n[phase 2] cuRobo plan to ROBOT_POUR_START", flush=True)

        def to_base(p_env, R_env):
            return R_root.T @ (np.asarray(p_env) - p_root), R_root.T @ R_env

        world, attached = {}, {}
        container_goal_env = None
        for name, (p, R, dims) in kitchen_static_boxes().items():
            world[name] = (p, R, dims)
        p_m, R_m = mixer[:3], quat_xyzw_to_R(mixer[3:7])
        for name, c, half, pitch in MIXER_COLLIDER_BOXES:
            world[f"mixer_{name}"] = (p_m + R_m @ np.array(c), R_m @ rot_y(pitch), 2 * np.array(half))
        p_c, R_c = cup[:3], quat_xyzw_to_R(cup[3:7])
        for name, c, half in container_collider_boxes():
            attached[f"container_{name}"] = (p_c + R_c @ np.array(c), R_c, 2 * np.array(half))
        ext = extension(str(hestia_sim_root()))
        for link, (p_f, R_f) in fingers.items():
            for name, (c, half) in ext["boxes"].items():
                attached[f"ext_{link[6:]}_{name}"] = (p_f + R_f @ np.array(c), R_f, 2 * np.array(half))

        cuboids = {}
        for name, (p, R, dims) in {**world, **attached}.items():
            pb, Rb = to_base(p, R)
            cuboids[name] = {"dims": [float(d) for d in dims], "pose": [*map(float, pb), *R_to_quat_wxyz(Rb)]}
        scene = {"cuboid": cuboids}
        if args_cli.dump:
            import json

            with open(args_cli.dump, "w") as fh:
                json.dump(
                    {
                        "q_arm": q_arm.cpu().tolist(),
                        "q_fingers": q_fingers.cpu().tolist(),
                        "goal": list(u_layout().ROBOT_POUR_START),
                        "scene": scene,
                        "attached": list(attached.keys()),
                    },
                    fh,
                    indent=1,
                )
            print(f"[phase 2] hand-off state written to {args_cli.dump}", flush=True)
            if args_cli.plan_only:
                return

        if max(abs(a - b) for a, b in zip(u_layout().ROBOT_POUR_START, PREBUILD_POUR_START, strict=True)) > 1e-6:
            raise RuntimeError("PREBUILD_POUR_START differs from u_layout().ROBOT_POUR_START")
        if abs(step_dt - PREBUILD_STEP_DT) > 1e-9:
            raise RuntimeError(f"control step {step_dt} != the planner service's {PREBUILD_STEP_DT}")
        t_wait0 = time.time()
        if not os.path.exists(svc_address + ".ready"):
            print("[phase 2] planner service still warming up; waiting for it", flush=True)
        while not os.path.exists(svc_address + ".ready"):
            if svc.poll() is not None:
                raise RuntimeError(f"planner service exited with code {svc.returncode}")
            if sim.is_rendering:
                sim.render()
            time.sleep(step_dt)
        waited = time.time() - t_wait0
        from multiprocessing.connection import Client

        t1 = time.time()
        with Client(svc_address, family="AF_UNIX", authkey=bytes.fromhex(svc_key)) as conn:
            conn.send(
                {
                    "scene": scene,
                    "attached": list(attached.keys()),
                    "q_arm": q_arm.cpu().tolist(),
                    "R_root": R_root.tolist(),
                    "p_root": p_root.tolist(),
                    "R_cup": R_c.tolist(),
                    "p_cup": p_c.tolist(),
                    "chute": base.chute_top_e()[0].cpu().numpy().tolist(),
                    "goal": args_cli.goal,
                    "goal_yaw_deg": CONTAINER_GOAL_YAW_DEG,
                }
            )
            res = conn.recv()
        t_total = time.time() - t1
        if "error" in res:
            raise RuntimeError("planner service failed:\n" + res["error"])
        t_plan, success = res["t_plan"], res["success"]
        container_goal_env = None if res["container_goal_env"] is None else np.array(res["container_goal_env"])
        goal_q = torch.tensor(u_layout().ROBOT_POUR_START, device=base.device, dtype=torch.float32).view(1, -1)
        print(
            f"[phase 2] planner was ready {res['t_ready']:.1f} s after its start (own process, built during Isaac "
            f"start-up); waited {waited:.2f} s at the hand-off. Plan {'OK' if success else 'FAILED'} in "
            f"{1000 * t_plan:.0f} ms ({res['attempts']} attempt(s)), {1000 * t_total:.0f} ms with scene update + "
            f"transfer; {len(world)} world boxes, {len(attached)} boxes attached to the hand. Fingers locked at "
            f"{NOMINAL_FINGERS[0]:.4f} (live {float(q_fingers[0]):.4f}, {float(q_fingers[1]):.4f})",
            flush=True,
        )
        if not success:
            print(f"[phase 2] status: {res['status']}", flush=True)
            return
        positions = torch.tensor(res["positions"], dtype=torch.float32)
        dt_traj = res["dt_traj"]
        duration = (positions.shape[0] - 1) * dt_traj
        print(
            f"[phase 2] trajectory: {positions.shape[0]} waypoints, dt {dt_traj * 1000:.1f} ms, "
            f"{duration:.2f} s (time-optimal at the robot's full limits)",
            flush=True,
        )
        # play it slower (the real bridge applies its own, lower limits): resample at 30 Hz over slowdown x duration
        t_src = torch.arange(positions.shape[0], device=positions.device, dtype=torch.float32) * dt_traj
        n_out = max(2, int(round(duration * args_cli.slowdown / step_dt)) + 1)
        t_out = torch.linspace(0.0, float(t_src[-1]), n_out, device=positions.device)
        idx = torch.clamp(torch.searchsorted(t_src, t_out, right=True) - 1, 0, positions.shape[0] - 2)
        w = ((t_out - t_src[idx]) / (t_src[idx + 1] - t_src[idx])).clamp(0, 1).unsqueeze(-1)
        targets = ((1 - w) * positions[idx] + w * positions[idx + 1]).to(base.device)
        print(
            f"[phase 2] executed {args_cli.slowdown:g}x slower: {targets.shape[0]} targets at 30 Hz, "
            f"{(targets.shape[0] - 1) * step_dt:.2f} s",
            flush=True,
        )

        # ---------------- Phase 3: execute ----------------
        print("\n[phase 3] executing the plan (joint targets at 30 Hz, hand closed)", flush=True)
        finger_target = torch.zeros((1, len(finger_ids)), device=base.device)
        prev = q_arm.view(1, -1).clone()
        max_robot_f = max_cup_f = 0.0
        max_tilt = max_track = 0.0
        max_tilt_t = 0.0
        min_height = 1e9
        is_rendering = sim.is_rendering
        hold_steps = int(args_cli.hold_s / step_dt)
        seq = [targets[k].view(1, -1) for k in range(targets.shape[0])] + [targets[-1].view(1, -1)] * hold_steps
        t0, n = time.time(), 0
        with torch.inference_mode():
            for k, tgt in enumerate(seq):
                vel = (tgt - prev) / step_dt
                for s in range(decimation):
                    q_t = prev + (s + 1) / decimation * (tgt - prev)
                    robot.set_joint_position_target_index(target=q_t, joint_ids=arm_ids)
                    robot.set_joint_velocity_target_index(target=vel, joint_ids=arm_ids)
                    robot.set_joint_position_target_index(target=finger_target, joint_ids=finger_ids)
                    base.scene.write_data_to_sim()
                    sim.step(render=False)
                    base.scene.update(dt=physics_dt)
                if is_rendering:
                    sim.render()
                prev = tgt
                n += 1
                pace(t0, n)
                robot_f, cup_f = base.mixer_contact_forces()
                max_robot_f = max(max_robot_f, float(robot_f[0].max()))
                max_cup_f = max(max_cup_f, float(cup_f[0]))
                tilt_now = float(base.cup_tilt()[0]) * 57.2958
                if tilt_now > max_tilt:
                    max_tilt, max_tilt_t = tilt_now, k * step_dt
                track = float((robot.data.joint_pos.torch[0, arm_ids] - tgt[0]).abs().max())
                if k < targets.shape[0]:
                    max_track = max(max_track, track)
                min_height = min(min_height, float(base.cup_pose_e()[0, 2] - base.support_top))
                if not sim.is_running():
                    break

            # ---------------- report ----------------
            cup_end = base.cup_pose_e()[0].cpu().numpy()
            tilt_end = float(base.cup_tilt()[0]) * 57.2958
            q_end = robot.data.joint_pos.torch[0, arm_ids]
            goal_err = float((q_end - goal_q.to(base.device)[0]).abs().max())
            limits = base._joint_pos_limits_t[0, arm_ids]
            margin = float(torch.minimum(q_end - limits[:, 0], limits[:, 1] - q_end).min())
            chute = base.chute_top_e()[0].cpu().numpy()
            R_ce = quat_xyzw_to_R(cup_end[3:7])
            held = float(base.cup_pose_e()[0, 2] - base.support_top) > 0.1
            grasp_off = float(
                np.linalg.norm(base.tcp_pose_e()[0, :3].cpu().numpy() - base.cup_grasp_point_e()[0].cpu().numpy())
            )

        ref = np.array(POUR_START_CONTAINER_REF) if container_goal_env is None else container_goal_env[:3, 3]
        print("\n================ RESULT ================", flush=True)
        plan_s = (targets.shape[0] - 1) * dt_traj
        print(f"plan: {targets.shape[0]} waypoints, {plan_s:.2f} s, planned in {1000 * t_plan:.0f} ms")
        print(
            f"final arm joints vs ROBOT_POUR_START: max difference {goal_err:.4f} rad; "
            f"joint-limit margin {margin:.3f} rad"
        )
        print(f"tracking during the move: max joint error {max_track:.4f} rad")
        print(f"container still in the hand: {held}  (TCP to handle grasp point {100 * grasp_off:.1f} cm)")
        ref_name = "documented pour start" if container_goal_env is None else "container goal"
        offset_cm = 100 * np.linalg.norm(cup_end[:3] - ref)
        print(
            f"container at the end: ({cup_end[0]:.3f}, {cup_end[1]:.3f}, {cup_end[2]:.3f}) m; target "
            f"({ref[0]:.3f}, {ref[1]:.3f}, {ref[2]:.3f}) [{ref_name}] -> offset {offset_cm:.1f} cm"
        )
        print(
            f"container tilt: {tilt_end:.1f} deg at the end, max {max_tilt:.1f} deg during the move "
            f"at t = {max_tilt_t:.2f} s of {(targets.shape[0] - 1) * step_dt:.2f} s (scripted-grasp reference 2.2 deg)"
        )
        corner_end = cup_end[:3] + R_ce @ np.array([-0.10, 0.05, 0.08])
        to_j1 = (p_root[:2] - chute[:2]) / np.linalg.norm(p_root[:2] - chute[:2])
        above_cm = 100 * (corner_end[2] - chute[2])
        horizontal_cm = 100 * np.linalg.norm(corner_end[:2] - chute[:2])
        along_cm = 100 * float((corner_end[:2] - chute[:2]) @ to_j1)
        print(
            f"container corner (-0.10, 0.05, 0.08) above the chute top: {above_cm:.1f} cm (definition 4.5 cm); "
            f"horizontal distance to the chute centre {horizontal_cm:.1f} cm "
            f"(definition 8.0 cm towards joint 1; along that direction {along_cm:.1f} cm)"
        )
        print(
            f"mixer contact during the move: robot max {max_robot_f:.1f} N, container max {max_cup_f:.1f} N "
            f"({'NONE' if max(max_robot_f, max_cup_f) < 1.0 else 'CONTACT'})"
        )
        print("========================================", flush=True)
        if is_rendering:
            print("[done] window stays open; close it to exit", flush=True)
            while sim.is_running():
                with torch.inference_mode():
                    for _ in range(decimation):
                        robot.set_joint_position_target_index(target=prev, joint_ids=arm_ids)
                        robot.set_joint_position_target_index(target=finger_target, joint_ids=finger_ids)
                        base.scene.write_data_to_sim()
                        sim.step(render=False)
                        base.scene.update(dt=physics_dt)
                    sim.render()
                time.sleep(step_dt)


if __name__ == "__main__":
    main()
