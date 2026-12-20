"""cuRobo planner service for grasp_to_pour_start.py, in its own process.

It builds and warms up the planner as soon as it starts (~30 s, in parallel with Isaac's start-up and the grasp),
then waits for one request: the hand-off state (scene boxes in the robot base frame, attached box names, arm and
finger joints, container pose, chute). It plans to the pour start and sends back the arm trajectory.
A separate process keeps cuRobo's CUDA-graph recording apart from Isaac's GPU work and random numbers.

    python curobo_planner_service.py <socket path> <authkey hex> <config json>
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
import traceback
from multiprocessing.connection import Listener

import numpy as np


def log(msg):
    print(f"[planner service] {msg}", flush=True)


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


def T_of(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def build(cfg):
    from curobo._src.util.config_io import join_path, load_yaml
    from curobo.content import get_robot_configs_path
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg

    fingers = [float(f) for f in cfg["fingers"]]
    robot_dict = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))
    kin = robot_dict["robot_cfg"]["kinematics"]
    kin["lock_joints"] = {"panda_finger_joint1": fingers[0], "panda_finger_joint2": fingers[1]}
    kin["extra_collision_spheres"] = {"attached_object": int(cfg["attached_spheres"])}
    # preferred (null-space / retract) configuration: ROBOT_POUR_START
    kin["cspace"]["default_joint_position"] = [*map(float, cfg["pour_start"]), *fingers]
    # link0 stands on the adapter / table and never moves
    kin["collision_link_names"] = [n for n in kin["collision_link_names"] if n != "panda_link0"]
    planner_cfg = MotionPlannerCfg.create(
        robot=robot_dict,
        # placeholder: the live scene is loaded at the hand-off (update_world keeps the warmed-up solvers)
        scene_model={"cuboid": {"placeholder": {"dims": [0.01, 0.01, 0.01], "pose": [10, 10, 10, 1, 0, 0, 0]}}},
        collision_cache={"cuboid": int(cfg["cuboid_cache"])},
        interpolation_dt=float(cfg["step_dt"]),  # 30 Hz targets, as the bridge's policy input
    )
    planner = MotionPlanner(planner_cfg)
    planner.warmup(enable_graph=True, num_warmup_iterations=3)
    return planner


def plan(planner, cfg, req):
    import torch
    from curobo._src.cost.tool_pose_criteria import PoseErrorFrame, ToolPoseCriteria
    from curobo._src.geom.sphere_fit.types import SphereFitType
    from curobo._src.geom.types import SceneCfg
    from curobo.examples.getting_started.motion_planning import _prepare_interpolated_trajectory, _trajectory_dt
    from curobo.types import GoalToolPose, JointState, Pose

    if len(req["scene"]["cuboid"]) > int(cfg["cuboid_cache"]):
        raise RuntimeError(f"{len(req['scene']['cuboid'])} boxes > planner cache {cfg['cuboid_cache']}")
    planner.update_world(SceneCfg.create(req["scene"]))
    dev = planner.default_joint_state.position.device
    jnames = planner.joint_names
    arm_names = [f"panda_joint{i}" for i in range(1, 8)]
    if list(jnames) != arm_names:
        raise RuntimeError(f"unexpected planner joints {jnames}")
    start = JointState.from_position(torch.tensor([req["q_arm"]], device=dev, dtype=torch.float32), joint_names=jnames)
    # the attached boxes are given in the robot base frame: identity offset (without it cuRobo puts them at
    # the hand origin); a surface fit of small spheres keeps the container within ~4 mm of its real shape
    planner.attachment_manager.attach_from_scene(
        start,
        list(req["attached"]),
        num_spheres=int(cfg["attached_spheres"]),
        surface_radius=0.004,
        sphere_fit_type=SphereFitType.SURFACE,
        world_objects_pose_offset=Pose.from_list([0, 0, 0, 1, 0, 0, 0]),
    )
    goal_q = torch.tensor([cfg["pour_start"]], device=dev, dtype=torch.float32)

    def hand_T(js):
        p = planner.compute_kinematics(js).tool_poses.get_link_pose("panda_hand")
        w, x, y, z = p.quaternion[0].cpu().numpy()
        return T_of(quat_xyzw_to_R([x, y, z, w]), p.position[0].cpu().numpy())

    R_root, p_root = np.array(req["R_root"]), np.array(req["p_root"])
    T_base_env = np.linalg.inv(T_of(R_root, p_root))
    T_cont_start = T_base_env @ T_of(np.array(req["R_cup"]), np.array(req["p_cup"]))
    T_hand_cont = np.linalg.inv(hand_T(start)) @ T_cont_start  # the RL policy's grip
    upright = dict(
        path_rotation_projector=np.diag([1.0, 1.0, 0.0]).tolist(),
        error_frame=PoseErrorFrame.WORLD,
        enforce_path_tolerance=True,
        path_tolerance=[0.0, 0.15],
        enforce_terminal_tolerance=True,
        terminal_tolerance=[0.002, 0.02],
    )
    container_goal_env = None
    t1 = time.time()
    if req["goal"] == "joint":
        goal_desc = "joint goal ROBOT_POUR_START"
        log(f"goal: {goal_desc}")
        planner.update_tool_pose_criteria({"panda_hand": ToolPoseCriteria()})
        result = planner.plan_cspace(JointState.from_position(goal_q, joint_names=jnames), start, max_attempts=10)
    else:
        # container goal from ROBOT_POUR_START's definition (u_layout_v3.py): container upright, its point
        # (-0.10, 0.05, 0.08) 4.5 cm above the chute and 8 cm from it towards joint 1; heading as recorded with
        # the scripted grasp. Anchored at the live chute.
        corner_c = np.array([-0.10, 0.05, 0.08])
        chute = np.array(req["chute"])
        to_j1 = (p_root[:2] - chute[:2]) / np.linalg.norm(p_root[:2] - chute[:2])
        corner = np.array([*(chute[:2] + 0.08 * to_j1), chute[2] + 0.045])
        R_goal = rot_z(float(req["goal_yaw_deg"]))
        container_goal_env = T_of(R_goal, corner - R_goal @ corner_c)
        T_hand_goal = T_base_env @ container_goal_env @ np.linalg.inv(T_hand_cont)
        w, x, y, z = R_to_quat_wxyz(T_hand_goal[:3, :3])
        goal_pose = Pose(
            position=torch.tensor([T_hand_goal[:3, 3]], device=dev, dtype=torch.float32),
            quaternion=torch.tensor([[w, x, y, z]], device=dev, dtype=torch.float32),
        )
        goal = GoalToolPose.from_poses({"panda_hand": goal_pose})
        goal_desc = (
            f"container goal ({', '.join(f'{v:.3f}' for v in container_goal_env[:3, 3])}) upright, heading "
            f"{float(req['goal_yaw_deg']):.1f} deg (hand goal compensates the RL grip)"
        )
        log(f"goal: {goal_desc}")
        # goal joints: IK seeded at and around ROBOT_POUR_START (the team's arm configuration); keep solutions
        # that reach the goal with >= 0.10 rad on every joint; prefer the most margin within 0.5 rad of it
        planner.update_tool_pose_criteria(
            {"panda_hand": ToolPoseCriteria(enforce_terminal_tolerance=True, terminal_tolerance=[0.002, 0.02])}
        )  # IK: end tolerance only
        ik = planner.ik_solver
        ns = ik.config.num_seeds
        gen = torch.Generator(device=dev).manual_seed(0)
        seeds = goal_q.view(1, 1, 7).repeat(1, ns, 1)
        seeds[:, 1:] += 0.15 * torch.randn((1, ns - 1, 7), device=dev, generator=gen)
        ikr = ik.solve_pose(goal, current_state=start, seed_config=seeds, return_seeds=ns)
        sol = ikr.solution.reshape(-1, ikr.solution.shape[-1])[:, :7]
        lim = planner.kinematics.config.kinematics_config.joint_limits.position[:, :7]
        margin_ik = torch.minimum(sol - lim[0], lim[1] - sol).min(dim=-1).values
        dist_ik = (sol - goal_q[0]).abs().max(dim=-1).values
        # 0.10 rad: the band the grasp task keeps out of ("the band the real bridge clamps", grasp_env_cfg.py)
        usable = ikr.success.reshape(-1) & (margin_ik > 0.10)
        near = usable & (dist_ik < 0.5)
        log(
            f"seeded IK: {int(ikr.success.sum())}/{ns} reach the goal, {int(usable.sum())} with >= 0.10 rad "
            f"joint margin ({int(near.sum())} within 0.5 rad of ROBOT_POUR_START)"
        )
        if usable.any():
            if near.any():  # the most joint margin among the solutions near the team's configuration
                i = int(torch.where(near, margin_ik, torch.full_like(margin_ik, -1e9)).argmax())
            else:
                i = int(torch.where(usable, dist_ik, torch.full_like(dist_ik, 1e9)).argmin())
            log(
                f"goal joints {np.round(sol[i].cpu().numpy(), 3).tolist()}: {float(dist_ik[i]):.3f} rad from "
                f"ROBOT_POUR_START, joint margin {float(margin_ik[i]):.3f} rad"
            )
            planner.update_tool_pose_criteria({"panda_hand": ToolPoseCriteria()})
            result = planner.plan_cspace(
                JointState.from_position(sol[i].view(1, -1).contiguous(), joint_names=jnames), start, max_attempts=20
            )
        else:
            log("no seeded IK solution with enough margin: planning to the pose directly")
            planner.update_tool_pose_criteria({"panda_hand": ToolPoseCriteria(**upright)})
            result = planner.plan_pose(goal, start, max_attempts=20)
    t_plan = time.time() - t1
    success = result is not None and bool(result.success.any())
    out = {
        "success": success,
        "t_plan": t_plan,
        "attempts": int(planner.last_planning_attempts),
        "goal_desc": goal_desc,
        "container_goal_env": None if container_goal_env is None else container_goal_env.tolist(),
        "status": None if (success or result is None) else str(getattr(result, "status", None)),
    }
    if success:
        traj = _prepare_interpolated_trajectory(result.get_interpolated_plan())
        positions = traj.position[0]
        traj_names = list(getattr(traj, "joint_names", None) or jnames)
        positions = positions[:, [traj_names.index(n) for n in arm_names]]  # drop the locked finger joints
        out["positions"] = positions.cpu().numpy().tolist()
        out["dt_traj"] = float(_trajectory_dt(traj))
    return out


def main():
    address, authkey, cfg = sys.argv[1], bytes.fromhex(sys.argv[2]), json.loads(sys.argv[3])
    parent = os.getppid()

    def watchdog():  # leave with the Isaac process
        while os.getppid() == parent:
            time.sleep(1.0)
        os._exit(0)

    threading.Thread(target=watchdog, daemon=True).start()
    listener = Listener(address, family="AF_UNIX", authkey=authkey)
    t0 = time.time()
    log("building and warming up the planner")
    planner = build(cfg)
    t_ready = time.time() - t0
    log(f"ready after {t_ready:.1f} s")
    open(address + ".ready", "w").close()
    conn = listener.accept()
    req = conn.recv()
    try:
        res = plan(planner, cfg, req)
    except BaseException:  # noqa: BLE001
        res = {"error": traceback.format_exc()}
    res["t_ready"] = t_ready
    conn.send(res)
    conn.close()
    listener.close()


if __name__ == "__main__":
    main()
