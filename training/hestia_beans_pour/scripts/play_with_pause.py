"""Play an RSL-RL checkpoint in the Isaac window, showing each episode's start pose for --pause_s before the policy
acts. Run from training/hestia_beans_pour with .venv/bin/python.

    play_with_pause.py --task <task> --checkpoint <model.pt> [--pause_s 10] [--visualizer kit]
"""

from __future__ import annotations

import argparse
import sys
import time

import gymnasium as gym
import torch

from isaaclab.app import launch_simulation

from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import hestia_beans_pour.tasks  # noqa: F401


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="HestiaBeansPour-Franka-Kitchen-PourFromStart")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument(
        "--pause_s", type=float, default=10.0, help="Show the start pose this long before each episode."
    )
    args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
    sys.argv = [sys.argv[0]] + hydra_args
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point", play_mode=True)
    apply_env_overrides(args_cli, env_cfg)
    env_cfg.scene.num_envs = args_cli.num_envs

    with launch_simulation(env_cfg, args_cli):
        from rsl_rl.runners import OnPolicyRunner

        from isaaclab.utils import to_dict

        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

        env = gym.make(args_cli.task, cfg=env_cfg)
        try:
            base = env.unwrapped
            wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            runner = OnPolicyRunner(wrapped, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
            runner.load(args_cli.checkpoint)
            policy = runner.get_inference_policy(device=base.device)
            sim, dt = base.sim, base.step_dt

            def pause(seconds):
                print(f"[play] start pose shown for {seconds:.0f} s", flush=True)
                t0 = time.time()
                while sim.is_running() and time.time() - t0 < seconds:
                    sim.render()
                    time.sleep(dt)

            obs = wrapped.get_observations()
            episode = 0
            pause(args_cli.pause_s)
            t0, steps = time.time(), 0
            last_frac = base.bean_fractions()[0].tolist()
            while sim.is_running():
                with torch.inference_mode():
                    obs, _, dones, _ = wrapped.step(policy(obs))
                steps += 1
                if not bool(dones[0]):
                    last_frac = base.bean_fractions()[0].tolist()
                wait = t0 + steps * dt - time.time()  # real time
                if wait > 0:
                    time.sleep(wait)
                if bool(dones[0]):
                    episode += 1
                    print(
                        f"[play] episode {episode} ended after {steps * dt:.1f} s; beans in container / delivered / "
                        f"spilled at its end: {[round(f, 3) for f in last_frac]}",
                        flush=True,
                    )
                    pause(args_cli.pause_s)
                    t0, steps = time.time(), 0
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
