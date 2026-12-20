# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gym registration of the kitchen beans-pour tasks.

* ``HestiaBeansPour-Franka-Kitchen-Motion``: phase 1, no beans (learn the motions fast).
* ``HestiaBeansPour-Franka-Kitchen-Pour``: phase 2 / full task, with beans (fine-tune phase 1 via ``--checkpoint``).
* ``HestiaBeansPour-Franka-Kitchen-PourFromStart``: pour subtask, with beans, from the pour start (container in hand).
"""

import gymnasium as gym

from . import agents

gym.register(
    id="HestiaBeansPour-Franka-Kitchen-Pour",
    entry_point="hestia_beans_pour.tasks.kitchen_pour.kitchen_env:FrankaKitchenPourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "hestia_beans_pour.tasks.kitchen_pour.kitchen_env_cfg:FrankaKitchenPourEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FrankaKitchenPourPPORunnerCfg",
    },
)

gym.register(
    id="HestiaBeansPour-Franka-Kitchen-Motion",
    entry_point="hestia_beans_pour.tasks.kitchen_pour.kitchen_env:FrankaKitchenPourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "hestia_beans_pour.tasks.kitchen_pour.kitchen_env_cfg:FrankaKitchenMotionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FrankaKitchenMotionPPORunnerCfg",
    },
)

gym.register(
    id="HestiaBeansPour-Franka-Kitchen-Grasp",
    entry_point="hestia_beans_pour.tasks.kitchen_pour.kitchen_env:FrankaKitchenPourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "hestia_beans_pour.tasks.kitchen_pour.grasp_env_cfg:FrankaKitchenGraspEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_grasp_ppo_cfg:FrankaKitchenGraspPPORunnerCfg",
    },
)

gym.register(
    id="HestiaBeansPour-Franka-Kitchen-PourFromStart",
    entry_point="hestia_beans_pour.tasks.kitchen_pour.kitchen_env:FrankaKitchenPourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "hestia_beans_pour.tasks.kitchen_pour.pour_start_env_cfg:FrankaKitchenPourFromStartEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FrankaKitchenPourFromStartPPORunnerCfg",
    },
)
