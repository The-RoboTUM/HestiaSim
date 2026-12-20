"""PPO for the grasp task (``HestiaBeansPour-Franka-Kitchen-Grasp``): the kitchen pour's networks and algorithm, its own
experiment folder (the observations differ from the pour task's, so its checkpoints do not load there)."""

from isaaclab.utils import configclass

from .rsl_rl_ppo_cfg import FrankaKitchenPourPPORunnerCfg


@configclass
class FrankaKitchenGraspPPORunnerCfg(FrankaKitchenPourPPORunnerCfg):
    max_iterations = 1500
    experiment_name = "franka_kitchen_grasp"
    run_name = "grasp"
