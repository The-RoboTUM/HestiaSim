# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration of the kitchen beans-pour task (``HestiaBeansPour-Franka-Kitchen-Pour``).

Reused from the pour task (``HestiaBeansPour-Franka-Pour``) unchanged: the Franka Panda (same USD, colliders, gains,
gravity off), the beans, the action space, the PhysX settings and many MDP terms.
New: the Hestia kitchen (``scenes/u_table_layout``), the real bean container (``components/container02``,
container02 v2, grasped at its handle), the mixer with its chute as the target, starting from the robot's home pose without a
reset dataset, a camera-free (proprioceptive) actor, and noise for sim-to-real.
"""

from __future__ import annotations

import math

from isaaclab_visualizers.kit import KitBackendCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.schemas import MassCfg, UsdPhysicsRigidBodyCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.visualizers import VisualizerCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.utils.presets import MultiBackendVisualizerCfg

from ..pour.beans import BeanShape, bean_bounding_radius, bean_lattice_c, build_beans_collection_cfg
from ..pour.geometry import CupGeometry
from ..pour.pour_env_cfg import _robot_cfg, spawn_franka_with_arm_collisions
from . import mdp
from .layout import (
    CONTAINER_CAVITY_CENTRE_X,
    CONTAINER_CAVITY_HI,
    CONTAINER_CAVITY_LO,
    CONTAINER_FLOOR,
    CONTAINER_WALL,
    HANDLE_TORSIONAL_PATCH_RADIUS,
    MIXER_COLLIDER_BOXES,
    hestia_sim_root,
    kitchen_layout,
    write_container_usda,
    write_kitchen_statics_usda,
)
from .finger_extension import extension
from .visual_meshes import visual_mesh_paths

LAYOUT = kitchen_layout()
FINGER_EXTENSION = extension(str(hestia_sim_root()))
"""gripper02 on both fingers (components/franka_panda/franka_cfg.py FINGER_EXTENSION): colliders + TCP, see
:mod:`.finger_extension`."""
KITCHEN_STATICS_USD = write_kitchen_statics_usda()

# Container (components/container02, container02 v2): 0.30 kg ESTIMATED, not weighed: 243.4 cm³ of material (CAD) x PLA
# 1.24 g/cm³, components/container02/README.md. (container01: 0.16 kg, weighed 2026-12-06.) Weigh the real one and put
# it here. Its own friction is a plain PLA print (it slides on the board and the mixer like the real one); the grip
# comes from the finger pads' material below.
_CONTAINER_MASS = 0.30
_CONTAINER_FRICTION = 0.5

# Finger pads: high-friction tape on the real gripper. Combine mode "max": a pad touching the container uses the
# pad's friction, everything else keeps its own. 3.0 is what the sim needs to hold the container (+200 beans, ~0.28 kg)
# level by its handle: PhysX's torsional patch friction has no measurable effect here, so the twist about the finger
# axis is resisted only by the pads' contact friction (1.5 let it swing to ~30 deg while lifting).
_GRIPPER_PAD_FRICTION = 3.0
_GRIPPER_PAD_DYNAMIC_FRICTION = 3.0
_GRIPPER_PAD_MATERIAL_PATH = "/World/PhysicsMaterials/GripperPad"
CONTAINER_CAVITY = CupGeometry(
    inner_width=CONTAINER_CAVITY_HI[0] - CONTAINER_CAVITY_LO[0],
    inner_depth=CONTAINER_CAVITY_HI[1] - CONTAINER_CAVITY_LO[1],
    cavity_depth=CONTAINER_CAVITY_HI[2] - CONTAINER_CAVITY_LO[2],
    wall_thickness=CONTAINER_WALL,
    bottom_thickness=CONTAINER_FLOOR,
)
"""The container's cavity (194 x 94 x 76 mm) as a centred cup; its centre is at x = CONTAINER_CAVITY_CENTRE_X."""

# Beans: the pour task's beans (~1 cm spheres, 0.6 g), 17 x 8 = 136 per layer in container02. The lattice has room
# for 3 layers (408 beans = about half full; bean_lattice_c counts the layers that fit in fill_level * depth incl. 6 mm
# clearance: 0.55 gives 3 layers). Training uses _NUM_BEANS = 200 (one full layer + 64, ~0.12 kg) to keep the contact
# solve cheaper; num_beans=408 fills the three layers. (container01: 13 x 9 = 117 per layer, 351 for three.)
_BEAN_SHAPE: BeanShape = "sphere"
_BEAN_RADIUS = 0.005
_BEAN_LENGTH = 0.004
_BEAN_GAP = 0.001
_BEAN_MASS = 0.6e-3
_BEAN_FRICTION = 0.5
_BEAN_RESTITUTION = 0.05
_BEAN_COLOR = (0.55, 0.33, 0.16)
_BEAN_FILL_LEVEL = 0.55
_NUM_BEANS = 200

# finger drive (panda_finger_joint1; joint2 is coupled to it and has no drive of its own: FRANKA_PANDA_CFG's
# "panda_finger2_passive", q2 = q1 in the sim): N/m and N s/m, see _kitchen_robot_cfg
_FINGER_DRIVE_STIFFNESS = 3500.0
_FINGER_DRIVE_DAMPING = 100.0
# Grasp force per finger [N]. The real robot grasps with a force-controlled grasp(force=20 N) (teleop bridge config
# grasp_force_n, passed unchanged to libfranka; the hand's firmware does the force control). ASSUMPTION, not measured:
# 20 N is the normal force each finger presses on the object (the usual meaning of a gripper's grasping force;
# libfranka's docs do not say whether it is per finger or in total, Franka's Gazebo gripper sim applies half per
# finger). In the sim the one finger drive (joint1) carries both fingers through the coupling, so its solver effort
# limit (joint_effort_limit; Isaac Lab's Franka: 200 N) is twice the per-finger force. Checked 2026-12-20 on the
# grasp policy holding the handle (PhysX projected joint forces): a 20 N cap gave ~10 N on each finger joint, the
# 40 N cap ~20 N (q1 = q2 within 0.05 mm). With
# the drive stiffness above the drive saturates once the fingers are pressed in by more than ~12 mm in total, like
# the real force control.
_FINGER_GRASP_FORCE = 20.0
_FINGER_DRIVE_EFFORT_LIMIT = 2.0 * _FINGER_GRASP_FORCE


##
# Spawners
##


def spawn_mixer(
    prim_path: str,
    cfg: UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn the mixer USD (mixer v2, Mana) as one kinematic body with simplified box colliders.

    The USD's own physics (rigid bowl and lid, convex-decomposition colliders) is removed: convex decomposition
    would close the chute hole, and nested rigid bodies are not allowed in a rigid object. The boxes of
    :data:`layout.MIXER_COLLIDER_BOXES` (machine, bowl, lid with the hole, chute walls) are added instead; the
    meshes stay for looks.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: PLC0415

    mixer_prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    for root_prim in sim_utils.find_matching_prims(prim_path, stage=mixer_prim.GetStage()):
        stage = root_prim.GetStage()
        for prim in list(Usd.PrimRange(root_prim)):
            for api in (
                UsdPhysics.RigidBodyAPI,
                UsdPhysics.MassAPI,
                UsdPhysics.MeshCollisionAPI,
                UsdPhysics.CollisionAPI,
            ):
                if prim.HasAPI(api):
                    prim.RemoveAPI(api)
        UsdPhysics.RigidBodyAPI.Apply(root_prim).CreateKinematicEnabledAttr(True)
        colliders_path = root_prim.GetPath().AppendChild("box_colliders")
        UsdGeom.Xform.Define(stage, colliders_path)
        for name, centre, half_extents, pitch_deg in MIXER_COLLIDER_BOXES:
            cube = UsdGeom.Cube.Define(stage, colliders_path.AppendChild(name))
            cube.CreateSizeAttr(1.0)
            cube.ClearXformOpOrder()
            cube.AddTranslateOp().Set(Gf.Vec3d(*centre))
            cube.AddRotateYOp().Set(float(pitch_deg))
            cube.AddScaleOp().Set(Gf.Vec3f(*(2.0 * value for value in half_extents)))
            cube.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
    return mixer_prim


##
# Scene assets
##


def add_finger_extension(stage, finger) -> None:
    """The finger extension (gripper02) as box colliders under one finger link, in the finger frame (the same pose on
    both fingers; the right finger's frame is the left one turned 180 deg). The link's mass is left as authored."""
    from pxr import Gf, UsdGeom, UsdPhysics  # noqa: PLC0415

    root = UsdGeom.Xform.Define(stage, finger.GetPath().AppendChild("gripper02"))
    for name, (centre, half) in FINGER_EXTENSION["boxes"].items():
        cube = UsdGeom.Cube.Define(stage, root.GetPath().AppendChild(name))
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.15, 0.45, 0.85)])
        xf = UsdGeom.Xformable(cube)
        xf.AddTranslateOp().Set(Gf.Vec3d(*centre))
        xf.AddScaleOp().Set(Gf.Vec3f(*(2.0 * h for h in half)))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
        cube.CreatePurposeAttr(UsdGeom.Tokens.guide)  # colliders hidden; the STL below is what is seen
    # looks: the part's own STL (gripper02_v2.stl, mm -> m), placed like in franka_cfg.FINGER_EXTENSION; no physics
    from .visual_meshes import write_visual_mesh_usd  # noqa: PLC0415

    usd = write_visual_mesh_usd(hestia_sim_root() / FINGER_EXTENSION["file"], (0.15, 0.45, 0.85))
    visual = UsdGeom.Xform.Define(stage, root.GetPath().AppendChild("visual"))
    w, x, y, z = FINGER_EXTENSION["quat_wxyz"]
    visual.AddTranslateOp().Set(Gf.Vec3d(*FINGER_EXTENSION["pos"]))
    visual.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, x, y, z))
    visual.GetPrim().GetReferences().AddReference(usd)


def spawn_kitchen_franka(prim_path: str, cfg: UsdFileCfg, translation=None, orientation=None, **kwargs):
    """The pour task's Franka (convex-hull arm colliders) with the finger extensions (gripper02, box colliders) and
    the high-friction pad material on both fingers (standard fingers and extensions).

    The fingers' collider prims sit inside instanced USD prims, which cannot carry their own material binding: the
    instanced prims inside the two finger links are made non-instanced (only those, the rest of the robot stays
    instanced), then the pad material is bound to every finger collider."""
    from pxr import Sdf, Usd, UsdPhysics, UsdShade  # noqa: PLC0415

    robot_prim = spawn_franka_with_arm_collisions(prim_path, cfg, translation, orientation, **kwargs)
    stage = robot_prim.GetStage()
    material_prim = stage.GetPrimAtPath(_GRIPPER_PAD_MATERIAL_PATH)
    if not material_prim.IsValid():
        material = UsdShade.Material.Define(stage, _GRIPPER_PAD_MATERIAL_PATH)
        material_prim = material.GetPrim()
        physics = UsdPhysics.MaterialAPI.Apply(material_prim)
        physics.CreateStaticFrictionAttr(_GRIPPER_PAD_FRICTION)
        physics.CreateDynamicFrictionAttr(_GRIPPER_PAD_DYNAMIC_FRICTION)
        physics.CreateRestitutionAttr(0.0)
        material_prim.AddAppliedSchema("PhysxMaterialAPI")
        material_prim.CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set("max")
    material = UsdShade.Material(material_prim)
    for root_prim in sim_utils.find_matching_prims(prim_path, stage=stage):
        fingers = [p for p in Usd.PrimRange(root_prim) if p.GetName() in ("panda_leftfinger", "panda_rightfinger")]
        for finger in fingers:
            for prim in Usd.PrimRange(finger, Usd.TraverseInstanceProxies()):
                if prim.IsInstance():
                    stage.OverridePrim(prim.GetPath()).SetInstanceable(False)
            add_finger_extension(stage, finger)
            bound = 0
            for prim in Usd.PrimRange(finger):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                        material, UsdShade.Tokens.strongerThanDescendants, "physics"
                    )
                    # torsional friction of the pad's contact patch (resists the container twisting about the finger
                    # axis); also set on the handle's colliders
                    prim.AddAppliedSchema("PhysxCollisionAPI")
                    for name in ("physxCollision:torsionalPatchRadius", "physxCollision:minTorsionalPatchRadius"):
                        prim.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(HANDLE_TORSIONAL_PATCH_RADIUS)
                    bound += 1
            if bound == 0:
                raise RuntimeError(f"No collider found under {finger.GetPath()} for the gripper pad material.")
    return robot_prim


def _kitchen_robot_cfg():
    """The pour task's Franka, mounted like in the scene (on the adapter, facing south-east), in its home pose."""
    robot = _robot_cfg()
    robot.init_state.pos = LAYOUT.robot_pos
    robot.init_state.rot = LAYOUT.robot_rot
    robot.init_state.joint_pos.update({f"panda_joint{i}": q for i, q in enumerate(LAYOUT.robot_home, start=1)})
    robot.init_state.joint_pos["panda_finger_joint.*"] = LAYOUT.gripper_open
    # Finger drive (_FINGER_DRIVE_STIFFNESS): in the horizontal grasp the gripper02 tip pads touch container02's handle
    # where it is 15.6 mm wide (layout.HANDLE_WIDTH), at a finger joint sum of ~23 mm (the pads sit 3.7 mm inside each
    # finger frame), so closing to 0 deflects each finger by ~11.5 mm: 3500 N/m would drive with ~40 N, ~20 N per
    # finger; the effort limit fixes it at _FINGER_DRIVE_EFFORT_LIMIT = 2 x _FINGER_GRASP_FORCE (20 N per finger, as
    # the real robot's grasp force; see there), whatever the handle's width. ~70 N is the hand's maximum continuous
    # grasp force, not the force used. (Before 2026-12-20: no cap, ~40 N drive force with gripper02 on container02,
    # ~35 N with the standard fingers on container01's 20 mm handle, half of it per finger.)
    # contact reporting, for the robot <-> mixer contact sensor (mixer_contact penalty)
    robot.spawn.activate_contact_sensors = True
    # high-friction finger pads (tape on the real gripper)
    robot.spawn.func = spawn_kitchen_franka
    robot.actuators["panda_hand"].stiffness = _FINGER_DRIVE_STIFFNESS
    robot.actuators["panda_hand"].damping = _FINGER_DRIVE_DAMPING
    robot.actuators["panda_hand"].joint_effort_limit = _FINGER_DRIVE_EFFORT_LIMIT
    return robot


def _container_cfg() -> RigidObjectCfg:
    """The bean container (components/container02, container02 v2), standing at its spot on the wooden board.

    Spawned from a generated USD (:func:`layout.write_container_usda`): one dynamic rigid body made of box colliders
    (floor, four walls, the handle's bar and leg). The scene key stays ``source_cup`` because the reused pour-task
    terms read ``env._source_cup``.
    """
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Container",
        init_state=RigidObjectCfg.InitialStateCfg(pos=LAYOUT.cup_pos, rot=LAYOUT.cup_rot),
        spawn=UsdFileCfg(
            usd_path=write_container_usda(mass=_CONTAINER_MASS),
            activate_contact_sensors=True,  # container <-> mixer contact sensor
            mass_props=MassCfg(mass=_CONTAINER_MASS),
            rigid_props=UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=False),
            physics_material=RigidBodyMaterialBaseCfg(
                static_friction=_CONTAINER_FRICTION,
                dynamic_friction=_CONTAINER_FRICTION,
            ),
        ),
    )


def _mixer_cfg() -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Mixer",
        init_state=RigidObjectCfg.InitialStateCfg(pos=LAYOUT.mixer_pos, rot=LAYOUT.mixer_rot),
        spawn=UsdFileCfg(usd_path=LAYOUT.mixer_usd, func=spawn_mixer),
    )


def container_bean_positions(
    shape: BeanShape = _BEAN_SHAPE,
    radius: float = _BEAN_RADIUS,
    length: float = _BEAN_LENGTH,
    gap: float = _BEAN_GAP,
    fill_level: float = _BEAN_FILL_LEVEL,
    num_beans: int | None = None,
) -> list[tuple[float, float, float]]:
    """Collision-free bean lattice in the container's cavity, in the container frame [m]."""
    positions = bean_lattice_c(
        CONTAINER_CAVITY,
        bounding_radius=bean_bounding_radius(shape, radius, length),
        gap=gap,
        fill_level=fill_level,
        max_beans=num_beans,
    )
    # bean_lattice_c centres the lattice on the frame origin; the cavity is shifted towards -x (handle on +x)
    return [(x + CONTAINER_CAVITY_CENTRE_X, y, z) for x, y, z in positions]


def beans_local_positions(cfg: FrankaKitchenPourEnvCfg) -> list[tuple[float, float, float]]:
    """Bean lattice for the current (possibly command-line overridden) bean settings."""
    return container_bean_positions(
        cfg.bean_shape, cfg.bean_radius, cfg.bean_length, cfg.bean_gap, cfg.bean_fill_level, cfg.num_beans
    )


def _turned_with_container(positions: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Container-frame offsets -> env-frame offsets of the container at its nominal yaw (for the spawn positions; the
    resets place the beans from the container's actual pose)."""
    c, s = math.cos(math.radians(LAYOUT.cup_yaw_deg)), math.sin(math.radians(LAYOUT.cup_yaw_deg))
    return [(c * x - s * y, s * x + c * y, z) for x, y, z in positions]


def configure_scene(cfg: FrankaKitchenPourEnvCfg) -> None:
    """Apply command-line overrides that change the scene: visual meshes, the bean collection, the container mass."""
    # Looks vs. physics: the components' STL meshes are visual only; the colliders stay the simplified boxes of
    # layout.py either way (see visual_meshes.py for why).
    visuals = visual_mesh_paths() if cfg.visual_meshes else None
    cfg.scene.kitchen.spawn.usd_path = write_kitchen_statics_usda(visuals=visuals)
    cfg.scene.source_cup.spawn.usd_path = write_container_usda(
        mass=float(cfg.container_mass), visual=visuals["container"] if visuals else None
    )
    if not cfg.beans_enabled:
        # motion phase (HestiaBeansPour-Franka-Kitchen-Motion): no beans in the scene at all
        cfg.scene.beans = None
        cfg.scene.source_cup.spawn.mass_props.mass = float(cfg.container_mass)
        return
    cfg.scene.beans = build_beans_collection_cfg(
        _turned_with_container(beans_local_positions(cfg)),
        cup_pos=tuple(cfg.scene.source_cup.init_state.pos),
        shape=cfg.bean_shape,
        radius=cfg.bean_radius,
        length=cfg.bean_length,
        mass=cfg.bean_mass,
        friction=cfg.bean_friction,
        restitution=cfg.bean_restitution,
        color=cfg.bean_color,
    )
    cfg.scene.source_cup.spawn.mass_props.mass = float(cfg.container_mass)


def _default_beans_cfg() -> RigidObjectCollectionCfg:
    return build_beans_collection_cfg(
        _turned_with_container(container_bean_positions(num_beans=_NUM_BEANS)),
        cup_pos=LAYOUT.cup_pos,
        shape=_BEAN_SHAPE,
        radius=_BEAN_RADIUS,
        length=_BEAN_LENGTH,
        mass=_BEAN_MASS,
        friction=_BEAN_FRICTION,
        restitution=_BEAN_RESTITUTION,
        color=_BEAN_COLOR,
    )


@configclass
class KitchenPourSceneCfg(InteractiveSceneCfg):
    """The Hestia kitchen: U tables, the Franka on its adapter, the mixer, the bean container."""

    # Static box colliders of the three tables + the Panda adapter, generated from scenes/u_table_layout/u_layout_v3.py
    # (layout.write_kitchen_statics_usda). The real table meshes are not needed without cameras and would be much
    # more expensive to collide with in 1000+ environments.
    kitchen = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Kitchen", spawn=UsdFileCfg(usd_path=KITCHEN_STATICS_USD))
    plane = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    robot = _kitchen_robot_cfg()
    mixer: RigidObjectCfg = _mixer_cfg()
    source_cup: RigidObjectCfg = _container_cfg()
    beans: RigidObjectCollectionCfg = _default_beans_cfg()
    # Contacts with the mixer (penalized: nothing but beans should touch it). Per-partner force reporting is
    # filtered to the mixer body, so contacts with the tables, the board or the beans do not count.
    robot_mixer_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", filter_prim_paths_expr=["{ENV_REGEX_NS}/Mixer"]
    )
    cup_mixer_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Container", filter_prim_paths_expr=["{ENV_REGEX_NS}/Mixer"]
    )


##
# MDP
##


@configclass
class ActionsCfg:
    """The pour task's actions: filtered relative arm joint deltas (+ actuation noise) and a binary gripper."""

    arm_action = mdp.NoisyEMARelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=[f"panda_joint{index}" for index in range(1, 8)],
        preserve_order=True,
        scale=0.03,
        use_zero_offset=True,
        alpha=0.20,
        # The applied delta is re-added to the CURRENT joint positions on every physics substep, so it acts as a joint
        # velocity of ~K/D * delta (50x for joints 1-2, up to 150x for the wrist). Noise on it is therefore velocity
        # noise: 0.002 rad gave 0.1-0.3 rad/s and centimetres of hand wander. 0.0003 rad ~ 0.5-1.5 mrad per control
        # step, the joint tracking error it is meant to model.
        noise_std=0.0003,
    )
    gripper_action = mdp.CurriculumGripperPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_finger.*"],
        alpha=1.0 - (1.0 - 0.2) ** (1.0 / 3.0),
        # the gripper02 tip pads touch the handle (15.6 mm there) at a finger joint sum of ~23 mm: closing to 0 presses
        # each finger ~11.5 mm into the drive, which then presses with its effort limit (20 N per finger)
        close_position=0.0,
        neutral_position=0.04,
        default_position=0.04,  # episodes start with the hand open
        contact_min_deflection=0.001,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Actor: only what the real robot measures (no cameras), with sensor noise."""

        arm_q = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"])},
            noise=Unoise(n_min=-0.003, n_max=0.003),
            scale=0.3,
        )
        arm_qd = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"])},
            noise=Unoise(n_min=-0.03, n_max=0.03),
            scale=0.05,
        )
        finger_position = ObsTerm(func=mdp.finger_position_obs, noise=Unoise(n_min=-0.0005, n_max=0.0005), scale=25.0)
        gripper_target = ObsTerm(func=mdp.gripper_target_obs, scale=25.0)
        last_action = ObsTerm(func=mdp.last_action, scale=0.2)
        time_remaining = ObsTerm(func=mdp.time_remaining_obs)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Privileged state for the critic only (not needed on the robot)."""

        tcp_pose = ObsTerm(func=mdp.tcp_pose_b_obs)
        cup_pose = ObsTerm(func=mdp.cup_pose_b_obs)
        mixer_pose = ObsTerm(func=mdp.mixer_pose_b_obs)
        tcp_to_grasp = ObsTerm(func=mdp.tcp_to_grasp_c_obs, scale=5.0)
        grasp_to_tcp_quat = ObsTerm(func=mdp.grasp_to_tcp_quat_obs)
        mouth_to_target = ObsTerm(func=mdp.mouth_to_target_b_obs, scale=2.0)
        cup_tilt = ObsTerm(func=mdp.cup_tilt_obs)
        cup_velocity = ObsTerm(
            func=mdp.normalized_cup_velocity_obs,
            params={"max_surface_speed": 0.5, "surface_radius": 0.13},
            clip=(-2.0, 2.0),
        )
        gripper_contact = ObsTerm(func=mdp.gripper_contact_obs, scale=250.0)
        bean_fractions = ObsTerm(func=mdp.bean_fractions_obs)
        task_stage = ObsTerm(func=mdp.task_stage_obs)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    """Staged potential (shaping) + bean transfer, terminal success / failure, smoothness regularizers."""

    progress = RewTerm(func=mdp.DeltaReward, weight=2.0, params={"quantity": "potential"})
    delivered = RewTerm(func=mdp.DeltaReward, weight=4.0, params={"quantity": "delivered"})
    spilled = RewTerm(func=mdp.DeltaReward, weight=-4.0, params={"quantity": "spilled"})
    success = RewTerm(func=mdp.pour_success_bonus, weight=5.0)
    failure = RewTerm(func=mdp.terminal_failure, weight=-1.0, params={"include_time_out": False})
    action_magnitude = RewTerm(func=mdp.action_l2, weight=-1.0e-4)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-5.0e-4)
    mixer_contact = RewTerm(func=mdp.mixer_contact_penalty, weight=-2.0, params={"force_scale": 20.0})
    joint_velocity = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"])},
    )


@configclass
class TerminationsCfg:
    """Failures first (they take precedence over success), then success, then the neutral timeout."""

    failure = DoneTerm(func=mdp.kitchen_nonfinite_failure)
    extreme_rigid_state = DoneTerm(func=mdp.extreme_rigid_state)
    cup_dropped = DoneTerm(func=mdp.cup_dropped)
    spill = DoneTerm(func=mdp.excessive_spill, params={"terminate": True})
    bean_out_of_bounds = DoneTerm(func=mdp.bean_out_of_bounds)
    success = DoneTerm(func=mdp.kitchen_pour_success)
    time_out = DoneTerm(func=mdp.unsuccessful_time_out, time_out=True)


@configclass
class EventsCfg:
    reset_scene = EventTerm(func=mdp.reset_kitchen_scene, mode="reset")


##
# Environment
##


@configclass
class FrankaKitchenPourEnvCfg(ManagerBasedRLEnvCfg):
    """Franka grasps the half-full bean container on the wooden board by its handle and pours the beans into the
    mixer's chute (PhysX)."""

    class_type: type | str = "hestia_beans_pour.tasks.kitchen_pour.kitchen_env:FrankaKitchenPourEnv"

    scene: KitchenPourSceneCfg = KitchenPourSceneCfg(num_envs=1024, env_spacing=5.0)
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        visualizer_cfgs=VisualizerCfg(
            eye=(0.2, 1.9, 1.7),
            lookat=(1.0, 0.55, 0.8),
            backend=MultiBackendVisualizerCfg(kit=KitBackendCfg(origin_type="env", origin_env_index=0)),
        )
    )
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()

    tcp_body_name: str = "panda_hand"
    tcp_offset_pos: tuple[float, float, float] = (0.0, 0.0, round(FINGER_EXTENSION["tcp_z"], 4))
    """TCP in the hand frame: 5 mm above the gripper02 tips (0.180 m below the hand; standard fingers: 0.107)."""
    tcp_offset_rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    table_top: float = LAYOUT.table_top
    """Height of the table tops in the env frame [m]."""
    support_top: float = LAYOUT.support_top
    """Top of the wooden board the container and the mixer stand on [m]; container heights are measured from it."""

    # -- beans (same meaning as in the pour task; can be overridden from the command line)
    bean_shape: BeanShape = _BEAN_SHAPE
    bean_radius: float = _BEAN_RADIUS
    bean_length: float = _BEAN_LENGTH
    bean_gap: float = _BEAN_GAP
    bean_mass: float = _BEAN_MASS
    bean_friction: float = _BEAN_FRICTION
    bean_restitution: float = _BEAN_RESTITUTION
    bean_color: tuple[float, float, float] = _BEAN_COLOR
    bean_fill_level: float = _BEAN_FILL_LEVEL
    """Room for 3 layers (half full), see the comment at ``_BEAN_FILL_LEVEL``; :attr:`num_beans` sets the count."""
    num_beans: int | None = _NUM_BEANS
    """Exact bean count (filled bottom layer first, 136 per layer); ``None`` = all beans up to ``bean_fill_level``
    (408 = three layers, about half full)."""
    beans_enabled: bool = True
    """``False`` = motion phase: no beans in the scene (fast); success is the pour pose held over the chute instead of
    delivered beans. The observations keep their sizes, so a motion-phase policy can be fine-tuned with beans."""
    motion_success_pour_quality: float = 0.9
    """Motion phase: success once the staged potential's ``pour`` quality (grasp x lip over the chute x clearance x
    tilt) stays above this value for :attr:`motion_success_dwell_s`."""
    motion_success_dwell_s: float = 0.5
    bean_reset_jitter: float = 0.0004

    visual_meshes: bool = True
    """Show the components' real meshes (repo STL files, converted to USD once and instanced). Visual only: the
    collisions are always the simplified boxes of :mod:`layout`. ``False`` shows the collider boxes instead."""

    container_mass: float = _CONTAINER_MASS
    """Mass of the empty container [kg] (weighed: 0.16 kg)."""

    pour_target_frac: float = 0.85
    """Fraction of the beans that must be in the mixer (chute or bowl) for success."""
    max_spill_fraction: float = 0.15
    """More spilled beans than this ends the episode as a failure."""
    bean_count_margin: float = 0.003
    spill_height_above_table: float = 0.02
    """A bean lower than this above the board top (on the board, a table, the adapter or the floor) is spilled [m]."""
    spill_rest_speed: float = 0.05
    """A bean resting (slower than this [m/s]) on the mixer outside the chute is spilled."""

    # -- noise for sim-to-real (uniform, +-)
    reset_joint_noise: float = 0.03
    """Arm start pose around home [rad]."""
    cup_pos_noise: float = 0.005
    """Container placement on the board [m]: +-5 mm in x and y."""
    cup_yaw_noise: float = math.radians(3.0)
    """Container rotation [rad]."""
    mixer_pos_noise: float = 0.005
    """Mixer placement [m] (sim model vs. real mixer)."""
    mixer_yaw_noise: float = math.radians(2.0)

    # -- safety bounds (env frame), used by the reused pour-task terminations
    state_bound_joint_position_margin: float = 0.05
    state_bound_max_joint_velocity: float = 20.0
    state_bound_max_cup_linear_velocity: float = 10.0
    state_bound_max_cup_angular_velocity: float = 50.0
    workspace_lower_bound: tuple[float, float, float] = (-1.0, -1.0, -0.2)
    workspace_upper_bound: tuple[float, float, float] = (2.5, 2.0, 2.2)

    def __post_init__(self):
        """30 Hz control, 20 s episodes, 240 Hz PhysX (same physics settings as the pour task)."""
        self.decimation = 8
        # 20 s: the scripted expert needs ~15 s for grasp, lift, raise + 90 deg turn, carry, tilt (careful speeds)
        self.episode_length_s = 20.0
        self.sim.dt = 1.0 / 240.0
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysxCfg(
            solver_type=1,
            bounce_threshold_velocity=0.2,
            friction_offset_threshold=0.01,
            friction_correlation_distance=0.00625,
            gpu_max_rigid_contact_count=2**24,
            gpu_max_rigid_patch_count=2**22,
            gpu_found_lost_pairs_capacity=2**23,
            gpu_found_lost_aggregate_pairs_capacity=2**26,
            gpu_total_aggregate_pairs_capacity=2**23,
        )

    def validate_config(self) -> None:
        """Catch bad command-line overrides early."""
        for name in ("bean_fill_level", "pour_target_frac", "max_spill_fraction"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must lie in (0, 1].")
        if self.bean_shape not in ("sphere", "capsule"):
            raise ValueError("bean_shape must be 'sphere' or 'capsule'.")
        for name in (
            "bean_reset_jitter",
            "reset_joint_noise",
            "cup_pos_noise",
            "cup_yaw_noise",
            "mixer_pos_noise",
            "mixer_yaw_noise",
        ):
            if not math.isfinite(float(getattr(self, name))) or float(getattr(self, name)) < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if self.bean_reset_jitter > 0.0 and 2.0 * self.bean_reset_jitter >= self.bean_gap:
            raise ValueError("bean_reset_jitter must be smaller than bean_gap / 2.")
        if not math.isfinite(float(self.container_mass)) or float(self.container_mass) <= 0.0:
            raise ValueError("container_mass must be finite and positive.")
        if self.cup_pos_noise > 0.02:
            raise ValueError(
                "cup_pos_noise above 2 cm exceeds what a blind grasp can tolerate (7.3 cm between the gripper02 tips "
                "around the ~16 mm handle, only 4-10 mm between the tip pads and the box wall along the handle)."
            )

    def play_mode(self) -> None:
        """One environment, camera on the robot and the mixer."""
        super().play_mode()
        self.scene.num_envs = 1
        self.sim.visualizer_cfgs.eye = (0.55, 1.35, 1.35)


@configclass
class FrankaKitchenMotionEnvCfg(FrankaKitchenPourEnvCfg):
    """Phase 1 of the split training (``HestiaBeansPour-Franka-Kitchen-Motion``): the same task without beans.

    The policy learns the motions (approach, grasp the handle, lift, carry, tilt over the chute) at a fraction of the
    cost; success = the pour pose held over the chute (:attr:`motion_success_pour_quality`). Phase 2 fine-tunes this
    policy on ``HestiaBeansPour-Franka-Kitchen-Pour`` (with beans) via ``--checkpoint``; observations and actions are
    identical, so the checkpoint loads unchanged.
    """

    beans_enabled: bool = False
