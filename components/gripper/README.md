# Gripper 01 and 02 (finger extension)

Finger extension from Track 3 (2026-12-13): a printed part bolted onto each of the Franka hand's two fingers, so the
fingers reach further down. One part per finger, the same part on both (the second one turned 180 deg to face the
first), as on the real hand (photos 2026-12-13).

**gripper02 is the part on the hand since 2026-12-18** and the one the simulators and the dashboard show
(`FINGER_EXTENSION` in `components/franka_panda/franka_cfg.py`). gripper01 is kept for reference.

## gripper02 (current)

| Version | File | Made by | What changed |
|---|---|---|---|
| v1 | `gripper02_v1.stp` (STEP, mm) | Track 3 (STEP author field "sky4o"); received 2026-12-18 as `Gripper - 2.0.stp` | CAD original, one solid. Origin at one corner of the part |
| **v2 (current)** | `gripper02_v2.stl` (mm, 60 KB, 1 192 triangles) | converted from v1 (2026-12-18) | **STL for the simulators**: origin moved to the mounting point (as gripper01 v2); axes as in v1; shape unchanged (closed solid) |

- Origin and front (v2): the same convention as gripper01 v2: the middle between the two bolt holes, on the inner
  face of the mounting tab. x = along the part, its tip at x = -109.2 mm; y = across (30 mm wide, centred);
  z = from the tab towards the gripping side (z -10 .. 30.1 mm)
- Size: 113.2 x 30 x 40.1 mm; volume 58.6 cm³ (centre of mass (-54.6, 0, 14.8) mm in v2)
- Against gripper01: **11.0 mm shorter from the bolt holes to the tip** (109.2 instead of 120.2 mm), the two holes
  in the tab are Ø4.2 mm instead of Ø3.2 mm (still 12 mm apart), the cross screw hole (Ø4.3 mm, Ø8 mm recess) is
  33.1 mm from them instead of 33.7 mm
- On the Panda: placed with gripper01's mounting pose, unchanged (same holes on the same finger). The tips therefore
  end 11.0 mm higher in the model. **Not measured on the real hand yet**: gripper01's height was set from
  H = 125 mm (housing bottom -> tip); the same measurement with gripper02 should read about 114 mm.

```bash
cd components/aluprofil_table/scripts
uv run --no-project --with trimesh --with cascadio --with scipy python cad_to_mesh.py \
    ../../gripper/gripper02_v1.stp ../../gripper/gripper02_v2.stl --unit mm --out-unit mm --origin 109.19 15 -35.1
```

(109.19, 15, -35.1) mm in v1 = the middle between the two holes on the tab's inner face, from the STEP's cylinder
faces (holes Ø4.2 at x 109.19, y 9 and 21, through the tab z -45.1 .. -35.1).

## gripper01

| Version | File | Made by | What changed |
|---|---|---|---|
| v1 | `gripper01_v1.stp` (STEP, mm) | Track 3 (names unknown); received 2026-12-13 as `Gripper01_v1.stp` | CAD original, one solid. Origin at one corner of the part |
| **v2 (current)** | `gripper01_v2.stl` (mm, 80 KB, 1 632 triangles) | converted from v1 (2026-12-13) | **STL for the simulators**: origin moved to the mounting point (below); axes as in v1; shape unchanged (closed solid) |

- Origin and front (v2): the middle between the two M3 holes, on the inner face of the mounting tab (the face that
  sits on the Franka finger). x = along the part, its tip at x = -120.2 mm; y = across (30 mm wide, centred);
  z = from the tab towards the gripping side (z -10 .. 29.7 mm)
- Size: 123.7 x 30 x 39.7 mm; volume 50.4 cm³ (centre of mass (-63.1, 0, 15.6) mm in v2)
- Mounting (photos): 2 x M3 through the tab at the top (holes Ø3.2 mm, 12 mm apart, at v2's origin), 1 x M4 cross
  screw lower down (hole Ø4.3 mm with an Ø8 mm recess, 33.7 mm from the M3 holes along the part) with a nut in the
  hexagon pocket

## On the Panda

The pose of the part on each finger is in `components/franka_panda/franka_cfg.py`, `FINGER_EXTENSION`, in the finger's
frame (MuJoCo Menagerie `left_finger` / `right_finger`; NVIDIA's Panda USD `panda_leftfinger` / `panda_rightfinger`
have the same frames). The MuJoCo kitchen preview and the Isaac export put it on both fingers (visual only).

**Placement (2026-12-13):**
- **Height from a measurement:** the hand's white housing bottom -> the lowest point of a blue tip, **H = 125 mm** (the
  model had 120.6 mm, so `pos` z went from 8 to 12.4 mm).
- **Sideways by the bolts:** the part's mounting point (its two M3 holes, exact from the STEP) lies flat on the model
  finger's outer face (`pos` y 26.3 mm). The hand's finger model has no holes, so this is "on the face", not hole to hole.
- **Check:** gap between the two blue tips (inner faces, narrowest point), gripper fully open: **73 mm in the sim,
  78 mm measured** on the real hand. The 2.5 mm per side most likely come from the real fingers: they are silver,
  angled aluminium fingers, while the sim shows Franka's standard plastic finger (MuJoCo Menagerie, NVIDIA's USD).
  With the real fingers' CAD (ask Track 3 whether they made them) the sim could show them and fit hole to hole.

## How v2 was made

```bash
cd components/aluprofil_table/scripts
uv run --no-project --with trimesh --with cascadio --with scipy python cad_to_mesh.py \
    ../../gripper/gripper01_v1.stp ../../gripper/gripper01_v2.stl --unit mm --out-unit mm --origin 120.2 10 -34.74
```

(120.2, 10, -34.74) mm in v1 = the middle between the two M3 holes on the tab's inner face, found from the STEP's
cylinder faces (holes Ø3.2 at x 120.2, y 4 and 16, through the tab z -44.74 .. -34.74).

Not done yet: collision shapes (for gripping in a physics simulation).
