# Container 02

Container with one handle, from Track 3 (2026-12-13). Replaces container01 (`components/container`) as the bean
container in the U kitchen (`scenes/u_table_layout`, mixer station's pickup zone).

| Version | File | Made by | What changed |
|---|---|---|---|
| v1 | `container02_v1.stp` (STEP, mm) | Track 3 (names unknown); received 2026-12-13 as `Container02_v1.stp` | CAD original, one solid. Drawn Y-up (height along y), origin at the bottom centre of the body |
| **v2 (current)** | `container02_v2.stl` (mm, 0.6 MB, 11 910 triangles) | converted from v1 (2026-12-13) | **STL for the simulators**: turned Z-up, same origin; shape unchanged (volume within 0.005 % of the CAD's) |

- Origin and front: centre of the body's bottom face; +x = handle side (the handle sticks out 35 mm, x 100..135)
- Size: 235 x 100 x 80 mm (body without handle 200 x 100 mm)
- Volume of material: 243.4 cm³ (CAD); centre of mass (14.8, 0, 30.2) mm. Mass not known yet: 243.4 cm³ x
  density (e.g. PLA, 1.24 g/cm³, would give about 300 g)

## How v2 was made

From the STEP with `components/aluprofil_table/scripts/cad_to_mesh.py` (STEP -> mm STL, Y-up -> Z-up, origin kept):

```bash
cd components/aluprofil_table/scripts
uv run --no-project --with trimesh --with cascadio --with scipy python cad_to_mesh.py \
    ../../container02/container02_v1.stp ../../container02/container02_v2.stl --unit mm --out-unit mm --y-up --origin 0 0 0
```

The script prints the check: 235 x 100 x 80 mm, x -100..135, volume 243 378 mm³ (CAD: 243 390 mm³). The STL counts
as "not closed" because the CAD's face patches do not share exact seam points; the volume shows it is still accurate.

Not done yet: collision boxes (as container01 has them) and the handle's detailed shape.
