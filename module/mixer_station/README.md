# Mixer station

The Bosch mum8 mixer standing on the wooden board: the place where ingredients go into the mixer bowl.
First module written the ontology's way; if the format works, it becomes the example for the next modules
(e.g. the airfryer).

- Made by: Jeffrey, Hanzhang
- Status: first draft (2026-12-03). This is the draft we designed initially. We used it to discuss with the
  ontology owner what the ontology wants a module to look like; the outcome of that discussion is written down
  outside this repo. The draft is not corrected yet: the corrections come in the next commit.
- Ontology: v0.9 (steps 1 to 4, R2 to R4), `../ontology_v0.9.pdf`
- Frame `station_origin`: centre of the wooden board's top face; +x along the 575 mm side, +y along the 763 mm
  side, z up. In `scenes/u_table_layout`, +y points to the inside of the U.
- Boundary: the wooden board, 575 x 763 mm; nothing of the module stands off the board.
- Components: `wooden_board` v1, `mixer` v2 (lab machine: Bosch MUMS8ZS60/01); item passing through:
  `container` v3
- Ports: `chute` (in: loose solids, liquids)
- Placed in: `scenes/u_table_layout` (left table), see `scenes/u_table_layout/scene.yaml`
- View it: `module/scripts/preview_module.py mixer_station` (alone) or `scenes/u_table_layout/preview_kitchen.py`
  (in the kitchen)

## What the first draft assumes

- **Robot:** the Panda is not a member and is in no module: it stands in the scene only and acts on the
  station from outside (decision 2026-12-03; no robot module is written).
- **Mixer:** states `power` off/on; part `arm` (tilting head) closed/open, hinge 0 / 75 deg as a placeholder;
  the cover (with the chute) is fixed to the arm; the bowl is a static part for now.
- **Port:** only `chute`, open while `arm: closed`. Delivery / pickup and further mixer ports later.
- **Features:** lever (moves the arm) and knob (speed) deferred.
- **Items:** the container passes through (its home is in storage, later); no homes in this module for now.
- All states binary for now.
