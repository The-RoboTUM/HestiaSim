# Mixer station

The Bosch mum8 mixer standing on the wooden board: the place where ingredients go into the mixer bowl.
First module written the ontology's way; if the format works, it becomes the example for the next modules
(e.g. the airfryer).

- Made by: Jeffrey, Hanzhang
- Status: draft v2 (2026-12-06). The first draft (2026-12-03) was used to discuss with the ontology owner what
  the ontology wants a module to look like (11.28 meeting, notes outside this repo); this version has those
  corrections. Still open: state-file cleanup, measured knob / lever positions, questions for the ontology owner.
- Ontology: v0.9 (steps 1 to 4, R2 to R4), `../ontology_v0.9.pdf`
- Frame `station_origin`: corner of the wooden board's top face, so everything on the board has x, y >= 0
  (2026-12-06; the first draft used the board centre); +x along the 575 mm side, +y along the 763 mm side, z up,
  right-handed (turned 180 deg against the board STL's axes). In `scenes/u_table_layout`, +y points away from
  the inside of the U.
- Mixer frame: `origin: corner`, the bottom corner of the mixer's bounding box at its front edge (left-bottom in
  the viewer), axes parallel to `station_origin`, so the whole mixer is at x, y, z >= 0. The mixer's front (CAD +x,
  bowl side) points to -y of its frame (`component_yaw: -90`).
- Items use the same corner rule (container: `origin: corner` in the state file).
- Homes: on the part itself, `mixer.bowl.home`, a pose in the mixer frame. The bowl's
  frame is the centre of its bottom (round: exception to the corner rule).
- Boundary: `counter_top`, the wooden board's top face, 575 x 763 mm, raised 19 mm above the table; nothing of the
  module stands off it. The board is not a member (11.28 meeting): it only gives the area, and the viewers draw it
  (`shown_as: wooden_board v1`). `task_space: open`.
- Components: `mixer` v2 (lab machine: Bosch MUMS8ZS60/01); shown under the area: `wooden_board` v1; item passing through:
  `container02` v2 (from Track 3, 2026-12-13; was `container` v3)
- Ports: `chute` (in: loose solids, liquids), `pickup_zone` (the module's door: items are handed in or out here,
  one at a time)
- Placed in: `scenes/u_table_layout` (left table), see `scenes/u_table_layout/scene.yaml`
- View it: `module/scripts/preview_module.py mixer_station` (alone) or `scenes/u_table_layout/preview_kitchen.py`
  (in the kitchen)

## What this draft assumes

- **Robot:** the Panda is not a member and is in no module: it stands in the scene only and acts on the
  station from outside (decision 2026-12-03; no robot module is written).
- **Mixer:** features `knob` and `lever` (below); part `mixer_top` (tilting head; `arm` in the first draft, renamed in the
  11.28 meeting) closed/open, hinge 0 / 75 deg as a placeholder; the cover (with the chute) is fixed to `mixer_top`.
  The bowl is a part while it sits on its home and an item as soon as it leaves it; it can only leave or enter its
  home while `mixer_top` is open (`home_access_when`).
- **Ports:** `chute`, open while `mixer_top: closed`; `pickup_zone` at the front of the board, where the container
  starts (`at: pickup_zone`). Further mixer ports later.
- **Features:** `knob` (speed ring M, O, snail, 1-7, turned one step at a time; M only while held) on the side of
  the head near its back, and `lever` on the column below it (down / up): lever up = `mixer_top` goes up (open),
  lever down = it goes down (closed). Positions estimated from the Bosch spec-sheet photo.
- **Items:** the container passes through (its home is in storage, later).
