# Blender path — validation PENDING

The analytic NumPy renderer is the validated default. The Blender generator
(`simulation/blender_generate.py`) exists so a photorealistic path can take
over later, but **it has never been executed here** (no Blender in this
environment). Everything below marked best-effort must be verified before any
claim is made about Blender output.

## Headless command

```bash
blender --background --python simulation/blender_generate.py -- \
    --seed 7 --out-dir artifacts/runs/run-7-blender --label blender \
    --image-size 640 480 --captures 6
```

Options: `--seed`, `--out-dir` (required), `--label`, `--image-size W H`,
`--captures 1..7`, `--kinds` (subset of
`nominal diameter height ovality bulge dent`). Blender 3.x/4.x expected; the
script picks `BLENDER_EEVEE_NEXT`, `BLENDER_EEVEE`, then `CYCLES`.

## What the script does

* Imports the shared math (`simulation.rig`, `simulation.parts`,
  `simulation.manifest`) so rig poses, board poses, the defect plan and the
  manifest format cannot drift from the analytic path.
* Builds the scene in meters (`m = mm / 1000.0` at this boundary): belt plane,
  one checkerboard (10×7 exact quads, black/white materials by square parity),
  one dense cylinder per cell (256 around × 48 high, vertices displaced by
  `surface_target_q` — the same bulge/dent function the analytic renderer
  uses), 4 cameras, one sun.
* Cameras: `R_world_from_blender = R_world_from_cv @ diag(1,-1,-1)`, location
  in meters. Lens from `fx` with a 36 mm sensor (`lens = fx * 36 / width`);
  shifts from the principal point.
* Sun direction matches `LIGHT_DIR_WORLD`; energy `3.0 * light_scale`
  (approximate).
* Renders backgrounds (board + cells hidden), calibration captures (board
  posed per capture, reference first with `T_world_from_board`), and cells
  (one visible at a time) into the standard `public/` + `truth/` layout with
  `generator.name = "blender"`. No truth masks yet (`masks_written: false`).
* The belt top sits 0.02 mm below `z = 0` so the reference board plane
  (exactly `z = 0`) never z-fights; the world frame is unchanged.

## Pending validation checklist

1. Run the headless command; confirm PNGs are written and match the layout.
2. Verify lens/shift mapping against `truth/rig.json` (reproject known 3D
   points; in particular the shift sign convention).
3. Verify sun direction/shadows against `LIGHT_DIR_WORLD`.
4. Verify reference-board corners land at `z = 0` and inner-corner world
   positions match `board_inner_corners`.
5. Verify dense-mesh defects match `surface_target_q` (sample mesh radii).
6. Assess determinism (fixed `cycles.seed`; EEVEE settings) and record
   measured render times — no numbers are claimed until measured.
7. Add a shadeless override pass for truth masks if needed.

Until then: use the analytic generator, and do not present Blender renders as
validated output.
