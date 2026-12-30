# Wardrobe kits in Paintdrop 0.2.1

Use `garment_kit` for a panel with measured ease, cuffs or a closed lapel trim. Use `accessory_kit` for a scarf, cowl, cloth flap, bent strap or rigged chain. Both tools build a separate Blender library in a worker. Keep the actor in Object Mode for the initial snapshot. The operator never switches modes in the live session.

## Fit a panel

Use an existing destination collection, garment name, body object and region. This example uses a vertex group whose weights exceed 0.5 on the desired faces. The sample material names must exist in the scene. Omit them for unassigned cloth.

```json
{"action":"garment_kit","design":{"body":"Body","collection":"Hunted","name":"Vest","group":"Vest area","material":"Leather","trim_material":"Piping","ease_mm":3,"thickness_mm":1,"hem":"rolled","trim_mm":4,"neighbours":["Body"],"protected":["Body","Head"]}}
```

1. Poll `{"action":"status","job":"<job>"}`. A ready result includes a scratch `.blend`, exact output names, trim measurements and checks for each tested pose. Open the scratch asset separately to inspect it if needed.
2. Apply with `{"action":"apply","job":"<job>","since":"<since>","confirmed":true}`. Use the revision returned with the job. If the target changed, submit a fresh job. An artist can continue sculpting and return to Object Mode to apply later.
3. The panel has an editable outward Solidify modifier. Deform weights are interpolated from the source surface, smoothed and normalized to at most four bone influences on a rigged actor. Set `smooth_weights` from 0 to 5. The default is one pass. Body geometry stays unchanged, including when personas share mesh data. For simulated cloth and live follow controls, see [Smart garments](wardrobe20.md).

The tool samples distance to the rest surface at the generated vertices. It rejects folds and insufficient clearance. Inspect the returned `offset_error_mm` and check the posed fit separately. Distances in fields ending with `_mm` use the scene unit scale.

### Cut a drawn outline

Choose face indices with `faces`, a vertex `group`, or an existing `pattern` such as `vest`, `tee`, `long`, `shorts` or `trousers`. Standard patterns require mapped anatomy. Pair one of these with `curve` to restrict the projected cut to the intended side.

```json
{"action":"garment_kit","design":{"body":"Body","collection":"Hunted","name":"Lapel","group":"Front panel","curve":"Lapel outline","direction":[0,1,0],"hem":"strip","trim_mm":3,"ease_mm":4}}
```

- Use one polyline or Bezier spline. The outline closes automatically. The worker samples eight segments per Bezier span and splits triangles at the projected polyline instead of snapping to the nearest vertex. Keep the outline simple, with 3 to 128 samples. It projects through the mesh along local Y by default. Without a region filter it can cut the back too.
- Alternatively pass `cut` as body-local XYZ points. A Paintdrop drawing returned by `marks` includes `curve` points and `view_direction_at_draw` for `direction`. Trace in the rest fit. Set `invert_cut:true` for an opening.
- `rim:0` chooses the longest boundary. Other openings follow in descending length order. Use `rim:"all"` for every opening or `trim:false` to skip trim. `hem` accepts `rolled`, `welt` or `strip`. `trim_mm` sets width, `height_mm` relief. The loop closes with shared vertices and rounds sharp corners. It checks self-intersections and rejects overly tight bends.
- Trim uses a maximum longitudinal sample step of 0.49 mm by default. `step_mm` accepts 0.15 to 0.5. This is a dense modeling asset. Check the export triangle budget before shipping.

## Build accessories

Accessory paths and centers use world-space Blender units. Supply `path` as a sequence of XYZ points or name one Blender `curve` instead. Use `material` for an existing material. Provide `body` to transfer weights to cloth. On a rigged actor, use `attach_bone` to anchor a chain or scarf tail. Otherwise the strongest deform bone at the nearest body vertex is used. For a separate parent rig, specify `rig` and `attach_bone`.

```json
{"action":"accessory_kit","design":{"kind":"chain","name":"Wrist chain","collection":"Hunted","path":[[0.43,0,1],[0.43,0,0.72]],"links":12,"links_per_bone":2,"hook":true}}
{"action":"accessory_kit","design":{"kind":"scarf","name":"Scarf","collection":"Hunted","body":"Body","center":[0,0,1.42],"radius_mm":101,"depth_mm":94,"clip_degrees":-35,"bones":5,"trim_material":"Brass"}}
{"action":"accessory_kit","design":{"kind":"torn","name":"Cloth flap","collection":"Hunted","belt":"Waist belt","width_mm":120,"length_mm":230,"seed":21}}
{"action":"accessory_kit","design":{"kind":"strap","name":"Shoulder strap","collection":"Hunted","belt":"Waist belt","wrapped":true,"path":[[0.18,-0.12,1.44],[0.02,-0.21,1.24],[-0.18,-0.13,1.0]]}}
```

- `chain` alternates link planes. One bone drives each link by default. `links_per_bone` groups consecutive links. The hook follows the last link.
- `scarf` and `cowl` gather at a clasp. Set `tail:false` to omit the tail. The optional path guides its fall from the clip. Use `height_mm`, `width_mm` and `length_mm` to adjust proportions. If you omit the center the worker estimates neck height from body bounds.
- `torn` folds a deterministic irregular cloth over a named mesh belt or rope. Use a path along the top edge for precise placement and `roll_mm` for the fold radius.
- `strap` copies the source mesh including UVs, material slots and modeled buckles. Use a straight belt along local X or set `wrapped:true` for a cylindrical belt around local Z. The rear cut defaults to `seam_degrees:180`. Place it away from the buckle. Separate buckle objects need a separate placement. Match the guide length to the original belt. `segment_mm` controls refinement.

## Verify placement

List every collision guard in `neighbours`. Without guards there is no clearance test. Rest is always sampled. Add `poses:["run","arms","crouch"]` for a mapped character or supply local unit WXYZ rotations, for example `"poses":{"frames":[{"label":"bend","rotation":{"PD.Link.002":[0.9962,0,0.0872,0]}}]}` on a standalone chain. The worker tests triangle intersections, samples penetration against closed meshes and compares edge lengths with rest. The defaults are `tolerance_mm:0` and `max_stretch:1.65`. A failure names the affected pose and part. Adjust placement and rebuild. Only the requested poses and named surfaces are checked. These tools generate geometry and rig controls. Simulation requires separate setup.

Run the Blender regression and worker round trip with `blender -b --factory-startup --disable-autoexec -t 2 --python-exit-code 1 -P tests/test_kit21.py -- --jobs`.
