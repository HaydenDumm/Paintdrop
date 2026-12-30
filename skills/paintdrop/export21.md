# Persona export and review in Paintdrop 0.2.1

Use these JSON payloads with the Paintdrop tool in either the full or compact bridge. Start snapshots when Blender is idle in Object Mode. A worker uses a temporary file and leaves the open scene's selection, visibility, poses and geometry alone. The named collection and its children define the outfit. Include the body and each part, plus the rig or its exact name. Keep unrelated meshes and alternate outfits outside that collection.

## Save a profile

```json
{"action":"persona_profile","confirmed":true,"design":{"profile":"Elizabeth / Hunted","collection":"Hunted","rig":"Elizabeth Rig","budget":120000,"action_frame":24}}
```

Omit confirmation and send just the profile name to read it. Use a unique profile per character and persona. Settings persist in the local Blender configuration. Sending additional design fields on a job overrides those fields for one run. The profile is optional if you send the collection directly.

## Deliver a GLB

```json
{"action":"export_persona","design":{"profile":"Elizabeth / Hunted","rest_pose":{"foot.L":[8,0,0],"foot.R":[8,0,0]}}}
```

Use exact bone names and XYZ local degrees. Omit rest_pose for the original rest position. A correction starts from identity pose transforms on the scratch rig. Constraints may influence the final pose. The worker evaluates each part, including linked export masks for the chosen outfit. The eye icon can stay off. Unlinked masks use their current viewport setting.

The report gives triangles by part, the five largest parts, duplicate Armature modifiers and counts of normalized vertices. Redundant modifiers on the same rig are evaluated once. Blender discards duplicate triangles during GLB export, including opposite-winding faces on the same three vertices. Paintdrop accounts for these on the scratch copy before budgeting and reports them in duplicate_triangles_removed. Inspect intentionally double-sided details in the target engine. Each weighted vertex keeps at most four normalized bone influences. Missing weights, conflicting rigs, empty evaluated parts and a budget overrun fail delivery. The worker imports its GLB and compares per-part triangle counts, bone names, used material names and world bounds. It reports mismatches instead of returning the GLB as ready.

This is a single-rig snapshot with skinned geometry. Existing shape keys bake at their evaluated values, and the report lists those parts in baked_shape_keys. Animation clips and editable morph targets are not included. Keep the source Blender file. Verify custom shaders and textures in the game, since the round trip does not compare shader appearance.

## Compare a character

```json
{"action":"review_sheet","design":{"profile":"Elizabeth / Hunted","size":256,"references":{"front":"D:/Art/front.png","head":{"reference":"D:/Art/head.png","crop":[0,0,0.333,1]}}}}
```

Use absolute paths to byte images up to 16 megapixels. Crops are normalized left, top, right, bottom. The CPU rasterizer shows a studio-lit approximation of base color, vertex paint and direct UV textures. Procedural shader networks and physical lights may look different in a full render.

The nine panels are front, side, back, three_quarter, head, hands, waist, feet and action. The first eight use the rest rig. Use action_frame for keyed motion or action_pose for a bone rotation map like rest_pose. Without either, action shows the current pose. The default front looks along +Y at a character facing -Y. Set forward to +Y for the opposite orientation.

The first successful sheet saves cameras and part hashes by profile or collection. Orange edges mark changed or added visible parts on later sheets. The report also lists removed parts. To refine framing, pass cameras with any view keys, for example:

```json
{"action":"review_sheet","design":{"profile":"Elizabeth / Hunted","cameras":{"head":{"center":[0,0,1.58],"yaw":0,"size":0.42}}}}
```

Camera size is orthographic width in scene units. The hands camera has a second_center for its right panel. Pass the other saved camera entries too if they must remain fixed while overriding a single view. An empty cameras object recalculates all defaults. The sheet size is pixels per view from 96 to 768 in multiples of four.

## Retrieve either output

```json
{"action":"status","job":"wd-example"}
```

Use the returned job ID. Once ready, copy result.file out of the temporary directory. These two jobs do not need an apply call. If stale, submit again from the current scene. A failed job may include details under result or a worker log.

## Standalone test

From the Paintdrop root, run this in a disposable Blender process:

```
blender --background --factory-startup --python-exit-code 1 --python tests/test_export21.py -- --worker
```

The fixture uses two wardrobes with shared body mesh, boots, gloves, trousers, top and chain. It verifies a hidden export garment, unchanged source body, stable camera coordinates, a changed top, corrected rest pose, normalized weights, duplicate modifiers and rejection of an over-budget or intentionally corrupted GLB. The final corruption test deliberately logs a glTF import error before the PASS line.
