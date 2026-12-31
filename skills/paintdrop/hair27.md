# Hair Studio 0.2.7

## From drawings to a game mesh

1. In **Object Mode**, choose a head under **Paintdrop → Hair Studio Live**. Use registered drawings from Portrait Studio or point **Choose image empties** at scaled, aligned front, left, right and rear views. Image planes determine direction and scale. An unregistered file alone needs explicit paint lines.
2. Place broad sheets against the scalp. Drag to set fall, use the wheel for length and Shift+wheel for width. **Full root** thickens and stiffens the base. Switch directly between Place, Style and Comb. Click the current tool again to finish. Pin individual points in Style and freeze completed layers so later locks can rest against them.
3. Select a region to edit the loose members together. **Temple hair** adds a staggered fan on each side. **Settle changed** simulates dirty loose guides only. **Fit depth** uses selected locks or the entire head if none are selected. With no profile it estimates the curve from the skull.
4. Save a named version before changing the whole silhouette. Adjust Volume, Round the bottom, Tuck behind ears and Frame the face. Compare two saved versions side by side at one scale. Restore uses the first name. Versions save guides, settings and material references on the head. Repainting replaces texture pixels. To preserve an earlier painted atlas, also save a separate Blender project copy.
5. **Check hair** lists outline overlap, temple gaps, bottom width, ear placement, scalp cover, penetration and suspicious mirror patterns. Click an issue to select affected locks. Recheck after editing. Use **Cover scalp** to add shallow filler locks.
6. **Paint from picture** samples along each lock. It rejects transparent pixels, similar backgrounds, face tones and likely gold jewellery. Use explicit hair and avoid swatches when colours overlap. The base stays subdued, with pale highlights towards the tip. Hidden rows use a calmer strip. Painting uses a bounded in-memory cache keyed by drawing pixels, projection, guide, swatches and settings.
7. Choose triangle and swing bone budgets. **Export game hair** writes one self-contained GLB and companion paint, normal and mask PNGs to a new filename. The editable locks remain in the file.

## Requests

Send the following through the Paintdrop tool. Use the actual scene names. A read returns immediately. Mutations return a job to review, then use `apply` and `confirmed:true` for the agreed edit. A preview of added objects is numerical. Use `detail:true` for all fault IDs.

```json
{"action":"portrait","design":{"head":"Head","detail":true,"steps":[{"op":"hair_check","pictures":["Front","Left","Right","Back"],"hair":["#553421"],"avoid":["#e2c593"]}]}}
```

```json
{"action":"portrait","design":{"head":"Head","steps":[{"op":"hair_save","name":"First"},{"op":"hair_temple","side":"both","count":4},{"op":"hair_shape","volume":0.15,"tuck_ears":0.65,"round_bottom":0.3,"frame_face":0.12},{"op":"hair_settle"},{"op":"hair_check"}]}}
```

| Step | Fields and behaviour |
| --- | --- |
| `hair_depth` | Optional `locks`, `pictures`, `amount` from 0 to 1. Give a precise profile with `lines:[{"lock":3,"picture":"Right","outline":[[0.5,0.25],[0.6,0.7]]}]`. Points use normalized coordinates from top left. |
| `hair_check` | Compares registered views at up to 256 pixels on the long side. Overlap is the intersection divided by the union of visible hair and the drawing mask. Missing views return null. Left and right follow the front picture. |
| `hair_bald`, `hair_cover` | Report coverage among surrounding roots. Add up to `count` filler locks, default 24, maximum 80. |
| `hair_mirror` | `locks` and optional `variation` from 0 for an exact twin to 1 for a staggered pair. Batches vary automatically. |
| `hair_group` | Choose `region` from bangs, sides, back, crown or fillers. Omit settings to list members. Supply `settings` such as `{"width":0.02,"length":0.18,"curl":0.23,"bulb":0.7}` to edit loose guides. |
| `hair_shape` | The four controls take absolute values from −1 to 1. Use `reset:true` to release them. |
| `hair_temple`, `hair_settle` | Temple accepts left, right or both and a count of 1–16 per side. Settle accepts optional locks and seconds. |
| `hair_save`, `hair_restore`, `hair_versions`, `hair_compare` | Use `name` to save or restore. Saving an existing name requires `overwrite:true`. Compare takes `left` and `right` version names and reports spans and changed guides. |
| `hair_paint` | Supply `pictures`, optional `hair` and `avoid` hex colour lists, explicit `lines` as above and up to 90 `strips`. Default 60. Repaint all together if the atlas fills. |
| `layers_check`, `layers_share` | Check the attribute budget, then pack eligible scalar channels together across users of the same material. Original layers stay editable. |
| `lash_brow` | Add flat lash strips with outward points and raised brows. `part` is lashes, brows or both. `thickness` ranges from 0.25 to 3. Requires two modelled eyes and usable lid borders. Follows relative expression keys and armature weights. Existing makeup and geometry stay in place. |
| `hair_game` | Required absolute `file` ending in .glb in an existing folder. Optional `locks`, `budget` default 26000, `long` default 0.20 m and `bone_budget` default 64 extra bones. Set `bones:false` for head-only binding. |

The game atlas keeps only used strips. V increases from the root to the tip within each island. Normals blend 58% towards the rounded head. Unpainted custom materials use their diffuse colour. Long loose guides share chains when necessary. The mesh includes weights, with motion left to the target engine. The reduction report measures distances from original vertices to the reduced surface of the same lock. Use `rollback` for unchanged exported files. Blender Undo alone leaves disk exports intact.

## Scene Tidy

Scan first. No entries start selected. Review each old or empty collection, unlinked material image node, duplicate loaded image or unused data block. Removing a collection can also make its contents disappear from the scene. Use a fresh file path for the recovery copy. The scan leaves linked data, protected assets, active paint nodes and existing fake users alone.

```json
{"action":"portrait","design":{"op":"scene_tidy","detail":true}}
```

Run cleanup alone. After review, supply the selected IDs to `remove` and a new absolute .blend path to `backup`. Confirm the job only after approving those entries. Cleanup checks the IDs again and saves a recovery copy first, including orphan data. Use Blender Undo or open the recovery copy to restore. The bridge never reloads a project automatically.

## Limits

Coverage is sampled inside the root field. The cut check tests exposed vertices and triangle centres, exempting the embedded root ring. Hair occlusion, wide locks, unusual poses and overlapping palette colours can need hand corrections. Inspect the profile and tips before export. Tests use generated heads. See [measurements](../../HAIR_027_RESULTS.md).
