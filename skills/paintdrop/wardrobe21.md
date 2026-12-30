# Wardrobe 0.2.1

Use the same Paintdrop actions through either bridge mode. Always specify names exactly. Work on a named collection for one persona. Source objects and protected meshes stay in the live file. Start jobs in idle Object Mode. If the artist enters Sculpt Mode, keep the result isolated and poll again later. Never switch mode or force a stale job.

## Hidden skin

Select one garment, then make the underlying mesh active. Choose **Paintdrop → Wardrobe → Link mask** and pick an existing Mask modifier. Use one vertex group per covered area. A second garment can reference the same modifier. Its coverage remains while any corresponding garment qualifies.

```json
{"action":"skin_link","design":{"body":"Body","garment":"Boots","mask":"Inside boots","policy":"while worn"}}
```

This and the commands below preview first. Repeat the same call with top-level `confirmed:true` and `since` from the preview. An edited mesh invalidates the preview. Each successful scene change uses an undoable Blender operator.

- `export only` is the default. Show skin while editing, mask it for collection exports.
- `while worn` reads eye, monitor and collection visibility every 0.2 seconds. If local views disagree, the first isolated viewport in the current view layer determines the global modifier state. The exporter uses membership in the named outfit, independent of editor visibility.
- `never` disables that garment's contribution. Keep the linked modifier name stable. If you rename it, link it again. Remove old visibility drivers first.
- For the existing clothing route, use `action:"clothing"`, `object:"Body"` and `design:{"mode":"skin_link","garment":"Boots","mask":"Inside boots"}`. Binding the deformation remains a separate operation.

## Fit, build and deliver

- [Poke, intentional hems and contact reports](poke21.md). Poke temporarily disables linked coverage masks on the worker body to measure actual fit. Pass `include_masks:true` to test the masked appearance.
- [Garments, hems, scarf, strap and articulated chain](kits21.md).
- [Verified persona GLB, profiles and fixed review cameras](export21.md).

For background actions, poll `{"action":"status","job":"wd-…"}`. Preview the returned file. Apply kit or poke results only with `{"action":"apply","job":"wd-…","since":"…","confirmed":true}`. Cancel with action `cancel`. Copy the files you want to keep out of the temporary output folder. The snapshot can take a moment on large scenes. Shape-key files use Blender Save Copy to preserve all key references. Other files use a partial library. Both keep the current file open. Sessions expire on file change.

## Append parts safely

```json
{"action":"apply_parts","design":{"file":"D:/Build/parts.blend","collection":"Day","names":["Coat","Coat Trim"],"rig":"Rig","protected":["Body","Face"],"keep_materials":true}}
```

Only import trusted Blender libraries. Existing objects keep their parent, collection, visibility, transforms and modifier stack. Replacement swaps the geometry and updates matching Solidify thickness. A new object takes its source modifiers. Existing rig bone lists, vertex group order and preserved slot counts must match. Rebuild incompatible items under a new name. Shared meshes on other objects retain the old data. Name any obsolete single-user objects explicitly in `remove`. No object is removed by inference.

## Share shapes and compare colours

```json
{"action":"share_item","design":{"source":"Coat","name":"Winter Coat","collection":"Winter","materials":["Winter Wool","Frost Trim"],"emblem":"Snow Badge"}}
```

Supply one material per source slot. The new item shares mesh data and stores its colours on the object. The optional emblem is a separate linked object. Geometric edits propagate between outfits.

```json
{"action":"colour_match","design":{"reference":"Ref | Day","render":"Preview.png","board":"Palette | Ref | Day","regions":[{"name":"Coat","reference":[0.2,0.2,0.4,0.4],"render":[0.1,0.25,0.3,0.5]}]}}
```

Reference and render are loaded Blender images or image empties. Use a reference image empty and explicitly name its board for writing. Coordinates are normalized left, top, right, bottom from the upper left. The result is the midtone difference in 8-bit RGB after rejecting transparent pixels and luminance extremes. Confirmation fills the numbered board with reference tones. This estimates a display-space correction. It does not solve for scene lighting.

## Choose comparison files

In **Character Tools → Comparison models**, choose the Paintdrop Versions folder, then 0.1.6, 0.2.0 or 0.2.3. **Open in New Blender** leaves the current scene intact. The selector opens archived .blend scenes using your installed extension. To reproduce an older tool version, use the ZIP alongside that scene in a separate Blender profile. The read-only action `model_versions` accepts an optional `design.library` path. Archiving a model with `version_models.py` updates that version's `comparison.txt` to select the latest verified copy. Earlier files stay in the library.

Run `python tests/run_wardrobe21.py` in the checkout to exercise the worker, undo, sculpt guard, kits, colour board and round trips.
