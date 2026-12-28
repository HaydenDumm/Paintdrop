# Painterly surfaces

Every reconstruction and every revision needs a paint review. First read the shape in clay. Then look at the paint flat and in the light that the character will actually play in.

## Applying the pass

`dots reconstruct` paints the reconstructed mesh by default. Save these optional settings in the character's `recognition.json` to adjust it.

```json
{
  "painterly": {
    "strength": 1.0,
    "quiet": ["badge", "embroidery"],
    "mode": "flow",
    "seed": 13,
    "palette": false
  },
  "auto_fabric": true
}
```

- `strength` accepts 0 to 2. Zero bypasses the new paint, edge cleanup and inferred garments. The old projection and any explicitly requested material bands remain active.
- `quiet` lists exact labels or part names. Faces, eyes, brows, prints and metals with recognizable names already stay quiet. Add custom names for markings and plated surfaces. An unlabelled image cannot reliably distinguish these from fabric.
- `flow` filters marks along the surface. `dabs` lays down two sizes of individual, tilted brush marks with tapered ends and ranked overlaps. They measure roughly 72 by 21 and 40 by 10 mm. The same model and seed give the same marks.
- `palette` enables calibration with paired patches from the project's `style.json`. For each matching part label the pass samples its dark and light bands and averages colors between the 40th and 90th brightness percentiles. It corrects the current middle color toward the reference in linear light, clamped to a factor of 0.35 to 1.6 per channel. Render again after changing the palette.
- `auto_fabric` looks for a short-sleeved shirt and tights only on an automatically traced humanoid with clear front and back evidence. The collar, cuffs and waist must agree across views, with matching colors on both arms and both legs. A successful fit supplies knit surfaces and rolled bindings. This inference places material on the existing body. Use a fitted garment for a shell with its own thickness. Overrides, masks, regions and explicit garments take precedence. Use `"fabric": false` to skip all fabric materials.
- A `PAINTERLY` object in `dots.json` also supplies defaults for reconstruction. A project-level `recognition.json` setting wins. The `PAINTERLY` dictionary in `character.py` controls explicit `painterly()` calls in a paint script.

## Reading the result

Run `dotsculpt <folder> style`. With no hand-authored `style.json`, this renders the available views at a common figure height under fixed studio lighting. It proposes up to eight nearly single-label patches inside the reference mask and displays the reference above the reconstruction. Reports and images land in the work folder.

| File | Use |
|---|---|
| `style.png` | Paired patches in the order reported by the stage |
| `style.json` | Per-patch measurements and verdicts |
| `render_front.png`, `render_side.png`, `render_back.png` | Registered orthographic views available on the sheet |
| `style_auto.json` | Suggested boxes for editing |
| `style_reference.png`, `style_render.png` | The aligned images used by those boxes |

The renderer evaluates the mesh with its vertex paint. Separate bindings, normal maps, material roughness and game post effects require a Blender or game inspection. `style auto` regenerates box suggestions even if a manual file exists. `style original` uses the color just before the brush pass on the same reconstruction. The original already contains protection against projection leaks. Use a separate build at strength zero to compare with legacy projection.

For a game capture, start from `templates/style.json` or copy the generated `style_auto.json` to the character folder as `style.json`. Image paths are relative to the character folder. Give each material a box on each picture in top-left pixel coordinates `[x0, y0, x1, y1]`. Keep boxes roughly 40 to 150 pixels across and within one surface. Set `tall` to the height of the figure in pixels. After a shape change, check for boxes that slipped onto the background or another garment.

```text
dotsculpt <folder> style
dotsculpt <folder> style auto
dotsculpt <folder> style original
dotsculpt <folder> style one front.png 1000 sleeve=180,260,225,330
dotsculpt <folder> style texture paint.png 4000
```

For a texture, `tall` is the height in texels that the whole character would occupy at that density. Material checks compare Lab lightness and color. Direction checks operate on the texture itself. An image of a lit model may hide a noise pattern.

## Eleven visual checks

1. At 150 pixels tall, each garment should still show large light and dark shapes and a few readable folds.
2. Look for a useful range between light and dark fifths of each patch. In earlier hand-painted studies cloth often spanned 15 to 30 lightness units, skin 10 to 25. Treat the actual reference as the target.
3. Give the shade its own hue. Move warm leather toward plum and skin toward rose. Check pale cloth for an unwanted color cast.
4. Let strokes flow along limbs, hair and straps and down loose cloth. Work in rest space so the direction continues across UV seams.
5. Combine smooth changes with a small number of soft steps. Reduce the steps if a rounded surface looks posterized.
6. Align folds with the relief. A dark valley and a broad lit crest should follow the actual fold. Reduce very fine relief on paper and thin cloth.
7. Give seams a dark groove and a lighter lip. Break the highlight where the edge is worn.
8. Give a traced hair lock a dark gap along both sides, a wandering band of light across the middle and a narrow rim near the tip. Use strands sparingly.
9. Leave quiet areas quiet. Keep wear local to elbows, corners, cuffs and other contact areas.
10. Preserve the engine's ability to light the model from different directions. Limit permanent shading to form, folds and contact.
11. Judge both the flat texture and the character under gameplay lighting. Measure near a few surfaces in the final scene when lighting changes.

## Painting an authored model

1. Sample the dark, middle and light bands of each material from the sheet.
2. Check borders on flat colors. Use `crisp` and `despeckle` where skin bleeds through cloth.
3. Find the wide folds in curvature and contact shade before adding detail.
4. Use `painterly(mask, along=tangents, quiet=prints)` from `scripts/texkit.py`. The direction may be one vector or one per texel. Explicit normals are in object space. When absent, normals come from the baked position map.
5. Match seams to geometry. Look closely at the highlighted lip and make sure tiny stitches survive.
6. For hair use `material='hair', lock=(u,v)` with root-to-tip coordinates 0 to 1 and cross-lock coordinates -1 to 1. Reconstructed strips derive these from the mesh rows.
7. For skin use `material='skin', blush=joint_mask`. Skin receives weak marks without tone steps. Preserve the face and eye drawing.
8. Render and review the patches in the game. Adjust weak materials and measure them again.

## Interpreting warnings

| Verdict | Evidence and first correction |
|---|---|
| TOO FLAT | Lightness span under half the reference. Check the sculpted fold and widen the ramp. |
| weak | Span below 70% of the reference. Review it by eye. |
| GREY SHADE | The dark fifth lost much of its color. Adjust the shadow hue and check the light. |
| CELLS, CRACKS OR GRAIN | More than 42% of marked texture windows lack direction, with at least eight marked windows. Replace regular patterns with broader strokes. |
| TOO NOISY | Small details overpower broad forms. Reduce fine marks or normal strength. |
| FOREIGN SHADE | A strong hue shift suggests the light is tinting a pale surface. |

The first, third and fourth verdicts give a failing exit code. Other warnings call for inspection. Very small or nearly featureless patches can carry too little evidence. A middle-tone ratio outside 0.75 to 1.35 is worth checking for lost exposure. These thresholds are screening aids developed from a few characters. A painted pattern, small ruffles or an incorrect box can mislead them.
