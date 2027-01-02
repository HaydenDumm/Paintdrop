# Hair Studio 0.2.9

## Start from the character

Inspect the approved front, sides and back in the Blender scene. Identify the part, the outline, the large turns in the fringe, which ears show and where the hair touches the nape. Follow the project's painterly style guide when present. Preserve asymmetry and the character's actual palette.

Open **N > Paintdrop > Hair Studio Live** in Object Mode. Select the head mesh and check the Head field. Select the registered front, side and back empties under **Choose image empties**. Portrait Studio's fitted marks also work. Keep registration consistent with the head pose.

1. **New crown** creates a starting shape on a head with no existing Hair Studio guides. The guides sweep from a shared part on the skull. Nine shallow lining sheets cover the crown and nape between them. Each visible guide is independent for styling. This tool leaves any unrelated hair meshes in the scene alone, so check for old hair before creating a crown.
2. For an existing style, save a named guide version first. Use **Layer guides** on a small selection. With no guides selected it works on all loose guides for that head. Braids, frozen guides and lining stay intact. Shape a large guide with Style or Comb. Each tip is connected to the guide's quad surface and follows it through motion. Use the **Layered mass** preset when placing just one extra lock by hand.
3. Inspect the side and three-quarter views in perspective. Use **Check hair** and the issue buttons to find scalp gaps, ear cuts and self-intersecting guides. Try a smaller sweep on a folded tip. Move the whole sheet when the bend starts above the split. Use **Cover scalp** only after checking the actual gap.
4. **Paint from picture** follows the aligned image, including the broad changes in tone from root to tip. **Paint palette** is an explicit three-swatch alternative. Newly painted guides use **Brush silk** with broken highlights across the head and a grazing colour shift. The material has **Shine** and **Iridescence** controls. Existing materials remain on unpainted objects. Save a project copy before repainting. Saved guide versions do not store old atlas pixels.
5. Review the actual painted result in material preview or a render. Check a backlight and diffuse light. The line of shine should connect neighbouring masses. Use **Export game hair** and check the resulting asset in the target engine. UV paint, softened relief and masks travel in the export. The view-dependent Blender highlights need the game's lighting.

## MCP

These are steps of the existing portrait action. Use real object names. Each change produces a numerical preview. Check the reported numbers and any skipped guides. Apply approved changes with the job ID and confirmed flag, then inspect the actual geometry. Keep the existing [Hair Studio controls](hair27.md) for brush strokes, guide versions, fit depth and export.

```json
{"action":"portrait","design":{"head":"Head | Hero","detail":true,"steps":[{"op":"hair_crown","pictures":["Front","Side","Back"],"count":15,"part":-0.12,"volume":0.38,"fall":1.0,"forks":1},{"op":"hair_check","pictures":["Front","Side","Back"]}]}}
```

```json
{"action":"portrait","design":{"head":"Head | Hero","steps":[{"op":"hair_save","name":"Before layering"},{"op":"hair_layers","locks":[2,4,5],"forks":2,"split":0.57,"sweep":-0.58,"flatten":0.55,"tuck":0.6,"pictures":["Front","Side"]},{"op":"hair_check","pictures":["Front","Side"]}]}}
```

```json
{"action":"portrait","design":{"head":"Head | Hero","steps":[{"op":"hair_paint","palette":["#281941","#674589","#d9adf9"],"shine":0.62,"iridescence":0.42}]}}
```

| Setting | Meaning |
| --- | --- |
| `count`, `part`, `fall`, `volume` | New crowns use 10–32 visible guides. The part lies between −0.38 and 0.38 head radii. Fall is 0.2–3 head radii. Volume is 0–1. |
| `forks` | 0, 1 or 2 tapered child tips. Each guide stays a single closed surface. Braids and guides reduced below 8 sides or 9 rows use simple tips. |
| `split`, `sweep` | For existing guides the split starts 0.35–0.76 of the way down the guide. Sweep from −1 to 1 controls the side and spread. The inspector also exposes these values. |
| `flatten`, `tuck` | 0–1. Flatten reduces excessive depth and clumping. Tuck follows detected upper ear rims. A missing ear is left alone. |
| `fit` | 0–1. Zero skips drawing registration. Otherwise the outer guides probe the outlines of the registered views. The result needs a gain in total overlap with no drop on any supplied view. `before` and `after` are percentages of intersection over union of the masks. |
| `pictures`, `hair`, `avoid` | Names of aligned drawings with optional hair and excluded colour swatches. Use a plain background and supply swatches if the mask picks up ornaments. Without a reference, shape is a procedural draft and no likeness score is returned. |
| `shine`, `iridescence` | 0–1 when painting the whole head. Painting part of an existing atlas preserves its head-wide controls. Use `pictures` for sampling or `palette` for three hex colours in shadow, body, highlight order. |

## Limits

A crown starts as swept hair on a humanoid head. A silhouette alone leaves the internal flow and hidden layers ambiguous. Use manual guides for precise fringes, unusual anatomy, braids, curls and accessories. Coverage for generated crowns samples the upper skull and back. Manually placed hairstyles use the area between their roots. Neither percentage proves likeness. Self-intersection checks test nonadjacent triangles within a guide. They allow overlap between separate sheets. Inspect motion as well as rest geometry. A small game budget may simplify the tips. Check the reported surface error and the exported silhouette before use.
