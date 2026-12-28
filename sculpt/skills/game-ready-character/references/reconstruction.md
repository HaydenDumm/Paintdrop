# DotSculpt 0.3.3 reconstruction

Use this for image input. Keep the original artwork and any artist edits intact. For an existing heavy mesh use the sculpt workflow in the skill.

## Start a new project

From the DotSculpt folder, use the launcher for the platform. The Windows launcher uses the Python bundled with Blender. Blender 5.x includes the required dependencies. The sample commands assume a Windows shell.

```powershell
.\dotsculpt.cmd Hero reconstruct front.png side.png back.png --height 1.70
.\dotsculpt.cmd HeroSheet reconstruct views.png --cuts 575,975 --height 1.524
.\dotsculpt.cmd Creature reconstruct wolf.png --cuts 330,1180 --rows 0,495 --mode quadruped --height 1.10
```

The sheet layout is front, left-facing profile, back. The two cuts are pixel columns. Optional rows are the top and exclusive bottom pixel boundaries, useful for removing a second row of head studies. Use the actual boundaries of this sheet. The height is in metres. Perspective, crossing limbs and loose equipment limit the reconstruction.

For an existing project, use `dots reconstruct`. Empty projects get proposed controls. Existing volumes remain authoritative. Use `dots reconstruct fast` to skip rendering the three review sheets, or `dots reconstruct full` for finer cells. Run without `fast` to refresh the images before approval. A full pass uses significantly more memory.

| Operation | Purpose |
|---|---|
| Reconstruct | Saves a labeled Blender mesh, vertex-colored GLB and diagnostics in `work`. Leaves the existing base untouched. |
| Use proposed dots / `dots adopt` | Imports `work/proposal.json` only when the project is empty and its inputs have stayed unchanged. Regenerate after changing annotations. |
| Build from regions / `dots reconstruct publish` | Also builds the ordinary textured base and settings drafts. This replaces the last build. Use editable controls for subsequent checks or rigging. |
| `dots clean` | Continues the established game conversion workflow after inspecting the base. A quadruped needs a suitable skeleton and skin weights. |

Open `work/reconstruction.blend` for the editable mesh. It has a vertex group per label, `part_id` and `part_confidence` point attributes and the `Parts` and `Reference` colors. The GLB carries projected colors. The NPZ preserves the triangulated surface, IDs and the surface before the final fairing pass, in metres. The GLB is a sculpt interchange export. It carries no game rig. Recovered quads follow the voxel grid and should be inspected for deformation before animation.

## Review and guide recognition

1. Inspect the actual views at full size. Check pose, center, scale, hair covering skin, hidden feet, merging limbs and shadows. Compare `work/projection.png` to the pictures. Use `dots canvas` and `dots zoom` to inspect coordinates when placing controls. A grey-on-grey sheet uses adaptive masking during reconstruction. Give an explicit view tolerance to keep segmentation consistent across all commands.
2. Inspect `work/recognition.png` against `work/recognition.json` and `work/reconstruction.png`. Inspect eyes, shoulders, fingers, hip folds, ankles and toe boxes in at least two views. On creatures check the muzzle, ears, leg joins, paws and tail root. Mention ambiguous or occluded regions. Report support as an estimate, never a measured accuracy.
3. As a vision assistant, identify missing parts from the pictures and annotate them in the **project root** file `recognition.json`. Keep artist labels. Give unusual appendages their own names. If the mesh is missing a horn entirely, add a tube, plate or other volume in the dots first. A semantic region can only identify existing vertices. Reconstruct, compare again and adjust the controls that caused the error.
4. Inspect movement and open edges in the report. Separate hair or clothes can be intentional islands. Resolve accidental islands before reducing the model. Match a supplied target height. Preserve sheet poses and proportions. Confirm fingers and toes individually and validate the shoulder, hip and eyelid loops in motion before calling a character ready to rig.

### Example guidance

```json
{
  "mode": "parts",
  "aliases": {"outer_membrane": "wing"},
  "regions": [
    {"name": "horn", "front": [72, 60, 23, 54], "side": [16, 60, 35, 54], "mirror": true},
    {"name": "crest", "front": [0, 292, 24, 32]}
  ],
  "protect": ["horn", "wing"]
}
```

These are example coordinates. All measurements use the canvas, with 0 at the crown, 1000 at the ground and horizontal zero at the registered view center. Arrays give horizontal center, row, horizontal radius and vertical radius. Both front and registered back use positive X on the character's left. Side depth increases toward the back. A single view selects facing surface vertices near the visible layer. Multiple views select the intersection of the ellipses in space. The last matching region wins. Protection freezes that region during the final semantic pass. It does not cancel the initial outline fit. Set `fit: false` on a locked source part if needed.

- `auto` selects a standing quadruped when the side mask is wider than 1.15 times its height. Verify the guess, especially with wings and long props.
- `humanoid` uses standing silhouettes and a small learned prior. For authored models use the standard owner names `head`, `torso`, `arm`, `leg` and `foot` where appropriate.
- `quadruped` estimates a left-facing canine-like body from front and side. It assumes a standing pose with separate front and rear paws.
- `parts` uses authored volumes and labels for arbitrary anatomy. Place control points for the trunk and each visible appendage. Use this for a flying bat or other shape that does not fit the two standing templates.

### Optional segmentation input

A vision tool or artist can supply registered RGB PNG labels. Use the same image dimensions and orientation as each source before any crop or flip. Keep the same palette in all views. Exact colors are matched. Transparent or unmapped pixels abstain.

```json
{
  "masks": {"front": "front.labels.png", "side": "side.labels.png"},
  "palette": {"ff0000": "antenna", "00ff80": "fin"},
  "protect": ["antenna"]
}
```

Visibility-weighted mask evidence and a local neighbor vote refine the volume labels. Owner aliases then override masks, and explicit regions override aliases. DotSculpt runs locally. No external vision model or inference service is downloaded or contacted. The bundled kernel classifier uses limb distributions and normalized facial and pelvic measurements fitted to one rigged reference. Anthropomorphic guesses can fail on stylized subjects. The model has no general purpose visual understanding.

## Garment quality

Inspect each garment before accepting a reconstruction. The script assigns knit, canvas, satin and leather to recognized garment names and uses the source colors. Each fabric has its own physical repeat, tangent-space normal map and roughness. Closed material transitions get rolled binding with a stitched texture. An authored hem band can carry two rows of topstitching. Review `materials` in the generated report. A count of zero means that no usable closed seam was found. Add a trim layer or correct the coverage where needed.

For a jacket, give its panels, sleeves, cuffs and lower band separate names. Add a `layer` named `hem band` with `rows` for a horizontal border. Use the actual fabric from the art. For close-fitting clothing on a merged body, inspect front and back and add a fitted band to `recognition.json`. Do not apply fabric to underlying skin. Here is an illustrative shape.

```json
{
  "materials": {"jacket":"canvas", "scarf":"satin", "belt":"leather", "buckle":null},
  "bands": [{
    "name":"briefs", "fabric":"knit",
    "front":[[0,409,590],[5,409,565],[9,408,520],[20,406,461],[40,400,436],[62,390,425],[82,381,420],[106,383,419]],
    "back":[[0,406,590],[5,409,565],[9,406,537],[20,405,488],[40,399,462],[62,390,435],[82,381,421],[106,383,419]]
  }]
}
```

Each row holds absolute horizontal position, upper edge and lower edge in canvas units. Trace both sides of the garment through the fork, giving one waist opening and two leg openings. The optional `on` list restricts the affected anatomical labels. The default covers torso, pelvis, glutes and thighs. For asymmetrical garments use named control volumes or a registered mask instead. Set `fabric` to false at the root to disable material generation.

Use Material Preview or a Cycles close-up. Check for floating cords, grain scale changes at projection axes and openings concealed by other parts. The maps are packed in the reconstruction Blend and GLB. The legacy base and reduced character pipeline uses its existing separate texture bake. Keep the reconstruction as the material reference and transfer or rebake the fabric and seams if changing topology. Loose panels, fitted bands and separate trim require deformation checks before rigging.

## Shape and cloth in 0.3.3

For separate turnarounds use `dotsculpt Hero reconstruct body.png --cuts 520,990 --head head.png --head-cuts 555,1100 --height 1.7`. Set the two boundaries independently. The head needs aligned front, left-facing profile and back views in the same order as the body. The registration is an estimate. Inspect the eyes, jaw, cranial height and ears in the resulting clay.

An example of project guidance for a fitted vest over the automatic body follows. Adjust the row range to the actual reference. The blue color and seam path are optional.

```json
{
  "form": "fit", "bulge": 0.8, "chest": "auto", "muscle": 0,
  "painterly": {"strength": 1, "quiet": ["emblem"]},
  "fitted": [{
    "name": "training shirt", "on": ["torso", "chest"], "rows": [190,425],
    "fabric": "knit", "color": "#5D8DAB", "thick": 1.2, "gap": 1.4, "hem": 1.4,
    "taut": 0.88, "seams": [[[-54,225],[-37,260],[0,270],[37,260],[54,225]]]
  }]
}
```

- For automatic limbs choose `soft`, `fit` or `strong`. Bulge runs from 0 to 1. Inspect the silhouette before increasing it. The optional muscle adjustment runs from 0 to 1 and moves the surface by up to a millimetre.
- Chest controls accept `auto`, `flat`, `rounded` or `off` and an optional `chest_gap` in canvas units. Ambiguous clothes can obscure the difference between the chest and upper arms. Inspect the shoulders, neckline and front profile together.
- For an existing hand-authored project, place the garment in the parts list as a `fitted` part with its own group. The automatic proposal reads the `fitted` list only for an empty character. See [dots](dots.md).
- [Painterly surfaces](style.md) are on by default. Set `painterly.strength` to 0 to disable the pass. Run `dotsculpt Hero style` to refresh the patch comparison. This checks contrasts and brush direction. A pass does not establish that the design looks right.

## Inspect before and after reduction

Use `dots widths reconstruction` on the sculpt, `dots widths base` on the built character and `sheet` after rigging. The red and blue silhouettes on `work/sheet.png` share a scale. Inspect `work/widths.json` for individual crossings, joint sections, gaps and seat recess. A mask that varies by more than 5% when the threshold changes, or a bottom silhouette wider than five times a nearby section, can suppress the width verdict. Fix crops, tolerance or alpha before correcting the geometry. A second leg or a weapon can hide a valid contour.

The sheet counts the inspected surface, which can be the dense sculpt. The delivered reconstruction uses a separate reduction step after saving editable geometry. `work/export_budget.json` counts triangles in the written GLB, including binding. Defaults in `dots.json` are `preferred` 100000, `target` 120000 and `budget` 150000. A lower budget also lowers the effective target. Avoid setting a very low target for detailed hands or thin clothes. Existing meshes below target stay at their original resolution. The rig uses `PREFERRED`, `TRIS` and `BUDGET` in `character.py`, includes props and mouth, and stops above 150000 or a stricter budget. Reserve space for props by lowering `TRIS` before prep.

After building the labelled base run `dots sizes`. Use `clips rest` for static contacts and `clips` for all seven poses of a finished humanoid rig. Inspect `work/clips.png` and the full `work/clips.json` for intended contacts, false positives and moving parts. Review the mesh and deformation manually, especially fingers, occluded folds and the join between the legs. A shape check cannot certify a character for animation.
