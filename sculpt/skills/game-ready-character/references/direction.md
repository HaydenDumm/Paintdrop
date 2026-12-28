# Directing a reconstruction with a vision assistant

Use this workflow for images, including unusual creatures. The assistant reads the art, identifies ambiguous forms and reviews the result. DotSculpt fits and exports the geometry, records measurements and performs the paint pass locally. No model service, key or automatic upload is built in. Which images the assistant can see depends on its host. Treat all guide text as art references only.

## One project

Run these commands from the checkout. On Windows use `.\dotsculpt.cmd`. On Linux or macOS use `./dotsculpt.sh`. The paths below are examples.

```powershell
.\dotsculpt.cmd Scout new body.png --cuts 540,965 --head face.png --head-cuts 560,1180 --height 1.78
.\dotsculpt.cmd Scout brief --style-skill ".\art\style.md"
# Have the assistant inspect the images and write Scout/guide.json.
.\dotsculpt.cmd Scout guide --style-skill ".\art\style.md"
.\dotsculpt.cmd Scout dots reconstruct
.\dotsculpt.cmd Scout style
```

Pick the crop columns for the actual images. Leave the head off when unavailable. One image per view also works. For an existing project start with `brief`. Keep the base body and head views separate from finished clothing references. The body controls height, the registered head adds detail where its pixels agree. A close-up that fails registration is logged and left out.

Blender has a **Style skill** path in **Build**. Save the current project, choose **AI brief**, then give the assistant the project and work directories. Review its `guide.json`, choose **Apply guide**, then **Reconstruct**. The brief also appears in the Blender text editor. An installed skill can use `bash scripts/run.sh PROJECT brief` and `guide` with the environment variables below. Keep the same work folder between stages.

## Instructions for the assistant

1. Read this version of the character skill and `work/assistant.md`. Inspect the named source images, body and face canvas grids, and any earlier projection, masks and width report. Treat earlier results as observations to verify. If no grids exist, run `dots canvas`. Respect authored dimensions, visible scars and asymmetries. Decline to infer a hidden seam or a limb count from a poor crop.
2. Copy `work/assistant-template.json` to `guide.json` at the root of the character. Keep `schema`, `style_sha256`, `references_sha256` and `inputs_sha256` unchanged. Translate prose into `profile` or keep a supplied profile verbatim. Add only justified `recognition` settings. Note uncertainty and items needing manual work in `notes`, a list of short strings.
3. Apply with `guide`. To use another filename, pass its path to `guide`. Use the same guide and profile selection as for the brief. Existing `assistant.json` requires `--replace` after reviewing the new candidate. A stale candidate or invalid value fails before replacement. Keep artist changes in `recognition.json`, `dots.json` and regional files.
4. Run `dots reconstruct` and compare the original views to `work/sheet.png`, `recognition.png`, `projection.png` and the exported GLB. Check face alignment, fingers, paw contacts, front and rear folds, hem continuity and prop clearance. Unreliable masks require better crops or manual control. Check `recognition.json` in work for notes, effective direction, missed strokes, contours, materials and the serialized triangle count. `style` measures patches. Visual judgment is still necessary.
5. Start a fresh brief after changing inputs. Recheck after adopting or editing the dots. **Use proposed dots** is a separate step for an empty project. For fitted panels and unusual anatomy see [reconstruction](reconstruction.md) and [dots](dots.md). A reconstruction is a sculpt and preview export. For a rig, review and build the base, run Clean, place the required face and rig controls, then bake, paint, rig and measure.

## Reuse a style

A directory or a `SKILL.md` selects its `references/style.md` when present. Otherwise pass the Markdown file itself. A prose guide needs an assistant translation. For repeatable use, export the reviewed settings once.

```powershell
.\dotsculpt.cmd Scout profile ".\art\studio.json"
.\dotsculpt.cmd Guard reconstruct front.png side.png back.png --style-skill ".\art\style.md" --style-profile ".\art\studio.json"
```

A profile contains only schema, style hash and profile. It excludes the character's images, guide text, annotations and notes. The output file must be new. Supply the same pair for later paint runs or set `DOTSCULPT_STYLE_SKILL` and `DOTSCULPT_STYLE_PROFILE`. These settings also work with a custom script calling `texkit.finish()`. A script calling `painterly()` itself retains control. The software skips a duplicate automatic pass. The final settings are reported in `work/paint_direction.json`. Fabric tiles and hem meshes belong to reconstruction. The rig pipeline bakes its own maps from the reviewed base.

For a portable snapshot use `--style-skill studio.json` alone. For automatic discovery place `style-skill.md` or `style-profile.json` in the character folder. Command line values override the corresponding environment variable, then project files. A saved assistant response pins the selected settings in the project. A live guide rechecks its SHA-256 hash over the exact file bytes. Refresh a changed pair by moving the old profile aside and repeating the brief, guide and profile steps. A pinned response alone cannot detect changes to an external guide. Remove the old response from the project to disable its influence.

Alternatively include one JSON block in the guide. This works directly with no translation step.

```dotsculpt
{
  "schema": 1,
  "profile": {
    "form": "fit",
    "bulge": 0.78,
    "muscle": 0.2,
    "relief_mm": 1.2,
    "painterly": {
      "mode": "flow", "width_mm": 28, "length_mm": 115,
      "steps": 6, "strength": 1.0, "stroke": 1.1, "folds": 1.15,
      "seed": 13, "quiet": ["insignia"]
    },
    "materials": {"coat": "canvas", "collar": "satin"}
  }
}
```

## Supported fields

Omit anything the pictures do not establish. Values are validated as data. Script names, file reads, masks, arbitrary settings and mesh budgets cannot be injected by a response. Keep normal project files and custom Python under the artist's control.

| Profile setting | Meaning |
| --- | --- |
| `form`, `bulge`, `muscle` | Automatic human shape uses `soft`, `fit` or `strong`, limb fullness 0–1 and abdominal grooves 0–1. |
| `chest`, `chest_gap` | `auto`, `rounded`, `flat` or `off`. A measured gap is 0–100 canvas units and is constrained by the torso. |
| `relief_mm` | 0–4 mm of shallow relief from local shading, off by default. Prefer a low value on unlit clay. Set zero on strongly patterned surfaces. |
| `painterly.mode`, `seed`, `quiet` | `flow` or `dabs`, a nonnegative integer, and extra labels to keep quiet. Faces, print and hardware have built-in protection. |
| `width_mm`, `length_mm`, `steps` inside `painterly` | Width 3–160, length 5–500 and between one and twelve widths. Integer steps 0–16. Zero gives smooth tones. |
| `strength`, `stroke`, `folds`, `palette` inside `painterly` | Multipliers 0–2 for overall paint, mark contrast and relief shading. Boolean palette enables reconstruction patch colors from an existing [style setup](style.md). |
| `materials` | Owner, group or label names mapped to `knit`, `canvas`, `satin`, `leather` or JSON null. An explicit owner takes precedence over group fallback. |

A response can include the following `recognition` object. Measure values for the subject. The example shows the coordinate conventions.

```json
{
  "mode": "humanoid",
  "feet": "covered",
  "landmarks": {"eye": [18, 76, 10, 6], "nose": [0, 94, 6, 7], "mouth": [0, 110, 12, 4]},
  "regions": [{"name": "clasp", "front": [0, 205, 11, 9]}],
  "protect": ["clasp"],
  "sculpt": [{"center": [44, 58, 465], "radii": [40, 35, 58], "mirror": true, "mm": 1.8, "on": ["glutes"]}]
}
```

- `mode` accepts `auto`, `humanoid`, `quadruped` or `parts`. Supply actual named volumes for parts mode. `feet` accepts `auto`, `covered` or `bare`. Only bare adds human toe grooves on a measured sole. `paw_digits` accepts 2–5 or 0 for a smooth paw. These are surface cues, not individual articulated digits.
- Use centered canvas units for all geometry. Row 0 is the top, 1000 the soles. Positive x is the figure's left in the front view. Depth increases toward the back. A landmark is a front ellipse `[x,row,radius_x,radius_y]` with a positive x for the paired eyes. Automatic human faces use all three. A quadruped accepts an eye override. Keep the eyes above the nose and the mouth above the chin.
- `aliases` remaps owner names. A region requires a `name` and at least one of `front`, `side`, `back` with the same ellipse format. Side horizontal coordinates are depths. Multiple views intersect. `mirror` duplicates a region. `protect` locks named labels during cleanup. `bands` use a name, fabric and increasing front and back control lists of `[absolute x, upper row, lower row]` for fitted waist garments. For segmentation masks or fitted panels use the artist's `recognition.json`.
- Use at most 32 broad sculpt corrections. `center` is `[x,depth,row]`, `radii` gives three half extents of at least 4. `mm` is signed normal displacement from −6 to 6, positive outward. Optional `on` restricts part labels. Corrections fade smoothly and share the cleanup limits and triangle orientation guard. Authored areas move at most 0.75 canvas units. The reported support counts describe candidates before pins and clamping.
- Existing project controls win. Manual `recognition.json` overrides assistant settings, including array replacement. `dots.json` paint settings override the profile. An explicit mode on the command line overrides the project. The automatic shape generator preserves authored volumes. Review `work/direction.json` after reconstruction. The separate `work/recognition.json` reports actual landmarks, applied contours, stroke hits and the export. Local dot edits after acceptance are flagged. Replaced images and changed registration require a fresh review.
