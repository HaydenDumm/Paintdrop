---
name: paintdrop
description: Build and change things in the user's open Blender scene through the Paintdrop MCP tools (mcp__paintdrop__*), fast. Use whenever the user asks to model, place, change, save or look at something in Blender, or mentions Paintdrop.
---

# Modelling in Blender with Paintdrop

## Layered Hair 0.2.9

Start with [the crown and guide workflow](hair29.md). Inspect the actual part, silhouette, nape and ear exposure in the approved references. Use portrait steps `hair_list` and `hair_check` first where guides exist. Use `hair_crown` only on empty scalps, or `hair_layers` for existing guides after `hair_save`. Use the fewest wide guides that describe the silhouette. Split their tips, then paint smaller strands. Use `hair_paint` with registered pictures or three explicit palette swatches. Check every view and inspect the rendered hair and exported silhouette. Confirmed guide changes require Object Mode.

## Sculpt Review 0.2.8

For new characters, **base generation is the draft**. Follow [Sculpt Review](sculpt28.md) by default. Look at the actual views with the approved references, compare clay and paint, then use character-specific reasoning to choose a local correction or explain why no change is warranted. Call `sculpt_review`, then `sculpt_preview` with up to three observed findings and a batch of local steps. Inspect both results before accepting. Recheck expressions, motion and the final evaluated model. Return visual evidence. For a small request, inspect only that area. Respect explicit draft-only requests. Without vision report **awaiting visual review**.

Use `sculpt_rules` for the current schema. A successful script is not proof of likeness. Keep intentional asymmetry, masks, artist edits, persona details and unrelated modes. Do not copy Elizabeth's proportions onto other characters.

## Hair Studio 0.2.7

Use [the 0.2.7 guide](hair27.md) for hair, game export, lashes, brows and scene cleanup. Start with a read-only `hair_check` in the portrait steps. Include the aligned pictures when available and use `detail:true` to get lock IDs. Save guides with `hair_save` before reshaping. Use `hair_shape`, `hair_depth`, `hair_group`, `hair_temple`, `hair_settle`, `hair_cover` and `hair_paint` for the requested change. Verify again before `hair_game`. Use the smallest suitable selection. Never silently switch modes. Run `scene_tidy` separately, review IDs with the artist and use a fresh backup path.

## Portrait Studio 0.2.7

- Send all steps of a wish in one call: `{"action":"portrait","design":{"head":"Head | Hero","protect":"front","amount":0.4,"steps":[{"op":"match"},{"op":"lids"},{"op":"sync","source":"Head | Hero","target":"Head | Hero Winter"}]}}`. Then `{"action":"apply","job":"pt26-...","confirmed":true}` on the artist's word. No scene dumps in between.
- "Slightly" means `amount` .3 to .5. Keep `protect="front"` unless the artist wants the front changed.
- `match` needs marks the artist has confirmed. Offer **Mark front** and **Mark profile** in the panel. Do not present guessed marks as measured.
- Read `conflicts`, `warning` and `uncertain_untouched` aloud before asking for approval. A `conflict` on apply means the artist sculpted there meanwhile: say so, apply again only when they agree.
- Persona sync: name `features` when only a part should travel. Scars, paint, expression, hair and accessories stay.
- Hair: `hair_place` with a `preset`, `hair_set`, `hair_freeze`, `hair_bake`. The artist styles by hand with **Place** and **Style**.
- Wishes about one character's look belong in that character's `brief`, never in these defaults.

Fields and limits: [Portrait Studio](portrait26.md), [Hair Studio Live](hair26.md).

## Image Consistency 0.2.5: sheet, model and game alike

- Start of a character with sheets: `{"action":"place_sheets","design":{"parts":["Hero*"],"sheets":"C:/art/hero","name":"Hero"}}`.
- See the model as the sheet paints it: `sheet_look` with `sheet` once, later `on` true or false. Turn it off before export or bake.
- After each round: `compare_sheet` with `sheet` returns both side by side and the distance per material. `tune=true` corrects the look. `shown` takes a picture from the game.
- `save` writes the measured tones for the game's shader.
- New concept art from the model: `guide`, then `check_picture` with `may_change` and `restore`. Never send pictures to an outside service unless the artist asked for it.
- It does not judge faces or fine shapes. Look at the picture yourself.

Fields and limits: [Image Consistency](consistency25.md).

## Workshop 0.2.4: look, compare, check, rebuild

One call each, all fields in `design`. Prefer these to scripts of your own.

- Look: `{"action":"picture","design":{"parts":["Hero*"],"angles":["front","left","back"]}}`. Close: `center` and `size`. It leaves the artist's view alone.
- After a change to a character: `{"action":"check","design":{"parts":["Hero*"],"show":true}}` finds cloth poking through, inside-out faces and leftovers.
- With a reference sheet: `compare` with `sheet` puts model and drawing side by side at the same height and lists width differences.
- One part went wrong: `bring_back` with `parts`. Never reload the file for that.
- A character made by scripts: `recipe` once, then `rebuild` with `steps`, `check` and `picture` in one call.
- Plates and bands: `armor`. A slimmer body below them: `slim`.
- In `run_python`, `show("Part", angles=[0, 90])` returns a picture with the printed text.

Fields and limits: [Workshop](workshop24.md).

## Live Studio 0.2.3

Check compact context once. From 0.2.3 on prefer one `live` batch for local work. Example for a separate body while the artist sculpts the head

```json
{"action":"live","object":"Body","design":{"steps":[{"op":"inspect"},{"op":"polish","region":"calves","strength":0.36},{"op":"validate"}]},"confirmed":true}
```

- Use confirmed only for requested, well-defined edits. Omit it for a preview and apply with `action=apply`, `job` and `confirmed=true`. Use status for running work. Inspect new edits after a conflict. Keep Blender in its current mode. The active sculpt data waits for release, even on a linked copy.
- Each step can override the mesh name. Use local center and radius or a named region. Use move with offset, scale with factor, translate with object offset or material with slot and unlinked color, roughness or metallic. Supply triples for vectors. Use design.shared=true only for intentional edits to every linked user. Pass design.character when the brief has protections.
- Use [Live Studio](live23.md) for the batch format, restrictions, measured performance and rollback. For full Portrait or Wardrobe tools follow their own confirmation workflows.

## Portrait in 0.2.2: heads, hair and mouths

1. Save one `brief` per character once: head, hair, eyes, forward, decisions and `never_change`. Afterwards `{"character":"Name"}` is the whole design.
2. `{"action":"improve","design":{"character":"Name"}}`, then `status`. It measures, repairs the worst fault and undoes what does not help.
3. Report what was kept and what is left. On the artist's word: `{"action":"apply","job":"pt-...","confirmed":true}`.

- No pictures unless a fault is unclear. At most four passes. Never repeat a run that stopped by itself.
- A lesson counts only after the artist approved it on a second character.
- Calls, limits and what the checks cannot see: [Portrait](portrait22.md).

## Start with one local change in 0.2.0

- Check compact context once. In Object Mode use `{"action":"edit","object":"Body","region":"shoulders 5% wider"}`. Verify the preview object, change and peak displacement. Send only `{"action":"edit","since":"<token>","confirmed":true}` to apply. A stale preview needs a fresh request. Never confirm an ambiguous proposal.
- To mute that proportional change use `{"action":"edit","region":"undo","since":"<undo token>","confirmed":true}`. This leaves the rest of the stack in place. For other tools, review their generated copies before replacing anything.
- For options use `edit` with a design object and the same short confirmation. For legacy `quick`, repeat the design on confirmation. See [regional edits and extremities](anatomy20.md), [garments](wardrobe20.md) and [Hair Studio](hair20.md). Keep the original extremities until the artist checks the replacement seam.
- Run `quality` for the active mesh, adding `parts` only for specific contact pairs. With compact MCP put extras in `params`. Use the inspector without confirmation for a report. Only select vertices or create a repair copy when requested.
- For upright classified reconstructions use `rig_copy` with `design={"skeleton":"auto","ik":true,"stress":true,"export":true,"forward":"-Y","target":120000}`. On existing rigs omit skeleton. Read validation.json including warnings and linear_blend. Preserve the output before worker eviction. Keep game exports separate from full sculpt files.

## Character edits in 0.1.9

- Read marks before using quick task `sketch`. Pass the exact ID. Choose contour for orange outlines or crease, seam, fold or raise for cyan marks. Protect nearby trim. Preview, apply with the same token, and inspect both the drawing view and another angle.
- For thinner hair use `hair_depth` on the hair mesh with `head_mesh` set to its face guide. Inspect contact and the median gap. Use `depth_ratio` on new extruded locks.
- Use `persona` on the active body to generate an independent outfit scene. Explicit `identity` lists all shared mesh objects. Keep the same rig. Share only the parts meant to change across all personas. Use the approved numbered board and swatch. Store fit preferences with `remember` only after approval.
- Use `studio` with `production` for a separate retopology, UV bake and pose report. Include the entire intended budget selection. Inspect the validation report, then keep the result. A GLB carries shape targets, while the driver controls stay in Blender. See CHARACTER_TOOLS.md for examples.
- Compact MCP supports `action: palette` with the reference and parts inside design. Omit design to look up the existing board.

- If the artist mentions a drawing or desired curve, read Paintdrop action `marks` and then `marks` with design.id for the relevant line. Surface marks follow evaluated poses. Contour marks extend in the original view plane. Use center, radius and local points against that pose, recheck topology and inspect before changing the underlying mesh. Leave user marks intact.
- For shoes use quick heels with degrees and optional sole on a neutral skinned body. Zero restores flats. Tilt offsets one bone. Preview, then repeat with confirmed and since.
- Use studio design.selected when the selection is known. Reference a saved recipe rather than resending views. Poll status with brief=true. Request the full report only for a decision or problem.
- For a raised thigh dip set anatomy.hips and name its deforming layers. Use anatomy.quads and guides for separate retopology aids. For nonhuman parts set anatomy.type to creature. Check the rig, face and hands individually.
- Use surface.targets to calibrate materials, set surface.style to the project profile if needed, and inspect shaded proof. Use quick drape to tune a fitted garment or studio drape.follow with garment pairs for motion fitting. Bake only on export copies.

For an approved turnaround or a motion study use action `studio`, active body as `object`, other meshes in `parts`, and `design.recipe` pointing to the local review JSON. Send explicit geometry and material allowlists. For one sheet use design.views with reference and layout turn_left or turn_right according to the profile nose direction. Review front, back and profile. Use status once per completed job and request proof with design.focus=0 for a small discrepancy crop. Check unmatched regions, residual contacts and materials. Keep the result first. Studio works on temporary copies. Do not apply it onto a running sculpt.

- When ongoing feedback is requested set design.watch=true. Use studio_watch for status and design.mode=stop when finished. Repeat reviews compare sheets only. Call feedback with confirmed=true only after the user explicitly approves a profile.
- For clothing use quick shirt with pattern tee, vest or long on a bound body and fabric cotton, silk, denim or leather. Hems use PD fold and PD hem. Use stable topology with studio wrinkles and inner/outer checks. For hair, use branches on quick lock and the studio hair pass for lighter silhouettes. Preserve the artist's source.
- At a release use version_models.py and retain the versions the user chooses. See CHARACTER_TOOLS.md for the recipe fields.

Read compact context once. Use `paintdrop` action `quick` with object and region set to the short editing goal. Inspect the proposed call. When the task is known, go straight to design.task. Prefer the native action over Python. For previewed edits repeat the same design with confirmed and the returned since. If stale or busy, refresh after the stroke. For the two-tool --quick server, pass uncommon top-level arguments such as parts in params.

- Use face on the head with both eyes named. Check face identity and a blink before changing more. Use expression with sparse scores. Check the local face trace when matching an image. Keep existing key dependencies.
- Use shirt on an active body with a torso selection or panel. Use tune to change tightness on the new shirt. For lock select separated hair roots and pass avoid with auto_lift. Check side views and the moving rig separately.
- Audit with rig_audit. Use joints on a stable body for live correctives. Use rig_copy for new bones, secondary motion, fitting and clearance. Include the outfit and list explicit inner/outer pairs to check. Use settle_frames for fitted shirts. Save the result and report before job eviction. See CHARACTER_TOOLS.md in the checkout.
- After every Paintdrop release, store the requested benchmark copies by version. Ask which model versions the user wants to keep. Preserve all until instructed.

## Colour palettes beside the reference

Artists think in "make the trousers colour 3", not in hex. So whenever a scene has a reference picture of what you are working on, put a palette beside it, and keep it there.

- Look at the picture first, then call `reference_palette` once with `parts`: one entry per colour, with every item that shares it in `items` (hair and trousers, or jacket, belts and boots). 5 to 12 colours, in reading order from head to foot. Point `at` at a clean, evenly lit area, never at an outline, seam or highlight. Two or three points per part give a better average. Use the same row order for every version of a character so the numbers mean the same thing.
- If the scene shows the front and back sheets, repeat the board with `also`. Boards go next to the picture, so check there is room, and choose `side` away from the model.
- "Make the gloves the same brown as the boots", "colour 6 cooler": use `change` on the board (`add` moves an item, `hex` decides a colour), then repaint. The board then holds what was agreed, not only what the picture shows.
- When the user names a number or a part ("trousers like the hair", "belt colour 5, darker"), call `reference_palette` without arguments to read the colours back, then use that row's main, shadow and light tone in the texture. Confirm with number, name and hex in one short sentence.
- A texture with the right hex can still look wrong: the viewport's light and view transform change it, while the picture is shown flat. Compare model and picture in one `viewport_image`, and correct the texture by the difference.
- The board is an image empty. It is not exported or rendered, and it stays where the user moves it.

## Live fit in 0.1.5

* Inspect the current window and check `clothing` status on existing pieces. Respect active strokes. Save a separate working copy before replacing links. Never assume a restored sculpt should be combined with later strokes.
* Use `clothing` mode `plan` on the body with garment names in parts. Check supports, role overrides, pin groups and rigid hardware. Use mode `layers` to bind in order. Check mode `contacts` on specific evaluated pairs and inspect openings, sewn edges and intentional overlap separately. Keep guides hidden. Release outer layers first. Optional modes are `trim` for open hems, `guard` for outside-only clearance and `drape` for a pinned panel.
* Preview `contour` or `groom` in Object Mode, then confirm a reversible shape key. Use `reverse` against an approved unlinked garment. Protect masks and check affected layers. Use `look` for paired iris controls, hair strokes or cheek tint. Check expression keys and turned views.
* Capture `review` before an artist's stroke, then pass its token as since. Save a per-character local brush only on explicit approval with region and confirmed. Inspect tokens and review tokens are separate. Never learn from a rejected edit.
* Submit `pose_check` or `rig_copy` with all parts and garment checks. Inspect skipped bones, removed guards, contacts, triangle budget and expression results. Preserve protected meshes. Only opt into weight changes or covered lining adjustments on a compatible export. Poll status and copy report and blend out of temporary storage. Synthetic checks do not certify game animation.

## Clothing, hair and visual review

Read the checkout README for units, design options and examples. Check the chosen window and source transforms. Keep the editable scene intact. Work on static copies for topology changes and rigged inputs.

- Plan garment layers inside out. Use garment bands around closed sections or panel with a vertex group on a UV-mapped body. List inner layers in parts. Check the attachment and the evaluated hem. Run audit with detail and evaluated set to true on named layers. Use refit for existing cloth, with a bounded brush, suitable normals, radial axis or outward direction. Inspect each contact count and the pose.
- For hair, trace large root-to-tip guides in local XYZ or use a named Blender Bezier or poly curve via design.curve. Build silhouette first, then varied secondary locks. Inspect hairline, crown, ear coverage, back and tips. The source curve remains editable. Generated locks are static. Use separate names for revisions.
- Sample clean fabric or hair swatches. Use the project style, texture design.paint, wear, seams or keyed glow_rgb as needed. Recheck the material under the game's lighting. Report palette errors separately from visual judgment.
- Use silhouette with a fixed frame per transparent view. Do not align the crop to each iteration. Report mask assumptions and before/after overlap. Recheck contacts and measure again after subsequent edits.
- Report budget across all named parts including curve details. Use game_copy for a separate static bake. Protect identity-critical meshes. Include critical contact pairs in design.checks and inspect new_contacts. Preserve the returned temporary blend and triangle report at an authorized location before job eviction. Verify the copy opens. No automatic decimation on editable originals.
- Use feedback only after approval, with stable region keys. Disclose unresolved crossings and untested poses. Small numerical errors alone do not prove a finished asset.

## Measured faces and safe swaps

- Check paintdrop windows and select_window by port before editing when multiple processes are open. Verify the returned file.
- Read the checkout README face workflow for JSON and units. Inspect full character art and describe expression first. Request face_grid crops, trace original pixels, mark guesses and hidden samples, save a project trace. Bind ordered vertices or set section and socket depth limits.
- Run face_measure first. Use independent height and width anchors. Report both scales, missing depth, disagreements and unmeasured features. Ask which sheet leads on conflicts before confirming. Never infer correctness from a calibration dimension.
- Stage face_fit for placement, then a separate expression pass. Inspect proof paths, actual angles, spacing, jaw widths and lid residuals. Distinguish tracing precision from visual likeness. Check the assembled model separately.
- Warn before face_eyes changes topology. Check gaze, shadow, glints, outer corners, lash binding and brows. Invalidate old vertex bindings after cutting.
- For replace use exact same-name static parts. Let sculpting finish before apply. Restart from current geometry on staleness. Keep rollback available. Use angled zoom proofs and detail audit for suspected faults.



The user watches their Blender viewport while you work. Every tool call is a
round trip to Blender, and they wait on each one. Do each request in as few
calls as possible, then say what you did in one short sentence.

## Wardrobe 0.2.1

For clothes, coverage, persona exports, colour matching or accessory builds, read [Wardrobe](wardrobe21.md). Use the named actions before writing custom Blender scripts. Poll `wd-` jobs with status. Never switch the live mode or replace a changed target. Wait for Object Mode before applying any confirmed correction.

## Working on an open mesh

Use `paintdrop_context` with `compact:true` once. Use `paintdrop` with action `inspect`, then pass its revision as `since` on followups. Prefer named objects. Use a stable region name for learned preferences. Never send vertex or image arrays through chat.

* Keep the live surface round and dense. Use `preview` in Object mode for reversible subdivision. Save decimation for an export copy. Use `regions` to see rig-based and estimated brush suggestions. Check their side and scale. With `polish`, pass a listed `hint` or a local XYZ center and radius. Be explicit about symmetry. A polish without a bounded brush affects the entire mesh.
* Use `audit` before repairs. For a confirmed narrow tear on an unmodified mesh, `repair` takes center, radius and optional distance. Keep its verified Weld modifier editable. Do not automatically weld clothing to underlying anatomy.
* For `texture`, give the slot and an optional reference file and crop for one fabric swatch. For actual projection, supply `views` with view, reference and crop per image. Each crop must frame the entire object in normalized left, top, right, bottom coordinates. Check local front (-Y), back (+Y), left (-X), right (+X). Mask occluding layers with transparency. Use a swatch plus views for tonal changes on cloth with existing seams. Omit the swatch for direct pattern transfer. Use `maps:true` for roughness, short-range AO and normals. Prefer the project's style_skill, or pass the compiled profile via `style`. Enable weave only on fabric.
* Use `wait_ms:3500` on short jobs and `status` to wait on long ones. A `proof` option of front or back on submission enables an optional proof call before commit. Use it when uncertain. Apply a ready job only within the requested scope. Recheck after rebasing. Let the user finish sculpting before committing geometry. Never force mode changes or reload the artist's scene. Use `rollback` on an applied job only when reverting is requested. Cancel abandoned jobs.
* Enable `follow:true` if the user wants continuing texture updates while sculpting. Review the returned refresh job before applying. Use `unfollow` to stop. `feedback` records learned preferences by region only after explicit approval. Distinguish swatch color error from placement, unseen-view fidelity and mesh accuracy.
* For new reconstruction consult sculpt/skills/game-ready-character/SKILL.md in the checkout. Use the project's art direction. Use `stage` on a configured project. Check branches on nonhuman heads from the side. The inferred depth needs review.

Paintdrop chimes and saves the open .blend by itself about two seconds after a change lands. Don't save it yourself. Pack images you paint with `run_python` (`image.pack()`), or their pixels are not in the file. If a scene has no file yet, ask the user to save it once.

* For live clothing, start from an approved fit. In Object mode use clothing with object=body, parts=garments and design.mode=link. Keep thickness_mm at 0 for existing shells. For a thin outward-facing panel, request 1–2 mm explicitly. Use design.group to mask loose sections. On a garment use design.mode=status, keep (apply fit only) or release (return to control mesh). Never target or export the hidden Paintdrop rest guide. Do not change topology while bound. Audit evaluated clothing after edits. This is fit transfer, not physics. Preserve the editable file and optimize only an export copy.

## Building new assets

1. **Once per conversation, call `paintdrop_context`.** It gives Paintdrop's rules,
   the project's conventions and palette, the asset library (names and
   attachment notes) and the scene. Don't call it again: tool results report
   what you made and where. Call `scene_info` only if the user changed the scene
   by hand and you need positions.
2. **Plan the whole request, then make one `batch` call.** List the steps from
   the bottom up. Give every piece a short, unique, descriptive name, and use
   `on_top_of` so each piece stands on the one under it. A building is usually a
   single batch.
3. **Use library assets by their exact names** with `add_asset`, in a batch.
   Pieces that belong together (a base, its roof and parapet, a drum's roof and
   windows) share an origin, so give them the same `location`, or the same
   `on_top_of`.
4. **Don't look unless you need to.** `viewport_image` is a slow round trip and
   a lot to read. Use it only when the user asks to see, or after a
   `run_python` script whose result you can't predict. Use it once, not after
   every step.
5. **Fix failures in one go.** If a batch step fails, the result says which step
   and why. Send a new batch with only the corrected step and the steps after it.
6. **`run_python` is the last resort.** Use it only when no tool can do it, in
   one script that does the whole job and prints what it made.

## Building blocks

- `make_box` (with `chamfer` to cut its corners), `make_drum` (a polygonal prism,
  one face looking down -Y), `make_ring` (parapets, trims, bands),
  `make_dome`. For rounded forms, prefer 48 or more sides and 12 or more rings unless a specific face count is requested.
- `add_windows` puts panes on every vertical face of a drum or box. Use
  `per_face` for several across, and `skip_faces` to leave faces bare,
  counting anticlockwise from the front face (0).
- `place_on_top`, `transform`, `duplicate` (radial or linear, with count
  including the original), `join`, `set_material`, `delete`, `rename`.
- `create_test_scene` lays out the project's tiles, footprint and scale model.
  Use it when the user starts a new model.
- `propose_asset` offers a new reusable component to the user, with a name in
  the library's style, a catalog and attachment notes. They name and save it in
  Blender. Offer one only for a component that's genuinely new and reusable.

Sizes are in Blender units. Positions are a piece's foot: its bottom middle.
A drum's `radius` reaches its corners; its faces sit `radius * cos(pi / sides)`
out from the centre.

## Example

"Put a 2x2 base down with a 16-sided drum on top, windows all round, a purple
parapet and a dome" is one batch:

```json
{"steps": [
  {"tool": "add_asset", "input": {"name": "2x2 Base"}},
  {"tool": "add_asset", "input": {"name": "2x2 Roof"}},
  {"tool": "make_drum", "input": {"name": "drum", "sides": 16, "radius": 1.3, "height": 0.62, "material": "ivory", "on_top_of": "2x2 Roof"}},
  {"tool": "add_windows", "input": {"target": "drum", "width": 0.2, "height": 0.18, "bottom": 0.24}},
  {"tool": "make_ring", "input": {"name": "drum_parapet", "sides": 16, "outer_radius": 1.34, "width": 0.1, "height": 0.12, "material": "purple", "on_top_of": "drum"}},
  {"tool": "make_dome", "input": {"name": "dome", "sides": 48, "rings": 12, "radius": 1.15, "rise": 0.6, "material": "purple", "on_top_of": "drum"}}
]}
```

Use the asset names and material keys `paintdrop_context` gives for the project;
the ones above are examples.

## When Blender isn't connected

If a call says Blender isn't connected, ask the user to open the Paintdrop tab in
Blender's sidebar (N) and click **Connect to Codex** (or the Connect button for your client).
