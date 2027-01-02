# Paintdrop 0.2.9 - Layered Hair

Paintdrop combines the Blarvis live Blender bridge and DotSculpt reconstruction tools. Build with `python build.py` and install **dist/paintdrop-0.2.9.zip**. Keep this checkout for the Codex or Claude Code server. Existing project folders and DotSculpt operator IDs remain compatible. Disable the standalone add-ons first.

## Hair Studio in 0.2.9

Open **N > Paintdrop > Hair Studio Live** in Object Mode. Choose the head mesh and align the front, side and back references. **New crown** builds a scalp lining and swept guides on a head without guides. **Layer guides** works on existing Hair Studio locks. Each guide can split into two or three connected tips. Shape one guide and its smaller tips follow. Check ear clearance, coverage and self-intersections with **Check hair**.

Use **Paint from picture** or **Paint palette** for broad brush marks, soft normals and a broken iridescent highlight across the crown. The export reducer counts every fork and simplifies tips at low budgets. Existing scenes keep their materials until you repaint.

See [the workflow and MCP examples](skills/paintdrop/hair29.md) and [tests and limits](HAIR_029_RESULTS.md). Run `python tests/run_portrait26.py hair29` for the new checks.

## Sculpt Review in 0.2.8

Open **N > Paintdrop > Sculpt Review** on a mesh. Use **Review active mesh** and **Proof** to see the same shape in several views. For corrections, the connected assistant can specify a surface stroke, a custom contour or a local profile based on what it sees. Inspect the before and after, then accept or dismiss. An applied job supports rollback while retained. Save your file separately. Review jobs are session-local.

New builds are drafts until an assistant or artist has visually checked them. The extension runs measurements locally. Visual judgment comes from your connected assistant. It needs vision for this step. The 0.2.7 quick builder is still available. The guide covers draft-only builds, protected views, editable topology copies, expression and pose probes and approved character preferences.

See [the workflow and API](skills/paintdrop/sculpt28.md) and [tests and limits](SCULPT_028_RESULTS.md). Run `python tests/run_sculpt28.py` with NumPy and Blender installed. After updating the extension, restart the MCP client if it still advertises the old commands.

## Hair Studio in 0.2.7

Use **Paintdrop → Hair Studio Live** in Object Mode. Place and comb a hairstyle, adjust its silhouette, then check it against the front, sides and back of the reference. Selecting a reported issue highlights its locks. Save named versions to compare or restore the guides.

- **Fit depth** uses the profile and estimates depth for ambiguous areas. **Settle changed** skips finished guides. **Cover scalp** and **Temple hair** fill different kinds of gaps.
- **Paint from picture** follows painted marks, subdues hidden rows and reuses unchanged strips. **Export game hair** produces a budgeted GLB with a compact atlas, mask, normals and rig. The source hairstyle stays editable.
- **Portrait Studio** adds expression-driven lash strips and brows. Layer guard checks attribute limits and shares eligible channels. **Scene Tidy** previews individual cleanup candidates and requires a recovery copy before removing selected items.

See [the 0.2.7 workflow and calls](skills/paintdrop/hair27.md) and [measured results](HAIR_027_RESULTS.md). Run `python tests/run_portrait26.py --window` for the generated head, GLB round trip and real-window checks.

## Portrait Studio

Sculpt a character once, bring the face closer to the artwork and carry the same person to every persona. The **Portrait Studio** panel shows every correction as a coloured ghost over the model first. **Accept** makes it one undo step, **Cancel** leaves no trace.

- **Mark** eyes, nose, lips, chin and ears on the front and profile drawing. **Match** moves your sculpt a little towards them. With **Protect front** only the depth changes.
- **Ears** get rim, ridge, bowl, tragus and lobe, and the earring stays at its place. **Eyelids** lie on the eyeball and close in a blink. **Check eyes** measures direction, iris, pupil and lash line.
- **Persona sync** carries the shared face to another persona. Scars, expression, paint and hair stay. Every feature can be locked.
- **Face Paint** has eight layers and a **Mirror X** switch that stays as you set it, also for heads that stand elsewhere in the scene. One side of one layer can be copied to the other.
- Strokes you make while a preview waits are kept.

## Working with individual locks

Click the scalp and a lock hangs down over head, ears and shoulders. Pull it into shape, pin points, set stiffness, thickness and curl, freeze what is finished and bake one clean mesh. The editable locks stay in the file.

Guides with all calls and limits: [Portrait Studio](skills/paintdrop/portrait26.md) and [Hair Studio Live](skills/paintdrop/hair26.md). Run `python tests/run_portrait26.py --window` to build and test.

## Image Consistency in 0.2.5

Your reference sheets, the model in Blender and the picture from the game are kept alike, in both directions. The **Sheets** panel has four buttons:

- **Place sheets**: choose the folder. The sheets stand beside the model at its own height, on request also half transparent over it.
- **Sheet look**: the model in the light and colours of the sheet, with its warm edge light and brush strokes. Your materials stay as they are, a second click brings them back.
- **Compare**: how far shadow, main and light tone of each material are from the sheet. The assistant also gets both side by side, and can compare a picture from the game.
- **Guide pictures**: model, outline, parts and a text for an image generator, so that new concept art starts from the real design. Afterwards Paintdrop names what the new picture changed and puts back what should have stayed.

The measured colours can be saved as a small .json for a game's shader. The [Image Consistency guide](skills/paintdrop/consistency25.md) has the calls and the limits. Run `python tests/run_consistency25.py --window` to build and test.

## Workshop in 0.2.4

Seven jobs that used to need long scripts are now one call each, and three of them have buttons in the **Workshop** panel.

- **Pictures from any side** come back directly, close-ups and test poses included. Your own view does not move.
- **Reference sheets** beside the model at the same height, with your drawing's outline in red and a list of where the widths differ.
- **Check** finds cloth or skin that pokes through armor, faces that are inside out, shared meshes and leftovers, and shows the worst places.
- **Bring back** one part from the version at the start of the session, everything else stays.
- **Rebuild** a character that is made by scripts: only the changed steps and what depends on them. A broken step names file and line and puts the scene back.
- **Armor** plates and bands measured from the body, and a removable **slimmer fit** for the body below.

The [Workshop guide](skills/paintdrop/workshop24.md) has the calls and the limits. Run `python tests/run_workshop24.py --window` to build and test.

## Live Studio in 0.2.3

Keep sculpting the face while the assistant works on a separate body mesh. Paintdrop waits between strokes, compares changes around each brush and leaves conflicting edits alone. The sidebar shows running jobs, previews, conflicts and rollback. Changes to the active sculpt mesh wait for that mesh to be released.

Use a single `live` call to inspect a mesh, adjust multiple regions and check the result. The first brush sends geometry to a background worker. Later calls update changed rows and return sparse patches. Portrait face checks, landmark fits and fringe fitting reuse a background Blender session. Topology, export and some clothing tools still use isolated copies.

See the [Live Studio guide and benchmark](skills/paintdrop/live23.md) for examples and limits. Run `python tests/run_live23.py` to build and test. For a real sculpt test add `--model "PATH/LiveStudio.blend"`.

## Portrait in 0.2.2

Paintdrop now measures the faults of a head and its hair, and repairs them one by one: a fringe that hangs in front of the forehead, locks that start in the air, hair inside the face, a closed or empty mouth. **Improve** makes up to four passes in a background copy. It keeps a repair only when the measurement got better and undoes it exactly when it did not. Your scene changes only when you apply the result, as one undo step.

A short brief per character travels inside the blend file: which meshes belong to the head, what was decided and what must never change. A repair that you approve on two characters becomes a default. Holes, lids that do not close and torn expressions are reported for you to correct by hand.

The [Portrait guide](skills/paintdrop/portrait22.md) lists the calls, the limits and what the checks cannot see. Run `python tests/run_tests.py` for the package. `tests/bench_tokens22.py` estimates how much text one repair costs compared with scripts written by hand.

## Wardrobe in 0.2.1

Open **Paintdrop → Wardrobe** in the 3D View sidebar. Select the garment and then its underlying body for **Check fit** or **Link mask**. Choose a persona collection to save an export profile, generate a review sheet or verify a GLB. Use **Refresh** to collect worker results. Only explicitly confirmed corrections touch the live scene. Keep backups of your source files.

**Character Tools → Comparison models** opens 0.1.6, 0.2.0 or 0.2.3 in a new Blender instance. Point Library at your Paintdrop Versions folder. This picks a saved model. The extension version is independent.

The [Wardrobe guide](skills/paintdrop/wardrobe21.md) covers the full and compact MCP routes, visibility policies, safe part replacement, shared meshes, numbered palettes, and the background workflow. For examples see [fit and quality](skills/paintdrop/poke21.md), [garment and accessory kits](skills/paintdrop/kits21.md) and [persona export and review](skills/paintdrop/export21.md).

Run `python tests/run_tests.py` and `python tests/run_wardrobe21.py` with Blender on the search path. Review output is a CPU material approximation. GLB verification checks a posed or rest snapshot with normalized weights, baked current shape-key values and no animation clips.

## Character Studio in 0.2.0

Open **N / Paintdrop / Character Studio** in Object Mode. Blender can reinstall the extension from the local ZIP between strokes. Reconnect after the upgrade. Refresh the MCP client if its tool list still shows the previous version.

- **Reconstruct a character from a sheet.** Front, rear and side contours guide an upright surface. A separate profile pass fits branching antlers. Wide shoulders, raised tails and long skirts have explicit rules. The automatic UV pass packs 2K color and 1K material maps. Use **Rig Last Reconstruction** to create a separate rigged Blender file, GLB and pose report.
- **Edit one part.** Enter `shoulders 5% wider` under **Short Edit**. Regional changes have their own shape keys. **Hands** and **Feet** build editable alternatives at the measured joints.
- **Fit an outfit.** Cut a shirt or trousers, select a fabric, paint the hem and fit masks, and add another layer over the first. Turn on simulation when ready. **Hair Studio** builds a fitted groom with sculpted locks, cards or a hybrid at a chosen triangle budget.
- **Review the character.** **Quality Inspector** selects problem vertices and checks contacts. **Auto Rig** and **IK + Stress Test** run on copies. Inspect the nine poses, including the exported skin's linear blending check, before using a game asset.

For one sheet with cuts at columns 580 and 953 and height 1.6764 metres, run this from the repository in an unused project folder.

```sh
python sculpt/dotsculpt.py study reconstruct costume.png --cuts 580,953 --height 1.6764 --rigged
```

See the [0.2.0 workflow](CHARACTER_TOOLS.md#character-studio-020), [anatomy](skills/paintdrop/anatomy20.md), [clothing](skills/paintdrop/wardrobe20.md) and [hair](skills/paintdrop/hair20.md) guides. The automated result is a first pass. Check hidden surfaces, fused limbs, motion and materials in your target engine.

### Validate an automatic export

Run `python tests/run_tests.py` for the packaged extension and `python sculpt/tests/run_tests.py --fresh --full` for reconstruction. In a disposable Godot 4 project, use the optional import check for an automatic upright GLB.

```sh
godot --headless --path /path/to/empty-project --script /path/to/Paintdrop/tests/godot_skin.gd -- /path/to/production.glb
```

This checks the mesh, normalized weights, skeleton, maps and the influence of a shin rotation. The check expects one skinned mesh with a shinL bone. Review the poses and collisions in the game before shipping.

## Earlier additions in 0.1.9

- **Sculpt from a drawing.** Press **Shape** beside a saved line, choose a seam, crease, fold, raised area or silhouette, then adjust the strength. A garment with a final simple Solidify keeps both sides together.
- **Build another persona.** Make the body active and choose **New Persona from Body**. A separate scene shares the original body, head, rig and expressions. Generate its shirt from a pattern and pick the numbered swatch on a **Colour palette** board. Shared meshes update in every linked scene.
- **Bake a production cage.** Select the source and the other pieces to count. The isolated job places region cuts, unwraps UVs, bakes pigment and normals, transfers rig weights and expression controls, tests poses and optionally writes a GLB. Review the validation report and keep a copy.
- **Fit Hair Depth to Face** reduces stand-off from the scalp, with an adjustable shape key and contact checks. New lock extrusions have a separate thickness ratio. Automatic humanoid reconstruction can now pack a 2048-square multiview color map in both the editable file and game mesh.

See the [0.1.9 workflow and limitations](CHARACTER_TOOLS.md#paintdrop-019-workflows) for reproducible calls. Run `python tests/run_tests.py` for the installed extension and `python sculpt/tests/run_tests.py --fresh --serial --full` for the reconstruction suite.

## Draw on Model

In Object Mode or Sculpt Mode, press **N**, open **Paintdrop / Draw on Model**, and choose **Surface** to mark fabric or anatomy in cyan. Choose **Contour** for an orange line showing a proposed silhouette. Enter an optional note for your first mark and click **Draw on Model** once. Click for a pin or drag for a line. Each release saves a mark and keeps drawing active. Use **Ctrl+Z** to undo a mark while drawing. Press **Esc**, **Enter** or right-click to finish. Use **Active mesh only** to target a specific layer. The X beside a note removes it. Save the blend file to keep the marks.

The connected assistant can read annotations with `{"action":"marks"}`. A mark references the evaluated object, so you can ask ?Follow the orange line on my jacket? without pasting a screenshot. Drawing itself makes no edits to the model.

## More character tools

- **Fit Heels or Restore Flats** tilts a bound character's feet and raises the skeleton by the measured sole displacement. Set the angle to zero to restore flats. Use **Offset a Joint** for a separate reversible pose offset.
- **Anatomy and Quad Cage on Copy** marks anatomical regions, builds optional hidden guides, and fits thigh correctives to raised legs. **Fit Through Motion on Copy** checks layered outfits and belts. Use **Adjust Garment Fit** for existing clothing controls.
- **Compare With Reference** now offers **Match materials to reference**. It uses visible pixels across aligned views to calibrate pigment, estimates broad lighting, and builds material-specific surface detail. Read the [character guide](CHARACTER_TOOLS.md#drawing-and-posing) for the relevant limitations, sample calls and copy workflow.
- Starting from an empty reconstruction project, Paintdrop can trace hanging fabric and prominent hair shapes from matching views. Use `--no-prior` for a geometric baseline without the Juno anatomy tables or the new accessory detectors. The output still uses procedural modeling.

In **Paintdrop ? Character Tools**, select the outfit meshes with the body active. Choose **Compare With Reference** and load an isolated front view or an aligned three-view sheet. Use **Review after edits** for a fresh background comparison once a stroke ends. The active mesh stays editable. **Keep Reviewed Copy** saves a separate Blender file, report and proof images.

**Optimize Hair on Copy** measures three silhouettes before accepting a lighter hair cage. **Joint and Hand Pass on Copy** fits support rings, joint response and optional finger details. For clothing, choose a cut and fabric on a weighted body. The [Studio guide](CHARACTER_TOOLS.md#studio-reviews) covers multiview fitting, motion capture format, collision checks and explicit preference sharing with Codex or Claude.

Open **3D View → Sidebar → Paintdrop → Character Tools** in Object Mode. **Save Versioned Copy** first. For the quickest clothing workflow, select the body faces under the shirt in Edit Mode, return to Object Mode, choose **Make Fitted Shirt** and play from the first frame. Select the shirt to adjust thickness, hem offset and tightness.

See the [character guide](CHARACTER_TOOLS.md) for face and eyelid controls, local landmark imports, expression keys, attached hair locks, cloth physics, arm and thigh correctives, skeletons, hair bones and spring animation. It includes examples for the MCP bridge. Append `--quick` to the server command for the compact character interface. The regular server still offers the full tool catalog.

Keep comparison builds in a library outside this checkout. With Python 3.11 or newer, run `python version_models.py --store "D:/Paintdrop Versions" --model "D:/Models/Study.blend"` after building. It verifies the source snapshot, extension and model copy. A comparison.txt file in each version folder selects its verified model. Pack external textures in the model before archiving. At the end of each update, ask which versions to retain. The program never removes a version automatically.

## Fitting a character in 0.1.5

Open **3D View → Sidebar → Paintdrop → Clothing Fit** in Object Mode. Save an editable copy. Select the garments, then Shift-select the body last. Use **Preview Layer Order** and read the proposed links in the Info editor. Choose **Layer Outfit**. The original **Follow Body** binds each garment directly.

- Shape the body or its active fit key with fixed topology. A hidden shared mesh and native Surface Deform bindings update the clothes. Keep the same vertex order, faces, transforms and armature. Avoid remeshing, Dyntopo and applying modifiers on the support. A rig pose alone is handled by each visible piece's weights.
- Start with a good fit. The links preserve offsets, including pre-existing gaps. Run **Check Against Selected** to compare the active mesh with the other selected meshes. Each count measures intersecting triangle pairs. Separate fasteners, sewn joins and openings from exposed skin. A completely enclosed mesh may have no surface intersections.
- Keep thickness at zero for garments that already have depth. On an open, outward-facing panel use **Add Fabric Hem** for Solidify and a limited bevel. For drape, assign a nonempty pin group, choose **Pin and Drape**, then configure collisions on the surrounding objects. Finish simulation separately before exporting.
- **Add Outside Guard** adds a bounded outside-only Shrinkwrap to flexible fabric. It checks the initial displacement and rejects a worsening fit. Inspect again after larger changes. Remove the guard before manually keeping or releasing the fit. A rigged copy drops these pose-dependent guards and reports them.
- Unlink outermost pieces first. **Keep Fit and Unlink** bakes a garment's rest fit. **Restore Original Fit** releases that link. Both leave independent shell modifiers editable. Store an untouched file for larger reverts.

### Layer planning with the assistant

These are individual calls. Use actual object names. Run the first request again with mode `layers` only after checking the proposed links. The planner uses name and size heuristics. Set `roles` or `supports` for exceptions. Keep all named pieces on the same armature, or all unrigged. Set `groups` for per-piece masks. Hardware translates by its mean displacement, keeping its shape during fitting. Choose `whole`, `islands` or `sides` (split on local X). Existing bone weights still control animation.

```json
{"action":"clothing","object":"Body","parts":["Jeans","Belt","Buckle","Scarf"],"design":{"mode":"plan","supports":{"Buckle":"Belt","Belt":"Jeans"},"groups":{"Scarf":"Root"},"rigid_parts":{"Buckle":"whole"}}}
{"action":"clothing","object":"Body","design":{"mode":"contacts","checks":[["Body","Jeans"],["Jeans","Belt"]]}}
{"action":"clothing","object":"Jacket","design":{"mode":"trim","thickness_mm":1.4,"hem_mm":0.45}}
{"action":"clothing","object":"Jacket","design":{"mode":"guard","gap_mm":0.4,"limit_mm":5}}
{"action":"clothing","object":"Scarf","design":{"mode":"drape","group":"Root"}}
```

### Shape and appearance

Work in Object Mode. Local coordinates, uniform scale and the scene unit scale determine the millimetre values in these new actions. Preview `contour` and `groom`, then repeat with `confirmed:true` to add a relative shape key. Compare by changing its value between 0 and 1. Masks, `design.group` and `design.protect` restrict the brush. Check for new collisions. The inversion check is local and cannot guarantee an intersection-free mesh.

- Fit the body inside a locked, **unlinked** garment with `reverse`, or move a garment outward with `clear`. Use outward normals. For paired cuffs, `cuff` accepts an inner guide, local XY axis and Z band. Other modes include `round`, `taper`, `face` (depth only), `fold`, `crease` and `mirror` (reflect the chosen side onto nearby opposite geometry).
- Groom hair with longitudinal UVs (roots at V=1 by default) or `tips_group` running from 0 at the scalp to 1 at the ends. Use a scalp guide and protect deliberate flyaways. Geometry stays editable.
- `look` asks for confirmation before assigning copies of node materials. Use `iris` on dedicated UV eye materials with one image, `strands` for directional color, roughness and bump, and `cheeks` for a mirrored vertex tint. Use a fresh original material for another variant. Bake shader effects for engines that cannot read Blender nodes.
- For sculpt feedback, capture `review` before the edit. Return to Object Mode and use the token as `since` to see only changed bounds, counts and linked pieces. Four short-lived captures are kept. A separate `review` with the same token, region and explicit confirmation stores a normalized local stroke in local preferences. Use `design.character` to share a named preference across files with matching object and region names. Preview `contour` mode `replay` at a specified center and radius. Manual changes are never auto-approved. Use `inspect` with its own revision token for compact change reporting.

```json
{"action":"contour","object":"Body","design":{"mode":"reverse","guide":"Jeans","gap_mm":2,"limit_mm":10,"group":"Covered"}}
{"action":"groom","object":"Hair","design":{"guide":"Scalp","gap_mm":1.5,"width_mm":280,"volume_mm":1,"protect":"Bangs"}}
{"action":"look","object":"Eye.L","parts":["Eye.R"],"design":{"mode":"iris","iris":1.12,"pupil":1.04,"radius_uv":0.19}}
{"action":"review","object":"Body","region":"waist","design":{"character":"Elizabeth"}}
{"action":"review","object":"Body","region":"waist","since":"CAPTURE","design":{"character":"Elizabeth"}}
```

### Rigged export and stress checks

Select all desired pieces and the rigged body last. **Check Rig Poses** and **Build Rigged Copy** run in an isolated background Blender. Use **Save Review Files** on the ready job before closing the file or evicting the job. Through MCP, poll `status`, then copy the temporary report and optional blend file to a permanent directory. Include the full support chain in `parts`. Use `game_copy` for a static bake.

```json
{"action":"pose_check","object":"Body","parts":["Jeans","Belt"],"design":{"checks":[["Body","Jeans"],["Jeans","Belt"]],"forward":"+Y"}}
{"action":"rig_copy","object":"Body","parts":["Jeans","Belt","Hair","Face"],"design":{"target":120000,"protect":["Body","Jeans","Hair"],"checks":[["Body","Jeans"],["Jeans","Belt"]]}}
```

The report compares current and rest positions with synthetic run, crouch, raised arms, torso twist and head turn. It counts moving vertices for available expression keys. Check skipped bones, constraints and actual game clips separately. Override bone names under `design.bones`, for example `{"armL":"upper_arm.L"}`. Change `forward` for a -Y facing model. Rigid accessories and face keys need visual review.

Rigged copies bake supported modifiers in rest space, retain skinning and shape keys, pack file textures and simplify eligible meshes toward 120,000 triangles. Protected meshes can prevent reaching the target. The hard ceiling is 150,000. Optional `design.harmonize.parts` rebuilds weights on explicitly listed, upright humanoid meshes using common hip, spine, chest, thigh, shin and upper arm landmarks. Map names in `design.harmonize.bones`. Use only on compatible rigs and inspect joint motion. An optional `design.lining` array such as `[{"z":[0.43,0.76],"mm":2,"group":"Covered"}]` adds a reversible body clearance key limited to covered local bands in the export. Neither adjustment is enabled by default.

## Clothing, hair and visual fitting

Use `paintdrop` in Object mode with a named source. The examples below are separate calls. Adjust dimensions to the model. Coordinates use the source object's local space, +Z up, -Y forward. Apply scale on a working copy first. Distances ending in _mm use 1000 mm per Blender unit unless design.mm_per_unit overrides it.

For every job, poll `{"action":"status","job":"JOB"}`, inspect counts and any preview, then use apply or cancel. Request a proof with the submission. The sidebar shows base triangle counts, intersections and silhouette overlap. Results wait during sculpting. Changes to a source, guide or collision layer can require a fresh job. Rollback lives in the last four jobs. Save a separate project file before extensive work.

### Garments and contact

```json
{"action":"garment","object":"Body","region":"waist","parts":["Tunic"],"fabric":"leather","proof":"three","design":{"name":"Waist strap","fit":"strap","axis":[0,0],"z":[1.02,1.06],"tilt":0.12,"gap_mm":3,"layer_gap_mm":2,"thickness_mm":3,"hem_mm":0.7}}
{"action":"garment","object":"Body","fabric":"canvas","design":{"name":"Side panel","fit":"panel","group":"Panel","gap_mm":3}}
{"action":"refit","object":"Skirt","parts":["Boot"],"strength":1,"design":{"gap_mm":3,"limit_mm":25,"spread":3,"passes":5},"proof":"back"}
```

- A band wraps a closed body section between the two local Z heights. Use tight, fitted, loose, flowing or strap. Place the XY axis inside the body. Supply two XY pairs for a sloping limb. Tilt is rise per X unit. Use folds, flare_mm, sides, rows and envelope_mm (minimum X and Y radii) to direct the cut. These shaped surfaces use a static fit.
- For collars, cuffs and irregular pieces, panel uses faces whose vertices all have at least 0.5 weight in the named group. It copies their UVs onto a triangulated shell with a raised border. Use one UV tile. The new mesh is parented to the source. Thickness and edge softness remain editable Solidify and Bevel modifiers. Rigging is separate.
- List up to eight nearby inner meshes as parts for bands or refit. They are sampled with viewport modifiers. The target uses control geometry. Refit adds the estimated inward Solidify thickness to its clearance. Run audit with detail and evaluated both true to check viewport surfaces after modifiers. Triangle pairs measure surface crossings before and after, so fully nested parts, later modifiers, unmatched layers or other poses need a separate inspection. Fix the fit before overriding residual band crossings with confirmed.
- Refit works on an existing garment. It casts inward along outward cloth normals. Use reverse for inside-out panels, direction for a single outward XYZ vector or axis for radial XY around a waist. Spread carries lift across folds. Limit the region with center and radius or a sculpt mask. Check each layer's result. A smaller total can leave local crossings.

### Guide hair

```json
{"action":"hair","object":"Head","region":"fringe","proof":"front","design":{"name":"Fringe","curve":"Bangs","width_mm":17,"depth":0.45,"twist":22,"taper":1.2,"children":1,"variation":0.4,"steps":20,"sides":12,"resolution":1024}}
```

Draw open Bezier or poly splines from root to tip. Alternatively replace curve with `"guides":[{"points":[[0,0,1.72],[0.05,-0.07,1.71],[0.08,-0.09,1.61]],"width_mm":18}]`. Guides may override width, depth ratio, twist in degrees, taper, starting normal, snap and clearance. Use broader primary locks for silhouette, then smaller guides at the temples and 0-4 secondary strands per lock. Variation and seed control tip scatter. For a natural groom, use narrower locks and more guides. Output is capped mesh hair, with padded UV tiles and painted directional shading. Roots snap to the nearest source surface. Check intersections among locks. The source curve stays editable. Rebuild under a new name after changing it.

### Materials

Generated parts accept fabric, style and reference plus a normalized crop for a swatch, or design.rgb in 0-1 sRGB. Set resolution from 128 to 2048. Existing texture jobs can opt into object-space brushwork and PBR maps using design.

```json
{"action":"texture","object":"Coat","slot":0,"fabric":"canvas","reference":"//sheet.png","crop":[0.3,0.4,0.33,0.43],"design":{"paint":0.8,"wear":0.25,"edges":true,"hem_px":3,"seams":[[[0.2,0.2],[0.8,0.2]]],"passes":4}}
```

Use a Principled material with a directly connected sRGB base image and 0-1 UVs. The configured project style or explicit style controls brush marks. Use along as an XYZ stroke direction. Edges follows the selected material's open mesh borders. Seams use UV polylines, origin bottom left. Wear is baked into color and retained as a mask. Set roughness to override a preset. With glow_rgb, tolerance and emission, a keyed mask drives emission strength on an unused Principled emission channel. Review colors after correction. For hair or a shaded garment, keep_light transfers swatch chroma while preserving the source lighting before brushwork. Omit passes in this mode. Palette passes optimize median swatch error only. They do not measure rendered lighting or likeness.

### Calibrated silhouette

```json
{"action":"silhouette","object":"Coat","views":[{"view":"front","reference":"//coat-cutout.png","crop":[0,0,1,1],"frame":[-0.5,0.7,0.5,1.7]}],"strength":0.6,"design":{"limit":0.012,"passes":5,"smooth":2}}
```

Use transparent, aligned cutouts. Frame maps the crop to local screen left, bottom, right, top in Blender units. Horizontal increases along X for front, -X for back, Y for right and -Y for left. Supply one to four views. Leave clear margins. For a partly hidden reference add visible to a view as normalized [left, top, right, bottom] inside its crop. Darkened areas are excluded from that view's score and motion. The worker measures intersection over union on a fixed frame, adjusts outer widths, smooths the displacement and accepts only an improved mean with no individual view or named layer getting worse. Height, interior detail and hidden geometry need review. Blue is missing area and orange is excess. The overlay shows the original and proposal side by side.

### Clothing Fit

To keep a fitted outfit in sync with a sculpt, start with the outfit already sitting correctly. In Object mode select garments, then Shift-select the body last. Use **Paintdrop → Clothing Fit → Follow Body**. Select the body again and sculpt with fixed topology. For a keyed body choose the active, visible outfit shape key. Blender drives the fit locally with Surface Deform, including after you save and reopen the file. No AI calls are needed while sculpting.

- Set thickness to 0 for existing shells, hems and belts. For a thin panel with outward normals try 1–2 mm. This adds an editable outward Solidify after the fit. Apply nonuniform object scale first. The optional garment vertex group controls the affected area. Reduce strength or mask free hems, rigid ornaments and hanging cloth. Check overlaps after large edits. This transfers shape changes and does not simulate cloth.
- The body can have shape keys and one Armature. Match the garments to that rig, or leave everything unrigged. A hidden **Paintdrop rest** object shares the body mesh and keys when needed, triangulates a guide for binding and keeps skeletal motion out of the fit. Leave it hidden, linked and out of exports. Keep vertex order, face connections, transforms and the modifier stack stable. Finish the fit before remeshing, Dyntopo, changing rigs or splitting mesh data. Check complex n-gons, folds and extreme poses.
- Select a garment and use **Keep Fit and Unlink** to bake only its current fit before the armature, or **Restore Original Fit** to remove the link and return to the garment control mesh. Both leave thickness editable. Keep requires a single-user garment without shape keys. Save a working copy first. Use these buttons to let Paintdrop clean up the last guide.
- For an animated export, work on a duplicate file, keep each fit and test the remaining modifiers, bone weights and animation. For a static export, list the visible pieces in `game_copy` with contact checks. It samples evaluated geometry including clothing and thickness. Optimize that copy only. Use `refit` before linking or after keeping a fit to correct local clipping.

```json
{"action":"clothing","object":"Body","parts":["Jeans","Shirt"],"design":{"mode":"link","thickness_mm":0},"strength":1}
{"action":"clothing","object":"Shirt","design":{"mode":"status"}}
{"action":"clothing","object":"Shirt","design":{"mode":"keep"}}
{"action":"clothing","object":"Jeans","design":{"mode":"release"}}
```


### Export budget

```json
{"action":"budget","object":"Body","parts":["Head","Fringe","Coat"]}
{"action":"game_copy","object":"Body","parts":["Head","Fringe","Coat"],"design":{"protect":["Head"],"target":120000}}
```

List every export object, including curves. Budget counts the evaluated viewport mesh. Game copy creates a temporary static Blender library and per-part triangle report. Add design.checks as pairs of object names to compare crossings before and after reduction. Inspect contacts.json for each pair. It samples evaluated geometry on the main thread and reduces unprotected meshes in the worker. The default target is 120,000 triangles and the maximum is 150,000. An impossible budget fails. The editable source stays intact. **Copy the returned file out of the temporary folder before closing Blender or starting more jobs.** Append its scene or open it directly. Check UVs, shading and intersections again. This static bake has no rig, animation or editable modifiers.

Learn this records regional settings after explicit approval. For a generated band, adjust thickness or sculpt clearance first. For hair, adjust lock widths. After a silhouette or refit pass, feedback estimates how much of the displacement you kept. For texture, supply design to reuse approved paint, wear, roughness and hem width. Learning stores preferences locally, separate from the curve or body. Explicit settings take priority.

## Face workflow

Use the live `paintdrop` tool. With several Blender processes, call `{"action":"windows"}` then `{"action":"select_window","window":12345}` using the returned port. Check the file before editing. Selection belongs to this MCP client. A closed pinned connection needs a new selection.

Select the head mesh. Use local X right, Z up, facing -Y. Work in Object mode on a copy. The assistant traces landmarks by hand from the grids. No recognition service is involved.

1. Send `{"action":"face_grid","face":{"front":{"image":"C:/art/head.png","box":[0,0,360,360]}}}`. Add a side view the same way. Each PNG has an original pixel offset and enlargement in the response. Coordinates in the trace are original image pixels from top left.
2. Send `face_measure` with both `trace:"//face.json"` and the completed `face` document to create it beside the saved blend. Existing traces are never overwritten. Edit the JSON directly to correct it. Later calls need only the trace path. Images inside the document resolve relative to that file.

Example document for a mouth curve. Replace the example vertex indices with corresponding points on the selected mesh.

```json
{
  "height_mm":100, "mm_per_unit":1000, "origin_mm":[0,0,0],
  "front":{
    "image":"head.png", "box":[0,0,360,360],
    "chin":[180,330], "line":[180,130], "level":[[80,130],[280,130]],
    "check":[[40,130],[320,130],140],
    "points":{"mouth":[[140,246],[180,242],[220,246,"guessed"]]}
  },
  "bindings":{"mouth":[14,17,20]}
}
```

- Set origin to the model chin in local millimetres. Measure chin to a stable brow or pupil line independently. Supply a level pair for roll and a second independent width in pixels and mm for the horizontal check. Never calibrate from the spacing under test. Mark known pitch or yaw. Height drives both axes. Review discrepancies over 3% before confirming.
- Points take an optional third value of visible, guessed (quarter weight), or hidden (excluded). Preserve the corresponding index in bindings. Partial lid traces are skipped. Use image-left .L and image-right .R. Trace paired curves in matching order and count. Trace both upper and lower from inner to outer with shared endpoints.
- Use upper, lower, fold, duct, iris, pupil, brow, wing, nostril, jaw, cheek and ear with side suffixes. Use hairline, bridge, tip, nose, lips, mouth, corner and chin for centre features. Add a side view with profile bound as side/profile (horizontal Y). Unbound features require manual correspondences except for jaw sections with jaw_cut and open lids with socket_cut. These limits are maximum Y in mm relative to chin. Use slot to isolate a material for measurement. Recheck bindings after topology changes.
- Add costume with its own calibration. Bone structure defaults to front and eyes to costume. Review conflicts, set e.g. `"lead":{"upper":"base","lower":"base"}` in the trace and only then use confirmed. Optional three supplies a three-quarter reference.
- Poll status with job and optional wait_ms. Read measure.json for all rows sorted by absolute error, signed mesh minus sheet and percent of height, lid mean/max distances and angles. Inspect proof.png and any costume.png. These are Standard RGB software previews of the selected surface with simple shading, not full scene renders. Separate objects, complex shaders and custom view transforms are excluded. Missing references leave model-only views. Save important results outside the temporary job cache.

### Reviewable changes

- `{"action":"face_fit","trace":"//face.json","features":["jaw","upper","lower"],"strength":0.7,"symmetry":true}` stages a local displacement. Symmetry averages small trace differences. Missing side data preserves depth. Inspect the proof, then apply or cancel by job. Re-measure after artist edits.
- Run a separate face_fit with `"expression":{"description":"weary, outer lids low","lid_height":-0.5,"droop":0.3,"brow_angle":2,"brow_height":0.2,"corners":-0.4}` after placement. Describe the full figure first. Offsets use mm and angles use degrees.
- face_eyes cuts new topology on dense closed skin. Preflight without confirmed first. Use a separate static head without existing eye objects. Review the trace before sending confirmed true. The eyes object accepts iris and white RGB, iris_radius, ring, pupil, shadow, glint, hang, gaze [x,z], distance, lash, brow_color, brow_width, thickness and inset. Keep thickness below inset. Check both outer corners and eyelid motion on the actual model. Brows use coloured geometry. Lashes bind to the surface.
- `{"action":"replace","object":"Head","parts":["Head","Eyeball.L","Eyeball.R"],"reference":"//finished.blend"}` stages same-name mesh data in local space with materials and images. Use single-user static meshes with matching local frames. No rig or transform transfer. Apply waits for Object mode and stops on changed geometry. Rollback requires the original job and intact backups. Save a separate file before major changes.
- On polish jobs use proof front, back, left, right or three with zoom. For local fault candidates use audit with detail true, parts listing peer meshes and optional contact naming a shading image. Inspect reported positions before editing. These checks are heuristic.

## Using the update

Open the **Paintdrop** sidebar in the 3D view. Select a character part and ask the assistant to inspect or polish a region. The panel shows active jobs, elapsed worker time and review controls. **Apply** commits a ready result. **Discard** drops it. **Roll back** protects later changes to the same patch or material. Use **Learn this** only after you approve a result and make any personal refinements.

After a change has landed, Paintdrop plays a soft **chime** and then **saves the open .blend** in place, once a run of changes has settled. Reads and failed calls do neither. The panel and the preferences have a switch for each and the chime's volume. Before its first save of a file in a session, Paintdrop copies the file as it was to `~/.paintdrop/backups` (one copy per file). A scene without a file is never saved. Neither is one whose file you have closed in between. Painted images that are neither packed nor saved are not part of the .blend.

For a new model open **Build → Reconstruct** or use `paintdrop.cmd Scout reconstruct front.png side.png back.png --height 1.70`. On Linux or macOS use `sh paintdrop.sh`. The [reconstruction guide](sculpt/README.md) includes authoring, style guidance, rigging, learned preferences and publishing. The integrated tracer looks for bilateral branching silhouettes above the head before estimating the skull. It proposes editable mirrored tubes with approximate depth. Set `"branches": false` in recognition.json to opt out. Authored parts bypass automatic tracing. Keep the dense original and set the polygon budget on an export copy.

## Live character tools

Call `paintdrop_context` with `{"compact":true}` once. Use the `paintdrop` tool for the examples below. Each line is a separate call. Substitute actual object names, job IDs and paths.

```json
{"action":"inspect","object":"Coat"}
{"action":"inspect","object":"Coat","since":"REVISION"}
{"action":"regions","object":"Coat"}
{"action":"polish","object":"Coat","hint":"shoulder.L","strength":0.35,"symmetry":true,"proof":"front","wait_ms":3500}
{"action":"polish","object":"Coat","region":"sleeve","center":[0.3,0,1.2],"radius":0.08,"strength":0.35}
{"action":"status","job":"JOB_ID","wait_ms":4000}
{"action":"proof","job":"JOB_ID"}
{"action":"apply","job":"JOB_ID"}
{"action":"feedback","job":"JOB_ID","note":"Keep the fold soft"}
```

- **Inspect** returns a revision. Passing it back can produce an unchanged response or just moved and masked counts and a local bounding box. Deltas use the four most recent snapshots up to 350k vertices. This tracks mesh edits and slot changes. Inspecting a mesh does not read every texture pixel.
- **Regions** uses rig labels, object names and geometric estimates. Use a returned hint exactly, or choose your own local XYZ sphere. Verify the side and scale. Some nonhuman meshes have too little information for an automatic suggestion.
- **Polish** processes a local neighborhood when scoped, preserves sculpt masks and open boundaries, damps unwanted volume loss and checks for flipped triangles and new intersections. Optional symmetry mirrors brush influence about local X = 0 or `symmetry_plane`. Strongly asymmetric meshes can leave unmatched points. A plain polish with no center or hint affects the whole mesh. **Preview** adds reversible viewport subdivision when appropriate.
- **Audit** reports boundary edges, slivers and possible seam pairs. Crossing counts are limited to nondegenerate meshes through 75k triangles. **Repair** requires a center and radius on an unmodified Object-mode mesh. It adds a checked Weld modifier to matching boundary pairs. Set `distance` in local units up to 10% of median edge length. Inspect before applying the modifier. Larger openings require manual retopology.
- **Review** by requesting `proof` as front or back when submitting. The proof action then returns original on the left and proposal on the right, as clay geometry or UV color. A preview never changes the scene. A rebasing result needs another review and apply. A waiting result may need Object mode after the artist finishes sculpting. The assistant should never change modes mid-stroke.
- **Learning** stores local rolling defaults, optional notes and bounded estimates for fullness, fold retention, vertical emphasis and center emphasis in `~/.paintdrop/preferences.json`. Keep the same region name across related tasks. Delete the preferences file to reset. This is explicit local preference learning from corrections.

## Reference projection and fabric

```json
{
  "action":"texture", "object":"Coat", "slot":0, "region":"canvas",
  "fabric":"canvas", "maps":true, "strength":0.55, "relief":0.6,
  "reference":"C:/art/coat.png", "crop":[0.14,0.41,0.21,0.48],
  "views":[
    {"view":"front","reference":"C:/art/coat.png","crop":[0.07,0.2,0.32,0.66]},
    {"view":"back","reference":"C:/art/coat.png","crop":[0.68,0.2,0.93,0.66]}
  ],
  "proof":"front", "follow":true, "wait_ms":6000
}
```

1. Supply aligned images. A top-level crop samples an evenly lit swatch. Each view crop should tightly bound the entire selected object's silhouette. Use normalized left, top, right and bottom from the upper left. Front looks from local −Y, back from +Y, right from +X and left from −X. Check orientation first. Use transparent artwork to exclude covering props and backgrounds. Other objects in the scene do not participate in depth tests.
2. Choose a preset or use automatic detection from region, material and object labels. Presets include denim, canvas, knit, satin, leather, skin, metal, hair and plain. For a garment with existing seams, supply the swatch and views together to preserve painted detail. Omit the swatch for direct pattern transfer. The metric `median_error_255` describes swatch color only. `projection_error_255` compares the transferred area to its sampled targets.
3. Use `maps:true` for tangent normals, roughness and short-range ambient occlusion. The worker preserves existing custom roughness links and leaves AO as a separate packed image for export. Weave can be overridden. Use an sRGB image linked directly to Principled Base Color and optional matching Non-Color normal through Normal Map. Use one active 0–1 UV tile and byte images up to 16 MP. Generated maps reuse the original resolution.
4. Set `style` to an absolute DotSculpt style profile JSON or a skill containing a dotsculpt JSON block. You can also set `style_skill` relative to your Paintdrop profile. The live pass reads material overrides, painterly strength, stroke, quiet labels, folds and relief. Only data is interpreted. Full reconstruction retains the existing style guide workflow.
5. Optional **follow** watches one applied job up to 2K and 200k vertices. After a quiet interval following geometry changes it prepares another result for review, using the original input to avoid accumulating color and weave. Check the old job's `refresh` field for the new ID. Changed UVs, paint or material replacement can pause refresh. Use `unfollow` to stop.

## Collaboration, recovery and cost

One reusable background Blender process runs numerical jobs. It expires after 90 idle seconds. Jobs have a four-minute timeout and limits of 650k vertices and one million triangles. Keep editing during computation. Snapshot and commit still need Blender's main thread. Prefer Object or Sculpt mode with dynamic topology off, a local single-user mesh, and no shape keys for polish. Geometry commits require Object mode. Your own edits are saved along with the next change Paintdrop makes. Save the file normally otherwise.

Apply checks identity, affected vertices, masks, geometry-dependent projection and UVs. Overlapping edits can restart the job up to twice. A direct paint stroke protects corresponding texels and adjacent pixels. Major repaints require a fresh request. Applied patches and original input maps have four rotating local recovery records in `~/.paintdrop/recovery`. These are numerical snapshots, separate from a saved Blender file. Use `rollback` with the job ID during the session. File loads clear jobs, and old jobs expire as new ones arrive. Keep full reconstruction separate from live edits.

For fewer model round trips use `wait_ms` up to 15000 on submission or status. Only the MCP server waits. To advertise just the live character tools, append `--sculpt` after `paintdrop_mcp.py` in the client configuration. The default configuration retains all tools.

## What you need

- **Blender 5.0 or newer.** Paintdrop 0.2.0 was tested on Blender 5.3.1 for Windows.
- **Codex or Claude Code** with MCP enabled.
- **Python 3** on your PATH. Your client runs Paintdrop's small MCP server with it,
  using only Python's standard library.

## Install

1. **The Blender add-on.** Download `paintdrop-<version>.zip` from this
   repository's **Releases** page (don't unzip it). In Blender, open **Edit >
   Preferences > Get Extensions**, open the dropdown at the top right, choose
   **Install from Disk...** and pick the zip. Then make sure **Paintdrop** is
   ticked under **Add-ons**.
2. **The MCP server.** Register the server with your client using the actual path to your checkout. For Codex, run

   ~~~
   codex mcp add paintdrop -- python C:\path\to\Paintdrop\bridge\paintdrop_mcp.py
   ~~~

   For Claude Code, run

   ```
   claude mcp add --transport stdio --scope user paintdrop -- python C:\path\to\Paintdrop\bridge\paintdrop_mcp.py
   ```

   If `claude` isn't found (for example when you only use the VS Code
   extension), use the Claude Code executable that comes with the extension:
   `%USERPROFILE%\.vscode\extensions\anthropic.claude-code-<version>\resources\native-binary\claude.exe`.
3. **The skill** (recommended). Copy skills/paintdrop to ~/.agents/skills/paintdrop for Codex. It teaches the assistant the fast way to use
   Paintdrop: one context read, then whole requests in one batch. Copy
   `skills/paintdrop` into your Claude Code skills folder, `~/.claude/skills/`
   (on Windows, `%USERPROFILE%\.claude\skills\paintdrop`).

## Use it

1. In Blender, press **N** and open the **Paintdrop** tab. Paintdrop starts its local bridge automatically unless disabled in preferences. The panel defaults to **Codex** and follows the latest identified MCP client. Click the Connect button if the bridge is off.
2. Start a Codex or Claude Code session and ask it to use Paintdrop:
   - *"Use Paintdrop to create a test scene"*: reference tiles, the footprint and a
     scale model, from your profile. The **Test scene** button in the panel does
     the same.
   - *"Put a 4 by 4 plinth down, 0.14 tall, with a 12-sided drum on top and a
     window on each face"*
   - *"Add a purple parapet round the drum and a smoothly rounded dome"*
   - *"Show me the viewport"*
3. The assistant's actions appear in the Paintdrop panel. Use **Ctrl+Z** for scene edits. External files and feedback are separate.

**Voice:** use your system's dictation in Claude Code's input box: **Win+H** on
Windows, or press **Fn** twice on a Mac.

**Saving components.** When Claude Code builds something reusable, a **Save
this new component?** box appears in the Paintdrop panel with a suggested name,
catalog and notes. Edit them and click **Save component**. It's saved as a
Blender asset in `<asset folder>/<family>_kit.blend`. To see it in the Asset
Browser, add the asset folder as a library under **Edit > Preferences >
Assets** (in older Blender versions: **File Paths > Asset Libraries**).

## Project profiles

Out of the box Paintdrop uses generic settings: a 1-unit grid, a simple palette
and its own asset folder. To fit your project, write a profile and choose it
under **Project profile** in Paintdrop's preferences. A profile is a JSON file;
start from [profiles/example.json](profiles/example.json).

| Field | Meaning |
| --- | --- |
| `name` | Your project's name |
| `conventions` | Rules for Claude, one per line: units, style, what to avoid |
| `tile`, `footprint` | Your grid's tile size in Blender units, and a model's default footprint in tiles |
| `road_height` | Optional: the height a platform's top meets the ground at, shown in the test scene |
| `corner_inset` | Optional: models stay inside the corner cut \|x\| + \|y\| <= (width + depth) / 2 - inset |
| `lane_width` | Optional: a lane this wide up to the footprint in the test scene |
| `materials` | Palette: `"key": ["material name", "sRGB hex"]`. Claude picks materials by key |
| `asset_folder` | Your asset libraries, relative to the profile file |
| `default_family` | The library new components go into by default |
| `scale_model` | Optional: `{"file": "x.blend", "object": "name"}`, shown at true size in the test scene |

Paths in a profile are relative to the profile file. Leave out any field to use
its default.

## Good to know

- **Only your computer can connect.** The bridge listens on 127.0.0.1 and
  checks a random token. Its address is in `~/.paintdrop/bridge.json` while it's
  connected.
- **Scripts:** when no tool fits, Claude Code may run a short Blender Python
  script in your scene. Undo works, but save your file before big experiments.
- **Collections:** pieces go into the *Jarvis model* collection. The test scene
  goes into *Jarvis reference*, which is never saved as an asset.
- Claude Code usage counts toward your Claude plan's limits as usual.

## Develop

Run `python build.py` and install the resulting zip after each change. The build stages the engine alongside the live tools. Loading the raw source folder skips that step.

Run `python tests/run_tests.py` for isolated Blender and live worker tests, then `python sculpt/tests/run_tests.py --fresh` for reconstruction tests.

| File | What it does |
| --- | --- |
| `paintdrop/__init__.py` | Preferences, the panel and its buttons, the save box |
| `paintdrop/bridge.py` | Local MCP bridge and modelling rules |
| `paintdrop/session.py` | Runs client calls on Blender's main thread; the panel's log |
| `paintdrop/after.py` | The signal that a change landed, the chime, the automatic save |
| `make_chime.py` | Makes `paintdrop/chime.wav` |
| `paintdrop/tools.py` | The tools (schemas and code), including `batch` and `viewport_image` |
| `paintdrop/kit.py` | Materials and mesh builders |
| `paintdrop/profile.py` | Project profiles |
| `paintdrop/library.py`, `paintdrop/merge_asset.py` | Listing, appending and saving assets |
| `paintdrop/reference.py` | The test scene |
| `paintdrop/swatches.py` | Numbered colour palettes beside reference pictures (`reference_palette`, the **Colour palette** button) |
| `bridge/paintdrop_mcp.py` | MCP server for Codex and Claude Code |
| `skills/paintdrop/SKILL.md` | AI workflow skill |

### Release comparison

The optional `tests/bench_011.py` harness uses local character fixtures. See its invocation examples. Extract the 0.1.0 and 0.1.1 extension ZIPs into separate folders named paintdrop. Run the baseline first. The offline report separates measured texture fit, repeatable mesh perturbation recovery and new silhouette tracing. Timings vary by machine. No character assets are included in the release package.

## License

GPL-3.0-or-later (see [LICENSE](LICENSE)), as Blender requires of add-ons.
