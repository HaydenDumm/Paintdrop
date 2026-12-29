# Character Tools in Paintdrop 0.1.8

Open the 3D View sidebar with **N**, then **Paintdrop → Character Tools**. Finish brush strokes and switch to Object Mode. Work in local +Z up, X across the figure, with applied object scale. Keep sculpt resolution until export.

## Drawing and posing

In **Paintdrop ? Draw on Model**, type an optional note, choose a mode, then click the drawing button. Click once for a pin or drag to trace a line. Release to save one mark, or press Esc to cancel. You can edit recent notes in the panel, hide the overlay and remove individual drawings. Save the blend file. Annotations live on the scene and stay out of exported meshes and textures. The assistant reads them on request.

- **Surface** records mesh triangles and barycentric coordinates. It follows ordinary sculpting, shape keys, transforms and rig poses. Start on the visible layer or check **Active mesh only**. A stroke stays on its original mesh and ends at the first miss. Use another stroke to mark a second piece.
- **Contour** traces a proposed outline in the view plane through the first hit. Drag beyond the object to indicate where fabric or a silhouette should extend. Only the first point locks to the surface, and the remaining points retain their local offsets. Review a contour from the drawing angle.
- Use a single viewport and stable topology in Object or Sculpt Mode. Disable Dynamic Topology first. After a remesh, modifier stack change or subdivision change, redraw marks whose face IDs no longer match. Use up to 128 stored marks per scene, each sampled at up to 128 points.

```json
{"action":"marks"}
{"action":"marks","object":"Cloth_trousers","design":{"id":"replace-me"}}
```

The first call returns summaries of the eight most recent matches, newest first. The second returns the evaluated local curve, original view direction and frame. For all attachment coordinates include `"anchors":true` inside design. Treat note text as the artist's annotation. Confirm the intended change from the conversation before editing. Check the pose and the current mesh, since a point on a posed garment can have different coordinates on the rest mesh.

Select the rigged body in Object Mode with the armature in Pose Position. In a neutral pose choose **Fit Heels or Restore Flats**, choose a bound sole if needed and start around 15?22 degrees. It rotates both foot bones, counter-rotates toe bones or blends a forefoot key on mapped feet and shoes, and applies one vertical offset to keep the support point grounded. A single-root rig is preferable. Use applied scale and upright +Z. Set zero to reset. This fits a stance to the shoe model you supply. Review IK, very tall shoes and walking animation separately. **Offset a Joint** uses an armature-space axis and an additive, reversible rotation on one bone.

```json
{"action":"quick","object":"Body","design":{"task":"heels","degrees":22,"sole":"Cloth_boot_soles"}}
{"action":"quick","object":"Body","design":{"task":"tilt","bone":"head","axis":"X","degrees":-6}}
{"action":"quick","object":"Cloth_top","design":{"task":"drape","body":"Body","tension":0.65,"weight":0.45,"looseness":0.2,"thickness_mm":1.4}}
```

Use the preview's `since` and `confirmed:true` for the same quick edit. Refresh the preview if the artist has changed the geometry or pose.

## Fitting on a copy

Select the relevant clothing and body, leaving the body active. Use **Anatomy and Quad Cage on Copy** with only the deforming hip layers selected, such as the trousers. Optionally specify the face mesh, paired eyes and a separate hand mesh. Choose **Creature anatomy** for named nonhuman parts. Use **Keep Reviewed Copy** after the job finishes.

For precise control, place this design in a JSON recipe, select its named objects, and call Studio. Paths in the recipe are relative to its file. Remove sections you don't need.

```json
{
  "design": {
    "anatomy": {
      "hips":true, "layers":["Cloth_trousers"], "quads":3500,
      "guides":true,"face":"Face","eyes":["Eyeball.L","Eyeball.R"],"hand_mesh":"Body_hands"
    },
    "checks":[["Body","Cloth_trousers"],["Cloth_trousers","Cloth_belts"],["Body","Cloth_top"],["Cloth_top","Cloth_jacket"]],
    "motion_file":"motion.json",
    "drape":{"follow":true,"compression_mm":8,"tension":0.6,"looseness":0.2,"weight":0.45,"thickness_mm":1.4},
    "views":[{"reference":"costume.png","layout":"turn_left","view":"front"}],
    "surface":{"targets":["Cloth_jacket","Cloth_trousers","Hair"],"kinds":{"Cloth_jacket":"leather"},"strength":0.8,"transfer":0.7}
  }
}
```

```json
{"action":"studio","object":"Body","design":{"selected":true,"recipe":"D:/Studies/studio.json"}}
{"action":"status","job":"replace-me","brief":true}
```

- **Anatomy** adds graded region groups. Supply `type: "creature"` and optional `regions` entries with object, name, local center and radii for unusual body plans. Use a rig with mapped hips and upper legs for thigh correction. It samples evaluated skin and clothing in flexion at 38, 64 and 90 degrees, solves the forward roll under edge-length constraints and drives the corrections separately on each side. Set `roll` to `subtle` for a softer response. Check knee lifts from front and side. This follows the [pose-space deformation approach](https://www.skinning.org/example-based.pdf).
- **Topology** leaves high-resolution keyed meshes intact. Hidden quad cages, facial patches and digit loops support manual retopology. Exclude them and the hidden clothing support meshes from export. Check boundary loops, UVs and animation weights before using any guide in production.
- **Garments** use the supplied inner/outer pairs, or infer supports from `drape.garments`. Use `drape.supports` to override an ambiguous order. Existing cloth panels use simulation settings, and stable meshes use rest-space binding and pose keys. Sculpt the support Basis with stable topology. Set `belts:false` to disable belt relief or adjust `belt_mm` and `belt_turn_mm` for high kicks. Check occluded regions and unrelated poses. Crossing counts measure triangle pairs, including hidden ones. Low counts do not guarantee a clean silhouette.
- **Baking** freezes garment fit on the detached copy with `drape.bake:true`. It runs by default for modeled panels and thickness shells needing stable topology. Set `target` inside drape to budget participating geometry at export, include every export mesh, and review the result. A live simulation cannot be frozen without choosing a frame. Keep the editable source.
- **Materials** accept `skin`, `hair`, `fur`, `fabric`, `denim`, `leather`, `metal`, `satin` and `knit`. Name targets explicitly to limit edits. Use `surface.style` with a compiled style JSON or the game's style skill. The current profile supplies a default. `delight` controls lighting removal and `detail` scales relief. The fitter supports simple single-tile UV materials or direct reconstruction vertex colors. It preserves authored shader inputs and reports skipped custom networks. Inspect per-material diffuse color error and samples in validation.json. Lighting, occlusion, normal maps and roughness need a lit render for evaluation.
- **Reconstruction** from a fresh project uses the original images and any supplied annotations. Disable automatic hanging cloth or forelock detection with `"drapery":false` or `"fringe":false` in recognition.json. The CLI baseline `reconstruct sheet.png --no-prior` disables both and skips the Juno anatomy prior, while retaining the procedural silhouette and mesh solver. Raw output needs human review before rigging.

## Keep a comparison copy

Use **Save Versioned Copy**, choose the parent folder of your version library, and confirm. Paintdrop creates a subfolder for the extension version. It adds a number on name collisions and leaves the working file open. Pack external textures first for portability. This copies the whole Blender project, including hidden objects.

After **Fit Bones on Rigged Copy**, wait for the job and use **Keep Reviewed Copy** in the same panel. It stores the model and validation report. Keep them before opening another scene, closing Blender or evicting the temporary job. To archive the extension and source as well, run the command in the [README](README.md). Ask which comparison models to keep at each release.

## From a body to a shirt

For a rigged humanoid choose **Make Fitted Shirt** on the active body and pick **Vest**, **Short sleeves** or **Long sleeves**. Paintdrop derives the panel from shoulders, hips and arm weights, then retains the largest connected piece. For a custom cut select a panel or paint a mask instead. Inspect the neckline and armholes before playing the cloth solver.

Choose cotton, denim, leather or silk. These presets tune mass, bending, stretch, compression, shear and new fabric shading. Supplying an existing material preserves its shader. **Raised seams and hems** adds a front/back seam estimate, the **PD seam** mask and the **PD fold** thickness mask. Automatically generated cuts also get a smooth rim and a continuous strip of quads. Change its width with `trim_mm` in a quick shirt design, from 1 to 14 mm. Fold peaks can reach 1.75 times the requested fabric thickness. Paint PD fold to change this profile. The modifier's thickness is the peak value. Keep the garment single-layer until the simulation is settled.

1. Start from a stable, single-user mesh in its rest fit. Select the faces the fabric should cover in Edit Mode. Leave openings at the neck, cuffs and waist. Tab back out.
2. Click **Make Fitted Shirt**. Optionally choose an existing material or a saved body mask. For an existing garment, choose an open, single-surface panel in the dialog with the body active. The panel should have no thickness and share the body's rig or both should be unrigged. Hide the original panel after creating the copy.
3. For soft cloth, start around 0.2 tightness, 4 mm ease and 1.2 mm thickness. For a fitted top try 0.8 tightness and 1 mm ease. Leave **Simulate cloth** enabled to see gravity, bending and collision. Start playback on the first frame. A dense sculpt can make simulation expensive. Use a lighter panel under 40,000 faces.
4. Select the shirt in Object Mode to change shell thickness, hem gap or **Adjust Shirt Tightness**. Use Weight Paint on **PD hem** for the final edge lock, **PD pins** to hold fabric during simulation and **PD fit** to pull fabric toward the body before simulation. Tuning preserves painting that differs from the previous generated mask. Free any baked cache and replay from frame one after edits. Changing the body's topology requires a new fit.
5. For a rigged export, select the outfit, then the rigged body last. Use **Fit Bones on Rigged Copy**. Zero settling frames captures the rest fit without simulating. Try 12–24 to settle under gravity in the worker. The frozen shirt retains its armature, UVs, hem material and thickness. Inspect the result in motion. The live setup stays in your source file.

The live stack follows the body in rest space, skins once, uses masked Shrinkwrap, simulates cloth with a body collider, reapplies the masked hem and adds thickness with Solidify. A collider remains on the body after deleting a simulated shirt. Remove it manually if other clothing no longer needs it. A separate body and shirt can still touch during rapid motion. The rig copy freezes cloth in rest pose and does not transfer Blender physics to the game.

## Faces and eyes

Select the head and choose **Shape Face and Eyelids**. Pick both eyeball objects. They anchor the proportions. Choose natural, stylized or angular shaping. Start with reduced strength on a finished character. Check the jaw from three quarters, the eye silhouette from the side and blinking from the front. There is a shape slider to dial the change back. Keep the eye setup centered and upright. The operation needs modeled lids to produce a convincing blink.

The tool adds relative keys for the face and up to 13 expression channels. These include left and right blink, squint, brow lift, brow compression, smile and frown plus jaw opening. Compatible existing keys are reused. Use **Import Expression Scores** for one local face blendshape JSON result. Only matched channels are updated. Set unwanted values back to zero between poses. Mouth opening on sealed topology is an approximate jaw motion. Teeth, lip separation and an oral cavity need authored geometry.

For a reference-driven fit, use the existing face trace workflow. Supply the detector output in `face.front.landmarker` or use `face.front.landmark_file` with a local JSON path. When the trace itself lives on disk the relative path starts in its directory. Provide `image_size` as [width, height] in pixels. Use a frontal upright view. Set `height_mm` to the measured distance between the chin and upper forehead anchors (152 to 10) and `origin_mm` to the local chin. Review `face_measure` before `face_fit`. Manually traced curves override detected points. Inspect stylized eyes, hair coverage and the jaw before applying. `face_eyes` changes topology and requires a reviewed trace and explicit confirmation. Its top-level `eyes.iris_fraction` controls iris diameter as a fraction of the lid width from 0.20 to 0.85. Traced irises take precedence over style defaults. Use `look` on existing eyeballs for material adjustments.

The importer reads normalized MediaPipe-style results locally. It does not run a detector or upload photos. The 468-point face mesh supplies the outlines. The optional extra ten points give iris locations. The [Face Landmarker guide](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) describes the detector and the [connection map](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/python/solutions/face_mesh_connections.py) documents the point indices. The separation of identity, expression and jaw response draws on [FLAME](https://flame.is.tue.mpg.de/). No FLAME data, pretrained weights or detector runtime ships with this release.

## Attached hair

On a single-user hair cage without shape keys select 1–12 separated triangles or quads in Edit Mode. Tab back and use **Extrude Hair Locks**. Pick a face or head as the optional obstacle. Work from the largest shapes inward. Select side faces of a previous lock for smaller branches. Each extrusion replaces the root face, shares its rim, tapers and inherits weights, material and the local UV patch. Check stretched UVs before painting individual highlights. Automatic lift can retry at +2, +5 and +9 mm. Unresolved collisions reject the proposed change. This checks new geometry against the rest cage and named obstacles. Check evaluated mirrors, subdivision and moving hair separately. Undo in Object Mode to revise the last extrusion.

For the underlying techniques, see this [stylized hair demonstration](https://www.youtube.com/watch?v=7kTTDlYM19U), [Blender cloth pinning](https://docs.blender.org/manual/en/5.0/physics/cloth/settings/shape.html) and [armature deformation](https://docs.blender.org/manual/en/5.0/modeling/modifiers/deform/armature.html).

## Rigging and motion

**Check Rig** reports bone coverage, unweighted vertices, reversed Paintdrop fingertips and suggested thigh offsets. **Add Shoulder and Hip Response** installs an underarm fold, pose-driven shoulder and hip keys and a localized smoothing modifier. The default response is attenuated on a body already used by live clothing guides. Review the arm-up, crouch and two-sided stride poses. A body already using these correctives should be adjusted through its existing keys.

**Fit Bones on Rigged Copy** runs in a separate Blender process. Select body and relevant parts with the body active. Thigh pivots use bilateral leg cross sections and a default 6 mm adjustment cap. Automatic fingertip repair targets terminal Paintdrop bones. Enable secondary bones for missing breast and glute roots. Check weighting on nearby garments, especially existing user meshes. Use explicit masks and chains for hair. For custom rigs map semantic names in `design.bones`. Use `forward` of +Y or -Y for an unusual rig. Rest changes require retesting existing animation.

Paintdrop marks the thigh pivots it has adjusted. Subsequent exports preserve those positions. For a new fit after an intentional body change, pass `design.joint_fit` as an object with `refit` set to true. Rebuild existing transferred shape keys from the editable source when changing the deformation profile.

## Short calls for Codex and Claude

With Blender connected, append `--quick` to the existing `bridge/paintdrop_mcp.py` server command and reconnect. This advertises only compact scene context and the Paintdrop dispatcher on a compatible installation. Leave the flag off for the general Blender tools. Use compact context once. With the compact server, put unusual parameters like `parts`, `face`, `trace` or `eyes` under `params`. With the full server, send them at the top level.

The first call below only suggests a tool. For a known goal go directly to the relevant preview. For quick edits, repeat the same object and design with `confirmed: true` and the returned `since`. If the stamp has changed, review the new preview before writing. A preview returns measurements, with no visible deformation. Rig jobs return a job ID. Use status and keep the output before it expires.

```json
{"action":"quick","object":"Face","region":"refine the jaw"}
{"action":"quick","object":"Face","design":{"task":"face","eyes":["Eyeball.L","Eyeball.R"],"style":"stylized","strength":0.7,"tilt":0.004}}
{"action":"quick","object":"Face","design":{"task":"expression","scores":{"eyeBlinkLeft":0.9,"mouthSmileRight":0.25}}}
{"action":"quick","object":"Hair","design":{"task":"lock","faces":[145],"avoid":["Face"],"auto_lift":true,"length_mm":36,"lift_mm":8}}
{"action":"quick","object":"Body","design":{"task":"shirt","group":"Shirt area","material":"Linen","rings":2,"tightness":0.22,"physics":true}}
{"action":"quick","object":"PD Shirt","design":{"task":"tune","tightness":0.72}}
{"action":"quick","object":"Body","design":{"task":"rig_audit"}}
{"action":"quick","object":"Body","design":{"task":"joints","strength":0.6,"fold":0.55}}
{"action":"rig_copy","object":"Body","params":{"parts":["PD Shirt"]},"design":{"settle_frames":12,"joint_fit":true,"response":true,"extended":true,"response_parts":["PD Shirt"],"clearance_pairs":[["Body","PD Shirt"]],"checks":[["Body","PD Shirt"]]}}
```

For a new unbound character use `rig_copy` with `design.skeleton.joints`. Supply XYZ points in the body's local Blender units for hips, spine, chest, neck, head, crown, uarmL, farmL, handL, palmL, thighL, shinL, footL and toeL. Supply the R equivalents for asymmetrical bodies. Missing right landmarks mirror around the pelvis. Supply `skeleton.fingers.L` as five arrays of four points each from knuckle through tip. Optionally set R as well. Assign rigid parts by object name in `skeleton.rigid`. These are initial smoothed weights based on the four closest influences. Check fingers individually and paint where surfaces are close.

A secondary-motion example follows. Replace every coordinate and name to match the rig. Points are rig-local. Use a vertex group on the named hair object to restrict chain weights. For hair alone set regions to an empty list. Restrict motion to unconnected roots without constraints. Spring baking uses the source animation in the worker and writes an action with bounded translation on the copy. It needs an animated parent to show lag. It adds no runtime game simulation.

```json
{"action":"rig_copy","object":"Body","params":{"parts":["Hair","Dress"]},"design":{"secondary":{"parts":["Body","Dress"],"regions":["breast","butt"],"chains":[{"object":"Hair","name":"locksL","group":"Fringe.L","parent":"head","points":[[0.06,0,1.74],[0.07,-0.03,1.67],[0.08,-0.04,1.61]]}]},"springs":{"bones":["breastL","breastR","buttL","buttR","locksL_0"],"start":1,"end":60,"limit_mm":12}}}
```

For outfit fitting, list skin then clothes in each clearance pair, ordered inside out. Include the same pairs in checks. Extended fitting trains additional high-angle poses. A lower count of intersecting triangles does not prove clean silhouettes, collision-free animation or compatibility with a game exporter. Compare the saved file in Blender, inspect skipped bones and test actual gameplay clips. Run `tests/pose_sweep.py` in a background process against a comparison file with a sibling `settings.json` containing its rig request. It writes a new `sweep.json` to that folder.

## Studio reviews

In Object Mode select the meshes to review. Make the body active when using a rig. Open **Compare With Reference**. Supply a front image, an aligned front/profile/back sheet or a recipe. Choose the profile by the direction its nose points. A three-view sheet needs clear vertical gaps. For a head sheet select just the head and related meshes. To study an asymmetric character or a busy backdrop, supply explicit crops and anchors in a recipe.

The default image comparison leaves the model unchanged. **Allow corrections on active mesh** enables a bounded shape and color pass on that mesh in an isolated copy. Recipes set their own permissions. **View Sheet Comparison** opens the packed proof in the Image Editor. Return to the 3D View with Shift+F5. Use **Keep Reviewed Copy** while the job is current. The saved model includes the selected objects and rig. Keep the whole working file separately.

Each row shows the reference, rest mesh before the sheet fitting step, proposed result and overlay. Blue indicates a gap, orange indicates extra area and light gray indicates agreement. The proof samples UV base colors or material colors without lighting. Custom shader networks use a color-map approximation and stay read-only. Live cloth, hair cards with alpha, normal maps and lighting need separate rendered review. The report records camera bounds, silhouette intersection over union, mean absolute RGB error on matched pixels, unmatched areas and crop locations. High scores can hide depth errors.

**Review after edits** monitors the selected meshes in this file. It waits for a quiet interval in Object Mode, coalesces changes and runs at most once every eight seconds. Follow-up reviews only compare references. They skip motion, topology and hair generation. A full job queue delays a review. Use Keep on any results you need, then dismiss an old result to free a slot. Replacing the object or opening a different file ends the watch. **Stop Automatic Reviews** leaves completed jobs available. No automatic review applies changes to the open project.

### Recipes and approval

Save a local JSON file like the following. Relative paths start at the recipe folder. Select Body, Hair, Face, Jacket and Jeans together with Body active. Substitute actual object and bone names, image paths, facing direction and pairs. Omit any section you don't need. The motion file is optional.

```json
{
  "profile": "hero-paint",
  "forward": "+Y",
  "views": [{"reference":"costume.png","layout":"turn_left"}],
  "auto": ["Hair"],
  "paint": ["Jacket","Jeans"],
  "limit_mm": 3,
  "color_limit": 0.12,
  "hair": {"object":"Hair","scalp":"Face","avoid":["Face"],"reduction":0.4},
  "loops": true,
  "volume": true,
  "relax": true,
  "wrinkles": {"Jeans":{"fabric":"denim"},"Jacket":{"fabric":"leather"}},
  "checks": [["Body","Jeans"],["Body","Jacket"]],
  "correct": true,
  "samples": 6,
  "motion_file": "motion.json"
}
```

For single views use `{"view":"front","reference":"body.png","crop":[0.04,0,0.35,1],"center":0,"anchor":0.5}`. The normalized crop runs from upper left to lower right. Center is the signed horizontal world coordinate at the anchor fraction. An explicit `frame` of left, bottom, right and top in world units locks framing across revisions. Use `ignore` rectangles relative to the crop for labels or accessories. Adjust `threshold` for a pale subject. Use up to four views and a resolution of 128 to 768 pixels. Prefer an isolated figure with transparent background. Keep front and profile aligned.

Use `fit` for geometry, `paint` for tint and `auto` to let the measured discrepancy choose either on named meshes. Geometry requires a silhouette gain without loss on any camera or an increase in the specified `protect_pairs` at rest. Color adjustments stay within the gain limit, lower overall error, and guard each scored angle. Optional `masks` maps mesh names to a group and/or protect group. Use `show` to exclude props. Unmatched areas need inspection. The fitter cannot invent missing body parts. `max_triangles` rejects a copy over budget and includes hidden meshes. Counts cover base mesh triangles before modifiers.

Example requests for the regular MCP interface follow. For the compact interface move `parts` under `params`. Omit watch unless continuous reviews are wanted.

```json
{"action":"studio","object":"Body","parts":["Face","Hair","Jacket","Jeans"],"design":{"recipe":"D:/Study/review.json","watch":true}}
{"action":"status","job":"TOKEN","wait_ms":5000}
{"action":"proof","job":"TOKEN","design":{"focus":0}}
{"action":"studio_watch","design":{"mode":"stop"}}
```

Use the returned job token. Omit focus to request the entire proof. A completed review links to the copy, report and proof. Preserve the files before opening another scene, canceling or filling the four-job cache. To share approved correction limits, specify a profile and use **Remember Approved Settings** or send `{"action":"feedback","job":"TOKEN","confirmed":true}` after user approval. Each approval updates the running fit, color or clearance limits for that profile. Explicit settings override the learned defaults. No images, geometry or model weights are stored in preferences.

### Movement and construction

**Optimize Hair on Copy** tries progressively lighter reductions on an unkeyed cage. It checks front, side and top silhouette IoU at fixed scale. The default minimum is 0.984 per view. Use `min_iou` to adjust. An optional head mesh supports a continuous rooted scalp. The reported triangle count includes this foundation and excludes separate cards. For identical details at lower cost, preserve painted broad locks and align the UV V axis with the strand direction. The material pass adds directional roughness and anisotropy. Use `avoid` for layer guides. Check the contact counts as some roots intentionally enter the scalp. To model a lock, select separated faces and choose **Extrude Hair Locks** with up to two forks. A blocked extrusion retries with more lift when enabled and rejects unresolved collisions.

**Joint and Hand Pass on Copy** inserts local support rings at elbows and knees and adds driven bend corrections. Open seams are reported separately. Enable **Reduce extreme shoulder and hip stretch** for a local length solve. Check raised arms and crouch after cutting. Use an independent body cage with relative keys and a fitted rig. A hand pass needs existing weighted digits with three segments on each finger. Map `handL`, `handR`, `fL0_0` through `fR4_2` in `bones` for other naming schemes. Nail patches require all surface probes to hit. Review skipped digits, especially on stylized hands. Use `nails:false` for gloves.

For animated clearance list each inner mesh first, then the outer surface in `checks`. Use compatible rigs and fixed topology. Freeze simulated garments with the rig-copy workflow first. Optional `anchors` names outer restraints such as belts. `contact_lining_mm` and `flex_mm` opt into local body insets on the copy. Both default to zero. The former affects rest skin and the latter drives pose-dependent corrections. Check exposed areas before accepting. `clearance_mm` caps an individual garment adjustment. Multiple controls can overlap. Wrinkles follow edge compression measured in the training poses. Try `height_mm` for the relief and `max_folds` for the number of controls per part.

Motion samples are an object with one to 240 frames. Use Blender bone-local rotations for `local`, model-axis deltas for `model` or Godot Y-up rotation deltas for `godot`. Supply WXYZ unit quaternions, without rest rotations or translations. Example with two frames follows.

```json
{"space":"local","frames":[{"label":"rest","rotation":{"thighL":[1,0,0,0]}},{"label":"step","rotation":{"thighL":[0.965926,0.258819,0,0]}}]}
```

The four contact totals cover neutral, synthetic poses, alternating clip samples used for fitting, and interleaved validation samples. With correction enabled, each group and each named pair total is checked before keeping the fit. A rejected outer correction is removed before trying a full rollback. Validation participates in selection. Counts measure intersecting triangle pairs. Mesh density, deliberate contact and hidden layers affect this metric. Test the exported rig in your engine separately, including driver baking and contacts between sampled frames.
