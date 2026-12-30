# Check a garment for visible skin

Start in Object Mode. Name the body and garment meshes. Include overlapping layers such as the belt in `occluders` if they should hide contact. Omitting them measures the requested pair alone.

```json
{"action":"poke","design":{"body":"Body","garment":"Vest","rig":"Rig","poses":["run","arms","crouch","twist","turn"],"occluders":["Belt"]}}
```

The job runs on a background snapshot. Poll `{"action":"status","job":"wd-…"}`. On `ready` inspect `result.poses`, `result.worst` and `result.picture`. The PNG shows the worst pose from the affected skin normal, with visible protrusion in red and a detail panel when there is a hit. Positions are world XYZ in Blender units. Area and depth use the scene unit scale and are in mm² and mm. The worst pose has the largest visible area, with depth breaking ties. Its location is the deepest measured sample in that pose.

- Rest is included automatically. Set `frames` to a list of integer timeline frames for authored motion or use `poses` for the same synthetic poses as `pose_check`. Map atypical rigs with `bones`. Missing preset bones fail the test. The combined limit is 24 additional samples.
- `group` restricts analysis to triangles with all three vertices above 0.5 weight in a named body group. Use `cover_gaps:true` with this group to count exposed openings with no cloth behind them, including missing panels. Keep cuffs and intentional openings outside this group.
- Defaults are `max_mm:20`, `tolerance_mm:0.05`. Set `double_sided:true` for reversed single-layer cloth. Use outward-facing body normals. Include up to six explicitly named occluding meshes.
- The estimate sums equal-area subtriangle samples with extra resolution at garment intersections. A sample is visible if its outward normal ray clears the skin, garment and specified blockers. Tangential views, grazing openings, nonuniform mesh density, transparent materials and very thin overlapping surfaces can disagree with a render. Check the proof. Existing active masks affect the evaluated surface.
- The recommendation is a starting point. Up to 15 mm² gives `nothing`. At 2,500 mm² or more, over 2.5 mm deep, or with gap coverage enabled, larger exposures suggest `mask`. Other cases suggest `slim` using the peak depth across poses plus 0.05 mm rounded up to tenths.

## Optional correction

Apply only after reviewing the preview and receiving approval. Use the job's unchanged revision.

```json
{"action":"apply","job":"wd-…","confirmed":true,"since":"…"}
```

A Mask or normal Displace modifier works on the union of touched triangle vertices. No base vertex is moved. Coarse polygons can extend beyond the visible spot. Check the resulting fit by running the poses again. Mask policy defaults to `export only`. Specify `policy:"while worn"` at submission for eye-toggle visibility. Slimming stays active until you disable its modifier.

A mesh shared by multiple objects, including a private rest guide, requires an existing `apply_group` at submission. The group must fully weight every touched vertex. The correction follows the **whole** group, so inspect its boundaries first. Shape changes and changed vertex indices require a new measurement. Changes in evaluated body topology disable automated correction. Slimming requires positive uniform object scale.

## Quality Inspector

Declare intentional geometry on the part as a JSON string custom property named `pd_intended` or supply the same object for this call only under `design.intended`.

```json
{"action":"quality","object":"Vest","parts":["Rope"],"design":{"occluders":["Jacket"],"intended":{"hems":"OpenEdges","solid_materials":["Flat Brass"],"contacts":{"Rope":"Tucked"}}}}
```

Open edges are allowed only when both vertices are tagged above 0.5. Contact exemptions require all three vertices of the evaluated source triangle to be tagged and unchanged source topology. Collapsed UVs are allowed only on listed material slots without image texture nodes. Nonfinite UVs remain faults. `intended` counts accepted edges, triangles and contact pairs separately. `affected_vertices` counts vertices still flagged. An explicit issue selection sets selection flags on the named mesh and leaves the artist's mode unchanged.

`contact_details` includes crossing counts and up to 256 sampled triangle pairs per target. Depth approximates penetration at crossing triangles from nearest-surface distances. `visible` indicates at least one sampled crossing with an unobstructed exterior direction. A fully nested object can have zero crossings. Use `poke` for actual coverage estimates. The clothing contacts action and the JSON report from `pose_check` also include these estimates. `pose_check` retains its numeric `pairs` field and adds `pair_names`.
