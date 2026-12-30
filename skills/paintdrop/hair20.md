# Hair Studio

Choose an isolated head mesh in Object Mode. Keep the head upright in world Z. Use the face direction in the world rest pose. The default is -Y. A direction of +Y works for Elizabeth.

For a new hairstyle, start with the head.

```json
{"action":"quick","object":"Face","design":{"task":"hair_studio","mode":"hybrid","forward":"+Y","locks":24,"color":"#493453","triangles":9000}}
```

To take cues from existing hair, select the hair as the active mesh and name the isolated head in `head_mesh`.

```json
{"action":"quick","object":"Hair","design":{"task":"hair_studio","head_mesh":"Face","forward":"+Y","mode":"hybrid","length_mm":85,"depth_mm":5,"physics":true,"seed":2,"avoid":["Body"]}}
```

Review the preview, then repeat the same request with top-level `confirmed:true` and `since` set to its token. The response names a separate editable mesh in `groom`. Keep the original for comparison and hide it before rendering or exporting the new hair. For a small adjustment to an existing groom, use `hair_depth` or `lock` instead of generating another.

## Controls

| Setting | Purpose |
| --- | --- |
| `mode` | `sculpted` uses tapered solid locks, `hybrid` adds two UV-painted ribbons per lock, `realistic` adds five finer ribbons per lock. All use editable game meshes. |
| `locks`, `triangles` | 8–72 primary locks and a total groom budget of 1,200–55,000 triangles. The builder chooses segment and cross-section counts, including the scalp, cards and any crown curl. A budget too low for the requested locks fails before commit. |
| `length_mm`, `depth_mm`, `gap_mm` | Extension down the nape, depth of primary locks, and radial scalp offset. Smaller depth gives finer relief without narrowing the silhouette. |
| `seed`, `wave` | Reproducible length and part variations, with a sweep from 0 to 1. A contact retry can ease the wave or expand clearance slightly. Check `wave`, `extra_mm`, `spacing_mm` and `retries` in the preview. |
| `head_mesh`, `influence`, `crest` | With existing hair as guide, sample its upper volume and color. Adjust guide influence from 0 to 1. A distinct arch above the crown may produce one tapered curl. Set `crest:false` to skip it. The result is a new cut and can differ from the old silhouette. |
| `color`, `iridescence` | Override the sampled color with a hex swatch. Thin-film amount ranges from 0 to 1. Materials include packed root-to-tip color and alpha maps, directional highlights, and tangent alignment on the Hair flow UV map. |
| `avoid` | Additional rest-pose obstacle meshes such as a collar. The tool checks surface contacts with the head, the new groom itself and these named meshes. Review the posed result separately. |
| `bones`, `physics` | On a rig, override head mapping with `{"head":"HeadBone"}`. Enable physics to add a Cloth modifier after the armature with a graded root pin group. The new object inherits the head bone. |

## Review

Check the forehead, ear clearance, rear hem and separation between cards. Tune dynamic tips by painting `PD | Pinned roots` and play from the first frame. Add collision modifiers to the relevant body or clothing meshes for motion. The creator leaves other objects untouched. Check hair against accessories in motion before approval.

When exporting, select only the wanted groom and its rig, use the active scene and exclude hidden meshes. The GLB carries mesh skinning and packed textures. Blender cloth simulation, thin film and anisotropic response need corresponding game-side support. Review transparent card sorting and two-sided shading in the target engine.
