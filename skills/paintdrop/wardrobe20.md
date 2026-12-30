# Smart garments in Paintdrop 0.2.0

## In Blender

Select the body in Object Mode and open **Paintdrop → Character Studio → Garment**. Choose a cut, fabric and color. **Hem stitches** adds an editable cuff strip with painted thread. **Simulate** adds Cloth and a body collider. Leave simulation off for a quick fitting.

- A mapped standing rig supports **Tee**, **Vest**, **Long**, **Shorts** and **Trousers**. For a hand-cut panel, select connected faces in Edit Mode, return to Object Mode and choose **Selection**.
- Use the same body for each cut. Type the lower garment's exact object name under **Outer layer over**. The outer panel uses extra clearance, checks for crossing triangles and projects onto the lower garment as it moves. The vest opens its armholes for the lower sleeves.
- Choose the garment and **Refit** to adjust its distance from the body, nominal wall thickness and tightness. The fabric follows body edits in rest space. A second wrap keeps the hem in place. Tight bends reserve space for both sides by reducing local thickness and anchoring the cloth. Paint **PD pins** or **PD fit** to override the default weights.
- **Material** changes the active slot independently of the simulation. Use a fabric swatch image or a hex color. Unrelated slots and materials shared by other garments stay intact.
- Start playback from the first frame. Free baked simulations before refitting. Replay after editing the body or cloth. Inspect sleeves, hips and the rear of the garment in motion.

## Compact calls

Use `action: quick`, name the object and send a design. Preview first. Confirm using the same request with `confirmed: true` and the preview's `since` token. Start again if the surface, fit or reference changes.

```json
{"action":"quick","object":"Body","design":{"task":"garment","pattern":"tee","name":"Linen","fabric":"cotton","color":"#E9D4AA","physics":true,"self_collision":true,"stitch":true,"tightness":0.85,"gap_mm":2.8,"waist":0.19}}
{"action":"quick","object":"Body","design":{"task":"garment","pattern":"vest","name":"Vest","support":"Linen","fabric":"leather","color":"#553737","stitch":true,"gap_mm":10.5,"waist":0.087}}
{"action":"quick","object":"Body","design":{"task":"garment","pattern":"trousers","fabric":"denim","board":"Palette | Ref | Huntress","swatch":6,"waist":0.13}}
{"action":"quick","object":"Linen","design":{"task":"outfit_fit","gap_mm":2.8,"thickness_mm":1.1,"tightness":0.82}}
{"action":"quick","object":"Vest","design":{"task":"textile","fabric":"leather","reference":"C:/art/jacket.png","crop":[0.2,0.3,0.27,0.39],"style":"painterly"}}
```

Each line is a separate call. Pick one color source per design. A palette uses a numbered swatch. A reference uses a crop around one material. The sampled light and dark tones control pigment variation. Existing colors remain editable in the shader. `style` accepts `painterly`, `natural`, `realistic` or a compiled JSON style profile. Use 128, 256 or 512 for `resolution` to set the size of the repeated tile. New panels generate fabric UVs, a tangent normal, a roughness and metallic map, and a color texture. Legacy meshes retain authored UVs. The fallback for a mesh without UVs uses directional projection.

## Reference cuts

```json
{"action":"quick","object":"Body","design":{"task":"garment","reference_mask":"C:/art/vest-mask.png","mask_crop":[0.04,0.02,0.35,0.97],"fabric":"cotton","color":"#335172","trim":true}}
{"action":"quick","object":"Body","design":{"task":"garment","pattern":"tee","trace":true,"reference":"C:/art/character.png","crop":[0.14,0.32,0.16,0.35],"mask_crop":[0.04,0.02,0.35,0.97],"tolerance":17}}
```

Use an orthographic view aligned to the body mesh. `mask_crop` encloses the body in the source image. Crop coordinates are fractions from the left and top, followed by right and bottom. `reference_mask` accepts an opaque white-on-black pattern or a cutout with transparent background. With `trace`, sample a material with `crop` and let its chroma guide the cut. `tolerance` sets the color tolerance from 2 to 60. This projects through the body and keeps the largest connected panel. Check occluded areas manually. Provide `view` as front, back, right or left and optional `mask_frame` in local mesh coordinates, ordered left, bottom, right, top. Front looks toward +Y.

For an exact cut, use `pattern: selection` and `group` with a painted vertex group, or `faces` with polygon indices. Use `trim: true` for a continuous rim, or leave it off for an irregular mask. The panel must be open, manifold and at most 40,000 polygons. Select a full sleeve or waistband, including the back.

## Limits and verification

A contact report counts intersecting triangle pairs in the evaluated pose. Inspect any residual crossings. The guard declines changes that increase tested crossings or displace the shell over 12 mm. A tighter inner garment and larger outer clearance can help with long simulations. Large gap changes, large thickness changes and multi-layer refits also check for regressions before accepting the edit. Set `verify_fit: true` to check smaller edits. Refit checks count self intersections for shells with up to 60,000 triangles.

## Rigid armor

By default `armor` produces a nonsimulated metal shell using the body?s skin weights. For articulated armor, cut a separate patch per joint and set `rigid_bone` to one deform bone. Start in the rest pose. For example, select a forearm by its group and make a rigid bracer.

```json
{"action":"quick","object":"Body","design":{"task":"garment","pattern":"selection","fabric":"armor","group":"farmL","rigid_bone":"farmL","gap_mm":3,"trim":true}}
```

The panel keeps an editable Solidify shell and a link to the rest body. After fitting, all vertices move with the chosen bone. Each joint needs play room. Inspect overlaps during animation. Recut the plate or edit it directly when changing fit.

In the gallery, **Wardrobe.blend** contains the editable study. **Wardrobe.glb** contains the three isolated garment meshes and their skeleton. The study uses Elizabeth’s existing character rig. The GLB was frozen at rest and tested independently of the game.
