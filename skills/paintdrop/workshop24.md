# Workshop 0.2.4

Everything goes into `design`. Unknown fields are refused with the list of known ones. `picture`, `compare` and `check` never change the scene: hidden parts, selection, poses and the artist's view come back, also after an error. The others show what they would do first and act with `confirmed=true`. `rebuild` acts at once, because its list was confirmed before.

## Look

```json
{"action":"picture","design":{"parts":["Hero*"],"angles":["front","three","left","back"]}}
{"action":"picture","design":{"parts":["Hero*"],"center":[0,0,1.4],"size":0.6,"angles":[25]}}
```

- `parts`: names, `*` patterns or collection names. Without parts: the character's brief, else several selected meshes, else everything visible. `hide` takes the same.
- `angles`: degrees around the figure (0 front, 90 its left side, 180 back) or `front`, `three`, `left`, `back`, `right`. Up to eight in one picture. `elevation` in degrees.
- `center` and `size` (width in Blender units, `tall` for another format) give a close view.
- `pose`: a name such as `crouch`, `run`, `overhead`, or `{"bone":["X",30]}`. The rig returns to its pose.
- `shading`: `solid`, `clay`, `material`, `rendered`. Default: what the viewport shows. `save` writes a .png, `file_only=true` sends no picture.

`viewport_image` still shows exactly what the artist sees. In `run_python`, `show("Part", angles=[0, 90])` returns a picture together with the printed text.

## Compare with a reference sheet

```json
{"action":"compare","design":{"parts":["Hero*"],"hide":["Hero wings"],"sheet":"C:/art/hero_sheet.png"}}
```

The sheet needs plain paper and separate standing figures. They are found by themselves and expected as front, side, back (two figures: front, back). Otherwise give `angles`, and `crops` as `[left,top,right,bottom]` fractions. Per view: the sheet, the model, the model with the sheet's outline in red. Both are scaled to the same height.

`overlap` is shared area divided by total area. `widths` lists where the model is wider or narrower: `outline` from edge to edge, `body` through the middle. `z` is the height in the scene. Arms, hair, capes and poses count as outline. A drawing is not a blueprint: 0.75 can be a good figure with other arms. Read the red line, do not chase the number.

## Check

```json
{"action":"check","design":{"parts":["Hero*"],"poses":["crouch"],"show":true}}
```

- `poking`: a part that lies under another almost everywhere, comes out on top in a few places and cuts through it there. With place, angle to look from and depth. `show=true` adds close views of the worst five.
- `mixed`: pairs that cross without a clear upper part, such as locks on a collar. Look once, usually fine.
- `turned`: faces that show their back, per part and material. A cape made of a single layer appears here too: games hide its back unless the material is double-sided.
- `shared_mesh`, `not_on_rig`, `no_weights`, `posed_bones`, `no_material` appear when there is something.
- `detail` 0.5 to 3 sets the distance of the rays, 1 is 1/120 of the figure's size. Thinner faults can be missed. `depth_mm` limits how deep a layer may lie. Rays start outside, so nothing inside a closed coat is seen.
- Blender waits while it looks: about 5 s for 37 parts with 900,000 triangles, 2 to 3 s for a few parts, as long again for every pose. Name only the changed parts while you work, check everything at the end.

## Bring one part back

`{"action":"bring_back","design":{"parts":["Hero boots"]}}` compares with the version from the beginning of the session, repeat with `confirmed=true`. `file` names any other .blend. Shape, weights and shape keys return. The materials of the open file, all other parts and position stay.

## Rebuild list

For characters that are made by scripts in a folder. Save the list once:

```json
{"action":"recipe","design":{"character":"Hero","folder":"C:/art/hero/tools","parts":["Hero*"],
 "steps":[{"name":"arms","run":"arms.build()","then":["engraving"]},{"name":"engraving","run":"engrave.build()"}]},"confirmed":true}
{"action":"rebuild","design":{"character":"Hero","steps":["arms"],"check":true,"picture":{"angles":[0,40]}}}
```

`run` is one line of Python. Modules from the folder are loaded fresh every time. `then` names steps that have to follow. Every script is read for typing errors before anything changes. If a step breaks, the answer names file and line, and the scene goes back to the state before. `check` and `picture` answer in the same call. Only rebuild from folders you trust: the steps are Python.

## Armor and a slimmer figure below

```json
{"action":"armor","design":{"name":"Bracer","around":["Body","Sleeve"],"bone":"forearm.L","front":[0,-1,0],"mirror":true,
 "pieces":[{"kind":"band","bottom":[0.12,0.02,0.12],"top":0.9,"gap_mm":5,"ridge_mm":7,"rim":{"width_mm":5,"height_mm":2}}]}}
```

- `bone` gives the axis from its lower to its upper end. Without a rig: `from` and `to`, two points inside the limb, low and high end. `around` is everything the armor has to clear.
- `plate` covers `half` degrees to each side of the front (or `[left, right]` of the figure, for example less on the inner thigh), `band` goes all the way round. `bottom` and `top` run from 0 to 1 along the axis, as one number or `[front, side]` (bands also `[front, side, back]`), which makes points and arches.
- `gap_mm`, `ridge_mm`, `flare_mm` at the lower edge, `thickness_mm`, `lames` with `overlap`, `turn` in degrees, `rim=false` for no bead.
- `materials`: names for metal, rim and lining. Without `soft=true` a piece follows one bone. `replace=true` rebuilds a part of the same name. `mirror` adds the other side.
- It gives clean plates to start from. Engravings, dents and unusual outlines are still work by hand.

`slim` pulls the body in below armor without touching its points: `{"action":"slim","design":{"body":"Body","waist":[[0.95,1],[1.15,0.92],[1.35,1]]}}`. Heights are the body's own coordinates, factors start and end with 1. `legs` works the same way on both legs. `off=true` removes it. Clothes over the body need their own fit.

## Tests

`python tests/run_workshop24.py` builds the package and runs the checks on generated shapes. `--window` adds the tests that need a viewport, in a small Blender of their own.
