# Image Consistency 0.2.5

Reference sheet, Blender model and game picture kept alike. Everything goes into `design`. Unknown fields are refused with the list of known ones. The **Sheets** panel has the same steps as buttons.

## The loop

1. `place_sheets`: the sheets stand beside the model at its own height.
2. `sheet_look`: the model in the light and colours of the sheet.
3. `compare_sheet`: both side by side, with the distance per material.
4. Change the model, compare again. `tune=true` corrects the look by what is still off.
5. In the other direction: `guide` writes pictures of the model for an image generator, `check_picture` says what the new picture changed.

## Place

```json
{"action":"place_sheets","design":{"parts":["Hero*"],"sheets":"C:/art/hero","name":"Hero","trace":true}}
```

- `sheets`: a folder, one file or a list, up to twelve pictures.
- A sheet with whole figures side by side is fitted to the model: same height, feet on the floor. Heads and other pictures follow in a row on the model's right-hand side, which is left of it as you look at it. Placing again moves them and adds none.
- `trace` also lays front, side and back half transparent over the model, visible only when looking straight from that side. `opacity` is .45.
- The side the model faces is found by colour. Otherwise give `front`: 0 for -Y, 180 for +Y.

## Look

```json
{"action":"sheet_look","design":{"parts":["Hero*"],"sheet":"C:/art/hero/body.png"}}
{"action":"sheet_look","design":{"parts":["Hero*"],"on":false}}
```

Paintdrop lays the model over each figure of the sheet and reads three tones per material (shadow, main, light), the light along the outline and the brush strokes. The look shows them with a light that stands still in the picture, as on a turnaround. Every slot gets a copy while the look is on. The artist's materials, textures and lights stay untouched and come back with `on=false`. Turn the look off before exporting or baking.

The reading stays on the materials and goes with the file, so `sheet` is needed once. `read_sheet` reads without switching the look on, `show=true` returns what was read. `save` writes the values as .json for a game's shader:

```json
{"edge":{"outer":"#F7A17C","inner":"#CC756B","wide":0.007,"broken":0.37,"side":"left"},
 "strokes":{"angle":38,"strength":4.7},
 "tones":{"jacket":[{"own":"#4A3030","shade":"#3B2833","main":"#573844","light":"#7D515A"}]}}
```

`own` is the colour on the model that belongs to these tones: a shader takes the ramp where the texture is near `own`, and keeps the texture's own detail.

## Compare

```json
{"action":"compare_sheet","design":{"parts":["Hero*"],"sheet":"C:/art/hero/body.png","tune":true}}
{"action":"compare_sheet","design":{"parts":["Hero*"],"sheet":"C:/art/hero/body.png","shown":"C:/game/turnaround.png"}}
```

`off` is the distance of shadow, main and light tone (CIELAB): below 5 is hard to see, above 12 is another colour. `shown` takes a picture from the game instead of the viewport: front, side and back in the sheet's order, plain background. `shown_angles` and `shown_crops` when they are arranged differently. `views` says how well the outlines cover each other; `compare` lists where the widths differ.

## A new picture from the model

```json
{"action":"guide","design":{"parts":["Hero*"],"folder":"//guide","change":"the coat becomes dark green"}}
{"action":"check_picture","design":{"folder":"//guide","picture":"C:/new.png","may_change":["Hero coat"],"restore":"C:/new_fixed.png"}}
```

`guide` writes `1 model.png`, `2 outline.png`, `3 parts.png` and `prompt.txt`. Give all of them to the image generator, plus one picture for the style. `angles`, `pose`, `elevation`, `height` as in `picture`; `front=180` for a model that faces +Y.

`check_picture` names parts that are missing, redrawn or have another colour, and marks changes in red. With `restore`, everything outside `may_change` (or `box`, as fractions) comes back from the guide picture. That only works when the new picture lies on the guide: look at `overlap`, below .94 the figure was moved or redrawn.

Paintdrop sends nothing anywhere. Which generator gets the pictures is the artist's decision.

## Limits

- It compares colour, light and outline. It does not judge a face, an expression or whether a buckle has the right shape. Look at the picture.
- Sheets need plain paper, separate standing figures and one light for all views.
- Very thin parts are read by their hue, and pale highlights on metal are left out. Materials nobody could read are listed in `unread`.
- The look is for the viewport with material or rendered shading, in EEVEE. A game needs the values in its own shader.
