# Portrait Studio 0.2.7

Use [Hair Studio 0.2.7](hair27.md) for `lash_brow`, `layers_check`, `layers_share`, hairstyle steps and selective cleanup.

Sculpt a character once, bring the face closer to the artwork and carry the same person to every persona. One request holds several steps. The artist sees one preview and accepts it as one undo step. Nothing changes before that.

```json
{"action":"portrait","design":{"head":"Head | Hero","protect":"front","amount":0.5,"steps":[
  {"op":"match"},{"op":"ear"},{"op":"lids"},{"op":"sync","source":"Head | Hero","target":"Head | Hero Winter"}],"picture":true}}
{"action":"apply","job":"pt26-...","confirmed":true}
```

- Every step works on the result of the step before it. `head`, `eyes`, `protect`, `amount` and `character` may stand once beside `steps`.
- `picture=true` returns the face now and in the preview, from three sides. It needs Object Mode and a 3D viewport.
- `rollback` with the job takes back only this batch. `cancel` forgets a preview. `status` with `detail=true` returns the full reports.
- A stroke made on the same points while a preview waits is kept: `apply` answers `conflict`, shows how much was changed, and the next `apply` puts the correction on top of the stroke. Strokes elsewhere are not touched.
- While a head is sculpted, its change waits. Other heads can be changed meanwhile.
- With `character`, the brief is respected: what stands under `never_change` is refused.

## Steps

| Step | Fields | What it does |
|---|---|---|
| `marks` | `view` front or profile, `reference`, `points` as `{"nose_tip":[u,v]}`, `crop`, `facing`, `camera` | places landmarks on the drawing. They are stored in the drawing, so moving the sheet keeps them right |
| `match` | `views`, `protect`, `amount`, `max_mm`, `regions`, `jaw`, `unsure` | moves the sculpt a little towards the marks. Reports drift in pixels at 1024 px head height and conflicts between the drawings |
| `ear` | `side`, `strength` of `rim`, `ridge`, `bowl`, `tragus`, `lobe`, `earrings`, `max_mm` | relief of the ear, the earring follows the lobe |
| `jaw` | `max_mm` | a steadier jaw line. Experimental, see below |
| `lids` | `gap_mm`, `wet_mm`, `blink`, `max_mm` | lid edges on the eyeball, blink closes |
| `eyes_check` | | direction of the eyes, iris, pupil, blink gap, lash line. Changes nothing |
| `layers`, `mirror`, `mirror_copy` | `layer`, `source` l or r, `region`, `soft_mm`, `opacity` | face paint: list, Mirror X, copy one side of one layer |
| `sync` | `source`, `target`, `features`, `locks`, `min_confidence` | carries the shared face to another persona |
| `clearance` | `against`, `poses` | tells intended contact from clipping, at rest and posed. Changes nothing |

Hair steps start with `hair_`: [Hair Studio Live](hair26.md).

`_l` and `_r` are the character's own sides. `u` runs from the left and `v` from the top of the picture, both 0 to 1.

## Marks and cameras

Buttons **Mark front** and **Mark profile** in the Portrait Studio panel: click the named point on the drawing, keep going, drag to correct, Backspace takes one back, Enter keeps them, Esc discards. First guesses are drawn as rings and do not pull at the face. Click or drag a mark to confirm it. Each drawing gets its own camera with tilt, turn, scale and an uncertainty in degrees. The model stays upright. `camera` overrides single values.

With `protect="front"` the face moves only along the lines of sight of the front drawing. If the profile asks for something the front drawing contradicts, the front stays and the difference is listed under `conflicts`.

## Persona sync

The first sync copies every difference in the chosen features, also older ones. Name `features` to carry only a part, and look at the numbers per feature before accepting. Later syncs compare with the stored common shape, so a persona's own nose or scar stays. Expressions, scars, paint, hair, accessories and materials are never copied. The list of locks in the panel belongs to each head.

## Face paint

Eight layers instead of three: Complexion, Blush, Freckles, Eye shadow, Liner, Brows, Lips, Persona markings. Older heads keep their three pictures as they are. New layers get a picture only when they are painted. **Mirror X** belongs to the character: it stays when you change brush, layer or file. If the head's middle is not at x=0 of the object, or an expression is on, Paintdrop mirrors over the surface as soon as the stroke ends.

## Limits

- Marks decide the quality of a match. Guesses are only a start, there is no image recognition.
- `jaw` made the line steadier on some sides and slightly rougher on others in the tests. Look before you accept.
- `sync` between meshes with different topology is weak: in the tests about half of a small change arrived. It says so in `warning`. With the same mesh it is exact.
- `ear` needs edges of about 1.5 mm. Points on the ear also slide a little, so check paint inside the ear.
- `clearance` recognises kinds of objects by name and may call an earring at the jaw border clipping.
- `mirror_copy` writes pixels. Ctrl+Z does not take that back, `rollback` or **Take this change back** does.
- A match on a strong setting can shift single rows of the front outline by a few pixels even with `protect`. Compare the picture before accepting.
- The mirror map of a head at 2K takes a few seconds once.
- `python tests/run_portrait26.py` builds the package and runs all tests. `--window` adds mouse tests in a small Blender of their own.
