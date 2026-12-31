# Hair Studio Live 0.2.7

Hair made of locks that hang by themselves. You place a lock on the scalp, it falls over head, ears, shoulders and the locks beneath it, you pull it into shape, freeze it and bake one clean mesh. Physics helps while you style. It does not decide the haircut.

See [0.2.7 tools and limits](hair27.md) for Comb, guide versions, group edits, fitting, reference painting and GLB export.

## In Blender

Panel **Hair Studio Live** in the Paintdrop tab.

1. **Place**: click the scalp. Dragging right after the click sets direction and length. Keep clicking for more, Esc ends.
2. **Style**: pull any point of a lock, the rest follows. A click pins a point.
3. **Settings** of the selected locks change live: length, width, thickness, taper, stiffness, root lift, curl, twist, weight.
4. **Freeze** what is finished. Frozen locks are solid for the others and cost no simulation.
5. **Bake** writes one mesh. The locks stay editable in their own collection.

Stiffness says how strongly a lock keeps its drawn shape: 0 hangs limp, 1 is rigid. Drawn hair usually looks right between .6 and .8.

## In one request

The same steps as the panel, in `portrait`, together with the other steps if you like:

```json
{"action":"portrait","design":{"head":"Head | Hero","steps":[
  {"op":"hair_place","preset":"bangs","at":[-0.2,0.05],"settings":{"length":0.16,"stiffness":0.75}},
  {"op":"hair_place","preset":"side lock","at":[-0.8,0.2]},
  {"op":"hair_list"}]}}
```

| Step | Fields | What it does |
|---|---|---|
| `hair_place` | `preset`, `at` or `point`, `settings`, `direction`, `keep_clear`, `mirror`, or a list `locks` | roots locks and lets them fall |
| `hair_set` | `locks`, `settings`, `material`, `keep_clear` | changes locks, the styled shape stays |
| `hair_drape` | `locks`, `seconds` | lets them fall again |
| `hair_grow` | `between` two locks, `count` | more like these two, in between |
| `hair_mirror` | `locks` | twins on the other side |
| `hair_freeze` | `locks`, `on` | finished locks become solid |
| `hair_fit_view` | `lock`, `view`, `outline` as `[u,v]` on the drawing | bends a lock to the drawn line, needs marks for that view |
| `hair_bake` | `name`, `budget`, `bones` | one closed mesh, on request with swing bones |
| `hair_remove`, `hair_list` | `locks` | removes, reports triangles and clipping |

Kinds: `bangs`, `side lock`, `back sheet`, `ponytail`, `braid`, `flyaway`. Settings: `length`, `width`, `thickness`, `taper`, `tip`, `stiffness`, `lift`, `curl`, `curl_size`, `wave`, `twist`, `weight`, `clump`, `bulb`, `points`, `sides`, `gap`. Lengths are in Blender units, the others go from 0 to 1.

- `at` is `[u, v]` on the scalp: u from -1 to 1 along the front hair line, v from 0 at the front to 1 at the back. `point` takes a world position instead.
- `keep_clear` names regions such as `eye_l` that a lock is pushed away from.
- Accept with `apply`, `job` and `confirmed`. `rollback` removes exactly what the request made.

## Limits

- Locks that are not frozen do not collide with each other. Freeze a layer before you place the next one on it.
- Wide back sheets can cut into a shoulder at their edge. `hair_list` and the bake report the depth in mm.
- Curl and wave are part of the mesh, not of the simulation. Grooves along a lock are soft.
- Do not rename the head while locks are on it: they find it by name. Renaming it back restores them.
- Ctrl+Z inside **Style** was not tested. Leave the tool first, or use Take back.
- A posed head is taken as it stands when a lock is placed. Finish the hair in one pose.
- Swing values for bones are suggestions. They were not tried in a game engine.
- `python tests/run_portrait26.py strand hair` runs the tests.
