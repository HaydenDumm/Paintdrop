# Portrait in Paintdrop 0.2.2

For a head with hair: measure the faults, repair the worst one, measure again. The measuring and repairing run in a background copy of the scene. The open file changes only on `apply`, as one undo step. Work in Object Mode and in the rest pose.

## The short route

1. Once per character, save a brief. The first call previews, the same call with `confirmed:true` saves it as the text `Paintdrop brief | Mira` in the blend file.

```json
{"action":"brief","design":{"character":"Mira","head":"Head","hair":"Hair","eyes":["Eye.L","Eye.R"],"parts":["Scarf"],"forward":"-Y","sheets":["references/mira head.png"],"colours":{"hair":"#3a2a24"},"decisions":["The fringe lies on the forehead."],"never_change":["Scarf"],"budget":100000}}
```

2. Improve, read the result, apply it.

```json
{"action":"improve","design":{"character":"Mira"}}
{"action":"status","job":"pt-..."}
{"action":"apply","job":"pt-...","confirmed":true}
```

Tell the artist in two sentences what was kept and what is left. Look at one picture only when a fault is unclear. `cancel` drops a job. A job whose meshes changed meanwhile is `stale`: start it again.

## Brief

- `{"action":"brief","design":{"character":"Mira"}}` reads it back in at most 900 characters. What does not fit is counted under `more`; the text block holds everything.
- `decide` adds sentences and keeps the older ones: `{"character":"Mira","decide":["The scar stays on the left."]}`. A field that is given replaces the old one, an empty field removes it. `mode:"forget"` deletes the brief.
- `never_change` lists objects no tool may touch. `improve` undoes a repair that changed one of them.
- No `character` lists the names in the file.

## Improve

- `passes`: 4 by default, 6 at most. Each pass takes the worst fault that has a repair and was not already tried in vain.
- A repair stays only when its fault got better, the score rose by at least 1 of 100 and no new fault above 0.2 appeared. Otherwise the meshes go back exactly as they were and new objects are removed.
- It stops when all checks pass, nothing repairable is left, two repairs in a row brought nothing, or at the limit. Do not start it again with the same settings: it would end the same way.
- `settings` passes options to one repair, by fault: `{"character":"Mira","settings":{"landmark":{...}}}`. The repairs of fringe, roots and clearance have no strength to set, so most runs need none.
- The reply names `score` (before, after), `faults` that are left, `stop`, `kept` and `undone` with the reason. `detail:true` on `status` adds the log of every pass.

## Single steps

```json
{"action":"face_check","design":{"head":"Head","hair":"Hair","eyes":["Eye.L","Eye.R"],"forward":"-Y"}}
{"action":"hair_fit","design":{"head":"Head","hair":"Hair","mode":"fringe"}}
{"action":"mouth","design":{"head":"Head","parts":["teeth","bag","tongue"]}}
```

| fault | meaning | repair |
|---|---|---|
| `fringe_gap` | front locks hang more than 8 mm (middle) or 14 mm (worst tenth) off the forehead | `hair_fit` fringe |
| `floating_root` | a lock starts more than 4 mm off the scalp, uncovered | `hair_fit` roots |
| `hair_in_face`, `hair_cross` | hair under the skin, through an eye or through `parts` | `hair_fit` clear |
| `mouth_membrane`, `mouth_see_through`, `no_teeth` | skin across the open mouth, a view into the head, no teeth | `mouth` |
| `landmark` | more than 2 mm from the approved landmarks | `face_match` |
| `hole`, `blink_gap`, `key_spike` | an open edge, an eye that does not close, torn edges in an expression | by hand |

Limits in mm belong to a head of 240 mm from chin to crown and scale with the head. In `mouth`, `parts` means parts of the mouth. Everywhere else it means other meshes to stay clear of.

Pins and clips that sit in the hair follow the fringe. A swept fringe with less than about 11 mm of air is left as it is, even when `face_check` remarks on it. `"settings":{"fringe_gap":{"force":true}}` lays it down on the artist's word.

## Export for a game

```json
{"action":"game_export","design":{"key":"mira","collection":"Mira","out":"C:/work/mira","budget":100000}}
```

Writes `mira.glb` with pictures and a report into `out`. It works on copies: masks, joined seams, a triangle budget that keeps neck and garment borders, four weights per point, shape keys. `format:"toon"` leaves the materials to the engine. `install:{"to":folder,"backup":folder}` replaces files only after the old ones are saved. Read `warnings` before saying it is done, then look at the character in the engine.

## Lessons

A kept repair of a character with a name is stored as a `trial`. Trials change nothing. After the artist approved it on two different characters it becomes a `rule`, and `improve` uses its settings as defaults. Your own settings still win. A lesson that only holds the default `mode` confirms the default and changes nothing. Never approve without the artist's word.

```json
{"action":"lesson"}
{"action":"lesson","design":{"mode":"approve","id":"fringe_gap-5d7215","character":"Mira"},"confirmed":true}
{"action":"lesson","design":{"mode":"forget","id":"fringe_gap-5d7215"},"confirmed":true}
```

Lessons are in `paintdrop/lessons22.json` in Blender's config folder. They hold settings, never mesh data.

## What the checks cannot see

- Beauty and likeness. A score of 100 means that no known fault was measured, not that the face is right.
- Colours, textures, painted eyes and lighting.
- Poses and simulation. The stored mesh and its shape keys are measured, not modifiers or an animated rig.
- A lock that lies correctly but has an ugly outline, and a gap that was meant to be there.
- Expressions other than `blink`, `open` and `smile`, unless `keys` names them.

After a repair of the mouth, turn the head in the viewport once with `open` at 1. After a repair of the hair, look once from the side.
