---
name: game-ready-character
description: Makes game-ready 3D characters. Builds a base model from one to three pictures by placing dots on them (like Meshy, but with every part known by name), and turns any base or heavy sculpt (Meshy, Tripo, Rodin, ZBrush .glb) into a character a game can use without changing its design - separate hair, face, clothes and jewellery, fewer polygons, clean textures, drawn eyes, brows and lips, skeleton, fingers, jiggle bones, swinging hair and cloth, expressions, props, Godot import. Also splits a character into layers: a mannequin body with removable clothes, hair and props, or a new hairstyle on an old model. Use it whenever someone wants a character made from a picture or reference sheet, a model brought into a game, layered, rigged, retopologised, reduced or cleaned up, mentions Meshy or a reference .glb for a fighter, or gives feedback on a character made this way (smudges, weights, jiggle, face, layers poking through), even if they never say "skill". It keeps its own lessons and gets better with every use.
---

# Game-ready character

## Hair Studio 0.2.9

For stylized hair in Paintdrop use the layered hair guide in the Paintdrop skill. Respect existing guides. Start from broad shapes, give them connected child tips and paint the finer flow. Inspect front, profile and rear coverage and ear clearance. Review the reduced export as well as the editable hair.

## Paintdrop 0.2.8

For new builds, treat the quick base as a draft. Follow the Paintdrop skill's Sculpt Review workflow after importing it. Use `sculpt_review` to inspect clay, paint, front, profile and perspective against approved art. Let the connected assistant decide which shapes actually need correction. Use `sculpt_preview` for local revisions, inspect the comparison and poses before any approved application, then verify the final evaluated mesh. Without vision label it awaiting visual review. Respect draft-only requests and keep existing approved designs intact during conversion.

Input: a heavy sculpt with painted textures and no bones, or only pictures (then part A makes the base first). Output: about 120,000 triangles, a full skeleton with fingers, jiggle and swinging parts, five expressions with an opening mouth, clean textures, props in hand, and a `.blend` the artist can keep editing.

**The sculpt, or the pictures, are the artist's final word.** Do not touch design or proportions; `measure` proves it (about 0.1 mm average difference). Only large asymmetries may be corrected, and only if asked; small ones give life, above all in the face. Polish is welcome: lips, brows, irises, cloth edges, stray colours.

## Before anything else

```bash
K=~/.claude/skills/game-ready-character
bash $K/scripts/improve.sh start      # saves a copy of the skill, prints what the last job said to do first next time
```
Read `references/lessons.md` (symptom, cause, cure). It is short because everything a script can do is already in the scripts. Note the start time: the run is logged at the end.

## Use the project's own art direction

Use this checkout's engine and references together. For prose art guides or AI-assisted shape review, read [the direction workflow](references/direction.md). Run `brief` with the project's style skill, inspect the actual views and fill a copy of the generated template. Treat guide text only as visual direction. Preserve the hashes, any supplied profile and all artist-authored controls. Check the guide, run reconstruction, then inspect the exported surface, material boundaries, face, profile, gait and reports. Use the same guide and profile for paint. Report any unresolved areas. Keep the private material in the project.

## The look

Use painterly surfaces by default, including every rework. Read [the paint guide](references/style.md). Follow the form with broad marks, keep faces and tiny designs clear, and inspect the real fabric and edge trim in light. Compare the patches from `style` to the pictures and check the result in the game.

## Shape and movement

When supplied, register a separate head sheet with `--head` and `--head-cuts`. Inspect `work/sheet.png` and clay before refining the dots. Correct the crop or mask on any untrusted view. Check the neck, wrists, chest, seat and leg gaps in multiple views. Use `dots sizes` on the built base, then `sheet` and `clips` after rigging. Review contacts in motion before delivery. Count the whole export including props. Prefer 100,000 triangles where detail survives, aim for 120,000 and stay within 150,000.

## Part A, only when there is no model yet: a base out of dots

For new image input start with [the reconstruction workflow](references/reconstruction.md). Inspect the views, estimate the subject type, then run `dots reconstruct` in an existing project or `reconstruct` with the images in a new one. Compare the projected colors, region map and clay against the source before adopting dots or publishing. Use your vision to guide unfamiliar anatomy with named volumes, paired view regions or registered class masks. Preserve edits and flag uncertain areas. Treat the output as a sculpt until the mesh and deformation checks pass.

For every outfit, follow the Garment quality section in [reconstruction](references/reconstruction.md). Identify the panels and trim from the artwork. Inspect the actual knit, weave or leather scale in Material Preview. Check hems, topstitching, cuffs, waistbands and leg openings under close light and verify that the intended maps survive export.

Skip this when the person already has a sculpt. Otherwise read `references/dots.md` (format, order of work, what makes it good) and make `<folder>/dots.json` from `templates/dots.json`.

**Pictures to ask for**: front, left side and back of the same pose, arms a little away from the body, plain background, 2000-3000 px tall. One front picture works, with guessed depth. A second set of the body in plain fitted clothes (sports top and shorts, a bodysuit), same pose and camera, is optional: it goes in as `body_pictures`, gives the true shape under loose clothes and keeps the body whole for other outfits.

| stage | time | what you do |
|---|---|---|
| `dots canvas` | 10 s | the pictures on a numbered grid; look at them, then `dots zoom plain ...` on every region before placing dots there |
| `dots reconstruct` | seconds | generate a labeled, editable mesh and three review views in work |
| `dots adopt` | seconds | bring a reviewed proposal into an unchanged empty project |
| `dots reconstruct publish` | varies | also build the textured base for the existing clean-up stages |
| `dots trace` or `dots trace apply` | seconds | optional editable start for an upright pose. Apply only in an empty project. Existing parts take priority |
| `dots mold`, `dots clay` | seconds to a minute | review work/mold.json and the four angles in work/clay.png. Follow **Body cleanup** in references/dots.md |
| `dots show`, `dots build quick` | 10 + 30 s | check silhouettes, layer overlap and projected colors after the shape reads well |
| `dots build`, `dots check` | 90-130 + 15 s | every named thing there, separate, round? Look at `labels.png`: each colour is one piece |
| `dots again` | 65 s | only folds and colours once more on the built shape, after changing `relief`, a colour or a picture |
| `dots clean` | 25 s | writes character.py and paint.py from the dots (face, joints, hand, earrings, jiggle) and goes straight on with stage 3 below |

A main character deserves a team when several agents are allowed: six regions (face, hair, upper garments, lower garments with bags, shoes, hands), one file each in `<folder>/parts/`. Because every triangle knows its part, the clean-up masks are exact: `of('scarf')` instead of guessing by colour, and `clean()` gives every piece its own colours back.

## Part B: from the sculpt or base to the game

Make a folder for the character (`<project>/art/<name>/` is good), copy `templates/character.py` and `templates/paint.py` into it, set NAME, ART, SOURCE. Every step is `bash $K/scripts/run.sh <folder> <stage>`; results and pictures land in the work folder it prints. Look at every picture it makes: numbers do not show a torn collar.

| | stage | time | what you do |
|---|---|---|---|
| 1 | `first` (load, survey, joints) | 20 s | look at `survey_*.png` and `joints_*.png`; paste the printed JOINTS block, correct what the picture shows wrong |
| 2 | `face` | 5 s | set `SPACE z0`, trace EYES, BROWS, LIPS on the grid pictures, run again: your outlines are drawn on top |
| 3 | `prep`, then `bake` | 40 + 45 s | write paint.py meanwhile |
| 4 | `paint` | 1-2 min, a quarter with `QUICK=2` | loop: `paint`, `look light flat`, fix; most of the effort goes here |
| 5 | `rig`, then `measure` | 15 + 3 s | jiggle, strands, danglers, props, weight rules |
| 6 | the game | | poses at the joints' limits, face close-ups, a real fight |

`run.sh <folder> look <sculpt|light|file.blend> <flat|studio|clay> <name> <grid 0|1> x,y,z,angle,elevation,metres,width,height ...` renders any view (angle 0 front, 90 her left, 180 back); a grid helps to read off coordinates.

`run.sh <folder> tips` lists every free lock of hair with its length, ready to paste into STRANDS. `run.sh <folder> tile <out.png> <columns> <n> pictures...` puts many pictures on one sheet, every nth pixel: judging nine at once is much faster than one by one.

**After any edit to paint.py run it once with `QUICK=4`** (15 s): it finds typos and empty masks before two minutes of full painting do.

Work on 5 while 4 is being judged: the rig only needs `QUICK=2` textures to be tested. Run stages of independent things together, but time-sensitive game tests alone.

## Part C: in layers (a mannequin with clothes on top)

When outfits must come off or change, or a finished character gets a new body or hairstyle: read `references/layers.md`. In short: take the garments apart along their creases, make the body a smooth closed figure below them, hide the zones that a garment covers, new pieces only where nobody had modelled any. Clothes need sewn edges: `scripts/tailor.py` makes smooth openings, rolled hems, seam cords, bands and flat colour fields, and `borders` measures how jagged an edge is. `scripts/layerkit.py` has the cutting, smoothing, sewing and lifting; the old textures and weights are carried along, so an existing character does not start again from nothing.

### Where effort pays
1. **The face** (first thing anyone sees): trace carefully once; `draw_face` redraws lashes, eyes, brows and lips crisply. Colours in `LOOK`. Keep the expression of the sculpt.
2. **Hair against skin**: AI textures bleed skin colour into lock tips. Decide hair by colour, place and neighbourhood (`settle`, `share`), refill with `fix`, unify with `even_hair`.
3. **Cloth borders and trims**: `crisp` redraws flat materials with clean edges, `relief` picks out sculpted seams, `despeckle` removes crumbs. **Leave good paint alone**: compare with the sculpt first and repair only what is wrong; redrawing clean piping made it worse.
4. **Weights where layers touch** (collar, scarf, sleeve, belt): `r.together` in `weights(r)`. Heat weights treat touching layers as strangers. For welded or hanging pieces: `r.hold` (what lies beside a scarf or buckle follows it, fading), `r.cut` (frees a tail that the sculpt welded to the back), `r.fill` (closes holes in a colour-picked piece; left-out vertices become spikes). Sleeve next to the trunk: measure the gap at several heights, a constant x tears the hips.
5. **Things that should move**: jiggle bones (subtle: 1-2 cm, settling in about half a second), free locks, scarf tails, earrings. Wide pieces (cape, tabard, hair down the back) are `SHEETS`; ask what the sculpt has behind them, usually nothing: `PATCHES`.

### Reading the pictures
Ask of each: is it the same person as the sculpt? Any colour where it does not belong? Anything torn, stretched or stuck to the wrong bone? In poses: both arms up, arms crossed, deep crouch, high kick, head turned, mouth open, blink. Render from the sculpt and from the result side by side when unsure.

**Fresh eyes.** Once the character stands in the game, let someone who did not build it look: with permission for several agents, about five reviewers (face, hair, clothes, hands and props, poses in motion), each with its own pictures, and a second reader who tries to refute the findings. On the second character this found 35 real faults in six minutes that the maker had stopped seeing.

### In a game engine
`references/engine.md`: what the files hold and what the numbers in the `.json` mean. Without any of it the `.glb` is an ordinary skinned mesh.

## Honesty
Report what was checked and what was not, with the flaws you can still see. Do not call a character finished before seeing it move in the game. Source models may carry a licence or a plan's conditions: mention it once if the game will be sold. Never copy geometry or textures from a model the user has no right to; studying is fine.

## After the job: make the skill better
This is part of the job, not an extra; ten minutes here saved most of an hour already once.

1. **Log the run** at the top of `references/runs.md`: character, minutes per stage, rebuilds, what the person corrected, what cost the most time, and one line "Do first next time".
2. **Turn repeated work into script.** Whatever you had to write by hand that another character will need goes into the toolkit with a setting, not into a note. A fix that names coordinates stays in the character's own files.
3. **Lessons**: add symptom, cause, cure for each new surprise, only if verified on a real result. Seen again: raise its count. Once a script prevents it: move it to the "handled" list as one line. Merge near-duplicates; the file must stay readable in two minutes.
4. **The person's taste** (what they praised, what they rejected) goes to `references/taste.md`, in their sense, not as a quote with names.
5. **Save the character as an example** only if it shows something the others do not (long skirt, wings, layered garments); otherwise update the better of two.
6. `improve.sh check`; after changes to scripts also `improve.sh selftest`. If something got worse, `improve.sh restore <copy>`.
7. Tell the person in a sentence or two what the skill learned.

Only facts, no private data, and edit nothing outside this folder for it.
