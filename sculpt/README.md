# Paintdrop reconstruction engine

The following guide uses the compatible DotSculpt command names inside this directory. Install only the combined Paintdrop extension from the root build.

# DotSculpt

**From one to three pictures of a character to a rigged, game-ready 3D model, inside Blender.**

![Pictures, dots, shape, finished model](docs/demo.png)

## Reconstruct in 0.3.4

Open the **Build** panel and choose **Reconstruct**. On Windows the same process starts from a fresh folder in one command.

```powershell
.\dotsculpt.cmd Scout reconstruct front.png side.png back.png --height 1.70
```

1. Generate a surface from standing views, or keep the volumes you already placed.
2. Check recognized regions in `work/recognition.png`. The local model estimates humanoid anatomy. A separate silhouette tracer handles standing quadrupeds. Custom named controls and optional segmentation masks support other anatomy.
3. Inspect `work/reconstruction.blend`, a projected GLB and the clay and color views. The editor restores compatible quads and keeps triangles at label seams. **Use proposed dots** makes the controls editable in an unchanged empty project. **Build from regions** replaces the ordinary textured base for the existing cleanup workflow.

Named garments get fabric normal and roughness maps, with rolled binding at closed material boundaries and topstitching on hem bands. Guide fitted garments with the `bands` field in `recognition.json`. Inspect the packed materials in `work/reconstruction.blend` or `work/reconstruction.glb`.

Use `--head head.png --head-cuts 580,1140` to register a separate head turnaround. Choose the two cut columns from your own image. The new `limb` controls describe shoulders, elbows, wrists and calves. A `fitted` layer adds thickness, tension, seams and rolled edges to a garment. The [paint guide](skills/game-ready-character/references/style.md) covers the default brush pass and how to turn it off.

| Check | What to read |
|---|---|
| **Check sheet** or `dots widths reconstruction` | `work/sheet.png` shows widths and uncertain masks. Open `widths.json` for leg gaps, limb sections and seat depth. |
| `style` | Compare sampled patches and exposure on the reference and render. |
| `dots sizes` after a build | Inspect the visible and complete boxes of accessories. |
| `sheet` and **Clips** or `clips` after rigging | Compare the rest silhouette and contact changes across seven poses. See [movement checks](docs/contacts.md). |

Keep `reconstruction.blend` for the detailed sculpt. The lighter `reconstruction.glb` includes trim and is checked after serialization. Rigged exports include props in the count. The preferred count is 100,000 triangles, the working target is 120,000 and the hard limit is 150,000. Check `work/export_budget.json` for reconstruction and `work/budget.json` for the rig. Only the rigging workflow adds animation controls.

See the [reconstruction guide](skills/game-ready-character/references/reconstruction.md) for sheet crops, AI guidance, safety checks and command options. See [0.3.4 results and limitations](docs/handback-0.3.4.md), [0.3.3 checks and limitations](docs/handback-0.3.3.md) and the [previous baseline](docs/reconstruction-0.3.2.md).

You place numbered dots on the pictures: along an arm, round a buckle, down a lock of hair. DotSculpt moves every dot to the nearest real edge in the picture, turns the dots into solid shapes, pulls the outline onto the picture and projects the colours. Because each dot belongs to a named part, you can correct the ownership of hair, accessories, clothing and fingers before cleanup and rigging.

It works with a sculpt from anywhere else too (Meshy, Tripo, Rodin, ZBrush): skip the dots and [start at the clean-up](#starting-from-a-finished-sculpt).

## Use AI with a project's style skill

**Give the assistant this checkout's [game-ready-character skill](skills/game-ready-character/SKILL.md) and your own art guide.** The first describes the modeling workflow. The second defines the look. A vision assistant such as Claude Code or Codex reads both along with the source views. DotSculpt itself runs locally in Blender, checks the response as data and generates the geometry and maps. It never calls a model service or uploads an image. Your assistant's own file access and network policy still apply.

For an existing project with current image grids start at `brief`. For a new one, use your actual height and images.

```powershell
.\dotsculpt.cmd Scout new front.png side.png back.png --height 1.78
.\dotsculpt.cmd Scout dots canvas
.\dotsculpt.cmd Scout brief --style-skill ".\art\SKILL.md"
```

Ask your assistant to do this.

> Use the game-ready-character skill in this checkout and the style guide in Scout/work/assistant.md. Inspect the original views, face grid and any previous checks. Copy Scout/work/assistant-template.json to Scout/guide.json. Keep its hashes intact. Translate the art direction into the profile, mark uncertain regions and supply measured shape corrections only where the views support them. Read references/direction.md in the skill for the allowed fields. Apply the guide, reconstruct, inspect the GLB from the front, side and back, then check the paint. Report what still needs an artist.

These are the commands the assistant or artist uses after reviewing the candidate.

```powershell
.\dotsculpt.cmd Scout guide --style-skill ".\art\SKILL.md"
.\dotsculpt.cmd Scout dots reconstruct
.\dotsculpt.cmd Scout style
.\dotsculpt.cmd Scout profile ".\art\studio.json"
```

**Reuse the look.** The last command exports only the reusable profile to a new file. Pass it on its own with `--style-skill studio.json` or check it against the live guide every time with the following settings.

```powershell
$env:DOTSCULPT_STYLE_SKILL = (Resolve-Path ".\art\SKILL.md").Path
$env:DOTSCULPT_STYLE_PROFILE = (Resolve-Path ".\art\studio.json").Path
.\dotsculpt.cmd Guard reconstruct front.png side.png back.png
```

A skill directory or `SKILL.md` selects its `references/style.md` when available. Plain prose needs an assistant translation once. A [structured Markdown guide](skills/game-ready-character/references/direction.md#reuse-a-style) works directly. You can also put `style-profile.json` in the character folder. Style controls include physical brush size, stroke direction mode, tones, fold contrast, fabric assignments, body form and optional millimeter relief. The automatic paint pass carries through to the baked texture unless the artist has already called the painterly pass.

In Blender use **Build → Style skill → AI brief**, then **Apply guide → Reconstruct**. For an accepted guide the local `assistant.json` pins the direction. DotSculpt checks for changed references, protects hand edits and requires `guide --replace` to replace an accepted response. Inspect `work/direction.json` and `work/recognition.json` for what was applied. See [the guide format, precedence and review loop](skills/game-ready-character/references/direction.md).

## Changes in 0.3.4

- A mesh fit checks front, side and available rear silhouettes after smoothing. Unstable masks, unpaired spans, locked regions and authored volumes have safeguards.
- Human proposals can pick up ears, refine the heel and arch and take measured face anchors. Quadrupeds have modeled paw grooves and ear contours, with extra resolution for eyes and muzzles.
- Garment groups carry their material across adjoining panels. Fitted knit uses flatter binding. The export restores colors at material boundaries after triangle reduction. Facial paint prioritizes the visible front view so a profile eye is less likely to appear twice.
- Run a comparison from a clean checkout with `python tests/benchmark_reconstruction.py ../old comparison --middle ../middle --repeat 3`. The default labels are 0.3.2, 0.3.3 and 0.3.4. The test rotates the order. It times reconstruction before opening the reference mesh for scoring.

## What you need

- [Blender](https://www.blender.org/download/) 5.0 or newer (tested with 5.3). Nothing else: no extra Python, no packages, no internet, no account.
- Pictures: **front**, **left side** and **back** of the same pose, arms a little away from the body, plain background, 2000-3000 px tall. One front picture works as well; the depth is then guessed.
- Optional: the same three views of the body in plain fitted clothes. It gives the true shape under loose garments and lets you change outfits later.

## Three ways to use it

They all run the same engine and read the same `dots.json`.

### 1. Blender add-on

![The add-on](docs/addon.png)

Pack it with `python build_addon.py` (any Python 3, also the one inside Blender). It writes `dist/dotsculpt-0.3.4.zip`. Install: *Edit > Preferences > Get Extensions > arrow at the top right > Install from Disk*. Then press N in the 3D view and open the tab **DotSculpt**. Use **Reconstruct** for a local prediction, then inspect the regions and edit the proposed dots.

1. **Character**: choose a folder, the height and the pictures, press **New**. The pictures stand in the scene. **Open** loads a character that exists.
2. In **Dots**, try **Trace body** on an empty project to get an editable starting shape. **Tube, Plate, Ball, Rings, Band, Hand** put a new part at the 3D cursor. Tab moves its dots, Alt+S makes a tube thicker, a loop cut adds a ring, Shift+D copies a part. **Save dots** changes only the numbers you changed; the last state is kept as `.bak`.
3. Under **Build**, use **Clay preview** to inspect the shape without replacing the saved base. Then use **Quick**, **Full**, **Check**, **Look**. Blender stays usable meanwhile, Cancel stops the run. The model arrives as collection *Base* (its pieces are called `base: jacket` and so on); **Compare** shows picture and model side by side.
4. **Face and body**: outlines of eyes, brows and lips, marks for the joints (their names begin with `body:` or `face:`). The rig needs the outlines.
5. **Clean-up**: Clean, Prep + Bake, Paint, Rig, or **All in one go**. The result arrives as collection *Game model*, the files are in `out/`.

### 2. Command line

```
dotsculpt hero new front.png side.png back.png --height 1.70
dotsculpt hero dots canvas          the pictures on a numbered grid
dotsculpt hero dots trace apply     optional, only on an empty project
dotsculpt hero dots mold            review the adjusted dots and work/mold.json
dotsculpt hero dots clay            check the untextured shape from four angles
dotsculpt hero dots show            your dots, after they found their edges
dotsculpt hero dots build quick     a first model in about half a minute
dotsculpt hero dots build           all details
dotsculpt hero dots check           is every feature there, separate and round?
dotsculpt hero dots clean           carry it over into the clean-up
dotsculpt hero all                  reduce, bake, paint, rig, measure
```

In the Windows command prompt it is `dotsculpt`, in PowerShell `.\dotsculpt.cmd`, everywhere else `./dotsculpt.sh` (or `python dotsculpt.py`). Results land in the character's folder (`base.glb`, `base.blend`) and in `out/`; pictures and logs in `work/`.

### 3. With Claude Code

The repository is also a plugin. Claude then looks at your pictures, places the dots, judges the result from all sides and does the clean-up:

```
/plugin marketplace add OWNER/dotsculpt
/plugin install dotsculpt@dotsculpt
```

Then ask for what you want: *"make a game-ready character from these three pictures"*. Nothing is sent anywhere by DotSculpt itself.

## Starting from a finished sculpt

This way needs some reading of numbers off pictures; the plugin for Claude Code does it for you.

1. Make a folder with the `.glb` in it and copy `character.py` and `paint.py` from `skills/game-ready-character/templates/` beside it. Set `NAME` and `SOURCE` in `character.py`.
2. `dotsculpt hero first` loads it, draws it from all sides and measures the joints. Paste the printed `JOINTS` block into `character.py` and correct what `joints_body.png` shows wrong.
3. `dotsculpt hero face` draws the face on a grid. Trace eyes, brows and lips into `character.py`.
4. `dotsculpt hero all`. Then look at the pictures, adjust `paint.py`, and run `paint` and `rig` again.

Loose locks, belts, capes and jewellery each have a setting: [`SKILL.md`](skills/game-ready-character/SKILL.md) has the order of work, [`lessons.md`](skills/game-ready-character/references/lessons.md) what tends to go wrong.

## How it works

| step | what happens |
|---|---|
| canvas | cuts the figure out of every picture and lays all views on one grid: 1000 units = the height |
| dots | rings for trunk and hair, tubes for limbs and locks, plates for buckles, layers for garments, balls for the round volumes of a body, hands with five fingers |
| snap | each dot moves to the nearest edge that has the part's colour inside it |
| shape | distance fields per group become a mesh; parts of one group melt together, groups stay separate |
| fit | the outline is pulled onto the pictures; eyes, brows and lips are carved from their traced outlines |
| light | the program learns the soft light the pictures were painted with; brightness it does not explain becomes folds, pleats and strands |
| order | an inner layer that pokes through an outer one goes back under it, unless a picture shows it there (on steep places such as shoulders some may stay: look from behind) |
| colour | the pictures are projected on and their different light is evened out over the surface; what no picture shows is filled from the same part, never from its neighbour |
| check | nose, sockets, lips, fingers, limbs, chest, waist, seat, and every small thing on your list: there, separate, round? |
| clean-up | about 120,000 triangles, one set of clean textures, crisp drawn eyes and lips, skeleton with fingers, soft and swinging parts, expressions |
| layers | on request, with Claude Code: a mannequin body and clothes that come off. [`tailor.py`](skills/game-ready-character/scripts/tailor.py) sews them: smooth openings, rolled hems, seam cords, one flat colour field per part, and a measure of how jagged an edge is |

The format of the dots: [`skills/game-ready-character/references/dots.md`](skills/game-ready-character/references/dots.md). `out/` holds two models: `<name>_view.glb` with its pictures inside, for any viewer, and `<name>.glb` for a game, whose vertex colours are data for the shader and whose textures lie beside it: [`engine.md`](skills/game-ready-character/references/engine.md). A body with clothes that come off: [`layers.md`](skills/game-ready-character/references/layers.md).

## How good is it?

Measured on the demo in this repository, an original drawn figure of 1.70 m whose true shape is known. Its dots were placed from the pictures alone.

| | |
|---|---|
| outline shared with the pictures | 98 % in each of the three views |
| from the true surface to the model | 2.07 mm on average, 95 % below 6.6 mm |
| from the model to the true surface | 2.54 mm on average, 95 % below 7.4 mm |
| weakest parts | shirt under the jacket 7.0 mm, hair cap 5.7 mm, hair 3.5 mm |
| with pictures of the body in fitted clothes | hidden thigh 3.81 to 2.24 mm, waist 4.51 to 1.23 mm |
| after the clean-up | 120,307 triangles, 63 bones, 0.060 mm on average from the dense model |

The distances count the surface one can see from outside, after laying the model onto the original (a shift of about 5 mm). Real drawings do not match from view to view as well as these pictures do: on another character the error was about 4 mm with three pictures and about 10 mm with only a front picture. Placing the dots is the work: the demo has 152 parts.

### What changed in 0.3.1

**Faces get a form.** Trace the profile of the head from the side picture with all its turning points and DotSculpt builds eye sockets, the bridge and wings of the nose, lips, the dent above the chin and the cheeks, instead of pushing bumps onto a ball. Only the depth changes, so the face stays where the front picture has it. On one finished stylised head used as a yardstick:

| Distance from the true face, mean | 0.3.0 | 0.3.1 |
|---|---|---|
| whole face | 4.41 mm | 2.13 mm |
| cheeks | 7.28 mm | 2.06 mm |
| nose | 1.16 mm | 0.66 mm |
| mouth | 3.20 mm | 2.25 mm |

One head only, and its rules were tuned on the same one, so expect less on others. The yardstick is not part of this repository.

**Real surfaces for thin things.** Four new kinds in `dots.json`: `lock`, `strap`, `ribbon` and `ruffle`. They are laid along their dots instead of being cut out of blocks, so hair, belts and frills have clean edges at any thickness. The Blender panel does not have buttons for them yet: write them in `dots.json`. See the [guide](skills/game-ready-character/references/dots.md).

### What changed in 0.3.0

Start with **Trace body** for a standing character with separated arms. It drafts a small set of editable volumes from the front mask and, when available, side depths. Use `dots trace` to write a suggestion to `work/trace.json`. Only `dots trace apply` or the explicit Blender button adds it to an empty project. Trace includes the visible clothing and hair. It cannot recover anatomy concealed by the outfit or automatically place facial details.

**Body molding** smooths uneven controls and blends the surface near joins during a build. To compare fits, run `dots clay mold=off`, `dots clay` or `dots clay mold=strong`. Each preview replaces the last preview in `work/clay.blend` and `work/clay.png`. It leaves the saved base and the source dots alone. Run Quick or Full to update the base before Clean. A sidebar choice applies to that run. For reproducible settings, put `"mold": "auto"` in dots.json. Per-part settings take precedence. See the [body cleanup guide](skills/game-ready-character/references/dots.md#body-cleanup).

Prep now fits the decimated surface back to compatible points on the cleaned sculpt before unwrapping. Set `REFIT = False` in character.py to skip this step. The [measurements and methodology](docs/benchmark-0.3.md) cover separate tests for traced silhouettes, control noise, 3D surface distance, mesh reduction and the final game export.

### What changed in 0.2.0

The same dots with the engine of 0.1.0 and of 0.2.0, seen from four angles the program never gets a picture of:

| | 0.1.0 | 0.2.0 |
|---|---|---|
| direction of the surface, cloth and skin | 9.8° off | 9.5° off |
| direction of the surface, hair | 25.7° off | 24.0° off |
| depth of the hair | 7.5 mm off | 6.9 mm off |
| colour, cloth and skin | 3.1 % off | 2.9 % off |

The demo has dots for nearly every fold and lock, so it gains little. Coarse dots gain most: pleats, gathers, fur and strands now come from the picture, and one single mass of dark hair stays whole where it used to be cut to pieces.

## Limits

Automatic fitting assumes a clear, consistent pose. Face landmarks, finger separation, hidden surfaces and the underside of loose clothes need inspection. A confident label cannot supply missing geometry. A contact warning can be an intended join. Open garment sheets can remain open after reduction. High-resolution intermediate sculpts and `base.glb` can exceed the delivery budget.


- It does not invent. A lock of hair nobody dotted is not there, and a depth no picture shows is a guess.
- An image-to-3D network is quicker for a rough shape and still better at fine folds: the light gives them only where a picture looks, and a dark pattern on smooth cloth can be taken for one (`relief: 0` on that part stops it). DotSculpt's strength is knowing the parts and staying on the picture's outline.
- Garments are fitted to the pose in the pictures. When the finished demo lifts a leg to 80°, some skin shows through the trousers, and its jacket shows through the scarf at the back.
- Characters that stand upright, one figure at a time. Four legs, sitting poses and two figures in one picture are not supported.
- Tested on Windows with an NVIDIA card. macOS and Linux should work with the same commands but have not been tried.

## Develop

```
python tests/run_tests.py           shapes, order of the layers, demo against its truth: 46 tests, about 100 s
python tests/run_tests.py --full    also the full build and the whole clean-up: about 6 minutes, about 2 GB in tests/tmp
python tests/test_addon.py          installs the add-on in a settings folder of its own: 37 checks, about 45 s
```

Pack the add-on again after a change to the engine: it carries a copy of it.

## Licence

GPL-3.0-or-later, as Blender's own add-ons. **Models you make with it are yours**: the licence covers the program, not its results. Only use pictures you have the right to use.
