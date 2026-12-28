# Lessons
Format: **symptom** - cause - cure. (n) = times seen. Everything here happened on a real model.

- **The waist or legs collapse on a grey clay sheet.** A shadow can be almost identical to the background. Check the mask and the fork in the proposal before sculpting. Adaptive border sampling and closing fine cracks recovered a connected body on the tested sheet. (1)
- **The hind paw points into the opposite leg.** On a staggered side view the widest lower-leg run can switch sides. Track one hock consistently and stop sampling before the floor shadow. (1)
- **A clean silhouette still has a helmet-like skull.** Check the side profile under the hair. Inspect the inferred cap as a separate island, especially at the brow, and replace it with authored locks for a hero. (1)

## Reconstruction
- **A floor shadow joins the paws.** The flank may be hidden behind a far leg. Inspect the side cutout and the last visible arc between the legs. A warning in `work/widths.json` means that the reported mask was too unstable to measure. (1)
- **A shirt follows every hollow.** Use a fitted shell with tension, then inspect the bridge, neckline and underarms in clay. Check that a cuff shared with a material edge gets a single roll. (1)
- **Cloth looks fine until the leg lifts.** Check `clips` on the rig, compare flagged spots with rest and inspect the unoccluded layer before making a local correction. (1)
- **A snout: from the side the face runs straight from the nose to the chin**. Nobody looks at the clay from the side when the paint is good. Look at the bare head at 0, 40 and 90 degrees beside the sheet before any paint; trace the profile with all its turning points.
- **A groove across the face at the height of the eyes**. How fast the face falls back changed too quickly from row to row. It is smoothed in headform.py; if it returns, `eye_corner` is too deep.
- **Thin cloth with jagged edges**. Blocks cannot do it at any size: use `strap`, `ribbon`, `ruffle`, `lock`.
- **A ridge circling the skull at the fringe**. A body-only fit can mistake visible hair for the head outline. Use separate skull depths, keep head protection enabled and inspect the profile in clay.
- **A wavy arm or pinched knee**. Check the adjacent widths and depths in the molding report. Correct one bad row before adding muscle volumes. Pin the joint when a bend is intentional.
- **An apparently detached limb in the labels**. Confirm the triangles really separate before rebuilding the joint. Component labeling now joins roots only and checks both traversal orders.

## Textures
- **Skin or gold colour on the tips of locks, dabs of other colours in hair** - the AI paints from a few views and guesses the rest - masks by colour and place, `settle`, `fix`, `even_hair`. (2)
- **White trim turns into hair, pink edges into skin** - colour rules alone - always add a place (height, distance to the neck); exempt the face from place rules or the chin goes too. (2)
- **Hair behind bleeds into a thin ear rim** - neighbours in space belong to something else - `majority` follows the surface. (1)
- **A visible seam across the hair** - a hard threshold in z - `ss` ramps for every place rule that changes colour. (1)
- **Cloth looks neon after `relief`** - ridges measured from zero - measure against the local mean (`relief` does). (1)
- **Shiny specks on a jacket** - single texels classed as buttons - drop those whose neighbourhood disagrees (`share` < .45). (1)
- **A cuff or stocking edge is ragged on the inside of a leg** - never seen by the AI's cameras - fit the edge on the good side with a few cosines and continue it round. (1)
- **White slivers in closed eyes** - lids do not cover the outermost part - the shader paints the rest as lash (`lids` uniform). (1)

- **Clean trim got ragged and changed colour** - `crisp` over paint that was already good - keep the source there (a mask restores it); repair only what differs from the sculpt. (1)
- **`above` painted gold or skin blotches** - it needs one smooth surface; folds are not - read its line: under about 80% of seeds or a spread over 0.6 mm means do not use it here; fit the piece's own plane instead. (1)
- **A white patch on the back** - a collar rule without a place limit - every garment rule gets a box. (1)
- **Cape or cloth shows white glossy sheets in the game** - gold cloth classed as metal in the shine mask - decide cloth by place as well as colour, inner side and hem included; look at it with the arm lifted. (1)
- **Blocky squares on metal** - a shine value on the steep part of the shader's ramp, block compression does the rest - use only flat values (.3, .6, .85, 1) and a uniform for the amount. (1)
- **Armour burns out to white** - the painting already has its reflections - `look.metal` about .45. (1)

## Shape and unwrap
- **Half a million "jagged" vertices** - roughness from edge lengths - use the change of the normal direction (prep does). (1)
- **Mouth line ends in two pits** - typical for Meshy - `PITS`. (1)
- **Eyes or lips miss from the flat face piece** - sculpted lids cut them off - seeds from the traced outlines (prep does); check the "face pieces" line. (1)

- **A hard line across the neck, seen at once** - head and body made apart meet in an open ring in plain sight - one surface from the jaw to under the neckline, painted by the place of each texel in both textures, a clear shadow under the jaw; other seams go under cloth. (1)
- **The neck looks like a smooth tube** - no anatomy - two muscles from behind the ears to the notch, a hollow there, the shoulders sloping up into the collar, 3 to 5 mm are enough. (1)
- **Neck too long, torso too short on a finished, rigged figure** - do not rebuild - one height map (how far each height goes up) used by every mesh, joint and strand, and small loose pieces moved whole. (1)
- **A hem is uneven only in the game** - the trunk is not its own mirror picture, the pose shows it - pull trunk points half way to the nearest place of the mirrored surface, twice, with soft borders. (1)
- **Chest and jacket front sit crooked as soon as the arms do different things** - heat weights give the arms 20 to 50 % of the whole front, even at the breastbone - no arm bone within 5 cm of the middle (9 cm on what stands out in front), all of it from 11 cm (15), nothing below the armpit, freed share to chest and spine, same rule for every layer; compare mirrored points on the posed body in the chest's own frame, not at rest. (1)
- **She looks lopsided although left and right match at rest** - the standing pose tilts hips and shoulders, or skin above the hip joint follows the thigh (dent and bulge that change sides with every step) - measure roll of hips and shoulders on the posed skeleton first; outside and back of the hip: share the bend by the angle round the joint, all thigh up to 42 degrees from straight down, all hip from 150. (1)

## Rig
- **The neck wrings like a cloth in a wide blow** - the head keeps looking at the target while the chest turns far - limit the turn between chest and face (about 60 to 70 degrees), half of it in the neck joint, and turn the trunk less in the wind-up. (1)
- **Things on the belt sink into wide trousers** - the keep-out radius was made for bare legs - a radius of its own for thigh and knee in each chain (`leg_r`, `knee_r`). (1)
- **Collar, frill, sleeve or suit edge cuts through its neighbour** - separate layers get unrelated heat weights - `r.together` with sigma .013-.018, left and right apart. (3)
- **Dark drips under a scarf, belt or buckle** - the AI welds layers into one skin - `r.hold` round the piece, `r.cut` for hanging tails. (1)
- **Black spikes round a brooch or star** - vertices picked by colour, shaded ones left on another bone - `r.fill`. (2)
- **Big torn sheets at the hips when an arm lifts** - sleeve and trunk divided by a constant x - divide along the measured gap, height by height. (1)
- **Pouch leaves its bottom behind when the leg lifts** - everything near the arm had been excluded - box plus colour, rigid, shared between hips and thigh. (1)
- **Prop floats in front of the hand** - its origin is not the handle - measure the handle's centre, set `offset`. (1)
- **Spike at the lower lip when the mouth opens** - vertices just under the cut not counted as lower lip (rig handles it); look at `open=1` anyway. (1)
- **Neck visible through the open mouth, teeth black** - back wall moved with the jaw; reversed winding let the ink cover the teeth (both handled). (1)
- **Ink dashes on brows, a shadow line above the lips** - the outline pass follows small ridges - vertex colour g = 0 there, b = lit flat (rig does). (1)
- **Jacket bunches when both arms go straight up** - one shoulder joint - known limit, tell the person. (1)
- **Looking into the body when long hair swings aside** - the sculpt has no surface under fused hair - `PATCHES`. (1)
- **Holes or a wrong-coloured fringe where a piece was cut loose** - faces with corners on both sides - `r.cut(..., keep=True)` between like colours, plain `r.cut` between different ones, `TIDY_CUTS`. (1)
- **A cut in cloth that never moves apart leaves a torn line at rest** - cut only where the two sides really move differently. (1)
- **Long hair rips off the shoulders when the head turns** - all of it hung on the head - back hair as a sheet with the neck as parent, front locks blend to the chest. (1)
- **Cape flies up to the shoulders in a run** - drag above 2 with little stiffness - drag about 1.5, stiff about .06; tabards 1.3 and .11. (1)
- **Wings or halo taken for arms by `joints`** - `DROP` them at load, bring them back as PROPS with `absolute=True`. (1)
- **An arm fused with a cape or bag is open inside once it is cut free** - there never was a surface - mirror the intact arm with its weights swapped left to right, and bring it in as a patch. (1)
- **Torn edge where cloth was cut** - read it height by height and lay a smooth strip .8 mm above what is left, rims tucked in; remove every face with a corner beyond the new edge, let the ink run out at the strip's end. (1)
- **Crumbs of a wrong colour beside a cut are often holes that show the inside** - close them region by region in the colour of the face next to them, then validate the mesh: filling can make double faces. (1)
- **Slivers in the face only in some poses** - a mask picked by colour (armour) caught single points on the border of face and hair - look for edges above the collar whose ends hang on different bones; check a face close-up in the fighting stance, not only at rest. (1)
- **A thin line all round where neck and head meet** (dark at the nape, pale at the jaw), which no repainting removes - it is an open gap under a millimetre: push the top ring of the neck 6 mm up inside the head and 1.6 mm inwards, keep normals and paint from before the move. (1)
- **Closed eyes leave a slit** - move the lid 2.5 to 5 texture pixels past the lower lid, give the closed lashes their own curve with the outer corner, keep the brow out of the fade. (1)
- **Lock ends cut off square by the reduction** - draw the last 13 mm to a point and thin the ink there; search once outwards and once downwards, or the locks at neck and cheek are missed. (1)

## Base out of dots
- **Bald spot on the head** - the skull mass was trimmed to the hair's outline and nothing lay under the gap - the scalp is always closed now (`scalp`); still look at the crown from above and behind. (1)
- **Drawn head beside the middle of the body, everything on it shifted** - sheets are drawn, not measured - `"middle"` in the picture; compare the chin with the navel first. (1)
- **Eyes take the colour of the lashes or hair** - the iris is a few pixels wide - give `face.look` and trace the iris; look at it at full size. (1)
- **Hair traced lock by lock comes out rough or with locks missing** - trimming and layer order are made for a rough mass - one group, `carve` empty, `keep` hair, `fit` false. (1)
- **A front view alone looks right and the turned view is wrong** - depth is a guess there - about 10 mm mean error against 4 mm with three pictures, on a figure of 1.74 m: ask for the side view. (1)

## Layers (body, clothes, hair as separate meshes)
- Clothes cut out of a sculpt look cheap from close by: jagged edges (1.0 to 1.4 mm), no hem, trims painted across the triangles. The person sent four pictures of exactly this. New tight clothes over the body took 10 s to compute and solved all of it at once; cleaning the old ones never did. (1)
- A narrow place of a garment is measured, not judged by eye: the one-piece was 2 cm wide between the legs and left the sides open. (1)
- Ask of every part: would a tailor sew this as a separate piece? If not, it belongs to its garment. Helper parts are visible in the `.blend` and read as mistakes. (1)
- A foot, sock or stocking in a boot nearly always looks out at the toe, and in a cel-shaded picture a white patch there passes for a highlight. Look at the boots in Blender from the front and the side, with the final file. (1)
- **Base layer looks out at elbows or hips** - its painted area was bigger than the garment - paint it only inside the smallest garment, with height and arm limits. (1)
- **Notches and an ink line where head and face join** - triangles of very different size - `refine` near the line first, spread the move (`sew`), ink width to a quarter along the join. (1)
- **Fingers weld or hands shrink** - the smoothing reached them - soft = 0 for hands, toes, face. (1)
- **Ragged neckline of an inner garment** - it was never modelled below the outer one - cut it along a curve of measured points and sew `piping` on it. (1)
- **The forehead keeps the shadow and colour of a fringe that is gone** - it was painted into the face - refill that strip from the skin round it. (1)
- **New hairstyle: locks sunk into the cheek, lashes through hair** - fitted to the picture, not to the head - `lift`. (1)
- **Back hair tears into strips, locks go through the arm, the fringe turns inside out at a hit** - each strand moved alone and without limit - `sheet`, arm capsules, `torso`, `bend`. (1)
- **The merge reads yesterday's result as its source** - input and output had the same path - the finished old model is copied to the build's own `old/` folder and only read there. (1)
- **Kinked hems, slivers and tiny holes in tight cloth in deep poses, though the weights are smooth** - the export keeps four bones per point and drops the rest, a step wherever the fourth and fifth swap - `tailor.four(w)` on body and cloth after all easing: it takes the fifth weight off all of them. (1)
- **Base layer pokes through beside a hem after easing the cloth's weights** - cloth and body no longer bend alike - ease the body's weights there (region mask, about 36 rounds) and let the cloth copy them. (1)
- **Leg opening looks like a U** - one curve from hip to hip - tables of half width per height, front and back apart: straight lines into a narrow strip that stays narrow underneath and opens late behind. (1)
- **Hollow or dimple above the seat** - the fit under old clothes followed their dent - measure the depth of the middle line against its sides per height, ease only the hollow. (1)
- **Hair looks like clay** - one flat light band - two bands along "down, laid onto the surface" (not the tangents: hair islands are packed rotated), streaks by the angle round the head, a tie point the combed back hair runs to. (1)
- **Tights look like white paint** - no skin in them - mix the skin tone in by thickness and viewing angle, denser at outline, garter, heel, toe; stays opaque, so no sorting trouble. (1)
- **Jacket torn where the collar goes over into the lapel** - the sculpt has a hole there and trimming the borders cut the last strip - cut the remains out (a ball of 8 mm), draw the missing edge as a smooth curve between two sound places, fill the closed line with the smallest surface, refine it, and solve for smooth curvature together with two rings of the old cloth (`mended` in the character's jacket script). Let trims end on the finished cloth, both at one point. (1)
- **White cord shows through on the inside of a collar** - round cord on a single sheet - flat underside there; always look from inside and above at neck openings. (1)
- **Two garments sit centimetres off the body when everything is put together** - the yardstick sculpt was replaced after makers had loaded it - give it a version in its name, start nobody before it is final, measure each part at hand-over. (1)
- **A scarf tail swings through belly or chest** - its chain may go to every side - a `back` limit on the chain, like a cape's. (1)
- **Fine dark cracks on skin along the seams of the picture** - the ground between the patches still holds the old colour, two pixels outside is enough - fill the ground from coarse to fine with the colour of the patch beside it, in all three pictures. (1)
- **New face form does not show, or the inside of the mouth flickers** - expressions keep the old form, and layers behind the lips were set to the same depth - measure the change on the outermost surface, add it to every point behind it and to every expression. (1)
- **Skirt stands off the corset, belts hang in the air** - each was fitted to the body for itself - one common surface by angle and height, from the hem of the upper piece on; belts keep their thickness, their inner side rests on it. (1)

## Tools
- **Helpers side by side filled 32 GB of memory** (nine Blender and eight game runs at once) and the person's computer stalled - a queue for heavy programs: three at a time, none started below 5 GB free. Say so in every helper's task. (1)
- **Cloth inside out** is not seen in shaders that draw both sides, only as dark ink - `orient.py` counts first hits that look away, and flips whole pieces. (1)
- **Face shadow like a moustache in an own test scene** - the head materials never got `fwd` - set it from the head bone every frame, like the game. (1)
- `rig` writes the `.blend` into ART: set `SCULPT_BLEND` and `SCULPT_OUT` when the source folder must stay untouched. (1)
- Bones in a mesh's skin are all bones of the rig: never take the first bind as "its" bone; name it in the json. (1)
- A game may set the shader's colours again each time the stage changes and wipe the character's own: keep them as metadata on the material and multiply. (1)
- `share` and `near` cost time per point asked: pass only the texels in question, never all millions. `above` takes about 6 s a call.
- Build the `.blend` in its final folder: moved afterwards, its texture links break. (1)
- A `#` comment inside a one-line block swallows the rest of the line; it once switched off a whole step and the picture even looked better. Read the log for the step's own line. (2)
- numpy lives inside Blender (`.../python/bin/python.exe`), there is no system Python. Blender logs every saved picture: run.sh filters it.
- After a mode switch fetch `me.uv_layers['UVMap']` again; clear old vertex groups before weights.
- `x ** .7` of a slightly negative number is NaN: clip first. Do not reuse r, g, b as loop names.
- Tests that measure latency fail when four programs run beside them: run those alone. (1)
- Two stages of one character write the same file names only if they are the same stage: load first, then survey, joints and face may run together.

## Handled by the scripts now (no need to think of it)
dark hair torn into shelves and holes because it was taken for dark tights or lashes - close-up of a head laid over the thighs - squares of the back picture's colour on the side - holes and stains in the fringe - labels of millions of triangles (45 s to 1 s) - baking in one session - fingers and knuckle row found from the surface - arm next to a bag mirrored from the other side - crotch found although the thighs touch - pearls shaded as balls - four bones per vertex - loose pieces without heat weights
