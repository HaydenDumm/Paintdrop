# A character in layers: body, clothes, hair, props
When: the person wants outfits to change, a mannequin to dress, a new hairstyle on a finished character, or clothes that can be damaged. Each layer is a mesh (or a few) of its own, all on one skeleton. Tools: `scripts/layerkit.py` (its header lists them), run through `run.sh <folder> script <your file>.py`.

**Pictures to ask for**: the full look (front, side, back) and a body sheet in the same pose and size, in plain fitted sportswear. The body sheet gives the shape; what the figure wears on it is only there so that the picture can exist and never becomes a layer.

**The body is a shop-window figure**: smooth, closed, without details, a plain fitted base layer painted as part of its surface. That is what clothes need below them, it suits every rating, and it is less work. The base layer has to be smaller than the smallest garment, or it looks out at the hips and elbows.

**List the garments from the sheet by name before the first dot**, back view included, and tick them off against the first build. Never swap a piece for another one on your own judgement (shorts for briefs was sent back). Where the sheet shows skin, no base layer may show: its border is the garment's own cut line, 4 to 6 mm further in, taken from the garment by script.

## Order of work
1. **Take the finished model apart** (skip for a new one: a dots base already is in parts). `grow` with seeds per garment; look at the pieces in colours, pulled apart. Skin that shows is a `stop`. Keep UV and weights: old garments keep their old textures.
2. **Body**: dots for the body sheet, or the visible skin and tight cloth continued under the loose cloth. Then `under(...)`: bands, seams and folds disappear where cloth hides them, skin that shows stays exact, and nothing sticks out of its clothes. Hands and feet are left alone (soft = 0), or fingers weld.
3. **Zones**: cut the body where garments end, a hand's breadth inside them: trunk, arms, hands, legs, feet, and the rest that is always visible. What is hidden costs nothing and can never poke through. Write down which garment covers which zones. A zone is hidden only if the garment covers all of it, in every pose: leave 2-3 cm of skin under every opening.
4. **Garments**: whatever was cut out of a sculpt has torn edges, painted trims and holes where another layer lay on it. Tight clothes are made new over the body, loose ones get new edges: see "Sewing" below. A garment is one complete mesh: no filler part under it ("suit under the jacket") for something the garment itself should be. The one good reason for a second part: it has to vanish under another garment, like the foot of a stocking that is taller than the toe of the boot.
5. **Head and face**: the drawn face stays; the rest of the head is new and sewn to its edge: `refine` near the edge to the same fineness, `split` close to it, `sew`, copy the face's shape keys to the sewn points, no ink line along the join.
6. **Hair** from dots: one group with all locks that touch, no carving, `fit` off; strands painted along each lock; hidden inner faces out; its own texture. Then `lift` beside the face and look at it from the front, three quarters and the side, eyes open and closed.
7. **Weights**: `carry` from the old surface beside each point; whatever is worn directly on something takes that something's weights.
8. **Merge**: a collection per layer in the `.blend` (that is what the artist opens), one mesh per garment in the `.glb`, and the table of what covers what. Save the bare figure once as its own closed `.blend`: new clothes are modelled on that.

## Sewing (`scripts/tailor.py`)
Tight clothes (one-piece, stockings, gloves, leggings):
1. **Lines first.** Take the old garment's border or painted trim as points and turn it into a curve with `loop` or `line`; lay it back on the body. Move the curve where the old outline was wrong: an opening may never leave a strip so narrow that skin shows beside it. Between the legs at least 3 cm wide at the lowest point, with the sides of the curve running into it without a kink.
2. **Cloth**: take a patch of the body itself, fine enough (3-4 mm), cut it with `beside` and `split`. `drape` lets it stand off the skin like the old garment did, at least 1.2 mm.
3. **Hems and seams are bodies, not paint**: `hem` rolls an oval along the curve, 6-8 mm wide and about 2 mm high at openings, 4 mm for seam cords, a third of it sunk into the cloth, so that it touches the skin and nothing gapes. `band` for garters, belts and cuffs. Seam cords end inside another hem, never in the open.
4. **Colour per part**: every part of one colour gets one point of a flat field (`fields`, `swatch`). Then no colour can run into the next one. Only patterns (ribs, quilting) need a real unwrap.
5. **Weights**: the cloth has exactly the body's weights beside each point. Hems get theirs through `along`: copied point by point they crumple in a deep bend.
6. **Ink line**: thin parts need a thin outline (vertex colour g .2 to .4), or a white cord turns into a dotted line in the game.

Briefs: a fitted surface with a short leg first (rows over the trunk, rings round each thigh, a covered gusset), then `cut` it along a leg line, a row given as a function of the distance from the middle and of front or back, fuller over the seat; a hem on the open edge. Quicker and cleaner than building the leg opening directly.

Loose clothes (jacket, skirt, coat) keep their folds from the sculpt; edges and trims are new:
- Cut the border a few mm inside its teeth along a smoothed line, distance measured over the surface (straight distance goes through to the other side and tears holes). A cuff or a glove: cut with a plane just under the lowest notch. Then a rolled hem over the cut.
- Paint the old trim over: every point takes the median of the clean cloth colour nearby, plus everything within 4 mm of the old trim, which is where the fringe sits. Then a cord on top.
- Lines of a trim: a dozen rough points from a straight picture, thrown onto the mesh, pulled to the middle of the paint. Draw them in pieces between the corners, or smoothing rounds off lapel tips. On a symmetric garment draw the side with the whole paint and mirror it.
- A seam between two colours that the texture frays (sleeve band to frill, boot to sole): find per angle round the limb the height that parts the colours best, median, smooth, and lay a cord over it.
- Buttons: press the old relief flat, set a dome on top. A torn turned-in facing: trim it short, lay a clean lining band along the hem. Torn frills and bows: model them new along lines measured on the old ones; that takes minutes and gives one flat colour each.
Before finishing: `borders` prints every open border and how jagged it is. Above .8 mm it looks torn; it has to be smoothed or lie completely under a hem. Then a deep crouch and a high kick from the front, the side and behind.

## Hair that swings and stays hair
| setting per chain | what for |
|---|---|
| `torso` (half width, half depth) | an ellipse round the chest and back that hair may not enter; better than one distance for behind |
| arms as capsules | long locks slide over the shoulder instead of through it |
| `sheet` | neighbours in the back hair hold on to each other, so a turn does not tear it into strips |
| `bend` (radians at the root) | a jolt can not turn a lock inside out: fringe .30, side locks .36, front locks .30, back .42 |

Judge it at the jolts, not only standing: hit, dive, sudden turn, landing, at the first two or three frames, from the front and the side.

## Checks
- Every layer alone, then one more each time, front and back: is each complete and closed where it has to be?
- The full costume: no zone, no base layer, no skin where cloth belongs. Garment by garment off and on again.
- Twisted poses (arms up, crossed, deep crouch, high kick, back bent) at the borders of zones.
- Two of the same character in one scene, one undressed: nothing shared between them.
