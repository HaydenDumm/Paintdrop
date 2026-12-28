# In a game engine

Files per character: `<name>.glb` (meshes Hair, Face, Body and props, skinned; blend shapes blink, angry, worried, open, smile), `<name>.json`, `<name>_paint.png`, `_normal.png`, `_mask.png`. The `.glb` works alone as an ordinary skinned mesh in any engine; the rest makes it move and shine like the drawing.

**json**: `bones` (name, parent, pos), `chains` (swinging strips: name, parent, pts, stiff, gravity, drag, body_r, back = metres behind which hair or a cape stays off the back), `halves` (bones that take half of a joint's turn), `jiggles` (name, mass, freq, damp, limit, swing: a damped spring per bone), `finger_axes`, `eyes` (centre and radii), `look` (iris, hair_light, shade_tint, ink ... as rgb), and what INFO in character.py adds. Space: y up, facing -z; from Blender: (x, y, z) -> (-x, z, y).

**json of a layered character** (references/layers.md): `layers` (Body, Clothes, Hair, Props: names of their meshes), `covers` (garment: the body zones to hide while it is worn), `sets` (mesh: name of its own texture set, "" = coloured by vertex colour alone); chains may carry `torso`, `sheet`, `bend`.

**Vertex colour** on Hair, Face, Body: r = lit by the way the head points, g = ink width for an outline pass, b = drawn part, lit flat. On props: rgb = colour (square root), a = shine.
**mask.png**: r skin, g hair, b shine (> .9 inside the eyes), a contact shadow.

Import the mask and the normal map as plain data (no sRGB), mipmaps on. Halves and jiggles stay still until your code drives them: rotate each half bone by half of its joint, step each jiggle as a damped spring, each chain as a verlet rope with its drag, stiffness and gravity.

**Check in motion**: poses at the joints' limits, face close-ups with open = 1, blink = 1, smile = 1, a swing test that prints how far jiggle bones travel and how fast they settle.
