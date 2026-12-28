"""Settings of one character. Lengths in metres: z up, facing -y, feet on z = 0, her left hand at +x.
Fill in from top to bottom; run.sh prints blocks to paste."""
import numpy as np
from kit import ss
NAME, ART, SOURCE = 'name', 'C:/path/to/the/folder/of/the/sources', 'name-reference.glb' # results go to ART/../assets/characters unless OUT says otherwise
HEIGHT, TRIS = 1.75, 120000                 # HEIGHT to the very top of the hair; SCALE=... instead keeps an exact factor. TURN=180 if she shows her back
PREFERRED, BUDGET = 100000, 150000  # desired count and final ceiling, props included
PAINTERLY = dict(strength=1., quiet=[])
SPACE = dict(px=.0001727, u0=550, v0=500, z0=None) # z0: printed by the face stage
# JOINTS = dict(...)                        # printed by the joints stage; right side = mirrored left unless listed. HAND = 5x4 points only if the finger search failed
FACE = dict(half=.078, low=1.45, high=1.67, back=-.03) # the front of the face that becomes one flat texture piece: half width, neck to forehead, how far back
PITS = []                                   # (x, y, z, radius): holes to smooth, often at the ends of the mouth
DETAIL = []                                 # (weight, lambda x, y, z: mask): .15 keeps thin things such as earrings, .95 lets go
# ---- traced on face_all.png / face_zoom*.png. Outer = away from the nose. A lash shape is top + out + bed; the eye opening is lid + bed + low
# EYES = [dict(top=[inner..outer], lid=[outer..inner], out=[outer tip..lowest], low=[lowest..outer], bed=[inner..lowest], iris=(u, v, radius across, radius up)), ...]   first the one on the left of the picture
# BROWS = [[closed outline], [closed outline]]
# LIPS = dict(top=[left..right], bottom=[right..left], line=[left..right, 11 points, a little longer than the lips])
# LOOK = dict(iris_mid=..., brow=..., lip_low=...)   colours that differ from texkit.LOOK
# ---- soft and loose parts
JIGGLES, STRANDS, DANGLERS = [], [], []
# SHEETS = [dict(name, parent, where=mask or 0..1, cols=[[top .. bottom], ...], stiff, gravity, drag, body_r, back)]   capes, tabards, long hair: several chains side by side
# CHAINS = [dict(name, parent, pts, stiff, drag)]   swinging bones for a prop;  HAIR_LOW = how far down the hair reaches;  HAND_R = 5x4 points when the hands do not hang alike
# PATCHES = [dict(x, z, fit, inside, like, weights)]   a plate where the sculpt has a hole under fused hair;  TIDY_CUTS = True: crumbs and small holes left by r.cut
# def weights(r): ...                       # r.W, r.I, r.J, r.x ...  r.together(src, dst, amount, sigma): layers that touch must share weights
#                                           # r.hold(piece, zone): what lies beside follows it; r.cut(tail, zone): free a welded tail (keep=True where both sides have the same colour: no holes); r.fill(mask, zone): close a colour-picked piece
# def ink(r, k): return k                   # thinner ink where it scratches: elbow folds, between cuff and skin
# PROPS: file, part, bone, offset, scale, turn, shine; limit = function(object name) -> triangles; absolute=True keeps the sculpt's place; joint = function(object name, V) -> [(bone, weights)] spreads one mesh over many bones
PROPS, EXTRA_BONES, INFO = [], [], dict() # also materials={mesh name: dict(kind='sunlight', ...)}, wings=[...], look metal=0..1; INFO: tip, base, muzzle, grip, grip_off, look=dict(iris=, iris2=, deep=, hair_light=, shade_tint=, ink=, halo_low=)
