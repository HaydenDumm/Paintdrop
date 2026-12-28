# Demo: a traveller with a known truth

An original character, modelled only for this repository. `make_truth.py` builds and photographs her, `dots.json` was written from the pictures alone, and the distance between the two shows how good the engine is.

- `front.png`, `side.png`, `back.png`: the pictures; `body_*.png`: the same figure in plain fitted sports clothes, same camera.
- `dots.json`: 152 parts in 22 groups. `truth.npz`: 47,734 points of the real surface with a part name each, used by the tests only.

```
dotsculpt demo dots canvas          then: dots build quick (35 s) or dots build (75 s), dots check, dots clean
dotsculpt demo prep                 then: bake, paint, rig, measure (3 minutes together); or all of them: dotsculpt demo all
blender -b --factory-startup --python demo/make_picture.py -- demo demo/work      the picture docs/demo.png
blender -b --factory-startup --python demo/make_truth.py -- demo                  pictures and truth anew (100 s)
```

Expected: 98 % of the outline shared in every view, `0 to look at`, 2.2 mm from truth to model and 2.7 mm back on average (she is 1.70 m tall); `expected.txt` holds what `measure` says of the finished model. With `"body_pictures": {"front": "body_front.png", "side": "body_side.png", "back": "body_back.png"}` in `dots.json` the hidden body comes nearer to the truth: thigh 3.8 to 2.3 mm, waist 5.0 to 1.3 mm.
