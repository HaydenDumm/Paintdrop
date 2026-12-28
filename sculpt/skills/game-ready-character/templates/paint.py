"""Paint repair. Try things with QUICK=2 (a quarter of the texels), finish without it. Look after every step (run.sh <char> look light flat ...)."""
from texkit import *
h, s, v = hsv(); r, g, b = c.T
# 0. before anything: which paint is already good? keep it, e.g. src = c.copy() ... c[good] = src[good]
# 1. what is what: masks by colour AND place (colour alone always fails somewhere), then settle() removes specks
hairc = (h > .60) & (h < .75) & (s > .35) & (z > .84 * H)
cls = settle(dict(hair=hairc, skin=(r > .75) & (r - b > .1) & (r - b < .4), gold=(h > .08) & (h < .16) & (s > .4)), z > .84 * H); hair[:] = cls['hair']; skin[:] = cls['skin']
# 2. wrong colours on the hair, then even it out:   fix(hair & ~hairc, hair & hairc, .005, 'hair'); even_hair(hair, hair & hairc)
# 3. cloth with clean borders:                      crisp(dict(leather=..., gold=..., cloth=...), where); relief(cloth)
# 4. plain skin:                                    tone(skin & ~face, skin & ~face, .008)
# 5. Set shine first. Use .3 for cloth or leather, .85 for enamel, 1. for metal.
# 6. Read the two ramp ends from the sheet. See references/style.md.
#    painterly(coat, along=(0,0,1), shade=dark, light=light, quiet=print_mask)
#    painterly(skin, along=limb_tangents, material='skin', blush=joint_mask)
#    painterly(locks, along=tangents, material='hair', lock=(length,across))
# 7. Run the style stage and inspect the patches in the intended game light.
draw_face(); finish()
