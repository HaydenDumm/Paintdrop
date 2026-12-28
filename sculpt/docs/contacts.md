# Checking layers and attachments

Run these from the same project directory and work folder used to build the model.

```
dotsculpt demo dots sizes
dotsculpt demo clips rest
dotsculpt demo clips
```

## Dimensions

After `dots build`, `dots sizes` snaps controls using the normal build path and checks each non-cut part against the labelled triangles in `work/base.npz`. For each part, `work/sizes.json` lists the drawn box, the complete built box and the visible built box. Width, height, centre and differences are in millimetres. Coordinates follow the canvas, with horizontal zero on the centreline, vertical zero at the crown and positive values downwards. A check appears when either size or centre misses the drawing by more than the larger of 3 mm and 5% of the drawn size on that axis.

A camera ray checks visibility at every labelled vertex. A hidden part can be correctly sized. Check the full box before resizing anything. The swept path and radii of a tube approximate its outline. A belt specified only by height uses its parent's ring widths if present. A missing outline is reported, never silently counted as a match. A named inventory receives one summary per entry, with the largest visible member printed and all members in the file. Rebuild after changing controls.

## Fit and movement

`clips rest` checks the rig in its rest pose. Without a saved rig it checks the latest base or reconstruction. `clips` additionally inspects left and right running strides, a crouch, arms overhead, a 40-degree trunk turn and an 80-degree left leg lift. Without a rig it reports that only rest was checked. Use `rig` once to update an older file lacking the new face-group labels. A fresh Blender process evaluates the armature, including its half-angle helpers, and exits without saving.

`work/clips.png` shows up to twelve pairs with the deepest estimated intersections. Gold and blue identify the two layers. A small white ring marks the sampled location. Each panel isolates the two surfaces and clips the inspection camera close to the contact, so other clothes cannot hide it. See `work/clips.json` for all group verdicts, world coordinates in metres, estimated depths in millimetres, and new contacts by pose. The posed lists omit crossings already seen on the same triangles at rest.

Layers are the groups used by `dots build`. Give independently moving accessories distinct groups. Surfaces fused into one group are checked together, with no test for self-intersection. A crossing is found by triangle overlap, then sampled near the crossing to estimate depth. Fit checks for skin and overlapping garments count outward breakthroughs. This prevents counting a body correctly enclosed in its shirt as a fault. The result is a local estimate. Tangencies, very small details, open hems and intended seams still need visual review. A completely buried object without crossing triangles can escape detection. Check its visibility with `dots sizes`.

For parts attached using `on`, the named support allows a sink up to `thick` canvas units. There is a 0.25 mm numerical tolerance. For intended joins add a top-level setting such as `"touch": [["buckle", "belt"]]` to `dots.json`. Names resolve to the groups containing those parts, so an allowed join covers that whole pair of groups.

## Bounded correction

A top-level `"lift_small": true` opts into correction at build time. It only lifts thin, separate sheet groups above skin, including fitted fabrics, straps, ribbons, ruffles and locks. The body stays fixed. It skips a layer with a measured fault of 6 mm or more. It rejects motion of 6 mm or more, new detected pairs and increased penetration, and requires a measurable improvement. Rebuild and check in motion after any correction. This is a rest-pose adjustment, not a cloth simulation.

## Testing

`python tests/test_clips.py` runs the synthetic fixtures inside Blender. Passing a rigged demo directory as the first argument adds an integration check for the fourteen inventory entries, seven poses and known trouser and scarf contacts. The latter checks are specific to the original demo and can change if the model itself is repaired.
