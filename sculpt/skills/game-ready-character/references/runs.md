# Runs
Newest first: character, minutes per stage, what was corrected, what cost the most time, and one line "Do first next time".

## 2026-12-27 ? 0.3.2 reconstruction and fabrics

One automatic three-view demo, one grayscale humanoid, one standing wolf and an authored jacket. Rebuilt after checking the hair cap, forearms, shoulder shape, shadow gaps and hock. The automatic demo measured 6.51 mm mean versus 8.83 mm in 0.3.1. The full legacy pipeline took 10.7 minutes including the bake. The add-on passed 44 checks. A fitted fabric band initially joined the leg openings. Extending its center controls through the actual fork gave three closed trim loops. The jacket close-up verifies the two stitched rows.

Do first next time ? inspect the registered silhouette and the clothing boundaries across views. Confirm the intended number of openings before rendering grain or reducing topology.

## 2026-12-27 - DotSculpt 0.3.1 (faces and real surfaces, half an hour)

A finished stylised head as yardstick, only measured, never copied. A head of plain rings with about 30 numbers read off the outlines: whole face 4.41 to 2.13 mm, cheeks 7.28 to 2.06, nose 1.16 to .66, mouth 3.20 to 2.25. The general rules it showed: a face falls back with the power 1.5 of the distance from the middle, not 2; the inner eye corners lie 5 units behind the root of the nose; beside the wings the cheek lies a little behind the line from root to foot of the nose. The yardstick's own proportions are in no file.
New kinds lock, strap, ribbon, ruffle. Trying it on a real project showed two faults the yardstick did not: a groove at eye height and a visible border at the temples.

Do first next time. Give the add-on buttons for the new kinds. Eyelids are still only a soft bulge without traced eyes.

## 2026-12-27 - DotSculpt 0.3.0

The full demo suite took 509 seconds on Blender 5.3.1. The full-detail build took 131 seconds, the largest single reconstruction stage. The release passed 68 engine and 41 add-on checks. A body-only build had pulled the skull toward the hair and rough traces produced bumps at the arm and waist. Capping that fit, smoothing controls, correcting connectivity and refitting the reduced mesh lowered the noisy-case mean from 6.01 to 5.22 mm. The finished sculpt-to-game mean was 0.060 mm. Check both directions against the reference too. The standard exported-model-to-reference mean rose from 2.52 to 2.61 mm.

Do first next time. Compare Clay preview in Auto and Off before adding small details. Check the shoulder, wrist, neck and knee at three-quarter angles. Keep a separate body reference when clothing hides them.
