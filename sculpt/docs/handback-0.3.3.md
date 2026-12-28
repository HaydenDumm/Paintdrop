# DotSculpt 0.3.3 handback

## Scope and evidence

The new sheet check, surface paint, contact tools and anatomical controls run locally in Blender. The existing anatomy table is unchanged. The new cross sections are hand-authored. All measured errors below concern the supplied development figure or authored synthetic tests.

- On 12,910 reference samples, the automatic body reconstruction changed from 6.51 to 5.32 mm mean distance and from 24.62 to 20.21 mm at the 95th percentile. The reduced body also measured 5.32 mm. Registration permits translation only. This is a one-direction comparison on a development figure.
- Front sections differing by over 5% fell from 16.8% to 7.9%. The largest absolute error in rows 165 to 235 fell from 41.25% to 5.56%. The separate synthetic three-view arm and chest test measures the proposed field before cleanup. The mean distances fell from 3.275 to 1.175 mm and 18.762 to 4.169 mm respectively.
- The authored full build retained 98.4%, 98.1% and 98.4% outline overlap and measured 2.07 and 2.54 mm in opposite directions. Its 63-bone rig used 120,303 triangles. The rigged distances were 2.07 and 2.60 mm. The separate quick rig test identified both the scarf contact and the lifted-leg trouser contact.
- Automatic knit detection found four bindings on the body demo. Review the painted patches under the intended lighting. Fine fingers, support under loose panels, face landmarks and complex hair still need artist inspection. Crossing tests can report intended joins. The program does not guarantee watertightness for authored open panels, animation topology or physically simulated fabric.

## Reproducing the checks

Use Blender's bundled Python for the test scripts. Run test_reconstruction.py, test_sheetcheck.py, test_limbs.py, test_style.py, test_delivery.py and test_clips.py under tests. Use Blender in background mode for test_fitted.py with two working directory arguments after the double dash. Run test_addon.py and run_tests.py --full --fresh --serial. Run benchmark_reconstruction.py with an extracted 0.3.2 source folder, a new results folder and --repeat 3. Use check_delivery.py in background Blender with -- followed by the output JSON path and one or more project folders. It inspects the serialized positions, indices, welds, edges and distances in both directions.

## Merging a private skill

Back up the destination. Keep private passages, settings, history and examples local. Merge SKILL.md, references/lessons.md, templates/character.py and any customized paint code manually. Reconcile scripts including anatomy.json, the style template and the dots, reconstruction and style references. Verify the public version against a clean scratch checkout. A publisher must refuse outstanding skill changes and missing scripts and must retain JSON files. No external skill installation, commit or push is part of this package.

## Added SKILL.md text

## The look

Use painterly surfaces by default, including every rework. Read [the paint guide](references/style.md). Follow the form with broad marks, keep faces and tiny designs clear, and inspect the real fabric and edge trim in light. Compare the patches from `style` to the pictures and check the result in the game.

## Shape and movement

When supplied, register a separate head sheet with `--head` and `--head-cuts`. Inspect `work/sheet.png` and clay before refining the dots. Correct the crop or mask on any untrusted view. Check the neck, wrists, chest, seat and leg gaps in multiple views. Use `dots sizes` on the built base, then `sheet` and `clips` after rigging. Review contacts in motion before delivery. Count the whole export including props. Prefer 100,000 triangles where detail survives, aim for 120,000 and stay within 150,000.

## Added lessons.md text

- **A floor shadow joins the paws.** The flank may be hidden behind a far leg. Inspect the side cutout and the last visible arc between the legs. A warning in `work/widths.json` means that the reported mask was too unstable to measure. (1)
- **A shirt follows every hollow.** Use a fitted shell with tension, then inspect the bridge, neckline and underarms in clay. Check that a cuff shared with a material edge gets a single roll. (1)
- **Cloth looks fine until the leg lifts.** Check `clips` on the rig, compare flagged spots with rest and inspect the unoccluded layer before making a local correction. (1)

## Inventory against the 0.3.2 source archive

### Added

- docs/contacts.md
- docs/handback-0.3.3.md
- skills/game-ready-character/references/style.md
- skills/game-ready-character/scripts/brush.py
- skills/game-ready-character/scripts/clips.py
- skills/game-ready-character/scripts/clipview.py
- skills/game-ready-character/scripts/contacts.py
- skills/game-ready-character/scripts/delivery.py
- skills/game-ready-character/scripts/fitted.py
- skills/game-ready-character/scripts/lettering.py
- skills/game-ready-character/scripts/limbs.py
- skills/game-ready-character/scripts/matte.py
- skills/game-ready-character/scripts/poses.py
- skills/game-ready-character/scripts/sheetcheck.py
- skills/game-ready-character/scripts/sizes.py
- skills/game-ready-character/scripts/style.py
- skills/game-ready-character/templates/style.json
- tests/check_delivery.py
- tests/test_clips.py
- tests/test_delivery.py
- tests/test_fitted.py
- tests/test_limbs.py
- tests/test_pose_quality.py
- tests/test_sheetcheck.py
- tests/test_style.py

### Changed

- .claude-plugin/plugin.json
- README.md
- blender_addon/blender_manifest.toml
- blender_addon/scene.py
- blender_addon/shapes.py
- blender_addon/ui.py
- dotsculpt.py
- skills/game-ready-character/SKILL.md
- skills/game-ready-character/references/dots.md
- skills/game-ready-character/references/lessons.md
- skills/game-ready-character/references/reconstruction.md
- skills/game-ready-character/scripts/autotrace.py
- skills/game-ready-character/scripts/dotkit.py
- skills/game-ready-character/scripts/dots.py
- skills/game-ready-character/scripts/fabric.py
- skills/game-ready-character/scripts/features.py
- skills/game-ready-character/scripts/forms.py
- skills/game-ready-character/scripts/kit.py
- skills/game-ready-character/scripts/mold.py
- skills/game-ready-character/scripts/prep.py
- skills/game-ready-character/scripts/recognition.py
- skills/game-ready-character/scripts/reconstruct.py
- skills/game-ready-character/scripts/rig.py
- skills/game-ready-character/scripts/run.sh
- skills/game-ready-character/scripts/sheets.py
- skills/game-ready-character/scripts/texkit.py
- skills/game-ready-character/templates/character.py
- skills/game-ready-character/templates/paint.py
- tests/benchmark_reconstruction.py
- tests/run_tests.py
- tests/test_reconstruction.py
- tests/verify_reconstruction.py

### Removed

None.
