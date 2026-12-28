# DotSculpt 0.3.4

## Image review and style compatibility

Start with the [README workflow](../README.md#use-ai-with-a-projects-style-skill) and [assistant response format](../skills/game-ready-character/references/direction.md). Use the modeling skill in this checkout. Pass your own style skill as data. Its text, training examples, source images, saved responses and history stay in your private workspace. Merge local changes to customized scripts separately. A pre-existing installed copy of the modeling skill does not gain new commands until updated.

The assistant sees the project through its own host. The program does not call a service. The assistant can identify the subject, select defaults, supply measured landmarks, name regions, mark protected areas, guide fitted bands and suggest local sculpt strokes. An approved profile carries reusable art settings. Plain Markdown needs interpretation. A structured profile or a guide with one dotsculpt block can be applied directly. The program checks the images and registration, preserves artist controls and records effective settings. A local profile can be used offline.

This release improves the automatic silhouette fit after cleanup. It reduces ambiguous profile corrections near overlapping upper legs, restores color ownership across reduced fabric boundaries and adjusts form and paint on faces, feet and quadrupeds. Hair, held items, partial occlusions, unusual limb counts and soft clothing still need inspection. A fitted reconstruction is a preview sculpt. Review and author the parts, face and rig controls before the animation workflow.

## Measurements

The same three development body views went through the automatic reconstruction command with default controls. Only the separate scoring process used the reference surface. Values are one-way distances from 12,910 reference samples to the detailed reconstruction after translation. Timings are local medians from three fresh projects per version, including startup, preview and export. The run order rotated each round. Triangle counts include trim in the serialized GLB.

| Version | Mean distance | 95th percentile | Mean front width error | Front sections off by over 5% | Median time | GLB triangles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3.2 | 6.51 mm | 24.62 mm | 4.69 mm | 16.8% | 10.15 s | 207,514 |
| 0.3.3 | 5.32 mm | 20.21 mm | 1.67 mm | 7.9% | 11.84 s | 119,994 |
| 0.3.4 | 5.28 mm | 19.92 mm | 1.43 mm | 5.6% | 13.09 s | 119,996 |

The changes in 0.3.4 reduce width errors on this example and add about 1.25 seconds. These numbers cannot predict the quality or speed of an arbitrary model. The shipped part prior did not change. New support for a vision assistant adds no trained weights.

A separate authored example with a live art guide and reviewed profile passed the full 70-check pipeline including baking and rigging. Its skeleton has 63 bones and all vertices are weighted. The final GLB had 120,303 triangles. The reduced model averaged 0.067 mm from the sculpt. Rigged distances averaged 2.07 mm from reference to model and 2.60 mm in reverse. The pose contact report flags possible overlaps for inspection, including intentional joins. Passing the tests does not guarantee clean motion.

## Repeat the checks

Use the Python bundled with Blender 5.x. Keep environment style paths unset for a comparison of defaults. Use a fresh output directory. The full test also exercises the live guide when both style environment variables are set.

```sh
python tests/benchmark_reconstruction.py ../0.3.2 comparison --middle ../0.3.3 --repeat 3
python tests/test_direction.py
python tests/test_reconstruction.py
python tests/test_style.py
python tests/test_limbs.py
python tests/test_delivery.py
python tests/test_sheetcheck.py
python tests/test_clips.py
python tests/test_addon.py
python tests/run_tests.py --full --fresh --serial
```

In Blender background mode use `tests/check_delivery.py` with `--` followed by an output JSON file and project paths. It checks serialized data, welds, edges and sampled distances in both directions. For the reference controls in an individual project, run `tests/verify_reconstruction.py` with `--` followed by the project path.

The triangle preference is 100,000 with a target of 120,000 and a maximum of 150,000 per delivered model including props. The editable sculpt can be denser. Inspect `work/export_budget.json` and the actual GLB after import. The width card describes the detailed source. Widths from untrusted views are withheld.

## Inventory against 0.3.3

### Added

- docs/handback-0.3.4.md
- skills/game-ready-character/references/direction.md
- skills/game-ready-character/scripts/contours.py
- skills/game-ready-character/scripts/direction.py
- tests/test_direction.py

### Changed

- .claude-plugin/plugin.json
- README.md
- blender_addon/blender_manifest.toml
- blender_addon/job.py
- blender_addon/ui.py
- dotsculpt.py
- skills/game-ready-character/SKILL.md
- skills/game-ready-character/scripts/brush.py
- skills/game-ready-character/scripts/delivery.py
- skills/game-ready-character/scripts/dotkit.py
- skills/game-ready-character/scripts/dots.py
- skills/game-ready-character/scripts/fabric.py
- skills/game-ready-character/scripts/forms.py
- skills/game-ready-character/scripts/limbs.py
- skills/game-ready-character/scripts/matte.py
- skills/game-ready-character/scripts/recognition.py
- skills/game-ready-character/scripts/reconstruct.py
- skills/game-ready-character/scripts/run.sh
- skills/game-ready-character/scripts/texkit.py
- tests/benchmark_reconstruction.py
- tests/run_tests.py
- tests/test_addon.py

### Removed

None.
