# Layered Hair 0.2.9 checks

These results come from Blender 5.3.1 in background mode on Windows. The fixture is a generated humanoid test head. No artist project was opened. These numbers describe tool behaviour on that scene. A character's likeness still needs visual review against the approved art.

| Check | Result |
| --- | --- |
| 48 guide meshes | Single connected, closed quad shell per guide, consistent winding and continuous brush UVs across the split. Includes left and right splits, two forks and the simplified low-budget shape. |
| Six mixed export budgets | All stayed within budget and returned normalized swing weights. |
| 16 visible guides and 9 lining guides | 8,316 editable triangles, 97.8% sampled scalp coverage, both ears tucked, 0.00 mm reported cut, no detected self-intersections. The remaining coverage warning identifies areas for visual inspection. |
| Front drawing fit | 62.87% to 70.03% intersection over union on one synthetic, deliberately enlarged silhouette. This tests whether the tool moves toward a registered target. |
| Palette | 25 guides used seven packed brush strips, including a quieter lining wash. Controls and graph positions checked after material creation. |
| GLB | 5,496 triangles at a 5,500 limit. Export and rollback ran on the layered crown. The existing game export suite also reimported an animated hair asset and checked UVs, maps, weights and normals. |
| Blender workflow | Old guide mirror, frozen guides, roots, painting after preview, selection across heads, Object Mode guard and rollback passed. |
| Visual inspection | Reviewed front, profile and rear rendered samples. Added a shallow lining to close gaps in the back and adjusted the hem. A generated crown is a starting point for combing. |

## Reproduce

Run from this checkout with NumPy and Blender available.

```text
python tests/run_portrait26.py
python tests/run_sculpt28.py
python build.py
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/smoke_release28.py -- dist/paintdrop-0.2.9.zip
```

The first command runs all 18 Studio suites. For the new isolated checks alone use `python tests/run_portrait26.py hair29`. Set `PD29_PREVIEW` to an output directory to render the three fixture views. The package smoke test registers and unloads the extension in a clean process without installing it.

Small budgets can remove child tips. Measurements check the exposed guide vertices and triangle centers at rest. Intersections between neighbouring guides are expected where sheets overlap. Inspect motion, lighting and actual game export before approving a hairstyle.
