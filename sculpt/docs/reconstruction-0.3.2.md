# Reconstruction evaluation for DotSculpt 0.3.2

## Automatic three-view reconstruction

This evaluation starts with the same three supplied body pictures at 1.70 m and no authored controls. Version 0.3.1 uses `new`, `dots trace apply` and `dots clay`. Version 0.3.2 uses `reconstruct`. Both save clay previews. The second path also produces semantic data, projected colors, a quad-dominant Blender file and GLB in a single Blender session.

The unchanged body benchmark samples 12,910 reference points and finds their nearest triangles after translation-only alignment. The error is one-way and does not penalize every possible extra surface. It excludes hair as a target. In 0.3.2 the underlying scalp and outer hair cap are separate, which helps the head measurement. We used the demo during development, so these are development results on one asset. The generation code never reads `truth.npz`.

| Reference distance in mm | 0.3.1 | 0.3.2 |
|---|---:|---:|
| Mean | 8.83 | 6.51 |
| 95th percentile | 30.00 | 24.62 |
| Head | 21.82 | 6.17 |
| Arms | 12.21 | 6.66 |
| Shirt | 8.51 | 8.84 |
| Tights | 5.36 | 5.32 |

The mean improved by 26.3%. The shirt regressed by 0.33 mm. Sleeves and overlapping garment layers still benefit from artist controls. The reconstructed surface has 207,514 triangle equivalents versus 163,372 previously. Recovered quads reduce editing clutter but do not guarantee animation flow around joints.

Reproduce in an empty destination folder with Blender's Python. The suite alternates execution order between fresh project runs and times reconstruction separately from scoring.

```powershell
python tests/benchmark_reconstruction.py path/to/0.3.1 fresh-results --repeat 3
python tests/test_reconstruction.py
python tests/test_addon.py
python tests/run_tests.py --full --fresh
```

## Geometry and materials

A standing humanoid sheet at 1.524 m produced 15 labels and 80,260 quads plus 23,348 triangles. A left-facing wolf sheet at an assumed height of 1.10 m produced 11 labels and 64,288 quads plus 14,704 triangles. Both core surfaces had zero open or nonmanifold edges. Seventeen selected human landmarks and thirteen creature landmarks matched the intended labels by ray casting. They were hand-picked after inspecting the sheets. They are smoke tests, with no independent full-surface annotations or ground-truth 3D meshes for these two subjects.

A manually guided knit band produced one waist and two leg bindings. The demo jacket uses existing authored volumes. Its material test includes canvas grain and topstitching along the hem. Multiple open and overlapping layers remain in the clothed study. Inspect boundaries and deformation before use. Blender and GLB checks reopen the exported mesh, count triangles, verify point labels and look for normal and metallic-roughness maps. The artist should inspect the actual results under changing light and after reduction.

## How the local prior was fitted

The optional training script accepts a matched Source 1 MDL v49 and VVD v4 pair. The vertex layout follows [Valve's Source SDK](https://github.com/ValveSoftware/source-sdk-2013/blob/master/src/public/studio.h#L1096-L1122). The script used 29,734 vertex records from the provided Juno reference, including records outside the selected body regions. It filters bone groups, estimates class-balanced distributions along arms and legs, and normalizes landmark positions and rear pelvic extent. Only aggregated statistics are shipped. No vertices, textures or model files are bundled.

Multi-view transfer is informed by [PartSLIP](https://openaccess.thecvf.com/content/CVPR2023/papers/Liu_PartSLIP_Low-Shot_Part_Segmentation_for_3D_Point_Clouds_via_Pretrained_CVPR_2023_paper.pdf). This implementation takes optional external masks, owner names and region annotations. It has no embedded language or general image segmentation model. Two-pass surface smoothing follows [Taubin's signal processing approach](https://www.cs.jhu.edu/~misha/Fall07/Papers/Taubin95.pdf) with label-dependent weights, protected boundaries, motion limits and triangle reversal checks.

The current rig pipeline assumes supported humanoid anatomy. A quadruped requires its own skeleton. The legacy texture bake is separate from the packed reconstruction materials.
