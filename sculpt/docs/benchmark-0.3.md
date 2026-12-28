# DotSculpt 0.3.0 • reconstruction and cleanup

The comparison uses the 0.2.0 checkout at `29b49ce` and the same demo pictures, authored controls and 3D reference in both pipelines. Tests ran with Blender 5.3.1 on Windows. Distances below are millimeters on a 1.70 m character. The sample covers one known 3D character. Accuracy on other characters depends on pose, visibility and agreement between views.

## What changed

- **Trace body** estimates editable cross sections, limb paths and a foot break from silhouette intervals. It follows the main connected shape through the center of the image. This is a geometric starting point for an upright centered character. Hands, facial features and hidden anatomy still need decisions from the artist. [Body reconstruction from cross sections](https://www.iccs-meeting.org/archive/iccs2021/papers/127460131.pdf) and [silhouette fitting](https://keio.elsevierpure.com/en/publications/model-based-3d-human-shape-estimation-from-silhouettes-for-virtua/) informed this approach.
- **Body molding** balances snapped positions against changes in slope over unevenly spaced rows. A second fit downweights isolated outliers. Endpoints and explicit pins stay fixed during the smoothing step. The design draws on [Eilers' penalized least squares smoother](https://doi.org/10.1021/ac034173t). Missing section depths now use the engine's shape-preserving cubic interpolation, following the principle described in the [PCHIP documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html).
- **Depth landmarks** use the same support radius for each basis function in the fit and the evaluation. A damped least squares solve handles repeated points. See [radial basis interpolation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RBFInterpolator.html). A separate movement limit stops the skull following a hair silhouette in the body pass.
- **Skin cleanup** uses actual mesh edges and normal similarity, subtracts the broader trend in curvature and limits vertex travel. It rolls back moves on faces that would flip or collapse. This adapts ideas from [bilateral normal filtering](https://pubmed.ncbi.nlm.nih.gov/21173457/) and [constrained surface nets](https://merl.com/publications/docs/TR99-24.pdf). The existing [two-pass smoothing](https://graphics.stanford.edu/courses/cs468-01-fall/Papers/taubin-smoothing.pdf) remains in place.
- **Mesh reduction** adds one constrained fit after decimation and before UVs. Each nearby dense point is matched to a low triangle of compatible orientation and material. The solver distributes residuals across its three vertices using barycentric weights, caps travel by edge length, and rejects unsafe or worse fits. This is a fixed-connectivity adaptation of [Hoppe et al., Mesh Optimization](https://hhoppe.com/proj/meshopt/).
- **Connectivity** now links only component roots. The old method could reassign a vertex after its incident faces were considered settled, splitting a connected surface into incorrect labels. A regression fixture in `tests/inside.py` exercises both traversal orders.

## Matched body builds

The body fixture uses the images in fitted clothes, leaving out the separate hairstyle and outer garments in the model. The pictures still include hair. This exposes a common failure during body modeling. The clean run uses the original controls. For the stress tests the same seeded noise was applied to both inputs. The harness perturbs four coordinates at interior stations of the torso, arm and leg with Gaussian noise of standard deviation 4 canvas units clipped at ±8. It preserves endpoint and station heights.

Each distance is the shortest distance from a reference point to the reconstructed triangle surface after translation-only alignment. The 12,910 samples cover the head, arms, shirt and tights, including hidden surfaces. This is a one-way measure. The full dressed tests below check both directions.

| Input | Mean before | Mean after | 95th percentile before | 95th percentile after |
|---|---:|---:|---:|---:|
| Clean | 5.73 | 5.16 | 23.59 | 18.18 |
| Seed 17 | 6.19 | 5.42 | 24.62 | 18.82 |
| Seed 41 | 5.83 | 5.00 | 23.48 | 18.18 |
| Seed 83 | 6.01 | 5.26 | 24.54 | 18.35 |
| Mean over the three noisy cases | 6.01 | 5.22 | 24.21 | 18.45 |

On the three noisy cases, the mean error fell 13.1%. By reference region the head went from 14.38 to 8.03 mm, arms from 5.16 to 4.75, torso from 6.23 to 5.89 and legs from 4.56 to 4.50. Most of the gain comes from the head guard. Some regions changed slightly in the other direction. On clean input the legs went from 4.37 to 4.50 and the torso from 5.83 to 5.85 mm.

The mean absolute control error against the clean authored values went from 5.79 mm after edge snapping to 4.51 mm after molding, down 22.1% across the 300 perturbed coordinates. A separate check at 67 usable demo facial landmarks measured a decrease from 0.470 to 0.0025 mm in the depth interpolator's residual at its own input points. That is an internal consistency check. The final face has additional voxelization, outline, carving and smoothing steps.

Input SHA-256 hashes, part results, sample counts, timings, and translation vectors are in [the body data](body-0.3.json). Both versions left the input files unchanged.

## Isolated reduction test

The starting point is the exact same 119,999-triangle low mesh and the same cleaned sculpt saved by 0.2.0 Prep. Of the 480,000 dense samples drawn for fitting, 477,553 passed the orientation and material checks. The following distances come from a different set of 100,000 vertices excluded from the fit. The test used the nearest point on the reduced surface before and after the update.

| Statistic | Before | After |
|---|---:|---:|
| Mean | 0.07285 | 0.05896 |
| 95th percentile | 0.2521 | 0.2051 |
| 99th percentile | 0.4197 | 0.3498 |
| Maximum | 1.8612 | 1.7948 |
| Triangles | 119,999 | 119,999 |

Mean distance fell 19.1%. No triangle changed orientation, and the maximum vertex movement was 0.709 mm. See [raw refit results](refit-0.3.json).

## Starting without dots

Trace Body used no authored parts. Each silhouette score below is the intersection over union of the projected model mask and the input mask, rounded to one decimal place by the existing comparison code. The silhouettes help build the shape, so this measures agreement with the input images. It cannot establish the accuracy of hidden surfaces.

| Quick build | Front | Side | Back |
|---|---:|---:|---:|
| Demo body, three pictures | 96.5% | 96.3% | 96.5% |
| Dressed demo, three pictures | 97.3% | 93.9% | 97.3% |
| Demo body, front picture only | 96.4% | — | — |

The three-view demo body produced five editable source parts, eight volumes with mirroring and one connected surface in the clay preview. A single view uses estimated depth. The automated draft represents the visible envelope of the character. A hand-authored model remains necessary for layered gear, articulated fingers and a riggable face.

## Full pipeline

The standard suite builds the complete dressed model from all 152 authored parts, runs the cleanup, bakes textures, rigs the character and loads the exported GLB back into Blender. The reference-to-model direction uses visible ground-truth points against triangles. The other direction samples the model and estimates distance to local planes in the reference point cloud. Which triangles are sampled changes with topology.

| Full demo | 0.2.0 | 0.3.0 |
|---|---:|---:|
| Front, side, back silhouette overlap | 98.4%, 98.0%, 98.4% | 98.4%, 98.1%, 98.4% |
| Reference to dense mesh, mean | 2.06 | 2.07 |
| Dense mesh to reference, mean | 2.68 | 2.54 |
| Dense mesh to reference, 95th percentile | 8.0 | 7.4 |
| Sculpt to game surface, mean | 0.076 | 0.060 |
| Sculpt to game surface, 99th percentile | 0.469 | 0.398 |
| Sculpt to game surface, sampled maximum | 3.37 | 3.73 |
| Reference to rigged GLB, mean | 2.06 | 2.07 |
| Rigged GLB to reference, mean | 2.52 | 2.61 |
| Rigged GLB to reference, 95th percentile | 7.1 | 7.4 |
| Exported triangles | 120,299 | 120,307 |
| Bones | 63 | 63 |
| Vertices with incomplete weights | 0 | 0 |

The reduced model follows its own sculpt better on average. The standard rigged test saw small increases in both directions against the original reference and an increase in the maximum sampled sculpt gap. The changes do not support a blanket claim that every finished asset is more accurate. The side-by-side reduction experiment above isolates the effect of refitting the same mesh. The export includes extra geometry added after the 119,999-triangle Prep stage.

The standard test draws 9,000 candidate points on the exported surface before visibility filtering. As a sensitivity check, an additional run with 90,000 candidates gave 2.614 to 2.630 mm mean export-to-reference distance, with 47,816 and 47,691 visible samples respectively. The opposite direction uses the same 17,289 visible reference points and measured 2.055 to 2.070 mm. The smaller difference at higher density indicates that the sampled estimate is sensitive to the point set.

On the hidden body test with a second set of fitted pictures, the thigh went from 2.29 to 2.24 mm and the waist from 1.25 to 1.23 mm. Without the extra pictures the thigh changed from 3.77 to 3.81 mm and the waist from 4.98 to 4.51 mm. A second body sheet remains more valuable than smoothing for uncertain anatomy.

The engine passed 68 checks including nine additional geometry checks. The Blender add-on passed 41 checks including an empty-project trace, a non-destructive clay preview and the molding option. No new runtime dependencies are required.

## Preview time

Three serial trials per mode used the same clean body input and a cached canvas. The starting mode rotated on each trial. Wall time included launching Blender, assembling the model, writing output and rendering the mode's review pictures.

| Mode | Times in seconds | Median |
|---|---|---:|
| 0.2 Quick | 22.35, 26.54, 23.05 | 23.05 |
| 0.3 Quick | 23.33, 22.37, 16.50 | 22.37 |
| 0.3 Clay | 9.26, 9.34, 9.24 | 9.26 |

Clay used 58.6% less time than 0.3 Quick. The tested vertex and triangle arrays were identical. Clay skips texture projection and game export. The variation between Quick runs is larger than the difference in their medians. Full-suite timings include variable GPU shader compilation and competing work, so they are not an engine speed benchmark.

## Reproduction

Keep 0.2.0 and 0.3.0 in separate directories. Use the Python interpreter bundled with Blender for the scripts requiring NumPy. Replace OLD and NEW with the corresponding checkout paths and use fresh output directories. Both full suites replace tests/tmp. Run these commands in disposable checkouts and preserve those folders for the isolated comparisons. To run only the new tests without keeping output, add --fresh to the new full suite.

```text
python OLD/tests/run_tests.py --full
python NEW/tests/run_tests.py --full
python NEW/tests/test_addon.py
python NEW/tests/body_benchmark.py OLD results-before
python NEW/tests/body_benchmark.py NEW results-after
python NEW/tests/compare_bodies.py OLD results-before NEW results-after
blender -b --factory-startup --python-exit-code 1 --python NEW/tests/inside.py -- rigged OLD/tests/tmp/full/out/full.glb NEW/demo/truth.npz 90000
blender -b --factory-startup --python-exit-code 1 --python NEW/tests/inside.py -- rigged NEW/tests/tmp/full/out/full.glb NEW/demo/truth.npz 90000
blender -b --factory-startup --python-exit-code 1 --python NEW/tests/refit_benchmark.py -- OLD/tests/tmp/full/work refit.json
python NEW/dotsculpt.py trial new NEW/demo/body_front.png NEW/demo/body_side.png NEW/demo/body_back.png --height 1.70
python NEW/dotsculpt.py trial dots trace apply
python NEW/dotsculpt.py trial dots clay
python NEW/dotsculpt.py trial dots build quick
```
