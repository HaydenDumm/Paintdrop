# Live Studio 0.2.3

Use `paintdrop_context` with `compact=true` once. In a running session check that it reports 0.2.3 or newer. Use `paintdrop` with `action=live` for bounded edits. Keep full references, vertex arrays and intermediate results out of chat.

## Example

An artist sculpts the face while the assistant adjusts a separate body mesh. This call targets both calves and checks the resulting surface. Omit `confirmed` to preview the change counts first.

```json
{
  "action": "live",
  "object": "Body",
  "design": {
    "steps": [
      {"op": "inspect"},
      {"op": "polish", "region": "calves", "strength": 0.36},
      {"op": "validate"}
    ]
  },
  "confirmed": true,
  "wait_ms": 3500
}
```

Use the exact object name. For a shared base such as Aless, include `"shared": true` inside `design` only if all users should receive the change. Include `design.character` to respect the character brief and `design.never_change` to protect additional named objects. For an independent costume edit, choose an unlinked mesh and material.

| Step | Inputs and behavior |
|---|---|
| `inspect` | Reports the input vertex and triangle counts and object mode. |
| `polish` | Smooths a region with feature and volume protection. Defaults to strength 0.52. |
| `move` | Displaces the selected surface by a local XYZ `offset` with smooth falloff. |
| `scale` | Scales around the brush center by XYZ `factor`, each between 0.25 and 4. |
| `material` | Updates the specified `slot` (default 0). Takes linear RGB `color`, `roughness` or `metallic` in [0,1] on unlinked Principled inputs. A connected texture needs the texture tool. |
| `translate` | Adds an XYZ `offset` to an unlocked, unconstrained mesh object's parent-space location. |
| `validate` | Checks finite coordinates and masks. Geometry changes automatically check local face orientation and intersections within that mesh. Use `contact` for separate garments or props. |

Each step can name its own `object`. Brush steps run in order on each mesh. Inspections describe the starting geometry. Validation protects the final proposal. Use a local `center` triple and positive `radius` in Blender units or one `region` such as `neck`, `shoulder.R`, `thigh.L` or `calves`. Paired rig landmarks use separate falloffs. `symmetry:true` mirrors one brush across local X=0. A mirrored move reverses its X offset. Check the rest axes first. Masked vertices retain their protection. Use `strength` in [0,1].

## While the artist works

- The main thread waits for the current stroke to finish. A separate face can stay in Sculpt Mode while body edits land. Paintdrop never forces a mode switch. The worker can also prepare an edit for the active mesh. Its final write waits until that mesh and all linked users are free. An active mesh, including a linked instance, returns `waiting`. Retry apply when the artist releases it.
- Paintdrop checks identity, connectivity, masks, affected coordinates, neighboring faces and relative shape keys before writing. Distant sculpt edits survive. Overlap, replaced data or a changed material field returns `conflict` and leaves the batch unapplied. Reinspect and submit a new, smaller request. Dynamic topology, absolute keys and linked libraries require a separate workflow.
- A preview returns `ready`. Apply with `{"action":"apply","job":"ls-…","confirmed":true}`. Explicitly confirmed requests commit when ready. A running task can be checked with `status` and its job ID. Use `cancel` for an outstanding preview and `rollback` for an applied job. The Paintdrop sidebar also has these controls. Guarded rollback checks for later edits. A sculpting session uses this recovery path without pushing an unrelated entry into Blender's sculpt undo.
- The bridge holds one socket up to `wait_ms` (default 3500, maximum 15000). A timeout can return a running job. Check its status before resubmitting. Use `detail=true` for worker timing and numerical payload bytes, excluding setup and protocol metadata.
- Six batches are retained in memory. Opening another file or disabling the add-on clears them. Save important versions. Up to 24 steps, eight geometry targets and 650,000 input vertices fit one batch. Large edits and dense expression stacks still take time to merge in Blender.

## Worker behavior

The numerical worker caches up to eight mesh inputs in private mapped files. Repeat calls update changed rows and return sparse coordinate patches. Large relative keys use one local bulk merge into their latest values. Material and location fields stay in Blender. The worker never opens the artist's saved project. It retires after 90 idle seconds.

Portrait face checks, face matching and fringe fitting can stream rest geometry to a persistent Blender worker. A changed layout forces a fresh snapshot of the inputs. Jobs that depend on the complete modifier stack, topology, or hidden objects still use private scene copies. Geometry and scene workers retire after 120 idle seconds. Export and review work remains isolated. A worker failure discards its cache. Inspect the error before retrying.

## Reproduction

Run `python tests/run_live23.py --model "PATH/LiveStudio.blend"` to build the extension and exercise the disposable comparison scene. Omit the model for asset-independent tests. The benchmark scripts document their arguments.

On Blender 5.3.1 for Windows, a 36,975-vertex copy of Aless ran seven rounds of inspection, two local calf polishes and validation over the local MCP bridge. The warm median covers rounds two through seven. Both versions produced byte-identical final vertex coordinates. Timings include the main-thread queue, worker and transport, with no artist interaction or model inference.

| Metric | 0.2.2 | 0.2.3 |
|---|---:|---:|
| First round | 2.917 s | 2.000 s |
| Warm median | 0.737 s | 0.204 s |
| AI tool calls per round | 6 | 1 |
| Local bridge requests, last round | 8 | 1 |
| Request and response characters, last round | 1,484 | 481 |
| Estimated text tokens, characters divided by four | 371 | 120 |

An earlier run took 0.749 s and 0.258 s for the same warm workflow. That puts the measured warm time reduction at 66?72% across the two runs. The first round improved by 26?31%.

`tests/bench_worker23.py` compares the same portrait solver using fresh scene copies and incremental transport. Three previews including startup took 6.134 s and 1.881 s respectively on a generated head. `tests/bench_anatomy23.py` measures region creation independently. On a 65,280-vertex fixture generating 14 groups took 203.5 ms and 85.3 ms with matching weights. These are local workloads. Render time, full reconstruction, images, hidden model tokens and total conversation costs are outside these measurements.
