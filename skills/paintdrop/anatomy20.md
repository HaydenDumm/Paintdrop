# Regional proportions and editable hands and feet

Use Object Mode on the local source. Preview each request, then repeat it with
top-level `"confirmed":true` and the preview token as `"since"`. Refresh a
stale preview before committing a change.

## Proportion

```json
{"action":"quick","object":"Body","design":{"task":"proportion","region":"shoulders","mode":"width","percent":5}}
{"action":"quick","object":"Face","design":{"task":"proportion","region":"jaw","mode":"width","percent":3,"eyes":["Eyeball.L","Eyeball.R"]}}
{"action":"quick","object":"Body","design":{"task":"proportion","region":"thumb","mode":"depth","side":"L","percent":-4}}
```

Each call adds one relative shape key. Set its value to zero to restore the
previous shape. Signed percentages from -20 to 20 control the requested scale
in the strongest part of the brush. The effect tapers at the boundary. The
reported peak is the measured displacement after artist masks and protection
against inverted triangles. Check the result in profile and in motion.

- Select `width`, `depth`, `height` or `volume`. Volume scales all three axes.
  On limbs and digits height follows the joint axis. A positive arch height
  lifts the sole. Use `both`, `L` or `R` for the anatomical side.
- Use `group` to restrict an edit or `protect` to preserve a painted group.
  The sculpt mask always applies.
- With a mapped rig, choose shoulders, upper_arm, forearm, chest, ribs,
  waist, hips, seat, thigh, calf, ankle, hand, fingers, thumb, index, middle,
  ring, little, foot, heel, arch or toes. Individual digits require rig
  weights or painted `PD region | thumb.L` style groups.
- A classified upright reconstruction can use existing part groups for
  regional edits before rigging. Check that left and right follow the
  chosen front axis. The unrigged default is `-Y`.
- The face regions jaw, chin, cheek, lips and nose use eye spacing. Supply
  two eye object names or two local XYZ `centers`. For ambiguous views,
  supply `forward` as `+Y` or `-Y`.

## Extremity

```json
{"action":"quick","object":"Body","design":{"task":"extremity","kind":"hand","side":"both","style":"natural"}}
{"action":"quick","object":"Body","design":{"task":"extremity","kind":"foot","side":"L","length_mm":220,"width_mm":88}}
```

The output consists of separate closed quad meshes, each with a single
subdivision modifier, a UV map, nail material faces and editable region
groups. The artist's existing hands and feet stay visible. Isolate the new
objects for review, match the materials, test movement and join the seam
before replacing an original. Never export both sets unintentionally.

Use an upright rigged source, a reconstruction with hand or foot groups, or
a single side with a local XYZ wrist or ankle `origin` on an unrigged
source. The `stylized` preset broadens the profile and shortens fingers.
Giving explicit `length_mm`, `width_mm` or `curl_degrees` (0 to 55)
overrides the automatic finger path adjustment. Check fit after overrides.

The generator reads existing deforming bones. Individual fingers can use
Paintdrop's `fL0_0` through `fL4_2` scheme, common Mixamo names or an
explicit `bones` map. Without deforming digit chains, the hand or foot
bone carries the missing chains. The generator does not create new bones.

## Inferred rig weights

On an inferred upright skeleton, reconstructed `part_id` groups determine
which bones can influence each region. Keep source group order intact.
The binder smooths transitions over connected surface edges, limits weight
gradients near the shoulder, and normalizes to four influences per vertex.
Hair follows the head, while a raised tail stays anchored near its root.

On a short biped the binder uses the lowest connected sleeve or paw edge
to size the shoulder blend. This keeps the waist stable when the arms rise.
The hips pass more support to the thighs before the calves start bending.

Read the mesh's `pd_binding_warning` property when present. It reports which
arm regions touch the torso and counts their shared edges. Separate a fused
limb before final articulation. For short thighs, inspect the knee bend and
foot placement in a crouch. An edge-length check measures strain only.
Check for collisions, cloth motion and planted feet in your game animation.
