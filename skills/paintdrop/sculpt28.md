# Sculpt Review 0.2.8

Use this workflow after a new character base or a significant anatomy pass. For a small request, stay on the affected part. A request for a draft, an export of approved geometry or a preservation-only cleanup does not authorize a redesign. Without a vision-capable assistant, leave the result **awaiting visual review**. Blender can measure geometry and produce pictures. The connected assistant must actually read those pictures.

## Work from evidence

1. Read the artist's brief, approved views and project style. Use the references in the current scene first. Identify the target persona and protected areas. Check front orientation, scale, camera tilt, expression and pose. Ask for a missing angle only if it would change a decision. Preserve intentional asymmetry. Do not impose an average face.
2. Call `paintdrop` with `action: sculpt_review`. Inspect the image returned, including the silhouette, profile and perspective. Compare clay to paint. A highlight, eyelash, projection error, lens mismatch or cast shadow may explain an apparent defect. Fix lighting, material or posing separately when they are the cause. Read warnings before proposing geometry.
3. Pick at most three specific discrepancies. State what you see, the likely cause, what to preserve and the visible check. Decide how to correct it using one or more local operations. If it is already right, use `sculpt_review` with the review job and a short `design.verdict` explaining why it passes unchanged. Do not invent a correction to complete a checklist.
4. Inspect the actual output from `sculpt_preview` at matching angles. Check changed regions and the protected view. A passing validator alone cannot approve appearance. Reject collateral changes. Keep the best candidate, retry a failed region once against the original, then flag any remaining problem. Use `cancel` to drop an unwanted job. If the artist edits during review, take a fresh proof, preserve those edits and reconsider. Never change modes to bypass a busy mesh.
5. With the artist's authorization, apply the **candidate** job and a specific verdict. Recheck the finished shape with a full review and inspect the evaluated viewport or game materials before claiming final appearance. Return the comparison and unresolved issues. Optimize only an export copy.

## Calls

Use one mesh as the target. Names and distances below are illustrative. Use the measurements from the actual job. All fields inside `design` belong to that step. Send `{"action":"sculpt_rules"}` for the operation schema and limits.

```json
{"action":"sculpt_review","object":"Head","design":{"character":"Hero","region":"lips","anatomy":"human","forward":"+Y","views":["front","side","three_quarter"],"eyes":["Eye.L","Eye.R"],"include":["Brows","Lashes"],"expressions":["smile","blink"],"protect":"front","max_mm":1.0,"size":240}}
```

Use a returned anchor only after checking it against the artwork. Names are estimates. For a profile with excess lip projection, a small depth edit could look like this.

```json
{"action":"sculpt_preview","job":"sr28-REVIEW","design":{"findings":[{"region":"upper lip","observed":"Left peak projects past the profile guide","cause":"Extra depth at the peak in clay","preserve":"Front outline, mouth opening and corners","check":"Profile, smile and blink"}],"steps":[{"op":"move","landmark":"lip_centre","offset":[0,-0.0004,0],"radius":0.006,"lock":"xz","falloff":"smooth"}]}}
```

After inspecting both pictures, choose one applicable action.

```json
{"action":"apply","job":"sr28-CANDIDATE","confirmed":true,"design":{"verdict":"Profile now follows the guide. Front and smile preserved."}}
{"action":"rollback","job":"sr28-CANDIDATE","confirmed":true}
{"action":"sculpt_review","job":"sr28-REVIEW","design":{"verdict":"Clay already matches. The discrepancy is in lip paint."}}
```

- Requests for `status` with `job` and `detail:true` return measurements without sending the picture again. `proof` with `job` replays the stored image. Reframe the exact candidate without another solve using `{"action":"proof","job":"sr28-CANDIDATE","design":{"focus":[0,0,0],"crop":[0.3,0.3,0.7,0.7]}}` or set `motion_view` with keys or poses named on the initial review. Keep using the original review tiles for picks. Repeat the same review with `since` set to its revision to skip an unchanged proof. These session jobs are bounded and expire. A stored picture alone says nothing about current scene freshness.
- Units are local XYZ, Z up. Default front looks from -Y. Set `forward` to `+Y` if necessary. `max_mm` limits actual world displacement after transforms. The front lock preserves X and Z exactly. Use `lock:"xz"` on all steps when protecting the front. Respect masks, `locked_groups`, `never_change` and the brief. Set `shared:true` only when the artist intends to edit all users of a linked mesh.
- `references` maps view names to a local image path or `{"path":"//sheet.png","crop":[0,0,0.33,1]}`. Coordinates are normalized left, top, right, bottom. Verify alignment manually. Only include approved images. Reference panels do not automatically match the character's pose. `focus:[x,y,z]` centers all model views on a local feature. `crop:[0.35,0.35,0.65,0.65]` then zooms that region. Match reference crops separately. `wire:true` adds authored edges. `section:{"axis":"x","value":0}` adds a cut.
- `tile:"front", "at":[[0.50,0.52]]` picks a surface point in an orthographic proof tile, normalized from its top left. Use it instead of a move center, stroke points or contour anchors. For `contour` supply corresponding `targets` in the same tile. Include one connected surface per stroke. The optional raw `sample` field uses mesh bounds, fixed local front -Y, independently of the viewing direction. `profile` adjusts a series of cross-sections around a chosen axis. Avoid broad displacements on thin, contacting surfaces.
- For edge flow try `sculpt_patch` on a review job with `design` containing local `center`, `radius` and optional `max_pairs`. Inspect the triangle-pair and transfer report. Repeat with the identical design and explicit confirmation for a separate hidden copy. This is a limited triangle-to-quad conversion. Check the copy before using it. Never replace the artist's original automatically.
- Save only approved preferences using `sculpt_note` with `confirmed:true` and `design` fields `character`, `region`, `preference`, `source`. These notes live in the current scene. Save the blend for persistence. With approval use the same action with `design:{"forget":"ID"}` to remove a note. Never turn a rejected attempt into a default.

## Quality checks

**Face.** Inspect sockets in profile, lid thickness, lash contact, blink, pupil direction, brow planes, cheek transition, nose projection, lip seam and corners, chin volume, jaw under the ear and neck insertion. Compare neutral, slight opening and smile. Elizabeth is a quality reference for specificity and expression. Her amber eyes, freckles, blush, lip color and individual proportions belong to her. Preserve the differences between personas.

**Body.** Begin with mass, balance, silhouette and weight-bearing contact. Inspect raised shoulders, armpit folds, chest, hips, thigh compression, fingers around props and foot contact. Look at garment clearance through the motion. Use `against` for garment names, `poses` for run, arms, crouch, turn, twist, jump, strike, deep or overhead. Use actual key names for `expressions`. For a comparison strip set `motion_view:"three_quarter"` with one to four keys or poses. Check the full rig separately for constraints, corrective keys and physics.

**Nonhumans.** Set `anatomy:"nonhuman"` and choose landmarks from their anatomy. For Leshra preserve the carved mask, angular branch elbows, twisted wooden core and split hoof contact. Skip human measurements.

**Proof limits.** These are rest-mesh views with a fixed perspective three-quarter camera and orthographic elevations. Approximate material rows can show paint boundaries. Verify procedural effects, modifiers, scene lighting, expression mixes and the final silhouette in the actual viewport. Pose samples use linear skinning. A front lock preserves coordinates, not perspective shading or occlusion. Avoid promising a perfect fit from one projection.
