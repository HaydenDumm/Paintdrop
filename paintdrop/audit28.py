"""Read-only sculpt checks. Positions, distances and hotspots are object-local.

Review the base mesh, including the polygons Blender triangulates for export.
Optional poses are linear skinning probes in rest space. Never pose, duplicate,
switch mode or write to the artist's rig. Simulated or ambiguous results are
advisory; only hazards measured on the candidate itself can veto a change.
"""
import hashlib
import bpy
import numpy as np

from . import forms, rig_review


POSES = ('run', 'arms', 'crouch', 'turn', 'twist', 'jump', 'strike', 'deep', 'overhead')


def _names(design, key, limit):
    names = design.get(key, [])
    if (not isinstance(names, list) or len(names) > limit or
            not all(isinstance(n, str) and n for n in names)):
        raise ValueError(f'{key} must list up to {limit} names')
    return list(dict.fromkeys(names))


def _normals(xyz, faces):
    a, b, c = xyz[faces].transpose(1, 0, 2)
    return np.cross(b-a, c-a)


def _lengths(xyz, edges):
    return np.linalg.norm(xyz[edges[:, 0]] - xyz[edges[:, 1]], axis=1)


def _surface(before, after, tri, eps):
    n0 = _normals(before, tri)
    a0 = np.linalg.norm(n0, axis=1)
    good = a0 > eps*eps
    info = {'degenerate_before': int((~good).sum())}
    if after is None:
        return info
    n1 = _normals(after, tri)
    a1 = np.linalg.norm(n1, axis=1)
    collapsed = good & (a1 <= np.maximum(eps*eps, a0*1e-5))
    reversed_faces = good & ~collapsed & ((n0*n1).sum(1) < 0)
    thin = good & (a1 < a0*.15) & ~collapsed
    info.update(reversed=int(reversed_faces.sum()), collapsed=int(collapsed.sum()),
                pinched=int(thin.sum()))
    bad = np.flatnonzero(reversed_faces | collapsed | thin)
    if len(bad):
        info['inspect_at'] = before[tri[bad[0]]].mean(0).round(6).tolist()
    return info


class _Hinges:
    """Track folds a length-only test misses, such as an accordion crease."""
    def __init__(self, before, after, tri):
        # For previews include just the touched triangles and their neighbors.
        # Keep the opposite triangle even if its three vertices didn't move.
        if after is not None:
            moved = np.any(after != before, axis=1)
            active = moved[tri].any(1)
            ring = np.zeros(len(moved), bool)
            ring[tri[active]] = True
            tri = tri[ring[tri].sum(1) >= 2]
        self.tri = tri
        n = len(before)
        a = tri.ravel()
        b = tri[:, [1, 2, 0]].ravel()
        code = np.minimum(a, b).astype(np.int64)*n + np.maximum(a, b)
        order = np.argsort(code)
        shared = np.diff(code[order]) == 0
        # Only paired faces. Boundaries and nonmanifold edges lack a single angle.
        valid = shared.copy()
        valid[1:] &= ~shared[:-1]
        valid[:-1] &= ~shared[1:]
        start = order[:-1][valid]
        self.pair = (start//3, order[1:][valid]//3)
        self.edge = (a[start], b[start])

    def _angle(self, xyz):
        normals = _normals(xyz, self.tri)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
        i, j = self.pair
        dots = np.einsum('ij,ij->i', normals[i], normals[j])
        return np.degrees(np.arccos(np.clip(dots, -1, 1)))

    def measure(self, before, after, rest):
        old = self._angle(before)
        if after is None:
            hits = old > 135.
            report = {'sharp_edges': int(hits.sum())}
            score = old
        else:
            new = self._angle(after)
            score = new-old
            hits = (new > 110.) & (score > 45.)
            report = {'new_creases': int(hits.sum())}
        if hits.any():
            peak = np.argmax(np.where(hits, score, -1.))
            i, j = self.edge
            report['crease_at'] = ((rest[i[peak]]+rest[j[peak]])*.5).round(6).tolist()
            report['angle_deg'] = round(float(old[peak]), 1)
            if after is not None:
                report['after_deg'] = round(float(new[peak]), 1)
        return report


def _topology(obj, before, edges, warnings):
    mesh = obj.data
    count = np.bincount(forms.field(mesh.loops, 'edge_index', 1, 'i').ravel(),
                        minlength=len(edges))
    degree = np.bincount(edges.ravel(), minlength=len(before))
    quads = forms.field(mesh.polygons, 'loop_total', 1, 'i').ravel() == 4
    interior = np.ones(len(before), bool)
    interior[edges[count != 2]] = False
    poles = interior & (degree != 4) & (degree > 0)
    stats = dict(boundary_edges=int((count == 1).sum()), wire_edges=int((count == 0).sum()),
                 branched_edges=int((count > 2).sum()), loose_vertices=int((degree == 0).sum()),
                 quads_pct=round(100*float(quads.mean()), 1) if len(quads) else 0)
    if stats['branched_edges']:
        warnings.append('Existing edges with more than two incident faces')
    if not len(quads):
        warnings.append('No surface faces to review')
    if stats['quads_pct'] >= 70:
        stats['interior_poles'] = int(poles.sum())
    else:
        poles[:] = False  # Non-four-valence is normal on triangulated meshes.
    return stats, poles


def _expressions(obj, before, after, tri, eps, design, warnings, blockers):
    keys = obj.data.shape_keys
    names = _names(design, 'expressions', 8)
    if not keys or not keys.use_relative:
        if names:
            warnings.append('Expression probe requires relative shape keys')
        return {}
    if 'expressions' not in design:
        names = [k.name for k in keys.key_blocks[1:]
                 if any(t in k.name.lower() for t in ('blink', 'smile', 'open', 'squint', 'frown'))][:6]
    # Isolate each key at weight one (clamped to its legal slider range).
    # A base correction travels with all expression states.
    neutral = forms.field(keys.reference_key.data).astype(float)
    change = None if after is None else after-before
    rows = {}
    for name in names:
        key = keys.key_blocks.get(name)
        if key is None or key == keys.reference_key:
            warnings.append('No expression key: '+name)
            continue
        delta = (forms.field(key.data)-forms.field(key.relative_key.data)).astype(float)
        if key.vertex_group:
            if not obj.vertex_groups.get(key.vertex_group):
                warnings.append('Missing expression mask: '+key.vertex_group)
                continue
            delta *= forms.weights(obj, key.vertex_group)[:, None]
        if not np.isfinite(delta).all():
            warnings.append('Nonfinite existing key: '+name)
            continue
        weight = min(1., key.slider_max)
        if weight <= 0:
            weight = max(-1., key.slider_min)
        delta *= weight
        moving = np.linalg.norm(delta, axis=1) > eps
        if not moving.any():
            warnings.append('No expression motion: '+name)
        shape = neutral+delta
        active = moving[tri].any(1)
        row = _surface(shape, None if change is None else shape+change, tri[active], eps)
        row['moving'] = int(moving.sum())
        row['weight'] = round(weight, 5)
        if row.get('collapsed') or row.get('reversed'):
            blockers.append('New collapse or reversed normal in isolated expression: '+name)
        elif row.get('pinched'):
            warnings.append('Inspect compressed expression geometry: '+name)
        rows[name] = row
    return rows


def _rig(obj):
    return next((m.object for m in obj.modifiers if m.type == 'ARMATURE'
                 and m.object and m.show_viewport and m.use_vertex_groups), None)


def stamp(obj, design):
    """Supplement the caller's mesh stamp with pose/contact dependencies."""
    digest = hashlib.blake2s(digest_size=16)
    seen = set()
    def note(value):
        digest.update(repr(value).encode('utf-8') + b'\0')

    def binding(mesh):
        rig = _rig(mesh) if design.get('poses') else None
        if design.get('poses'):
            note(rig.session_uid if rig else None)
        if rig:
            if rig.session_uid not in seen:
                seen.add(rig.session_uid)
                digest.update(np.asarray(rig.matrix_world).tobytes())
                for bone in rig.data.bones:
                    note((bone.name, bone.parent.name if bone.parent else None, bone.use_deform))
                    digest.update(np.asarray(bone.matrix_local).tobytes())
            note([g.name for g in mesh.vertex_groups])
            # Iterating groups is only needed on an explicitly requested pose sweep.
            weights = ((i, g.group, g.weight) for i, v in enumerate(mesh.data.vertices)
                       for g in v.groups)
            digest.update(np.fromiter(weights, dtype='i4,i4,f4').tobytes())

    keys = obj.data.shape_keys
    against = _names(design, 'against', 4)
    if not (design.get('poses') or keys or against):
        return ''
    if keys:
        note(keys.use_relative)
        groups = [k.vertex_group for k in keys.key_blocks]
        note([(k.vertex_group, k.slider_min, k.slider_max) for k in keys.key_blocks])
        if not (design.get('poses') and _rig(obj)):
            for group in sorted(set(groups)):
                if group and obj.vertex_groups.get(group):
                    digest.update(forms.weights(obj, group).tobytes())
    binding(obj)
    for name in against:
        other = bpy.context.scene.objects.get(name)
        if not other or other.type != 'MESH' or other.data.is_editmode:
            raise ValueError('Contact probe needs a mesh outside Edit Mode: '+name)
        if other.data.shape_keys:
            digest.update(forms.coords(other).tobytes())
        binding(other)
    return digest.hexdigest()


class _Binding:
    """Read weights once per mesh. No pose channels or scene frames are touched."""
    def __init__(self, obj, rig):
        bones = {b.name for b in rig.data.bones if b.use_deform}
        groups = {g.index: g.name for g in obj.vertex_groups if g.name in bones}
        table = {n: ([], []) for n in groups.values()}
        count = len(obj.data.vertices)
        totals = np.zeros(count)
        for i, v in enumerate(obj.data.vertices):
            for g in v.groups:
                name = groups.get(g.group)
                if name and g.weight > 0:
                    table[name][0].append(i)
                    table[name][1].append(g.weight)
                    totals[i] += g.weight
        self.unbound = int((totals == 0).sum())
        self.weights = {name: (np.asarray(ids), (np.asarray(w)/totals[ids])[:, None])
                        for name, (ids, w) in table.items() if ids}
        self.to_rig = rig.matrix_world.inverted() @ obj.matrix_world
        self.to_local = self.to_rig.inverted()

    def pose(self, xyz, transforms):
        posed = xyz.copy()
        for name, (idx, w) in self.weights.items():
            if name in transforms:
                m = np.asarray(self.to_local @ transforms[name] @ self.to_rig)
                posed[idx] += (xyz[idx]@m[:3, :3].T + m[:3, 3] - xyz[idx])*w
        return posed


def _transforms(commands):
    # Compose parent before child in rest-armature space, including unanimated
    # descendants. The reuse of pose_set keeps axes consistent with rig review.
    matrices = {}
    for pb, rot in sorted(commands, key=lambda item: len(item[0].parent_recursive)):
        rest = pb.bone.matrix_local
        m = rest @ rot @ rest.inverted()
        if pb.name in matrices:
            m = matrices[pb.name] @ m
        for b in [pb, *pb.children_recursive]:
            matrices[b.name] = m
    return matrices


def _stress(rest, posed, edges, poles, eps):
    lengths = _lengths(rest, edges)
    ratio = np.divide(_lengths(posed, edges), lengths, out=np.ones(len(edges)),
                      where=lengths > eps)
    severe = (ratio < .60) | (ratio > 1.5)
    stats = dict(compressed=int((ratio < .60).sum()), stretched=int((ratio > 1.5).sum()))
    if severe.any():
        peak = np.argmax(np.abs(np.log(np.maximum(ratio, 1e-12))))
        stats['inspect_at'] = rest[edges[peak]].mean(0).round(6).tolist()
        stats['ratio'] = round(float(ratio[peak]), 4)
        if poles.any():
            stats['poles_in_fold'] = int(poles[np.unique(edges[severe])].sum())
    return stats


def _others(obj, design, rig, warnings):
    others = {}
    for name in _names(design, 'against', 4):
        other = bpy.context.scene.objects.get(name)
        if (not other or other == obj or other.type != 'MESH' or
                other.data.is_editmode or not len(other.data.polygons)):
            warnings.append('Cannot test contact with '+name)
            continue
        to_local = np.asarray(obj.matrix_world.inverted() @ other.matrix_world)
        binding = _Binding(other, rig) if rig and _rig(other) == rig else None
        if rig and not binding:
            warnings.append('Rest contact only, no shared binding: '+name)
        others[name] = (forms.coords(other), forms.faces(other), to_local, binding)
    return others


def _contacts(before, after, tri, others, transforms=None):
    """Count crossing triangle pairs. Designed contacts are not automatic failures."""
    rows = {}
    if not others or not len(tri):
        return rows
    base = forms.tree(before, tri)
    candidate = None if after is None else forms.tree(after, tri)
    for name, (points, faces, m, binding) in others.items():
        if transforms is not None:
            if not binding:
                continue
            points = binding.pose(points, transforms)
        partner = forms.tree(points@m[:3, :3].T + m[:3, 3], faces)
        row = dict(before=len(base.overlap(partner)))
        if candidate is not None:
            row['after'] = len(candidate.overlap(partner))
        rows[name] = row
    return rows


def _poses(obj, before, after, tri, edges, poles, eps, design, report, hinges):
    poses = _names(design, 'poses', len(POSES))
    if any(p not in POSES for p in poses):
        raise ValueError('Use poses from '+', '.join(POSES))
    if not poses and not design.get('against'):
        return
    warnings = report['warnings']
    rig = _rig(obj) if poses else None
    others = _others(obj, design, rig, warnings)
    if others:
        report['contacts'] = _contacts(before, after, tri, others)
        report['contact_scope'] = 'triangle pair overlaps on control meshes, before modifiers'
    if poses and not rig:
        warnings.append('No enabled vertex-group armature for pose probes')
    if not rig:
        return
    bones = design.get('bones', {})
    if not isinstance(bones, dict) or any(not isinstance(n, str) or not rig.pose.bones.get(n)
                                         for n in bones.values()):
        raise ValueError('bones must map pose roles to existing bone names')
    if design.get('forward', '-Y') not in ('-Y', '+Y'):
        raise ValueError('forward must be +Y or -Y')
    opts = dict(poses=poses, bones=bones, forward=design.get('forward', '-Y'))
    binding = _Binding(obj, rig)
    report['pose_scope'] = 'rest linear blend estimate, no drivers, constraints, modifiers or dual quaternion'
    report['unbound'] = binding.unbound
    rows = report['poses'] = {}
    for pose, commands, missing in rig_review.pose_set(rig, opts):
        row = rows[pose] = {}
        if missing:
            row['missing'] = missing
            warnings.append('Incomplete pose: '+pose)
        transforms = _transforms(commands)
        if not binding.weights.keys() & transforms.keys():
            row['skipped'] = 'no affected weights'
            continue
        posed = binding.pose(before, transforms)
        changed = None if after is None else binding.pose(after, transforms)
        row['before'] = _stress(before, posed, edges, poles, eps)
        # Report a usable anchor in the rest mesh, even for a bent limb.
        if changed is None:
            row['rest_to_pose'] = hinges.measure(before, posed, before)
        else:
            row['posed_edit'] = hinges.measure(posed, changed, before)
            if row['posed_edit']['new_creases']:
                warnings.append('Inspect new crease in pose: '+pose)
        if changed is not None:
            row['after'] = _stress(after, changed, edges, poles, eps)
            if any(row['after'][k] > row['before'][k] for k in ('compressed', 'stretched')):
                warnings.append('Increased edge strain: '+pose)
        if others:
            row['contacts'] = _contacts(posed, changed, tri, others, transforms)


def audit(obj, before, after, design):
    """Return small JSON diagnostics for a base mesh or a proposed edit.

    Optional keys: expressions (max 8), against (max 4), poses, bones,
    forward (-Y/+Y), anatomy (auto/human/nonhuman) and character.
    """
    warnings, blockers = [], []
    report = dict(warnings=warnings, blockers=blockers)
    if obj.type != 'MESH' or obj.data.is_editmode:
        raise ValueError('Read a mesh outside Edit Mode')
    if design.get('anatomy', 'auto') not in ('auto', 'human', 'nonhuman'):
        raise ValueError('anatomy must be auto, human or nonhuman')
    before = np.asarray(before, dtype=float)
    if before.shape != (len(obj.data.vertices), 3) or not len(before) or not np.isfinite(before).all():
        raise ValueError('Need finite base positions in vertex order')
    if after is not None:
        after = np.asarray(after, dtype=float)
        if after.shape != before.shape or not np.isfinite(after).all():
            blockers.append('Candidate must preserve vertex count and have finite positions')
            return report
    tri = forms.faces(obj)
    edges = forms.field(obj.data.edges, 'vertices', 2, 'i')
    eps = max(float(np.ptp(before, axis=0).max())*1e-8, 1e-12)
    report['topology'], poles = _topology(obj, before, edges, warnings)
    surface = report['deformation'] = _surface(before, after, tri, eps)
    hinges = _Hinges(before, after, tri)
    surface.update(hinges.measure(before, after, before))
    if surface.get('new_creases'):
        warnings.append('Inspect sharp fold where adjacent faces closed by over 45 degrees')
    for key in ('reversed', 'collapsed'):
        if surface.get(key):
            blockers.append(f'{surface[key]} {key} triangles relative to source')
    if surface.get('pinched'):
        warnings.append('Inspect triangles compressed below 15% area')
    if after is not None:
        surface.update(_stress(before, after, edges, poles, eps))
        if surface['compressed'] or surface['stretched']:
            warnings.append('Inspect high edge strain')
    keys = _expressions(obj, before, after, tri, eps, design, warnings, blockers)
    if keys:
        report['expressions'] = keys
    _poses(obj, before, after, tri, edges, poles, eps, design, report, hinges)
    for label, row in [('rest', report), *report.get('poses', {}).items()]:
        for name, counts in row.get('contacts', {}).items():
            if counts.get('after', 0) > counts['before']:
                warnings.append(f'Inspect new contact pairs at {label}: {name}')
    anatomy = design.get('anatomy', 'auto')
    character = str(design.get('character', '')).lower()
    if anatomy == 'auto':
        if 'leshra' in character:
            anatomy = 'nonhuman'
        elif 'elizabeth' in character or 'draken' in character:
            anatomy = 'human'
    report['anatomy'] = anatomy
    if anatomy == 'nonhuman':
        report['inspect'] = ('Mask depth, angular branches, trunk twist, hoof contact'
                             if 'leshra' in character else 'Use creature landmarks and contact points')
    elif anatomy == 'human':
        report['inspect'] = ('Lid contact and blink, lip volume, nose and jaw depth'
                             if 'head' in obj.name.lower() or keys
                             else 'Shoulder and armpit, hip crease, knee folds and foot contact')
    return report
