"""DotSculpt layer fit and pose checks, run by the CLI in a separate Blender."""
import json
import os
from pathlib import Path

import numpy as np

from clipview import preview
from contacts import Policy, Surface, inspect, measure
from poses import exercise
from sizes import sizes  # Called by dots.py after snapping.


def load(path, default=None):
    if not path.is_file() and default is not None:
        return default
    return json.loads(path.read_text(encoding='utf-8-sig'))


def document(root, work):
    doc = load(root/'dots.json', {})
    parts = doc.get('parts', [])
    for path in sorted((root/'parts').glob('*.json')):
        region = load(path)
        new = region.get('parts', [])
        replaced = set(region.get('replaces', [])) | {p['name'] for p in new}
        parts = [p for p in parts if p['name'] not in replaced
                 and p.get('group', 'body') not in replaced]+new
        if 'touch' in region:
            doc['touch'] = [*doc.get('touch', []), *region['touch']]
    if not parts:
        parts = load(work/'proposal.json', {}).get('parts', [])
    doc['parts'] = parts
    return doc


def split(X, T, groups, names):
    result = {}
    for i, name in enumerate(names):
        ids, local = np.unique(T[groups == i], return_inverse=True)
        if len(ids):
            result[str(name)] = X[ids], local.reshape(-1, 3)
    return result


def base(path):
    with np.load(path) as data:
        X, T = data['X'], data['T']
        if 'grp' in data.files:
            return split(X, T, data['grp'], data['names'])
        if 'groups' not in data.files:
            raise ValueError('This reconstruction predates layer tracking. Run dots reconstruct again.')
        labels, ids = np.unique(data['groups'], return_inverse=True)
        owner = data['owner'][T[:, 0]]
        groups = np.where(owner>=0, ids.ravel()[owner], -1)
        return split(X, T, groups, labels)


def summary(states, doc):
    """Keep complete measurements in JSON, show at most twelve distinct pairs."""
    resting = None
    poses, clips, groups = {}, [], {}
    for name, parts in states.items():
        found, seen = inspect(parts, Policy(doc, parts), resting)
        if name == 'rest':
            resting = seen
            for key in parts:
                local = [h for h in found if key in h['pair']]
                groups[key] = 'clips' if any(h['status']=='clips' for h in local) else (
                    'touches' if local else 'clear')
        else:
            found = [row for row in found if row['status']=='clips']
        rows = [dict(pose=name, **r) for r in found]
        clips.extend(row for row in rows if row['status']=='clips')
        poses[name] = sorted(rows, key=lambda r: -r['depth_mm'])
    examples = {}
    for row in sorted(clips, key=lambda h: -h['depth_mm']):
        examples.setdefault(tuple(row['pair']), row)
    return dict(groups_at_rest=groups, poses=poses,
                highlights=list(examples.values())[:12], pairs_to_check=len(examples))


def lift_small(P, T, grp, names, parts, doc):
    """Opt-in lift for thin individual groups at rest. Never change the body.

    Check the result against the rest of the assembly before accepting a move.
    P is still in canvas units with y down. layerkit and the BVHs use metres.
    """
    from layerkit import lift
    policy = Policy(dict(doc, parts=parts), names)
    candidates = policy.soft - policy.skin
    if not candidates:
        return P
    scale = doc['height']*.001
    X = P*[scale, scale, -scale]+[0, 0, scale*1000]
    groups, vertices = {}, {}
    for i, name in enumerate(names):
        ids, local = np.unique(T[grp == i], return_inverse=True)
        if len(ids):
            groups[name] = Surface(name, X[ids], local.reshape(-1, 3))
            vertices[name] = ids
    changed = P.copy()
    for name in sorted(candidates & groups.keys()):
        # Solid hardware or other authored objects fused to the sheet must stay rigid.
        if any(p.get('kind') not in ('fitted','lock','ruffle','strap','ribbon')
               for p in parts if p.get('group', 'body') == name and not p.get('cut')):
            continue
        sheet = groups[name]

        def scores(test):
            result = {}
            for key, other in groups.items():
                pair = frozenset((key, name))
                if key == name or pair in policy.allowed:
                    continue
                row, _ = measure(other, test, exposed=key in policy.skin,
                                 allowance=policy.allow.get(pair, 0.))
                if row and row['status']=='clips':
                    result[key] = row['depth_mm']
            return result

        before = scores(sheet)
        leaks = sorted(before.keys() & policy.skin)
        if not leaks or max(before.values()) >= 6.:
            continue
        trial = sheet
        for key in leaks:
            body = groups[key]
            V = lift(trial.X, trial.normals, trial.T, (body.X, body.normals, body.T),
                     most=.0059, clear=.0006, wide=.012, say=lambda *a: None)
            trial = Surface(name, V, sheet.T)
        motion = np.linalg.norm(trial.X-sheet.X, axis=1).max()
        if not np.isfinite(motion) or motion >= .006 or not motion:
            continue
        after = scores(trial)
        if (any(depth > before.get(key, 0.) for key, depth in after.items())
                or not any(after.get(key, 0.) < before[key]-.05 for key in leaks)):
            continue
        groups[name] = trial
        changed[vertices[name]] += (trial.X-sheet.X)*[1., 1., -1.]/scale
        print(f'Lifted {name} up to {motion*1000:.2f} mm. Recheck with clips.')
    return changed


def main():
    from kit import CHAR, WORK, REST, log, settings
    if REST not in ([], ['rest']):
        raise ValueError('Use clips for all seven poses, or clips rest.')
    root, work = Path(CHAR), Path(WORK)
    doc = document(root, work)
    notes = []
    rig = None
    if (root/'character.py').exists():
        c = settings()
        rig = Path(os.environ.get('SCULPT_BLEND') or c.art)/(c.NAME+'.blend')
    meshes = [p for p in (work/'base.npz', work/'reconstruction.npz') if p.is_file()]
    if rig and rig.is_file():
        source = rig.name
        layers = load(work/'materials.json', {}).get('parts', [])
        if any(p.stat().st_mtime_ns > rig.stat().st_mtime_ns for p in meshes):
            notes.append('Newer geometry exists. The measurements refer to the last saved rig.')
        states = dict(exercise(rig, layers, rest_only=bool(REST)))
    elif meshes:
        mesh = max(meshes, key=lambda f: f.stat().st_mtime_ns)
        source = mesh.name
        if not REST:
            notes.append('No saved rig. Only rest was checked. Run rig to test movement.')
        states = {'rest': base(mesh)}
    else:
        raise ValueError('Run dots build, dots reconstruct or rig before checking contacts.')
    if len(states['rest']) < 2:
        notes.append('Fewer than two layers. No inter-layer pairs can be checked.')
    for note in notes:
        log(note)
    log('Checking', source, len(states['rest']), 'layers,', len(states), 'poses')
    report = summary(states, doc)
    report.update(source=source, notes=notes, triangles=sum(len(t) for _, t in states['rest'].values()))
    target = work/'clips.json'
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    for h in report['highlights']:
        print(f"{h['pose']:<10} {h['pair'][0]} / {h['pair'][1]}  {h['depth_mm']:.2f} mm")
    log(report['pairs_to_check'], 'pairs to check. See', target)
    preview(report['highlights'], states, work/'clips.png')
    log('Contact preview:', work/'clips.png')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f'Clips: {error}') from error
