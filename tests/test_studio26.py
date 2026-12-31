"""The one request an assistant sends: several steps, one preview, one approval, short answers."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); import boot26
import json
import bpy
import numpy as np
import shapes26
from paintdrop import core26, live, panel26, studio26

one = shapes26.head('One')
two = shapes26.head('Two', (1.2, 0, 0), .018)
a, b = one['head'].name, two['head'].name


def ask(action='portrait', **more):
    text = live.call(dict(action=action, **more))
    return json.loads(text), len(text.encode())


def fails(word, **more):
    try:
        ask(**more)
    except ValueError as exc:
        assert word in str(exc), (word, str(exc))
        return
    raise AssertionError('Should fail with '+word)


def everything(o):
    return [core26.read(k.data).copy() for k in o.data.shape_keys.key_blocks]


# Nothing but reading: no job, no change.
r, size = ask(design=dict(head=a, op='eyes_check'))
assert r['state']=='read' and 'job' not in r and size<1200, (size, r)
fails('Known', design=dict(head=a, op='nothing'))
bpy.context.view_layer.objects.active = None
fails('Name the head', design=dict(op='eyes_check', head=''))
print('PASS reading steps, unknown steps', size, 'bytes')

# Ears, jaw and lids in one request, applied and taken back as one.
before = everything(one['head'])
r, size = ask(design=dict(head=a, protect='front', amount=.5, steps=[dict(op='ear'), dict(op='jaw'), dict(op='lids')]))
assert r['state']=='ready' and [s['op'] for s in r['steps']]==['ear', 'jaw', 'lids'] and size<1800, (size, r)
assert all(np.array_equal(x, y) for x, y in zip(before, everything(one['head'])))
done, _ = ask('apply', job=r['job'], confirmed=True)
assert done['state']=='applied' and not all(np.array_equal(x, y) for x, y in zip(before, everything(one['head'])))
full, _ = ask('status', job=r['job'], detail=True)
assert full['state']=='applied' and len(full['steps'])==3
back, _ = ask('rollback', job=r['job'], confirmed=True)
assert back['state']=='reverted' and all(np.array_equal(x, y) for x, y in zip(before, everything(one['head']))), back
print('PASS three corrections, one preview, one approval, exact way back', size, 'bytes')

# Correct one persona and carry it to the other in the same request.
other = everything(two['head'])
r, size = ask(design=dict(head=a, steps=[dict(op='ear', amount=.6), dict(op='sync', source=a, target=b)]))
assert r['state']=='ready' and b in r['moves'] and size<1800, (size, r)
ask('cancel', job=r['job'])
assert all(np.array_equal(x, y) for x, y in zip(other, everything(two['head'])))
print('PASS correction and persona sync in one request, cancel leaves nothing behind', size, 'bytes')

# The brief of a character keeps what must not change.
ask('brief', design=dict(character='Test', head=a, never_change=[a]), confirmed=True)
fails('protects', design=dict(character='Test', op='ear'))
print('PASS the brief is respected')

# The panel runs the same requests.
if not hasattr(bpy.types.WindowManager, 'pt26_job'):
    panel26.register()
wm = bpy.context.window_manager
wm.pt26_head = one['head']
wm.pt26_target = two['head']
panel26.ghost = lambda job: None       # drawing needs a window
assert bpy.ops.paintdrop.portrait_studio(operation='ear')=={'FINISHED'} and wm.pt26_state=='ready' and wm.pt26_report, wm.pt26_report
assert bpy.ops.paintdrop.portrait_studio(operation='cancel')=={'FINISHED'} and not wm.pt26_job
assert bpy.ops.paintdrop.portrait_lock(feature='nose')=={'FINISHED'} and core26.settings(one['head'])['locks']==['nose']
assert bpy.ops.paintdrop.portrait_studio(operation='sync')=={'FINISHED'} and wm.pt26_state in ('ready', 'checked'), wm.pt26_report
print('PASS panel buttons')
print('PORTRAIT STUDIO REQUESTS OK')
