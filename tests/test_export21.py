"""Blender --background --factory-startup --python-exit-code 1 --python tests/test_export21.py"""
import json
from pathlib import Path
import sys
import tempfile
import time
import types


def _fixture():
    import bpy
    scene = bpy.context.scene
    a, b = [bpy.data.collections.new(c) for c in ('Day', 'Night')]
    for c in [a, b]:
        scene.collection.children.link(c)
    bpy.ops.object.armature_add(enter_editmode=True)
    rig = bpy.context.object
    rig.name = 'WardrobeRig'
    prev = rig.data.edit_bones[0]
    for i in range(1, 6):
        bone = rig.data.edit_bones.new('link' + str(i))
        bone.parent = prev
        bone.head = prev.tail
        bone.tail = (0, 0, 1 + .1 * i)
        prev = bone
    bpy.ops.object.mode_set(mode='OBJECT')
    mat = bpy.data.materials.new('Linen')
    mat.diffuse_color = (.4, .2, .05, 1.)
    sizes = dict(Body=(.25,.2,.85), Top=(.31,.24,.33), Trousers=(.31,.23,.32),
                 Boots=(.31,.28,.1), Gloves=(.07,.08,.12), Chain=(.02,.02,.2))
    for name, dims in sizes.items():
        bpy.ops.mesh.primitive_cube_add(location=(.5 if name=='Gloves' else 0, -.3 if name=='Chain' else 0,
            dict(Body=.9,Top=1.2,Trousers=.52,Boots=.11,Gloves=1.,Chain=1.12)[name]))
        obj = bpy.context.object
        obj.name = name
        obj.scale = dims
        obj.data.materials.append(mat)
        obj.users_collection[0].objects.unlink(obj)
        a.objects.link(obj)
        obj.parent = rig
        for i, bone in enumerate(rig.data.bones):
            group = obj.vertex_groups.new(name=bone.name)
            group.add(list(range(8)), (i+1) / 24, 'REPLACE')
        obj.modifiers.new('Rig', 'ARMATURE').object = rig
        if name=='Body':
            obj.shape_key_add(name='Basis')
            key = obj.shape_key_add(name='Contour')
            for vertex in key.data:
                vertex.co.y += .1
            key.value = 1.
            obj.vertex_groups.new(name='Covered').add([0,1,2,3],1.,'REPLACE')
            mod = obj.modifiers.new('Mask', 'MASK')
            mod.vertex_group = 'Covered'
            mod.invert_vertex_group = True
            other = obj.copy()
        else:
            other = obj.copy()
            other.data = obj.data.copy()
        other.name = name + ' alternate'
        b.objects.link(other)
        if name=='Chain':
            obj.modifiers.new('Second Rig', 'ARMATURE').object = rig
    bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree')
    return dict(collection=a.name, rig=rig.name)


def _background(spec):
    import bpy
    from pd_worker import jobs21, links21
    links21.register()
    body = bpy.data.objects['Body']
    top = bpy.data.objects['Top']
    top.hide_set(True)
    mask = body.modifiers['Mask']
    links21.link(top, body, mask)
    bpy.context.view_layer.update()
    assert not mask.show_viewport and top.hide_get()
    start = time.monotonic()
    key = jobs21.start('export_persona', spec)['job']
    jobs21.jobs[key]['process'].wait(timeout=60)
    status = jobs21.status(key)
    print('Worker', round(time.monotonic()-start,2), status['state'])
    assert status['state']=='ready', status
    assert status['result']['triangles']==62, status
    assert not mask.show_viewport and top.hide_get()
    assert body.data == bpy.data.objects['Body alternate'].data
    assert len(body.data.vertices)==8
    jobs21.close()
    links21.unregister()


def main():
    import bpy
    package = types.ModuleType('pd_worker')
    package.__path__ = [str(Path(__file__).resolve().parents[1] / 'paintdrop')]
    sys.modules['pd_worker'] = package
    from pd_worker import export21 as tool
    spec = _fixture()
    if '--worker' in sys.argv:
        _background(spec)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        spec = _fixture()
    with tempfile.TemporaryDirectory() as tmp:
        parts, rig = tool._scope(spec)
        tool._pose(rig,{})
        body = next(o for o in tool._surfaces(parts) if o.name=='Body')
        assert len(body.v)==4 and all(abs(v[0]-.25)<1e-5 for v in body.v)
        t = time.monotonic()
        before = tool.run('review_sheet', dict(spec,action_pose={'Bone':[12,0,0]}), Path(tmp))
        elapsed = time.monotonic() - t
        print(f'Review in {elapsed:.2f} seconds')
        assert elapsed < 30 and len(before['cameras']) == 9 and not before['changed']
        bpy.data.objects['Top'].scale.x *= 1.12
        after = tool.run('review_sheet', dict(spec, cameras=before['cameras'],
                         previous=before['hashes'], references={'front':before['file']}), Path(tmp))
        assert after['changed']==['Top'] and after['cameras']==before['cameras']
        for pose in ({}, {'Bone':[12,0,0]}):
            if pose:
                bpy.ops.wm.read_factory_settings(use_empty=True)
                spec = _fixture()
            folder = Path(tmp) / ('corrected' if pose else 'normal')
            folder.mkdir()
            report = tool.run('export_persona', dict(spec,rest_pose=pose), folder)
            print(json.dumps(report)[:2000])
            assert report['status']=='ok', report.get('error')
            assert len(report['heaviest'])==5 and report['triangles']==62
            assert report['normalized_vertices']['Top']==8 and 'Chain' in report['duplicate_armatures']
            assert report['imported_bones']==6 and all(report['checks'].values())
            # Imported skin must be four normalized weights at rest.
            imported = bpy.data.objects['Top']
            assert all(len(v.groups)==4 and abs(sum(g.weight for g in v.groups)-1)<1e-5
                       for v in imported.data.vertices)
            if pose:
                assert min((imported.matrix_world @ v.co).y for v in imported.data.vertices) < -.32
        bpy.ops.wm.read_factory_settings(use_empty=True)
        spec = _fixture()
        failed = tool.run('export_persona', dict(spec,budget=50), Path(tmp))
        assert failed['status']=='failed' and failed['over_budget'] and 'file' not in failed
        bpy.ops.wm.read_factory_settings(use_empty=True)
        spec = _fixture()
        real = tool._roundtrip
        def break_file(path, expected):
            path.write_bytes(b'invalid GLB')
            return real(path, expected)
        tool._roundtrip = break_file
        broken = tool.run('export_persona',spec,Path(tmp))
        assert broken['status']=='failed' and 'file' not in broken
    print('PASS Wardrobe export')


if __name__=='__main__':
    main()
