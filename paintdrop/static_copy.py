"""Worker-side static export study. Only evaluated snapshot meshes are loaded."""
import bpy
import json
from mathutils import Matrix


def reduce(root,cfg):
    spec=cfg.get('design',{})
    goal=int(spec.get('target',120000))
    if not 100<=goal<=150000:
        raise ValueError('Target must be 100 to 150000 triangles')
    locked=set(spec.get('protect',[]))
    manifest=json.loads((root/'snapshot.json').read_text())
    if locked-set(manifest):
        raise ValueError('Protect only listed objects')
    # Isolate staged objects from the default scene. Decimate on disposable copies.
    prior={block.as_pointer() for block in bpy.data.images}
    objects={}
    scene=None
    meshes=[]
    try:
        with bpy.data.libraries.load(str(root/'sources.blend'),link=False) as (src,dst):
            dst.meshes=[item[0] for item in manifest.values()]
        meshes.extend(dst.meshes)
        for im in bpy.data.images:
            if im.as_pointer() in prior or im.packed_file:
                continue
            if im.source not in ('FILE','GENERATED'):
                raise ValueError('Pack non-file textures before snapshotting')
            im.pack()
            if not im.packed_file:
                raise ValueError('Cannot pack '+im.name)
        for (name,(_,transform)),mesh in zip(manifest.items(),dst.meshes):
            if not mesh:
                raise ValueError('Missing staged mesh')
            ob=bpy.data.objects.new(name,mesh)
            if ob.name!=name:
                ob.rename(name,mode='ALWAYS')
            objects[name]=ob
            bpy.context.scene.collection.objects.link(ob)
            ob.matrix_world=Matrix(transform)
        def count(ob):
            return len(ob.data.loop_triangles)
        before={name:count(ob) for name,ob in objects.items()}
        checks=spec.get('checks',[])
        if len(checks)>64:
            raise ValueError('Use at most 64 contact pairs')
        def contacts():
            from wear import tree
            import numpy as np
            cache={}
            def shape(k):
                if k not in objects:
                    raise ValueError('Contact pair missing from export: '+k)
                if k not in cache:
                    ob=objects[k]
                    m=ob.data
                    v=np.empty((len(m.vertices),3),'f')
                    m.vertices.foreach_get('co',v.ravel())
                    f=np.empty((len(m.loop_triangles),3),'i')
                    m.loop_triangles.foreach_get('vertices',f.ravel())
                    matrix=np.array(ob.matrix_world)
                    cache[k]=tree(v@matrix[:3,:3].T+matrix[:3,3],f)
                return cache[k]
            return [len(shape(a).overlap(shape(b))) for a,b in checks]
        bpy.context.view_layer.update()
        prior_pairs=contacts()
        initial=sum(before.values())
        fixed=sum(before[name] for name in locked)
        if fixed>=goal and initial>goal:
            raise ValueError('Protected parts alone exhaust this target')
        # Reserve small details and spread the remaining budget proportionally.
        remaining=initial
        for attempt in range(4):
            if remaining<=goal:
                break
            free={k:v for k,v in objects.items() if k not in locked and count(v)>24}
            available=sum(count(o) for o in free.values())
            if not available or remaining-available>=goal:
                raise ValueError('Target is smaller than protected parts and minimum detail')
            ratio=max(.01,1-(remaining-goal+max(2,len(free)))/available)
            deps=bpy.context.evaluated_depsgraph_get()
            for name,ob in free.items():
                m=ob.modifiers.new('Budget','DECIMATE')
                m.ratio=ratio
                m.use_collapse_triangulate=True
            bpy.context.view_layer.update()
            reduced={k:bpy.data.meshes.new_from_object(o.evaluated_get(deps),depsgraph=deps,
                     preserve_all_data_layers=True) for k,o in free.items()}
            meshes.extend(reduced.values())
            for k,new in reduced.items():
                ob=objects[k]
                ob.modifiers.clear()
                if not new.loop_triangles or (ob.data.uv_layers.active and not new.uv_layers.active):
                    raise ValueError('Lost geometry or UVs on '+k)
                ob.data=new
            remaining=sum(map(count,objects.values()))
        if remaining>goal or remaining>150000:
            raise ValueError('Could not meet triangle goal safely. Review protected parts.')
        final_pairs=contacts()
        (root/'contacts.json').write_text(json.dumps(
            [[a,b,start,end] for (a,b),start,end in zip(checks,prior_pairs,final_pairs)],indent=2))
        scene=bpy.data.scenes.new('Paintdrop static study')
        for ob in objects.values():
            scene.collection.objects.link(ob)
        output=root/'game-copy.blend'
        bpy.data.libraries.write(str(output),{scene},path_remap='ABSOLUTE',compress=True)
        stats={k:[before[k],count(ob)] for k,ob in objects.items()}
        (root/'triangles.json').write_text(json.dumps(stats,indent=2))
        return dict(before=initial,after=remaining,goal=goal,protected=fixed,
                    checked=len(checks),contacts=str(root/'contacts.json'),
                    crossings=[sum(prior_pairs),sum(final_pairs)],
                    new_contacts=sum(1 for a,b in zip(prior_pairs,final_pairs) if not a and b),
                    copy=str(output),report=str(root/'triangles.json'),
                    note='Temporary static viewport bake. Save separately before closing or evicting the job. Inspect seams and shading.')
    finally:
        if scene:
            bpy.data.scenes.remove(scene)
        for ob in objects.values():
            bpy.data.objects.remove(ob,do_unlink=True)
        for mesh in meshes:
            if mesh and not mesh.users:
                bpy.data.meshes.remove(mesh)
