"""Bounded mesh checks for the sidebar. Keep heavyweight audits explicit."""
import time
import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import StringProperty
from . import forms,clothing as cf

_state={}
_due=None
_active=None
_watch=False


def identity(obj):
    return bpy.context.scene.session_uid,obj.session_uid,obj.data.session_uid


def geometry(obj):
    mesh=obj.data
    if len(mesh.vertices)>350000 or len(mesh.loops)>2400000:
        raise ValueError('Select a section under 350k vertices and 2.4M corners')
    v=forms.field(mesh.vertices)
    if not len(v) or not len(mesh.polygons):raise ValueError('Select a surface mesh')
    f=forms.faces(obj)
    edges=forms.field(mesh.edges,'vertices',2,'i')
    counts=np.bincount(forms.field(mesh.loops,'edge_index',1,'i').ravel(),minlength=len(edges))
    issues={}
    def add(label,ids):
        if len(ids):issues[label]=np.unique(ids)
    add('Open boundaries',edges[counts==1])
    add('Nonmanifold edges',edges[counts>2])
    add('Loose geometry',np.flatnonzero(np.bincount(f.ravel(),minlength=len(v))==0))
    add('Loose edges',edges[counts==0])
    add('Invalid coordinates',np.flatnonzero(~np.isfinite(v).all(axis=1)))
    if 'Invalid coordinates' not in issues:
        scale=1e-12*max(1e-16,float(np.ptp(v,axis=0).max())**2)
        area=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)
        add('Zero area',f[area<scale])
    if mesh.uv_layers.active:
        uv=forms.field(mesh.uv_layers.active.data,'uv',2)
        ids=forms.field(mesh.loop_triangles,'loops',3,'i')
        a,b,c=uv[ids].transpose(1,0,2)
        d,e=b-a,c-a
        det=d[:,0]*e[:,1]-d[:,1]*e[:,0]
        add('Collapsed UVs',f[(abs(det)<1e-12)|~np.isfinite(det)])
    return issues


def skin(obj,issues):
    rig=cf._rig(obj)
    if not rig:return
    indices={g.index for g in obj.vertex_groups if rig.data.bones.get(g.name) and rig.data.bones[g.name].use_deform}
    unbound,excess,partial=[],[],[]
    for v in obj.data.vertices:
        w=[g.weight for g in v.groups if g.group in indices and g.weight>1.e-6]
        if not w:unbound.append(v.index)
        else:
            if abs(sum(w)-1.)>.015:partial.append(v.index)
            if len(w)>4:excess.append(v.index)
    for label,found in [('Unweighted',unbound),('Over four influences',excess),('Nonunit weights',partial)]:
        if found:issues[label]=np.asarray(found)


def crossings(obj,other,issues):
    """Only explicit pairs. Test evaluated surfaces and retain selectable source IDs."""
    deps=bpy.context.evaluated_depsgraph_get()
    a,b=(m.evaluated_get(deps) for m in (obj,other))
    if len(a.data.loop_triangles)+len(b.data.loop_triangles)>360000:
        raise ValueError('Reduce subdivision or inspect smaller surfaces')
    ta,tb=forms.faces(a),forms.faces(b)
    transform=np.array(a.matrix_world.inverted()@b.matrix_world)
    p=forms.field(b.data.vertices)@transform[:3,:3].T+transform[:3,3]
    if len(ta)==0 or len(tb)==0:return 0
    left=forms.tree(forms.field(a.data.vertices),ta)
    hits=left.overlap(forms.tree(p,tb))
    if hits and len(obj.data.vertices)==len(a.data.vertices) and np.array_equal(ta,forms.faces(obj)):
        issues['Contact with '+other.name]=np.unique(ta[[i for i,_ in hits]])
    return len(hits)


def repair_copy(obj,issues,confirm):
    """Prepare an isolated alternative. Leave all artists' geometry and weights in place."""
    if not cf.single_source(obj) or obj.library or obj.data.library:
        raise ValueError('Choose a local single-user mesh')
    if 'Invalid coordinates' in issues:raise ValueError('Inspect non-finite positions first')
    trim=bool({'Loose geometry','Loose edges'} & issues.keys()) and not obj.data.shape_keys and not obj.modifiers
    rig=cf._rig(obj)
    groups={g.index:g for g in obj.vertex_groups if rig and rig.data.bones.get(g.name) and rig.data.bones[g.name].use_deform}
    affected=sorted({int(i) for n in ('Over four influences','Nonunit weights') for i in issues.get(n,())})
    edits={}
    for i in affected:
        weights=[(g.group,g.weight) for g in obj.data.vertices[i].groups if g.group in groups]
        if any(groups[k].lock_weight for k,_ in weights):continue
        top=sorted(weights,key=lambda pair:-pair[1])[:4]
        total=sum(w for _,w in top)
        if total>1.e-6:edits[i]=(weights,{k:w/total for k,w in top if w>0})
    report=dict(trim_loose=trim,normalize=len(edits),skipped=len(affected)-len(edits))
    if not trim and not edits:return dict(state='unchanged',**report)
    if not confirm:return dict(state='preview',**report)
    clone=obj.copy()
    mesh=None
    try:
        mesh=obj.data.copy()
        clone.data=mesh
        clone.name=obj.name[:42]+' | Repair'
        if trim:
            import bmesh
            bm=bmesh.new()
            try:
                bm.from_mesh(mesh)
                wires=[e for e in bm.edges if not e.link_faces]
                bmesh.ops.delete(bm,geom=wires,context='EDGES')
                loose=[p for p in bm.verts if not p.link_faces]
                bmesh.ops.delete(bm,geom=loose,context='VERTS')
                bm.to_mesh(mesh)
            finally:bm.free()
        # Trimming requires a modifier-free source, so indices never move for weight edits.
        for i,(before,after) in edits.items():
            for k,_ in before:
                group=clone.vertex_groups[k]
                if k in after:group.add([i],after[k],'REPLACE')
                else:group.remove([i])
        mesh.update()
        clone.hide_render=True
        bpy.context.scene.collection.objects.link(clone)
        clone.hide_set(True)
        return dict(state='applied',copy=clone.name,hidden=True,**report)
    except Exception:
        bpy.data.objects.remove(clone,do_unlink=True)
        if mesh and not mesh.users:bpy.data.meshes.remove(mesh)
        raise


def pose_markers(obj,issues):
    from .rig20 import POSES
    for kind in ('viewport','linear'):
        key=obj.get('pd_review_'+kind)
        if not key or not isinstance(key,str):continue
        attr=obj.data.attributes.get(key)
        if not attr or attr.domain!='POINT' or attr.data_type!='INT':continue
        values=forms.field(attr.data,'value',1,'i').ravel()
        for k,label in enumerate(POSES):
            ids=np.flatnonzero(values & (1<<k))
            if len(ids):issues['Last '+kind+' / '+label]=ids


def review(obj,data):
    if bpy.context.mode!='OBJECT':raise ValueError('Switch to Object Mode for a fresh check')
    problems=geometry(obj)
    skin(obj,problems)
    pose_markers(obj,problems)
    if (data.get('design') or {}).get('repair_copy'):
        return repair_copy(obj,problems,data.get('confirmed') is True)
    mesh=obj.data
    deps=bpy.context.evaluated_depsgraph_get()
    count=len(obj.evaluated_get(deps).data.loop_triangles)
    images={}
    for mat in mesh.materials:
        if mat and mat.node_tree:
            for node in mat.node_tree.nodes:
                if node.type=='TEX_IMAGE' and node.image:
                    images[node.image.name]=list(node.image.size)
    result=dict(object=obj.name,vertices=len(mesh.vertices),triangles=count,over_limit=count>150000,
                uv=len(mesh.uv_layers),images=images,rig=bool(cf._rig(obj)))
    requested=list(dict.fromkeys(data.get('parts',[])))
    if len(requested)>6:raise ValueError('Inspect at most six contact pairs')
    if requested:
        result['contacts']={}
        for name in requested:
            if name==obj.name:raise ValueError('Select a different contact target')
            result['contacts'][name]=crossings(obj,cf._mesh(name),problems)
    result['affected_vertices']={k:len(v) for k,v in problems.items()}
    selected=data.get('region')
    if selected and selected not in problems:raise ValueError('Check the latest issue list')
    if selected and data.get('confirmed') is True:
        if not cf.single_source(obj) or obj.hide_get() or obj.hide_select:
            raise ValueError('Select a visible local editable source')
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.context.view_layer.objects.active=obj
        mask=np.zeros(len(mesh.vertices),bool)
        mask[problems[selected]]=True
        mesh.polygons.foreach_set('select',np.zeros(len(mesh.polygons),bool))
        mesh.edges.foreach_set('select',np.zeros(len(mesh.edges),bool))
        mesh.vertices.foreach_set('select',mask)
        mesh.update()
        bpy.context.tool_settings.mesh_select_mode=(True,False,False)
        bpy.ops.object.mode_set(mode='EDIT')
        result['selected']=int(mask.sum())
    _state.clear()
    _state.update(identity=identity(obj),result=result,targets=requested)
    return result


@persistent
def notify(scene,deps):
    global _due
    if not _watch or not _active or bpy.app.background:return
    for update in deps.updates:
        if getattr(update.id,'session_uid',0) in _active[1:]:
            _due=time.monotonic()+.7
            return


def poll():
    global _due,_active
    from . import live
    if not _watch:return None
    obj=bpy.context.active_object
    if not obj or obj.type!='MESH' or bpy.context.mode!='OBJECT' or live.busy():return .5
    if identity(obj)!=_active:
        _active=identity(obj)
        _due=time.monotonic()+.35
    if _due and time.monotonic()>=_due:
        _due=None
        try:
            if len(obj.data.vertices)>85000:raise ValueError('Use Check for larger meshes')
            review(obj,{})
        except Exception as exc:
            _state.clear()
            _state.update(identity=identity(obj),error=str(exc))
        for win in bpy.context.window_manager.windows:
            for area in win.screen.areas:
                if area.type=='VIEW_3D':area.tag_redraw()
    return .35


def stop():
    global _watch,_active,_due
    _watch=False
    _active=_due=None
    _state.clear()
    if notify in bpy.app.handlers.depsgraph_update_post:bpy.app.handlers.depsgraph_update_post.remove(notify)
    if bpy.app.timers.is_registered(poll):bpy.app.timers.unregister(poll)


class PAINTDROP_OT_quality(bpy.types.Operator):
    bl_idname='paintdrop.quality'
    bl_label='Check Character'
    bl_options={'REGISTER','UNDO'}
    issue:StringProperty(options={'HIDDEN'})
    mode:StringProperty(default='check',options={'HIDDEN'})

    def execute(self,context):
        global _watch
        from . import live
        try:
            if self.mode=='watch':
                if _watch:stop()
                else:
                    _watch=True
                    bpy.app.handlers.depsgraph_update_post.append(notify)
                    bpy.app.timers.register(poll,first_interval=.2,persistent=True)
                return {'FINISHED'}
            if live.busy():raise ValueError('Finish your stroke first')
            obj=live.target(None)
            if self.mode=='repair':
                report=review(obj,dict(design={'repair_copy':True},confirmed=True))
                self.report({'INFO'},'Hidden copy: '+report['copy'] if 'copy' in report else 'No safe automatic repairs')
                return {'FINISHED'}
            others=([o.name for o in context.selected_objects if o.type=='MESH' and o!=obj]
                    if self.mode=='pairs' else _state.get('targets',[]) if self.issue else [])
            if self.mode=='pairs' and not others:raise ValueError('Select a second mesh to check contact')
            review(obj,dict(parts=others,region=self.issue,confirmed=bool(self.issue)))
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}


class PAINTDROP_PT_quality(bpy.types.Panel):
    bl_label='Quality Inspector'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='Paintdrop'
    def draw(self,context):
        layout=self.layout
        ob=context.active_object
        row=layout.row(align=True)
        row.operator('paintdrop.quality',text='Check',icon='VIEWZOOM')
        row.operator('paintdrop.quality',text='Contacts').mode='pairs'
        row.operator('paintdrop.quality',text='Watch',depress=_watch).mode='watch'
        if not ob or ob.type!='MESH' or _state.get('identity')!=identity(ob):return
        result=_state.get('result')
        if not result:
            layout.label(text=_state.get('error','Check again'))
            return
        box=layout.box()
        box.label(text='Last check  /  '+ob.name)
        box.label(text=f"{result['triangles']:,} triangles  /  {result['uv']} UV maps",
                  icon='ERROR' if result['over_limit'] else 'MESH_DATA')
        if result['images']:
            box.label(text=f"Max texture  {max(max(v) for v in result['images'].values())} px")
        box.label(text='Skin weights checked' if result['rig'] else 'No armature modifier')
        for name,count in result.get('contacts',{}).items():box.label(text=f'{name}  /  {count} triangle pairs')
        for key,count in result['affected_vertices'].items():
            box.operator('paintdrop.quality',text=f'{key}  /  {count} verts',icon='RESTRICT_SELECT_OFF').issue=key
        if set(result['affected_vertices']) & {'Loose geometry','Loose edges','Over four influences','Nonunit weights'}:
            box.operator('paintdrop.quality',text='Repair on Hidden Copy',icon='DUPLICATE').mode='repair'
        if not result['affected_vertices']:box.label(text='No flagged base vertices',icon='CHECKMARK')


CLASSES=(PAINTDROP_OT_quality,PAINTDROP_PT_quality)
