"""Turn a saved surface mark or silhouette into a reversible sculpt key."""
import bpy
import numpy as np
from mathutils.kdtree import KDTree
from . import forms, clothing, clearance
from .tailor import number
from .portrait import bounded


def mark_for(obj, spec):
    marks = bpy.context.scene.pd_marks
    for mark in reversed(list(marks)):
        if mark.target == obj and (not spec.get('id') or mark.uid == spec['id']):
            if not mark.record:
                break
            return mark
    raise ValueError('Draw a line on the selected mesh first')


def evaluated(obj):
    from . import markup
    e = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    a,b=obj.data,e.data
    base=forms.field(a.loops,'vertex_index',1,'i').ravel()
    ids=forms.field(b.loops,'vertex_index',1,'i').ravel()
    if markup.counts(a)==markup.counts(b) and np.array_equal(base,ids):return e
    # A simple, final Solidify duplicates the indexed panel and reverses
    # the winding on its second surface. Validate each ring before folding
    # stroke anchors onto a single center surface. Reject other remeshes.
    mods=[m for m in obj.modifiers if m.show_viewport]
    n=len(a.vertices)
    if (mods and mods[-1].type=='SOLIDIFY' and mods[-1].solidify_mode=='EXTRUDE'
            and len(b.vertices)==2*n and len(b.polygons)>=2*len(a.polygons)
            and len(ids)>=2*len(base) and np.array_equal(base,ids[:len(base)])):
        starts=forms.field(a.polygons,'loop_start',1,'i').ravel()
        counts=np.diff(np.r_[starts,len(base)])
        expected=np.repeat(starts,counts)
        opposite=expected+(expected-np.arange(len(base)))%np.repeat(counts,counts)
        if np.array_equal(ids[len(base):2*len(base)],base[opposite]+n):return e
    raise ValueError('Use the original topology or a final simple Solidify. Disable subdivision and redraw.')


def panel(obj):
    bpy.context.view_layer.update()
    e=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    points=forms.field(e.data.vertices).astype(float)
    n=len(obj.data.vertices)
    if len(points)==n:return points
    if len(points)==2*n:return .5*(points[:n]+points[n:])
    raise ValueError('Garment topology changed')


def sample_line(line,step):
    if len(line)<2:return line
    seg = np.linalg.norm(np.diff(line,axis=0),axis=1)
    arc = np.r_[0.,np.cumsum(seg)]
    if arc[-1]<1.e-8:return line[:1]
    t = np.linspace(0,arc[-1],min(384,max(len(line),int(arc[-1]/step)+1)))
    return np.column_stack([np.interp(t,arc,x) for x in line.T])


def closest(q,line,radius):
    tree=KDTree(len(line))
    for i,p in enumerate(line):tree.insert(p,i)
    tree.balance()
    use = np.flatnonzero(((q>=line.min(0)-radius)&(q<=line.max(0)+radius)).all(1))
    distances = np.full(len(q),radius*2.)
    idx=np.zeros(len(q),int)
    for i in use:
        _,j,dist=tree.find(q[i])
        distances[i]=dist
        idx[i]=j
    return distances,idx


def normals(v,f):
    a,b,c=v[f].transpose(1,0,2)
    n=np.cross(b-a,c-a)
    result=np.zeros_like(v)
    for j in f.T:np.add.at(result,j,n)
    return result/np.maximum(1e-14,np.linalg.norm(result,axis=1)[:,None]),n


def silhouette(v,f,n,view,line,radius,cap):
    """Match each target sample to a nearby front/back boundary in its original view."""
    side=(n@view<0)
    a=f.astype('i8')
    b=a[:,[1,2,0]]
    edges=np.minimum(a,b)*len(v)+np.maximum(a,b)
    keys,idx,count=np.unique(edges.ravel(),return_inverse=True,return_counts=True)
    visible=np.bincount(idx.ravel(),weights=np.repeat(side,3))
    ids=keys[(count==1)|((visible>0)&(visible<count))]
    if not len(ids):raise ValueError('No visible outline in the traced view')
    i,j=divmod(ids,len(v))
    mid=.5*(v[i]+v[j])
    def flat(p):return p-(p@view)[:,None]*view
    start=flat(mid)
    target=flat(line)
    # Select a continuous neighborhood by penalizing depth jumps beyond the initial hit.
    near=np.linalg.norm(mid-line[0],axis=1)
    ok=near<(np.linalg.norm(line-line[0],axis=1).max()+3*radius+cap)
    if not ok.any():raise ValueError('Start the contour closer to the silhouette')
    mids=mid[ok]
    positions=start[ok]
    chosen=[]
    last=line[0]
    for p in target:
        d=np.linalg.norm(positions-p,axis=1)
        pick=np.argmin(d+.21*np.linalg.norm(mids-last,axis=1))
        if d[pick]>max(2*radius,cap*2):continue
        last=mids[pick]
        chosen.append((pick,p-positions[pick]))
    if not chosen:raise ValueError('Draw near the edge or increase the falloff')
    # Many samples often land on one edge. Average their directions before diffusion.
    key=np.array([k for k,d in chosen])
    unique,inv=np.unique(key,return_inverse=True)
    diff=np.array([d for k,d in chosen])
    vector=np.column_stack([np.bincount(inv,weights=x) for x in diff.T])/np.bincount(inv)[:,None]
    vector*=np.minimum(1,cap/np.maximum(1e-10,np.linalg.norm(vector,axis=1)))[:,None]
    dist,owner=closest(v,mids[unique],radius)
    band=forms.ramp(radius,.12*radius,dist)
    return vector[owner]*band[:,None],band


def shell_layer(obj,info,v,f,fn,norm,d,strength,mm,maxmove):
    """Keep cloth binding upstream and both sides of a hem in sync.
    A pre-binding shape key may disappear entirely during shrinkwrap.
    """
    name='PD | Sketch '+info['kind']+' '+info['mark']
    mode=info['kind']
    data=obj.data
    attr=tree=mod=field=None
    try:
        scalar=mode!='contour'
        attr=data.attributes.new(name,'FLOAT' if scalar else 'FLOAT_VECTOR','POINT')
        if scalar:
            attr.data.foreach_set('value',(d*norm).sum(1).astype('f'))
        else:attr.data.foreach_set('vector',d.astype('f').ravel())
        field=attr.name
        tree=bpy.data.node_groups.new(name,'GeometryNodeTree')
        for io in ('INPUT','OUTPUT'):
            tree.interface.new_socket(name='Geometry',in_out=io,socket_type='NodeSocketGeometry')
        gain=tree.interface.new_socket(name='Strength',in_out='INPUT',socket_type='NodeSocketFloat')
        gain.min_value=0.
        gain.max_value=1.
        gain.default_value=1.
        gain.force_non_field=True
        def node(kind,x,y):
            n=tree.nodes.new(kind)
            n.location=(x,y)
            return n
        link=tree.links.new
        inputs=node('NodeGroupInput',-600,220).outputs
        out=node('NodeGroupOutput',530,230)
        read=node('GeometryNodeInputNamedAttribute',-600,-150)
        read.data_type='FLOAT' if scalar else 'FLOAT_VECTOR'
        read.inputs['Name'].default_value=field
        offset=read.outputs['Attribute']
        if scalar:
            surface=node('GeometryNodeInputNormal',-590,0)
            scale=node('ShaderNodeVectorMath',-345,-25)
            scale.operation='SCALE'
            link(surface.outputs[0],scale.inputs[0])
            link(offset,scale.inputs['Scale'])
            offset=scale.outputs[0]
        amount=node('ShaderNodeVectorMath',-100,0)
        amount.operation='SCALE'
        link(offset,amount.inputs[0])
        link(inputs['Strength'],amount.inputs['Scale'])
        write=node('GeometryNodeSetPosition',185,240)
        link(inputs['Geometry'],write.inputs['Geometry'])
        link(amount.outputs[0],write.inputs['Offset'])
        link(write.outputs['Geometry'],out.inputs[0])
        tree['pd_sketch']=info['mark']
        tree['pd_amount']=gain.identifier
        mod=obj.modifiers.new(name,'NODES')
        mod.node_group=tree
        last=max(i for i,m in enumerate(obj.modifiers) if m.type=='SOLIDIFY' and m.show_viewport)
        obj.modifiers.move(len(obj.modifiers)-1,last)
        data.update()
        for attempt in range(7):
            p=panel(obj)
            _,after=normals(p,f)
            if np.all((fn*after).sum(1)>=.10*(fn*fn).sum(1)) and np.linalg.norm(p-v,axis=1).max()<=maxmove*1.3:
                break
            data.attributes[field].data.foreach_set('value' if scalar else 'vector',
                ((d*norm).sum(1) if scalar else d).astype('f').ravel()*(.6**(attempt+1)))
            data.update()
        else:raise ValueError('Surface folded. Reduce the drawing depth.')
        if getattr(mod,'properties',None) and hasattr(mod.properties,'inputs'):
            getattr(mod.properties.inputs,gain.identifier).value=float(strength)
        else:
            mod[gain.identifier]=float(strength)
        obj.update_tag()
        peak=float(np.linalg.norm(panel(obj)-v,axis=1).max()*mm)
        if peak<.001:raise ValueError('The cloth stack blocked this stroke')
        return dict(info,layer=mod.name,peak_mm=round(peak,4),type='garment')
    except Exception:
        if mod:obj.modifiers.remove(mod)
        if tree and not tree.users:bpy.data.node_groups.remove(tree)
        if field and data.attributes.get(field):data.attributes.remove(data.attributes[field])
        raise


def stroke(obj,spec,apply):
    from . import markup
    mark=mark_for(obj,spec)
    e=evaluated(obj)
    pts=markup.resolve(mark,e)
    if not pts:raise ValueError('Drawing topology changed. Redraw on this mesh.')
    count=len(obj.data.vertices)
    if len(e.data.vertices)==2*count:
        # Map the line to the same surface used for the Jacobian. Anchor
        # offsets remain on the original view plane for contour sketches.
        doc=markup.decode(mark.record)
        v=panel(obj)
        pts=[np.asarray(off)+np.asarray(weights)@v[np.asarray(ids)%count]
             for _,ids,weights,off in doc['anchors']]
    else:
        v=forms.field(e.data.vertices).astype(float)
    f=forms.faces(obj)
    mm=1000*clothing._scale(obj)
    width=number(spec,'radius_mm',32,1,300)/mm
    maxmove=number(spec,'limit_mm',18,.1,120)/mm
    strength=number(spec,'strength',.8,.001,1.)
    mode=spec.get('mode','contour' if mark.mode=='CONTOUR' else 'crease')
    view=np.array(markup.decode(mark.record)['direction'],float)
    view/=max(np.linalg.norm(view),1e-12)
    line=sample_line(np.array(pts),width*.1)
    norm,fn=normals(v,f)
    if mode=='contour':
        if mark.mode!='CONTOUR':raise ValueError('Draw with Contour first')
        d,w=silhouette(v,f,fn,view,line,width,maxmove)
    else:
        if mark.mode!='SURFACE' or mode not in ('crease','seam','raise','fold'):
            raise ValueError('Use a Surface drawing for a crease, seam, fold or raised area')
        height=number(spec,'depth_mm',2.5,.05,50)/mm
        dist,_=closest(v,line,width)
        t=np.minimum(1,dist/width)
        w=forms.ramp(1.,.08,t)
        # Compensating lips push fabric away from a fold or into a seam.
        if mode=='raise':value=w
        elif mode=='seam':value=np.exp(-32*t*t)-.18*np.exp(-55*(t-.37)**2)
        elif mode=='fold':value=.65*np.exp(-18*(t-.43)**2)-np.exp(-18*t*t)
        else:value=.34*np.exp(-18*(t-.53)**2)-np.exp(-13*t*t)
        if spec.get('volume',True) and mode in ('fold','crease'):
            area=np.bincount(f.ravel(),np.repeat(np.linalg.norm(fn,axis=1),3),minlength=len(v))
            balance=4*w*(1-w)
            value-=balance*np.clip(np.dot(value*w,area)/max(np.dot(balance*w,area),1.e-15),-.7,.7)
        d=norm*(height*value*w)[:,None]
    if spec.get('symmetry'):
        plane=number(spec,'plane',0.,-10000,10000)
        ids=np.flatnonzero(w>0)
        if len(ids):
            points=v[ids].copy()
            points[:,0]=2*plane-points[:,0]
            dist,owner=closest(v,points,width)
            other=ids[owner]
            mirrored=w[other]*forms.ramp(width*.38,0,dist)
            active=mirrored>w
            d[active]=d[other[active]]*[-1,1,1]*forms.ramp(width*.38,0,dist[active])[:,None]
            w=np.maximum(w,mirrored)
            d[abs(v[:,0]-plane)<1.e-6,0]=0.
    mask=forms.bounds(obj,v,dict(action='sketch',design=spec))
    smooth=np.column_stack([forms.smooth(q,f,2) for q in d.T])
    d=(.65*d+.35*smooth)*(mask*(w>0))[:,None]
    d*=np.minimum(1.,maxmove/np.maximum(1.e-10,np.linalg.norm(d,axis=1)))[:,None]
    d=bounded(v,f,d)
    if np.linalg.norm(d,axis=1).max()<1.e-8:raise ValueError('Line missed the active unmasked area')
    info=dict(mark=mark.uid,kind=mode,vertices=int((np.linalg.norm(d,axis=1)>1e-7).sum()),
              requested_peak_mm=round(float(np.linalg.norm(d,axis=1).max()*strength*mm),4))
    if not apply:return info
    if len(v)!=len(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices):
        return shell_layer(obj,info,v,f,fn,norm,d,strength,mm,maxmove)
    base=forms.coords(obj)
    had_keys=bool(obj.data.shape_keys)
    key=None
    try:
        if any(m.show_viewport for m in obj.modifiers):
            d=clearance.unpose(obj,d,sampler=panel)
        d=bounded(base,f,d)
        name=forms.key(obj,d,'Sketch '+mode+' '+mark.uid)
        key=obj.data.shape_keys.key_blocks[name]
        # Check the actual evaluation after constraints, not only the rest basis.
        for k in range(7):
            key.value=1.
            posed=panel(obj)
            _,after=normals(posed,f)
            if np.all((fn*after).sum(1)>=.10*(fn*fn).sum(1)) and np.linalg.norm(posed-v,axis=1).max()<=maxmove*1.3:
                break
            d*=.6
            key.data.foreach_set('co',(forms.field(obj.data.shape_keys.reference_key.data)+d).astype('f').ravel())
            obj.data.update()
        else:raise ValueError('The evaluated surface folded. Reduce the offset or unpose the rig.')
        key.value=strength
        info['layer']=key.name
        info['peak_mm']=round(float(np.linalg.norm(panel(obj)-v,axis=1).max()*mm),4)
        if info['peak_mm']<.001:raise ValueError('Modifier stack blocked the edit')
        return info
    except Exception:
        if key:obj.shape_key_remove(key)
        if not had_keys and obj.data.shape_keys and len(obj.data.shape_keys.key_blocks)==1:obj.shape_key_clear()
        raise


class PAINTDROP_OT_sculpt_note(bpy.types.Operator):
    bl_idname='paintdrop.sculpt_note'
    bl_label='Sculpt from Drawing'
    bl_options={'REGISTER','UNDO'}
    uid:bpy.props.StringProperty(options={'HIDDEN'})
    mode:bpy.props.EnumProperty(name='Shape',items=[(s,s.title(),'') for s in ('crease','fold','seam','raise','contour')])
    depth:bpy.props.FloatProperty(name='Depth (mm)',min=.05,max=50,default=2.5)
    radius:bpy.props.FloatProperty(name='Falloff (mm)',min=1,max=300,default=32.)
    limit:bpy.props.FloatProperty(name='Travel limit (mm)',min=.1,max=120,default=18.)
    strength:bpy.props.FloatProperty(name='Strength',min=.001,max=1,default=.8)
    mirror:bpy.props.BoolProperty(name='Mirror across local X')
    protect:bpy.props.StringProperty(name='Protect group')

    def invoke(self,c,e):
        m=next((m for m in c.scene.pd_marks if m.uid==self.uid),None)
        if not m or not m.target:return {'CANCELLED'}
        self.mode='contour' if m.mode=='CONTOUR' else 'crease'
        return c.window_manager.invoke_props_dialog(self)

    def execute(self,c):
        from . import quick,live
        try:
            m=next((m for m in c.scene.pd_marks if m.uid==self.uid),None)
            if not m or not m.target or c.mode!='OBJECT' or live.busy():
                raise ValueError('Return to Object Mode and finish the stroke first')
            spec=dict(task='sketch',id=self.uid,mode=self.mode,depth_mm=self.depth,radius_mm=self.radius,
                      strength=self.strength,limit_mm=self.limit,symmetry=self.mirror,protect=self.protect)
            result=quick.run(m.target,dict(design=spec,confirmed=True))
            self.report({'INFO'},result['layer'])
            return {'FINISHED'}
        except Exception as e:
            self.report({'WARNING'},str(e))
            return {'CANCELLED'}
