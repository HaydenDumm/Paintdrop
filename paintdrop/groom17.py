"""Silhouette-budgeted grooming on the detached character."""
import math
import bpy
import numpy as np
from mathutils import Vector
from . import forms, motion, projection, vision
from .tailor import number


def world(o):
    m=np.array(o.matrix_world)
    return forms.coords(o)@m[:3,:3].T+m[:3,3]


def outline(objects,bounds,size=224):
    result=np.zeros((3,size,size),bool)
    for obj in objects:
        v=world(obj)
        f=forms.faces(obj)
        xy=(v-bounds[0])/max(bounds[1]-bounds[0])*(size-6)+3
        for i,cols in enumerate(([0,2],[1,2],[0,1])):
            for start in range(0,len(f),40000):
                for _,x,y,_ in projection._samples(xy[:,cols][f[start:start+40000]],size,0,size):
                    result[i,y,x]=True
    return result


def silhouette(a,b):
    return ((a&b).sum((1,2))/np.maximum((a|b).sum((1,2)),1)).tolist()


def reduce(obj,ratio):
    m=obj.modifiers.new('PD | Reduce internal edges','DECIMATE')
    m.ratio=ratio
    m.use_collapse_triangulate=True
    obj.modifiers.move(len(obj.modifiers)-1,0)
    with bpy.context.temp_override(object=obj,active_object=obj):
        if 'FINISHED' not in bpy.ops.object.modifier_apply(modifier=m.name):
            raise ValueError('Cannot reduce this hair object')


def shade(mat,grain):
    """Put UV-aligned brush strokes into the roughness, retaining paint and normals."""
    if not mat or not mat.use_nodes:return False
    nt=mat.node_tree
    bs=next((n for n in nt.nodes if n.type=='BSDF_PRINCIPLED'),None)
    if not bs or 'PD | Fibre' in nt.nodes:return False
    aniso=bs.inputs.get('Anisotropic IOR Level')
    if aniso and not aniso.is_linked:aniso.default_value=.52
    if 'Sheen Weight' in bs.inputs and not bs.inputs['Sheen Weight'].is_linked:
        bs.inputs['Sheen Weight'].default_value=.18
    if grain<=0:return True
    tex=nt.nodes.new('ShaderNodeTexCoord')
    wave=nt.nodes.new('ShaderNodeTexWave')
    wave.name='PD | Fibre'
    wave.bands_direction='X'
    wave.inputs['Scale'].default_value=48
    wave.inputs['Distortion'].default_value=1.45
    wave.inputs['Detail Scale'].default_value=1.1
    mix=nt.nodes.new('ShaderNodeMixRGB')
    mix.inputs[0].default_value=grain
    r=bs.inputs['Roughness']
    if r.is_linked:nt.links.new(r.links[0].from_socket,mix.inputs[1])
    else:mix.inputs[1].default_value=(*[r.default_value]*3,1)
    nt.links.new(tex.outputs['UV'],wave.inputs[0])
    nt.links.new(wave.outputs[0],mix.inputs[2])
    nt.links.new(mix.outputs[0],r)
    for i,n in enumerate((mix,wave,tex)):
        n.location=bs.location+Vector((-240-i*240,-550))
    return True


def foundation(head,hair,rig,spec):
    """One radial sheet conforming to the skull, falling lower at the nape."""
    from .tailor import material
    points=world(head)
    tree=forms.tree(points,forms.faces(head))
    lo,hi=points.min(0),points.max(0)
    span=hi-lo
    center=lo+span*(.5,.5,.61)
    forward=1 if spec['forward']=='+Y' else -1
    size=32
    rings=9
    vertices=[]
    faces=[]
    pad=.0018/bpy.context.scene.unit_settings.scale_length
    for i in range(rings+1):
        for j in range(size if i else 1):
            a=j*2*math.pi/size
            t=(1.69-.60*math.sin(a)*forward)*i/rings
            d=np.array([math.cos(a)*math.sin(t),math.sin(a)*math.sin(t),math.cos(t)])
            hit,_,_,length=tree.ray_cast(center,d)
            r=1/np.linalg.norm(d/(span*(.46,.47,.40)))
            dist=np.clip(length,.68*r,1.08*r) if hit is not None else r
            vertices.append(center+d*(dist+pad))
            if i:
                here=1+(i-1)*size+j
                nxt=1+(i-1)*size+(j+1)%size
                faces.append((0,here,nxt) if i==1 else (here-size,here,nxt,nxt-size))
    m=bpy.data.meshes.new('PD | Scalp')
    m.from_pydata(vertices,[],faces)
    m.update()
    base=bpy.data.objects.new(hair.name+' | Foundation',m)
    bpy.context.scene.collection.objects.link(base)
    for f in m.polygons:f.use_smooth=True
    uv=m.uv_layers.new(name='Root flow')
    for f in m.polygons:
        j=f.index%size
        for l in f.loop_indices:
            k=m.loops[l].vertex_index-1
            u=(j+.5) if k<0 else j+int(k%size!=j)
            uv.data[l].uv=(u/size,1-(k//size+1)/rings)
    rgb=spec.get('root_color')
    if rgb is None:
        part=vision.Part(hair)
        ids=np.arange(0,len(part.f),max(1,len(part.f)//1800))
        c=part.color(ids,np.full((len(ids),3),1/3),{})
        rgb=(np.median(c,0)**2.2*.61).tolist()
    m.materials.append(material('PD | Root shade',rgb))
    if rig:
        b=motion.mapped(rig,spec).get('head')
        if not b:raise ValueError('Map the head bone for the scalp')
        base.vertex_groups.new(name=b.name).add(list(range(len(vertices))),1,'REPLACE')
        base.modifiers.new('PD | Follow head','ARMATURE').object=rig
        base.parent=rig
        base.matrix_parent_inverse=rig.matrix_world.inverted()
    bpy.context.view_layer.update()
    return base


def separate(obj,other,limit):
    """Keep the outer layer on the original side of a nearby inner surface."""
    m=np.array(obj.matrix_world)
    v=world(obj)
    f=forms.faces(obj)
    surface=forms.tree(world(other),forms.faces(other))
    hits=surface.overlap(forms.tree(v,f))
    if not hits:return [0,0]
    d=np.zeros_like(v)
    for i in np.unique(f[[j for _,j in hits]]):
        point,n,_,dist=surface.find_nearest(v[i])
        if point is None:continue
        n=np.array(n)
        gap=(v[i]-point)@n
        d[i]=n*np.clip(.18*limit-gap,0,limit)
    d=.65*d+.35*np.stack([forms.smooth(q,f,2) for q in d.T],1)
    d=forms.safe(v,f,d)
    for s in (1,.5):
        count=len(surface.overlap(forms.tree(v+s*d,f)))
        if count<len(hits):
            obj.data.vertices.foreach_set('co',(forms.coords(obj)+s*d@np.linalg.inv(m[:3,:3]).T).astype('f').ravel())
            obj.data.update()
            return [len(hits),count]
    return [len(hits),len(hits)]


def run(parts,rig,spec):
    lookup={o.name:o for o in parts}
    hair=lookup[spec['object']]
    if hair.data.shape_keys or any(m.type not in ('ARMATURE','SUBSURF') for m in hair.modifiers):
        raise ValueError('Use an unkeyed hair cage with armature or subdivision only')
    if len(hair.data.loop_triangles)>350000:
        raise ValueError('Use one hair layer below 350k triangles')
    before=len(hair.data.loop_triangles)
    v=world(hair)
    frame=v.min(0),v.max(0)
    start=outline([hair],frame)
    original=hair.data
    minimum=number(spec,'min_iou',.984,.90,1)
    spent=0
    cap=None
    reductions=[]
    if spec.get('scalp'):
        cap=foundation(lookup[spec['scalp']],hair,rig,spec)
        spent=len(cap.data.loop_triangles)
    fraction=number(spec,'reduction',.4,0,.6)
    avoid=[lookup[n] for n in spec.get('avoid',[])]
    if hair in avoid:raise ValueError('Select another layer as the hair guide')
    clearance=number(spec,'separation_mm',2,.01,8)/1000/bpy.context.scene.unit_settings.scale_length
    accepted=False
    for delta in dict.fromkeys([fraction,max(0,fraction-.08),max(0,fraction-.16),0]):
        hair.data=original.copy()
        if delta:reduce(hair,max(.32,1-delta-spent/before))
        fixed={o.name:separate(hair,o,clearance) for o in avoid}
        scores=silhouette(start,outline([hair]+([cap] if cap else []),frame))
        after=len(hair.data.loop_triangles)+spent
        reductions.append([after,round(min(scores),5)])
        if min(scores)>=minimum and (not delta or after<before):
            accepted=True
            break
        old=hair.data
        hair.data=original
        bpy.data.meshes.remove(old)
    if not accepted:
        if cap:bpy.data.objects.remove(cap,do_unlink=True)
        cap=None
        after=before
        scores=[1.]*3
        fixed={}
    shaded=0
    for o in [hair]+([cap] if cap else []):
        if o.data.users>1:o.data=o.data.copy()
        for i,mat in enumerate(list(o.data.materials)):
            if not mat:continue
            o.data.materials[i]=mat.copy()
            shaded+=int(shade(o.data.materials[i],number(spec,'grain',.14,0,.4) if o.data.uv_layers.active else 0))
    if cap:parts.append(cap)
    return dict(triangles=[before,after],iou=scores,attempts=reductions,materials=shaded,
                foundation=cap.name if cap else None,contacts=fixed,accepted=accepted)
