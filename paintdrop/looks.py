"""Non-destructive look variants for painted characters. No image resampling."""
import bpy
import numpy as np
from . import clothing as cf, forms


def num(spec,key,default,lo,hi):
    v=float(spec.get(key,default))
    if not lo<=v<=hi:
        raise ValueError(f"{key} must be in {lo}–{hi}")
    return v


def iris(mat,spec):
    images=[n for n in mat.node_tree.nodes if n.type=='TEX_IMAGE' and n.image]
    if len(images)!=1 or images[0].inputs['Vector'].is_linked:
        raise ValueError("Start with a dedicated eye material with one unmodified UV image")
    tex=images[0]
    scale=num(spec,'iris',1.,.70,1.30)
    pupil=num(spec,'pupil',1.,.6,1.45)
    radius=num(spec,'radius_uv',.19,.01,.39)
    center=spec.get('center_uv',[.5,.5])
    if len(center)!=2 or any(not radius*1.45<c<1-radius*1.45 for c in center):
        raise ValueError("Keep the entire iris inside its eye map")
    tree=mat.node_tree
    wire=tree.links.new
    def node(name,x,y):
        n=tree.nodes.new(name)
        n.location=(tex.location.x+x,tex.location.y+y)
        return n
    vec=node("ShaderNodeTexCoord",-1550,0).outputs['UV']
    sub=node("ShaderNodeVectorMath",-1320,0)
    sub.operation='SUBTRACT'
    wire(vec,sub.inputs[0])
    sub.inputs[1].default_value=(*center,0)
    length=node('ShaderNodeVectorMath',-1120,-170)
    length.operation='LENGTH'
    wire(sub.outputs[0],length.inputs[0])
    def factor(x,inner,outer,high,low,label):
        curve=node("ShaderNodeMapRange",x,-260)
        curve.label=label
        curve.clamp=True
        curve.interpolation_type='SMOOTHSTEP'
        wire(length.outputs['Value'],curve.inputs[0])
        for i,v in enumerate((inner,outer,high,low),1):
            curve.inputs[i].default_value=v
        return curve.outputs[0]
    # Warp only pigment. Keep globe, gaze, UVs, lid corners and expression keys.
    outer=factor(-910,radius*scale*.99,radius*1.45,1/scale,1.,'Iris scale')
    inner=factor(-700,radius*scale*.27,radius*scale*.9,1/pupil,1.,'Pupil scale')
    mul=node('ShaderNodeMath',-480,-250)
    mul.operation='MULTIPLY'
    wire(outer,mul.inputs[0])
    wire(inner,mul.inputs[1])
    zoom=node('ShaderNodeVectorMath',-385,60)
    zoom.operation='SCALE'
    wire(sub.outputs[0],zoom.inputs[0])
    wire(mul.outputs[0],zoom.inputs['Scale'])
    add=node('ShaderNodeVectorMath',-180,60)
    add.operation='ADD'
    add.inputs[1].default_value=(*center,0)
    wire(zoom.outputs[0],add.inputs[0])
    wire(add.outputs[0],tex.inputs['Vector'])


def strands(mat,shader,spec):
    tree=mat.node_tree
    def node(name,x,y):
        n=tree.nodes.new(name)
        n.location=(shader.location.x+x,shader.location.y+y)
        return n
    wire=tree.links.new
    uv=node('ShaderNodeTexCoord',-1300,-780)
    scale=node('ShaderNodeVectorMath',-1060,-780)
    scale.operation='MULTIPLY'
    scale.inputs[1].default_value=(num(spec,'strokes',65,4,256),3.,1.)
    wire(uv.outputs['UV'],scale.inputs[0])
    noise=node('ShaderNodeTexNoise',-850,-780)
    noise.inputs['Scale'].default_value=1.
    noise.inputs['Detail'].default_value=2.
    wire(scale.outputs[0],noise.inputs[0])
    # Break up specular streaks while retaining the original maps.
    for i,(name,op,color,amount) in enumerate([('Base Color','SOFT_LIGHT',True,.20),('Roughness','MIX',False,.24)]):
        mix=node('ShaderNodeMixRGB',-430,-505-i*230)
        mix.blend_type=op
        mix.inputs[0].default_value=amount
        port=shader.inputs[name]
        if port.is_linked:
            wire(port.links[0].from_socket,mix.inputs[1])
        else:
            mix.inputs[1].default_value=port.default_value if color else (port.default_value,)*3+(1.,)
        wire(noise.outputs['Fac'],mix.inputs[2])
        wire(mix.outputs[0],port)
    bump=node('ShaderNodeBump',-195,-965)
    bump.inputs['Distance'].default_value=.00012
    bump.inputs['Strength'].default_value=num(spec,'relief',.18,0,.7)
    wire(noise.outputs['Fac'],bump.inputs['Height'])
    if shader.inputs['Normal'].is_linked:
        wire(shader.inputs['Normal'].links[0].from_socket,bump.inputs['Normal'])
    wire(bump.outputs[0],shader.inputs['Normal'])
    if 'Anisotropic IOR Level' in shader.inputs:
        shader.inputs['Anisotropic IOR Level'].default_value=.4


def blush(obj,mat,shader,cfg):
    spec=cfg['design']
    if 'center' not in cfg:
        raise ValueError('Place a brush at one cheek for mirrored color')
    v=forms.coords(obj)
    w=forms.bounds(obj,v,dict(cfg,symmetry=True))
    color=np.asarray(spec.get('color',[1.,.4,.32]),float)
    if color.shape!=(3,) or not np.isfinite(color).all() or np.min(color)<0 or np.max(color)>1:
        raise ValueError("Use a linear RGB tint")
    tint=np.ones((len(w),4),'f')
    tint[:,:3]+=w[:,None]*num(spec,'tint',.32,0,1)*(color-1)
    tree=mat.node_tree
    vertex=tree.nodes.new('ShaderNodeVertexColor')
    mix=tree.nodes.new('ShaderNodeMixRGB')
    mix.blend_type='MULTIPLY'
    mix.inputs[0].default_value=1.
    port=shader.inputs['Base Color']
    if port.is_linked:
        tree.links.new(port.links[0].from_socket,mix.inputs[1])
    else:
        mix.inputs[1].default_value=port.default_value
    tree.links.new(vertex.outputs[0],mix.inputs[2])
    tree.links.new(mix.outputs[0],port)
    attr=obj.data.color_attributes.new(name="PD | Cheeks",domain='POINT',type='FLOAT_COLOR')
    vertex.layer_name=attr.name
    attr.data.foreach_set('color',tint.ravel())


def apply(obj,cfg):
    spec=cfg['design']
    mode=spec.get('mode','iris')
    parts=[obj]+[cf._mesh(n) for n in cfg.get('parts',[])]
    if len(set(parts))!=len(parts) or len(parts)>(2 if mode=='iris' else 1):
        raise ValueError('Choose a single material or a pair of eyes')
    slot=int(cfg.get('slot',0))
    staged=[]
    try:
        for p in parts:
            if not cf.single_source(p) or not p.data.uv_layers or p.material_slots[slot].link!='DATA':
                raise ValueError('Use a single editable source mesh with UVs and a mesh material')
            old=p.data.materials[slot]
            if not old or not old.node_tree or old.get('pd_refinement'):
                raise ValueError('Choose an original node material')
            mat=old.copy()
            staged.append((p,old,mat))
            mat.name='PD | '+mode+' | '+p.name
            mat['pd_refinement']=mode
            shader=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
            if mode=='iris':
                iris(mat,{**spec,**spec.get('per_eye',{}).get(p.name,{})})
                if 'brightness' in spec:
                    shader.inputs['Emission Strength'].default_value=num(spec,'brightness',.2,0,3)
                if 'roughness' in spec:
                    shader.inputs['Roughness'].default_value=num(spec,'roughness',.36,.1,1.)
            elif mode=='strands':
                strands(mat,shader,spec)
            elif mode=='cheeks':
                blush(p,mat,shader,cfg)
            else:
                raise ValueError('Choose iris, strands or cheeks')
        for p,old,mat in staged:
            p.data.materials[slot]=mat
        bpy.context.view_layer.update()
    except Exception:
        for p,old,mat in staged:
            p.data.materials[slot]=old
            bpy.data.materials.remove(mat)
        raise
    return dict(state='painted',materials=[m.name for p,old,m in staged])
