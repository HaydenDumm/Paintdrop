"""Reference materials for the isolated character studio.

Fit *changes* to the artist's pigment across visible surfaces, rather than
stamping a lit camera image on the mesh. Estimate broad illumination as a
nuisance term. Keep authored normal, emission and roughness networks intact.
"""
import os
import re
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from . import forms, projection, vision, clothing
from .tailor import number


# Profile, roughness, edge lift, anisotropy. Keep specular response in the BSDF.
KINDS = {
    'metal':  (r'iron|steel|brass|gold|silver|metal|buckles?|bracers?|ammo|armou?r', .30, .054, .12),
    'denim':  (r'denim|jeans?|trousers?', .71, .027, 0.),
    'leather':(r'leather|pouch|boots?|belts?|gloves?|straps?|holster', .49, .035, 0.),
    'fur':    (r'fur|pelt|tail|hide', .69, .011, .24),
    'hair':   (r'hair|mane|fringe|braids?|locks?', .43, .011, .52),
    'skin':   (r'skin|body|arms?|legs?|hands?|feet|neck|face|head|ears?', .53, .004, 0.),
    'satin':  (r'satin|silk', .38, .022, .28),
    'knit':   (r'knit|wool|sweater', .83, .020, 0.),
    'fabric': (r'fabric|shirt|canvas|cloth|coat|jacket|scarf|linen|cotton|vest|dress|cape|skirt', .77, .022, .06)
}
TEXTILES = {'fabric','satin','knit','denim'}


def kind(labels, specified=None):
    if specified:
        if specified == 'canvas':
            return 'fabric'
        if not isinstance(specified,str) or specified not in KINDS:
            raise ValueError('Unknown surface kind '+str(specified))
        return specified
    for name in labels:
        word = re.sub(r'([a-z])([A-Z])', r'\1 \2', name).replace('_',' ')
        if re.search(r'\b(eye(ball|lid)?s?|iris|lips?|brows?|lashes|tattoo|decal|cards?)\b',word,re.I):
            return None
        for key,(pattern,*_) in KINDS.items():
            if re.search(r'\b(?:'+pattern+r')\b',word,re.I):
                return key
    return None


def style(path,root):
    """Read the same declarative profile as Paintdrop's standalone texture job."""
    import direction
    if isinstance(path,dict):
        return direction.document(path) if 'schema' in path else direction.profile(path)
    saved = {k:os.environ.get(k) for k in ('DOTSCULPT_STYLE_SKILL','DOTSCULPT_STYLE_PROFILE')}
    try:
        if path:
            os.environ['DOTSCULPT_STYLE_SKILL'] = str(path)
            os.environ.pop('DOTSCULPT_STYLE_PROFILE',None)
        _,_,profile = direction.style(root)
        if profile is None and (path or any(saved.values())):
            raise ValueError('Supply a compiled style JSON or a single dotsculpt block')
        return profile or {}
    finally:
        for k,v in saved.items():
            if v is None:
                os.environ.pop(k,None)
            else:
                os.environ[k] = v


def trace(camera,parts):
    """Capture winning face and barycentrics once, including unpainted occluders."""
    shape = camera.h,camera.w
    depth = np.full(shape,-np.inf)
    owner = np.full(shape,-1,'i')
    face = np.zeros(shape,'i')
    weights = np.zeros((*shape,3),'f')
    for i,p in enumerate(parts):
        xy = camera.project(p.v)
        for start in range(0,len(p.f),50000):
            f = p.f[start:start+50000]
            for tri,x,y,bary in projection._samples(xy[f],shape[1],0,shape[0]):
                z = (p.v[f[tri],camera.depth]*bary).sum(1)*camera.near
                np.maximum.at(depth,(y,x),z)
                visible = z>=depth[y,x]
                dest = y[visible],x[visible]
                owner[dest] = i
                face[dest] = tri[visible]+start
                weights[dest] = bary[visible]
    mask = owner>=0
    overlap = np.count_nonzero(mask&camera.mask&camera.visible)
    union = np.count_nonzero((mask|camera.mask)&camera.visible)
    return camera,owner,face,weights,overlap/max(1,union)


def observations(p,index,slot,views):
    result = []
    for camera,owner,tri,bary,score in views:
        if score<.45:
            continue
        inside = (owner==index)&camera.mask&camera.visible
        if not inside.any():
            continue
        inside[inside] = p.slots[tri[inside]]==slot
        valid = inside & (projection._box_sum(inside.astype('f'),1)>=8)
        if valid.sum()<12:
            continue
        f,b = tri[valid],bary[valid]
        uv = (np.einsum('nij,ni->nj',p.uv[f],b) if p.uv is not None
              else np.zeros((len(f),2),'f'))
        result.append((camera, f,b,uv,camera.target[valid]))
    return result


def source(mat):
    """Only a flat tint or untransformed UV paint, plus the known 0.1.7 balance."""
    if mat is None or not mat.node_tree:
        return None
    shader = next((n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED' and n.outputs[0].is_linked),None)
    if not shader:
        return None
    socket = shader.inputs['Base Color']
    if not socket.is_linked:
        return shader,None,None,np.ones(3,'f')
    link = socket.links[0]
    balance = None
    gain = np.ones(3,'f')
    if link.from_node.type=='MIX_RGB' and link.from_node.name=='PD | Sheet balance':
        balance = link.from_node
        if (balance.blend_type!='MULTIPLY' or not balance.inputs[1].is_linked or
                balance.inputs[2].is_linked or balance.inputs[0].is_linked or balance.inputs[0].default_value!=1):
            return None
        gain = np.array(balance.inputs[2].default_value[:3],'f')
        link = balance.inputs[1].links[0]
    node = link.from_node
    if (node.type!='TEX_IMAGE' or not node.image or node.inputs['Vector'].is_linked or
            link.from_socket.name!='Color' or node.projection!='FLAT' or
            node.image.source not in ('FILE','GENERATED') or node.image.is_float or
            node.image.colorspace_settings.name!='sRGB' or not 4<=np.prod(node.image.size)<=4096**2):
        return None
    return shader,node,balance,gain


def pixels(src,size):
    """Byte image pixels are encoded sRGB. Only the shader multiplier is linear."""
    import brush
    shader,node,_,gain = src
    w,h = node.image.size if node else (size,size)
    result = np.empty((h,w,4),'f')
    if node:
        node.image.pixels.foreach_get(result.ravel())
        if not np.allclose(gain,1.):
            lut = vision.srgb(brush.linear(np.arange(256,dtype='f')[:,None]/255)*gain)
            for k in range(3):
                result[:,:,k] = lut[np.rint(result[:,:,k]*255).astype('u1'),k]
    else:
        result[:] = (*vision.srgb(np.asarray(shader.inputs['Base Color'].default_value[:3])),1.)
    return result


def sample(image,uv):
    h,w = image.shape[:2]
    x,y = np.minimum(np.maximum(uv*(w,h),0),(w-1,h-1)).astype(int).T
    return image[y,x]


def taps(uv,w,h):
    """The same four native texels and weights as the review camera."""
    x,y = (uv*(w,h)-.5).T
    u,v = np.floor(x).astype('i'),np.floor(y).astype('i')
    dx,dy = (x-u).astype('f'),(y-v).astype('f')
    xx = np.stack([u,u+1,u,u+1],axis=1)%w
    yy = np.stack([v,v,v+1,v+1],axis=1)%h
    weights = np.stack([(1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy],axis=1)
    return xx,yy,weights


def mix_rgb(texels,weights):
    return vision.srgb(np.einsum('ijk,ij->ik',vision.linear(texels),weights))


def fit(p,obs,rgb,normals,options,kind,vertex=None):
    """Robust per-view shading regression and consensus on the mesh graph.

    Only remove the directional component of log luminance residual. Keep the
    material's median tone. Limit highlights and reject extreme hue outliers
    caused by imperfect alignment, especially near the silhouette.
    """
    uv,targets,ids,weights,deltas,groups = [],[],[],[],[],[]
    for cam,tri,bary,coords,ref in obs:
        face = p.f[tri]
        if vertex is None:
            x,y,t = taps(coords,rgb.shape[1],rgb.shape[0])
            src = mix_rgb(rgb[y,x,:3],t)
            alpha = np.einsum('ij,ij->i',rgb[y,x,3],t)
        else:
            old = np.einsum('ijk,ij->ik',rgb[vertex[tri]],bary)
            src,alpha = vision.srgb(old[:,:3]),old[:,3]
        n = projection._unit(np.einsum('ij,ijk->ik',bary,normals[face]))
        angle = np.abs(n[:,cam.depth])
        w = (.08+.92*angle**2)*np.clip(alpha,0,1)
        err = ref-src
        prior = np.median(err,axis=0).clip(-.17,.17)
        residual = np.linalg.norm(err-prior,axis=1)
        w *= 1/(1+(residual/.23)**3)
        y0 = .045+src@projection._LUMA
        yr = .045+ref@projection._LUMA
        textured = np.ptp(np.percentile(y0,[5,95]))>.035
        if textured and options['protect']:
            # A belt, cuff or glint in the painting can land on a different
            # substrate in the model. Estimate the common pigment shift first.
            # Reject both warm/cool outliers and strong luminance transitions
            # before diffusion, including where every nearby pixel disagrees.
            light = err@projection._LUMA
            chroma = err-light[:,None]
            offset = np.median(chroma,0).clip(-.035,.035)
            wrong = abs(chroma-offset).max(1)
            contrast = abs(light-np.median(light).clip(-.13,.13))
            gate = forms.ramp(.065,.025,wrong)*forms.ramp(.19,.075,contrast)
            w *= gate
        lighting = np.log(yr/y0)
        centered = n-np.average(n,axis=0,weights=w+1.e-8)
        gram = (centered.T*w)@centered + np.eye(3)*(.02*w.sum()+1.e-6)
        coeff = np.linalg.solve(gram,(centered.T*w)@lighting.clip(-.7,.7))
        shade = (centered@coeff).clip(-.28,.28)*options['delight']
        change = (ref+.045)*np.exp(-shade[:,None])-.045-src
        if textured and options['protect']:
            # Preserve local trim and the original texture's color family.
            # Keep an object-wide correction, with only small local deviations.
            level = (change@projection._LUMA).clip(-.125,.125)
            tint = np.clip(change-level[:,None]-offset,-.012,.012)
            change = level[:,None]+offset+tint
        # Avoid copying makeup, complexion or deep printed shadows into
        # neighbouring surfaces. Keep the original high-frequency paint.
        bound = .090 if kind=='skin' else .205
        deltas.append(change.clip(-bound,bound))
        uv.append(coords)
        targets.append(ref)
        ids.append(face)
        weights.append(bary*w[:,None])
        groups.append(np.full(len(tri),cam.name))
    ids = np.concatenate(ids).ravel()
    weights = np.concatenate(weights).ravel()
    delta = np.concatenate(deltas)
    field = np.empty((len(p.v),4),'f')
    field[:,3] = np.bincount(ids,weights,minlength=len(field))
    for i in range(3):
        field[:,i] = np.bincount(ids,np.repeat(delta[:,i],3)*weights,minlength=len(field))
    return (field,np.concatenate(uv),np.concatenate(targets),np.concatenate(groups),
            delta,weights.reshape(-1,3).sum(1))


def pigment_transfer(tex,mask,uv,delta,weights,settings,kind):
    """Recover smaller motifs that the coarse vertex field cannot describe.

    Gather only the *difference* from the graph estimate. Visibility weights
    suppress outliers and conflicting projections from mirrored UV islands.
    The taper at chart edges keeps their continuous mesh estimate in force.
    """
    amount = settings['transfer']*settings['strength']*(.35 if kind=='skin' else 1.)
    if not amount:
        return
    h,w = mask.shape
    x,y = np.minimum(np.maximum(uv*(w,h),0),(w-1,h-1)).astype(int).T
    idx = x+y*w
    residual = delta-sample(tex[:,:,:3],uv)/settings['strength']
    radius = max(1,round(max(w,h)/320))
    def blur(v):
        a = np.bincount(idx,v,minlength=w*h).reshape(h,w)
        return projection._box_sum(projection._box_sum(a,radius),radius)/(2*radius+1)**2
    confidence = blur(weights)
    variation = blur(weights*(residual**2).mean(1))
    denom = confidence+.08
    taper = np.clip((projection._box_sum(mask.astype('f'),1)-5)*.25,0,1)
    factor = amount*taper/(1+variation/denom/.018)
    for k in range(3):
        tex[:,:,k] += np.clip(blur(weights*residual[:,k])/denom,-.13,.13)*factor


def geometry(p,allowed,normals,mean,kind,preset,detail):
    """Surface turn and edge wear in object space, continuous across UV seams."""
    import brush
    scale = bpy.context.scene.unit_settings.scale_length
    v = p.v*scale
    smooth = v.copy()
    for _ in range(4):
        smooth += .64*(mean(smooth)-smooth)
    turn = np.tanh(((v-smooth)*normals).sum(1)/.0022)
    # Count actual mesh boundaries, not UV splits or material partitions.
    hem = np.zeros(len(v),'f')
    if kind in TEXTILES|{'leather'}:
        if 'PD hem' in p.obj.vertex_groups:
            hem = forms.weights(p.obj,'PD hem')
        else:
            a,b = p.f,p.f[:,[1,2,0]]
            keys,counts = np.unique((np.minimum(a,b).astype('int64')*len(v)+np.maximum(a,b)),return_counts=True)
            left,right = np.divmod(keys[counts==1],len(v))
            hem[left] = hem[right] = 1.
    lip = np.clip(mean(hem[:,None])[:,0]*1.65-hem,0,1)
    marks = np.zeros(len(v),'f')
    marks[allowed] = brush.strokes(v[allowed],wide=.001*preset['width_mm'],long=.001*preset['length_mm'],
                                    seed=preset['seed'],mode=preset['mode'])
    surface = detail*preset['strength']
    step = preset['steps']
    if step and kind!='skin':
        turn = .7*turn+.3*np.round(turn*step)/step
    lift = KINDS[kind][2]
    color = (turn*lift*preset['folds']+marks*preset['stroke']*min(.014,lift)+.024*lip-.022*hem)*surface
    return color,turn,hem,lip,marks


def ambient(p,allowed,normals,turn):
    """Bake short-range self-occlusion. Limit ray count on dense reconstructions."""
    idx = np.flatnonzero(allowed)
    if len(idx)>50000:
        return np.clip(1.+.26*np.minimum(0,turn),.6,1.),'cavity'
    limit = max(float(np.linalg.norm(np.ptp(p.v,axis=0)))*.035,1e-6)
    tree = BVHTree.FromPolygons(p.v.tolist(),p.f.tolist(),all_triangles=True)
    n = normals[idx]
    axis = np.where((abs(n[:,2])>.95)[:,None],[0,1,0],[0,0,1])
    tangent = projection._unit(np.cross(n,axis))
    other = np.cross(n,tangent)
    origin = (p.v[idx]+n*limit*.002).tolist()
    rays = min(10,max(3,120000//len(idx)))
    value = np.ones(len(p.v),'f')
    for j in range(rays):
        phi = 2.39996323*j
        r = np.sqrt((j+.5)/rays)
        d = n*np.sqrt(1.-r*r)+r*(np.cos(phi)*tangent+np.sin(phi)*other)
        hit = (tree.ray_cast(o,t,limit)[3] for o,t in zip(origin,d.tolist()))
        value[idx] -= np.fromiter((0. if x is None else 1.-x/limit for x in hit),'f',len(idx))/rays
    return value.clip(0,1),'hemisphere'

def atlas(p,tri,values,shape):
    """Average stacked charts deterministically. Only interpolate the low band."""
    h,w = shape
    sums = np.zeros((h,w,values.shape[1]+1),'f')
    for i,x,y,b in projection._samples(p.uv[tri]*(w,h)-.5,w,0,h):
        px = np.einsum('ij,ijk->ik',b,values[p.f[tri[i]]])
        if len(i)*32>=h*w:
            flat = y*w+x
            for k in range(px.shape[1]):
                sums[:,:,k] += np.bincount(flat,px[:,k],minlength=h*w).reshape(h,w)
            sums[:,:,-1] += np.bincount(flat,minlength=h*w).reshape(h,w)
        else:
            np.add.at(sums[:,:,:-1],(y,x),px)
            np.add.at(sums[:,:,-1],(y,x),1)
    mask = sums[:,:,-1]>0
    arr = sums[:,:,:-1]/np.maximum(1,sums[:,:,-1:])
    # Extrude three gutter texels for magnification without dark borders.
    for channel in range(0,arr.shape[2],3):
        projection._bleed(arr[:,:,channel:channel+3],mask,np.ones_like(mask),mask)
    return arr,mask


def resample(image,x,y,w,h):
    # Bilinear at the native color-map texel centers, including non-square maps.
    x = np.clip((x+.5)*(image.shape[1]/w)-.5,0,image.shape[1]-1)
    y = np.clip((y+.5)*(image.shape[0]/h)-.5,0,image.shape[0]-1)
    a,b = x.astype('i'),y.astype('i')
    c,d = np.minimum(a+1,image.shape[1]-1),np.minimum(b+1,image.shape[0]-1)
    u,v = (x-a).astype('f')[...,None],(y-b).astype('f')[...,None]
    if x.ndim==2 and x.shape[0]==1 and y.shape[1]==1:
        # Separable interpolation on full strips. Keep the inner rows small
        # until the final horizontal pass across the original color map.
        rows = (1-v)*image[b[:,0]]+v*image[d[:,0]]
        return (1-u)*np.take(rows,a[0],axis=1)+u*np.take(rows,c[0],axis=1)
    return ((1-v)*((1-u)*image[b,a]+u*image[b,c])+
            v*((1-u)*image[d,a]+u*image[d,c]))


def measure(rgb,uv,targets,groups,field):
    """Guard each observed view. The metric is sRGB, separate from shader lighting."""
    h,w = rgb.shape[:2]
    x,y,t = taps(uv,w,h)
    before = rgb[y,x,:3]
    delta = resample(field,x,y,w,h)
    per_view = {name:groups==name for name in np.unique(groups)}
    def scores(a):
        d = abs(mix_rgb(a,t)-targets)*255
        return np.array([d.mean()]+[d[g].mean() for g in per_view.values()])
    initial = best = scores(before)
    amount = 0.
    for gain in (1.,.68,.36,.15):
        new = np.rint(np.clip(before+gain*delta,0,1)*255)/255
        current = scores(new)
        if current[0]+.015<best[0] and np.all(current[1:]<=initial[1:]):
            amount,best = gain,current
    return amount,initial,best,list(per_view)


def tint(rgb,field,amount):
    """Preserve native size, source alpha and fine texture without a second 4K atlas."""
    h,w = rgb.shape[:2]
    for y in range(0,h,128):
        tile = rgb[y:y+128,:,:3]
        yy,xx = np.ogrid[y:y+len(tile),:w]
        delta = resample(field,xx,yy,w,h)
        np.clip(tile+delta*amount,0,1,out=tile)


def packed(name,rgba,color=False,alpha=False):
    h,w = rgba.shape[:2]
    img = bpy.data.images.new(name,w,h,alpha=alpha)
    img.colorspace_settings.name = 'sRGB' if color else 'Non-Color'
    img.pixels.foreach_set(np.ascontiguousarray(rgba,'f').ravel())
    img.update()
    img.pack()
    if not img.packed_file:
        raise RuntimeError('Cannot pack '+name)
    img.filepath_raw = '//Paintdrop/'+bpy.path.clean_name(img.name)+'.png'
    return img


def install(mat,rgb,tex,mask,kind,settings,profile,paint):
    """Retain authored inputs. AO is available to the exporter without baking shadows twice."""
    new = mat.copy()
    new.name = 'PD | '+kind+' | '+mat.name[:40]
    shader,node,balance,_ = source(new)
    tree = new.node_tree
    link = tree.links.new
    def add(idname,x,y):
        n = tree.nodes.new(idname)
        n.location = (shader.location.x+x,shader.location.y+y)
        return n
    if paint:
        # Keep the original image node for any alpha, emission or mask users.
        active = add('ShaderNodeTexImage',-620,250)
        active.image = packed(new.name+' paint',rgb,True,node is not None and node.image.depth in (32,64,128))
        if node:
            active.interpolation = node.interpolation
            active.extension = node.extension
        link(active.outputs['Color'],shader.inputs['Base Color'])
        if balance and not balance.outputs[0].is_linked:
            tree.nodes.remove(balance)
        if node and all(not s.is_linked for s in node.outputs):
            tree.nodes.remove(node)
        node = active
    result = []
    if settings['maps']:
        _,rough,_,anisotropy = KINDS[kind]
        if kind!='metal' and shader.inputs['Roughness'].default_value!=.5:
            # Respect an artist's finish. A large roughness drop can transform
            # a broad painted sleeve highlight into a hard specular stripe.
            rough = .79*shader.inputs['Roughness'].default_value+.21*rough
        detail = settings['detail']
        turn,hem,lip,marks,ao = tex[:,:,3:].transpose(2,0,1)
        # Occlusion, roughness, metallic. Avoid hard UV chart borders in normals.
        values = np.ones((*mask.shape,4),'f')
        values[:,:,0] = np.where(mask,ao,1.)
        values[:,:,1] = np.clip(rough+detail*(.043*marks-.032*turn-.032*hem+.015*lip),.09,.94)
        values[:,:,2] = .88 if kind=='metal' else 0.
        orm = next((n for n in tree.nodes if n.type=='TEX_IMAGE' and n.get('pd_map')=='orm'),None)
        if orm is None:
            orm = add('ShaderNodeTexImage',-910,-510)
        orm.label = 'R  Occlusion     G  Roughness     B  Metal'
        orm.image = packed(new.name+' ORM',values)
        orm['pd_map'] = 'orm'
        split = next((a.to_node for a in orm.outputs['Color'].links if a.to_node.type=='SEPARATE_COLOR'),None)
        if split is None:
            split = add('ShaderNodeSeparateColor',-520,-520)
            link(orm.outputs['Color'],split.inputs[0])
        result.append('ao')
        for socket,channel in [('Roughness',1),('Metallic',2)]:
            port = shader.inputs[socket]
            if not port.is_linked and (channel==1 or kind=='metal'):
                link(split.outputs[channel],port)
            if port.is_linked and port.links[0].from_node==split:
                result.append(socket.lower())
        # Use Blender's named exporter socket when available or create it once.
        name = 'glTF Material Output'
        if not any(n.type=='GROUP' and n.node_tree and n.node_tree.name==name for n in tree.nodes):
            group = bpy.data.node_groups.get(name)
            if not group:
                group = bpy.data.node_groups.new(name,'ShaderNodeTree')
                group.interface.new_socket(name='Occlusion',in_out='INPUT',socket_type='NodeSocketFloat')
                group.nodes.new('NodeGroupInput')
            if group.bl_idname=='ShaderNodeTree' and any(x.name=='Occlusion' for x in group.interface.items_tree):
                output = add('ShaderNodeGroup',-220,-690)
                output.node_tree = group
                if output.inputs.get('Occlusion'):
                    link(split.outputs[0],output.inputs['Occlusion'])
        for key,value in [('Anisotropic IOR Level',anisotropy),('Anisotropic',anisotropy),
                          ('Sheen Weight',.12 if kind in {'fur','hair'} else .035 if kind in TEXTILES else .012)]:
            socket = shader.inputs.get(key)
            if socket and not socket.is_linked:
                socket.default_value = max(socket.default_value,value)
        if not shader.inputs['Normal'].is_linked and detail>0:
            normal = add('ShaderNodeNormalMap',-380,-1060)
            image = add('ShaderNodeTexImage',-820,-1040)
            h,w = rgb.shape[:2]
            out = np.ones((h,w,4),'f')
            depth = min(2.,profile.get('relief_mm',.5)/.5)
            height = .12*hem+.058*lip+.030*marks+.056*turn
            dy,dx = np.gradient(height)
            grad = np.dstack([dx,dy]).astype('f')
            grain = .018 if kind in TEXTILES else .007 if kind in {'hair','fur'} else 0.
            for start in range(0,h,128):
                tile = out[start:start+128]
                yy,xx = np.ogrid[start:start+len(tile),:w]
                d = resample(grad,xx,yy,w,h)
                if grain:
                    weave = np.sin(xx*1.34+yy*.83)*np.cos(xx*.49-yy*1.19)
                    d[:,:,0] += grain*weave
                    d[:,:,1] -= grain*weave*.68
                tile[:,:,:2] = (.5-d*detail*depth).clip(.22,.78)
                tile[:,:,2] = .5+.5*np.sqrt(np.clip(1-((tile[:,:,:2]*2-1)**2).sum(2),0,1))
            image.image = packed(new.name+' normal',out)
            link(image.outputs[0],normal.inputs['Color'])
            link(normal.outputs[0],shader.inputs['Normal'])
            result.append('normal')
    if node:
        tree.nodes.active = node
    return new,result


def process(p,slot,selected,obs,rgb,normals,kind,preset,profile,settings):
    import kit
    field,uv,targets,groups,delta,weights = fit(p,obs,rgb,normals,settings,kind)
    allowed = np.zeros(len(field),bool)
    allowed[p.f[selected]] = True
    mean = kit.around(kit.edges(p.f[selected]),len(field))
    # Diffuse confidence and pigment together to avoid a dark silhouette fringe.
    for _ in range(3):
        field = .62*field+.38*mean(field)
    confidence = field[:,3:]
    floor = max(.012,np.median(confidence[confidence>0])*.08) if np.any(confidence) else 1.
    color = settings['strength']*field[:,:3]/(confidence+floor)
    variation,turn,hem,lip,marks = geometry(p,allowed,normals,mean,kind,preset,settings['detail'])
    color += variation[:,None]
    if settings['maps']:
        ao,method = ambient(p,allowed,normals,turn)
    else:
        ao,method = np.ones(len(field)),'off'
    dims = np.array(rgb.shape[:2])
    shape = np.maximum(8,np.rint(dims*min(1,settings['resolution']/dims.max())).astype(int))
    data = np.column_stack([color,turn,hem,lip,marks,ao]).astype('f')
    tex,mask = atlas(p,selected,data,tuple(shape))
    if not mask.any():
        return None
    pigment_transfer(tex,mask,uv,delta,weights,settings,kind)
    amount,old,new,names = measure(rgb,uv,targets,groups,tex[:,:,:3])
    if not amount and not settings['maps']:
        return None
    if amount:
        tint(rgb,tex[:,:,:3],amount)
    mat,maps = install(p.obj.material_slots[slot].material,rgb,tex,mask,kind,settings,profile,amount)
    p.obj.data.materials[slot] = mat
    return dict(kind=kind,samples=len(uv),mae_255=[round(float(q),3) for q in (old[0],new[0])],
                views={n:[round(float(a),3),round(float(b),3)] for n,a,b in zip(names,old[1:],new[1:])},
                gain=amount,maps=maps,occlusion=method,hem_vertices=int((hem[allowed]>.4).sum()))


def vertex_kinds(p,default,preset,options):
    """Read DotSculpt part labels when present. Never guess cloth from skin color."""
    regions = np.full(len(p.v),default,dtype='<U12')
    part = p.obj.data.attributes.get('part_id')
    if not part or part.domain!='POINT' or part.data_type!='INT':
        return regions
    ids = forms.field(part.data,'value',1,'i').ravel()
    groups = options.get('regions',{})
    for group in p.obj.vertex_groups:
        label = group.name
        if label in preset['quiet'] or label in ('eye','mouth','nose'):
            regions[ids==group.index] = 'protected'
        else:
            hint = kind([label],groups.get(label))
            if hint:
                regions[ids==group.index] = hint
    return regions


def process_vertex(p,slot,selected,obs,normals,default,preset,settings,options):
    """Relight a point- or corner-painted surface without requiring a UV unwrap."""
    import brush,kit
    layer,original,indices = p.vertex_colors[slot]
    field,_,targets,groups,_,_ = fit(p,obs,original,normals,settings,default,indices)
    allowed = np.zeros(len(p.v),bool)
    allowed[p.f[selected]] = True
    labels = vertex_kinds(p,default,preset,options)
    allowed &= labels!='protected'
    if not allowed.any():
        return None
    edges = kit.edges(p.f[selected])
    safe = edges[labels[edges[:,0]]==labels[edges[:,1]]]
    mean = kit.around(safe,len(p.v))
    for _ in range(2):
        field = .77*field+.23*mean(field)
    field[~allowed] = 0.
    color = settings['strength']*field[:,:3]/(field[:,3:]+.025)
    variation,turn,_,_,marks = geometry(p,allowed,normals,kit.around(edges,len(p.v)),
                                        default,preset,settings['detail'])
    color += variation[:,None]
    color[~allowed] = 0.
    color[labels=='skin'] = np.clip(color[labels=='skin'],-.07,.07)
    # Evaluate the actual interpolated, linear-light vertex colors in each view.
    # For corner paint, retain discontinuities between shared vertices.
    mesh = p.obj.data
    vertex = (np.arange(len(p.v)) if mesh.color_attributes[layer].domain=='POINT'
              else forms.field(mesh.loops,'vertex_index',1,'i').ravel())
    face = np.concatenate([x[1] for x in obs])
    bary = np.concatenate([x[2] for x in obs])
    masks = {str(name):groups==name for name in np.unique(groups)}
    def scores(candidate):
        view = np.einsum('ijk,ij->ik',candidate[indices[face],:3],bary)
        error = abs(vision.srgb(view)-targets)*255
        return np.array([error.mean()]+[error[g].mean() for g in masks.values()])
    old = best = scores(original)
    amount = 0.
    result = original.copy()
    changed = np.any(color[vertex]!=0,axis=1)
    for gain in (1.,.68,.36,.15):
        proposed = original.copy()
        adjusted = vision.srgb(original[changed,:3])+gain*color[vertex[changed]]
        proposed[changed,:3] = brush.linear(adjusted.clip(0,1))
        current = scores(proposed)
        if current[0]+.015<best[0] and np.all(current[1:]<=old[1:]):
            result,best,amount = proposed,current,gain
    if not amount and not settings['maps']:
        return None
    # Keep authored layers and any material users on other objects untouched.
    mat = mesh.materials[slot].copy()
    mat.name = 'PD | Vertex | '+mat.name[:40]
    tree = mat.node_tree
    bs = next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED' and n.outputs[0].is_linked)
    def connect(name,values,domain,y):
        node = next((n for n in tree.nodes if n.type=='VERTEX_COLOR' and n.get('pd_surface')==name),None)
        attr = mesh.color_attributes.get(node.layer_name) if node else None
        if not attr or attr.domain!=domain or attr.data_type!='FLOAT_COLOR':
            attr = mesh.color_attributes.new(name=name,type='FLOAT_COLOR',domain=domain)
        attr.data.foreach_set('color',np.ascontiguousarray(values,'f').ravel())
        if not node:
            node = tree.nodes.new('ShaderNodeVertexColor')
            node['pd_surface'] = name
        node.layer_name = attr.name
        node.location = (bs.location.x-550,bs.location.y+y)
        return node
    maps = []
    method = 'off'
    if amount:
        node = connect('PD | Albedo',result,mesh.color_attributes[layer].domain,200)
        tree.links.new(node.outputs['Color'],bs.inputs['Base Color'])
        if len(mesh.materials)==1:
            idx = mesh.color_attributes.find(node.layer_name)
            mesh.color_attributes.active_color_index = idx
            mesh.color_attributes.render_color_index = idx
        maps.append('vertex_color')
    if settings['maps']:
        ao,method = ambient(p,allowed,normals,turn)
        orm = np.ones((len(p.v),4),'f')
        orm[:,0] = ao
        orm[:,1] = bs.inputs['Roughness'].default_value
        orm[:,2] = bs.inputs['Metallic'].default_value
        for label in np.unique(labels[allowed]):
            select = (labels==label)&allowed
            orm[select,1] = np.clip(KINDS[label][1]+settings['detail']*(.045*marks[select]-.05*turn[select]),.08,.94)
            orm[select,2] = .88 if label=='metal' else 0.
        orm_node = connect('PD | ORM',orm,'POINT',-480)
        split = next((a.to_node for a in orm_node.outputs['Color'].links if a.to_node.type=='SEPARATE_COLOR'),None)
        if split is None:
            split = tree.nodes.new('ShaderNodeSeparateColor')
            split.location = (bs.location.x-280,bs.location.y-480)
            tree.links.new(orm_node.outputs['Color'],split.inputs[0])
        maps.append('vertex_ao')
        for channel,name in [(1,'Roughness'),(2,'Metallic')]:
            if not bs.inputs[name].is_linked:
                tree.links.new(split.outputs[channel],bs.inputs[name])
            if bs.inputs[name].links[0].from_node==split:
                maps.append('vertex_'+name.lower())
    mesh.materials[slot] = mat
    return dict(kind=default,samples=len(targets),mae_255=[round(float(a),3) for a in (old[0],best[0])],
                views={n:[round(float(a),3),round(float(b),3)] for n,a,b in zip(masks,old[1:],best[1:])},
                regions={str(n):int((labels==n).sum()) for n in np.unique(labels)},gain=amount,
                maps=maps,occlusion=method,source=layer)


def run(cfg):
    """Use only from the detached Studio worker, on selected scene copies."""
    if not bpy.app.background:
        raise ValueError('Surface generation requires the isolated Studio worker')
    import brush, kit
    spec = cfg['spec']
    options = {} if spec['surface'] is True else spec['surface']
    if not isinstance(options,dict):
        raise ValueError('Set surface to true or a material recipe')
    settings = {name:number(options,name,.65,0,1) for name in ('strength','detail','delight')}
    settings['transfer'] = number(options,'transfer',.55,0,1)
    settings['maps'] = options.get('maps',True)
    settings['protect'] = options.get('protect',True)
    if not all(isinstance(settings[name],bool) for name in ('maps','protect')):
        raise ValueError('Use booleans for surface.maps and surface.protect')
    settings['resolution'] = int(number(options,'resolution',512,64,1024))
    profile = style(options.get('style'),Path(cfg['root']))
    preset = brush.config(profile.get('painterly'))
    names = spec.get('show',[o.name for o in cfg['parts'] if not o.hide_render and o.name not in cfg.get('hidden',[])])
    objs = [o for o in cfg['parts'] if o.name in names and o.type=='MESH' and len(o.data.polygons)]
    targets = options.get('targets',names)
    if (not objs or len(objs)!=len(set(names)) or not isinstance(targets,list)
            or not targets or set(targets)-set(names)):
        raise ValueError('Choose visible parts for surface targets')
    kinds = options.get('kinds',{})
    if not isinstance(kinds,dict) or set(kinds)-set(names):
        raise ValueError('Use object names for material overrides')
    for requested in kinds.values():
        kind([],requested)
    regions = options.get('regions',{})
    if not isinstance(regions,dict):
        raise ValueError('Map part labels to material kinds in surface.regions')
    for requested in regions.values():
        kind([],requested)
    if sum(len(o.data.loop_triangles) for o in objs)>3000000:
        raise ValueError('Use up to 3 million review triangles')
    parts = [vision.Part(o) for o in objs]
    traced = cfg.get('captures')
    if traced is None:
        views = [q for v in spec.get('views',[]) for q in vision.panels(v)]
        if not 1<=len(views)<=4:
            raise ValueError('Surface generation needs one to four views')
        cameras = [vision.Camera(v,parts,spec.get('forward','-Y'),int(number(spec,'resolution',480,128,768))) for v in views]
        traced = [trace(camera,parts) for camera in cameras]
    skipped,results = {},{}
    remaining = 96*1024**2
    for i,p in enumerate(parts):
        if p.name not in targets:
            continue
        if not p.obj.material_slots:
            skipped[p.name] = 'no material slots'
            continue
        if p.obj.get(clothing.OWNER):
            skipped[p.name] = 'hidden clothing support'
            continue
        if p.obj.data.users>1 and not clothing.single_source(p.obj):
            p.obj.data = p.obj.data.copy()
        normals = None
        for slot,s in enumerate(p.obj.material_slots):
            key = p.name if len(p.obj.material_slots)==1 else f'{p.name} [{slot}]'
            vertex = slot in p.vertex_colors
            src = source(s.material)
            if (not src and not vertex) or s.link!='DATA':
                skipped[key] = 'custom or missing color network'
                continue
            if not vertex and (p.uv is None or not np.isfinite(p.uv).all() or p.uv.min()<-.001 or p.uv.max()>1.001):
                skipped[key] = 'single UV tile required'
                continue
            labels = [p.name,s.material.name]
            if set(labels).intersection(preset['quiet']):
                skipped[key] = 'protected by style'
                continue
            hint = next((profile['materials'][a] for a in labels if a in profile.get('materials',{})),None)
            guess = kind(labels,kinds.get(p.name,hint))
            if (vertex or p.obj.get('pd_sheet_atlas')) and p.obj.data.attributes.get('part_id') and not guess:
                guess = 'fabric'
            if not guess:
                skipped[key] = 'specify kind to override'
                continue
            obs = observations(p,i,slot,traced)
            if not obs:
                skipped[key] = 'insufficient aligned pixels'
                continue
            node = src[1] if src else None
            pixels_count = (len(p.vertex_colors[slot][1]) if vertex else
                            int(np.prod(node.image.size)) if node else settings['resolution']**2)
            if pixels_count>remaining:
                skipped[key] = '96 MP budget reached, narrow targets'
                continue
            if normals is None:
                normals = kit.normals(p.v,p.f)
            selected = np.flatnonzero(p.slots==slot)
            if vertex:
                sub = process_vertex(p,slot,selected,obs,normals,guess,preset,settings,options)
            else:
                rgb = pixels(src,settings['resolution'])
                sub = process(p,slot,selected,obs,rgb,normals,guess,preset,profile,settings)
                del rgb
            if sub:
                results[key] = sub
                remaining -= pixels_count
            else:
                skipped[key] = 'no safe change'
    count = sum(v['samples'] for v in results.values())
    scores = [round(sum(v['samples']*v['mae_255'][i] for v in results.values())/count,3)
              for i in (0,1)] if count else None
    return dict(changed=len(results),skipped=skipped,materials=results,mae_255=scores,samples=count)
