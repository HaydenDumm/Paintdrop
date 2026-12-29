"""Fixed-camera orthographic albedo renders, part IDs and bounded sheet fitting."""
import numpy as np
import bpy
from pathlib import Path
from mathutils import Vector
from . import forms,projection,clothing
from .tailor import number

def srgb(rgb):
    rgb=np.maximum(0,rgb)
    return np.clip(np.where(rgb<.0031308,12.92*rgb,1.055*rgb**(1/2.4)-.055),0,1)

def linear(value):
    return np.where(value<.04045,value/12.92,((value+.055)/1.055)**2.4)

def image(path,rgb):
    h,w=rgb.shape[:2]
    img=bpy.data.images.new('PD sheet review',w,h)
    try:
        img.colorspace_settings.name='Non-Color'
        pixels=np.ones((h,w,4),'f')
        pixels[:,:,:3]=np.clip(rgb,0,1)
        img.pixels.foreach_set(pixels.ravel())
        img.filepath_raw=str(Path(path).resolve())
        img.file_format='PNG'
        img.save()
    finally:
        bpy.data.images.remove(img)

def material(mat):
    if mat and mat.use_nodes:
        bs=next((n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
        if bs:
            socket=bs.inputs['Base Color']
            if socket.is_linked:
                node=socket.links[0].from_node
                if node.type=='TEX_IMAGE' and node.image and not node.inputs['Vector'].is_linked:
                    return socket,node.image
                return None,next((n.image for n in mat.node_tree.nodes if n.type=='TEX_IMAGE' and n.image and n.image.colorspace_settings.name=='sRGB'),None)
            return socket,None
    return None,None

_DECODE=linear(np.arange(256,dtype='f')/255.)
_CACHE_LIMIT=192*1024**2


def sample(img,uv,cache):
    """Bilinear UV sampling in scene-linear light with bounded native texels."""
    if img.name not in cache:
        w,h=img.size
        if not w*h or w*h>16777216:
            raise ValueError('Use a packed color map up to 4096 square')
        a=np.empty(w*h*4,'f')
        img.pixels.foreach_get(a)
        # Blender byte-image .pixels exposes normalized file bytes. Shader
        # constants, color attributes and floating-point images are linear.
        data=a.reshape(h,w,4)[:,:,:3]
        if img.is_float:
            np.clip(a,-65504,65504,out=a)
            data=data.astype('f2')
        else:
            a*=255
            np.rint(a,out=a)
            data=data.astype('u1')
        while cache and sum(v.nbytes for v in cache.values())+data.nbytes>_CACHE_LIMIT:
            cache.pop(next(iter(cache)))
        cache[img.name]=data
    a=cache.pop(img.name)
    cache[img.name]=a
    h,w=a.shape[:2]
    x,y=(uv*(w,h)-.5).T
    u,v=np.floor(x).astype('i'),np.floor(y).astype('i')
    dx,dy=(x-u).astype('f')[:,None],(y-v).astype('f')[:,None]
    encoded=not img.is_float and img.colorspace_settings.name=='sRGB'
    def tap(x,y):
        value=a[y%h,x%w]
        if encoded:return _DECODE[value]
        return value.astype('f') if img.is_float else value/np.float32(255.)
    return ((1-dy)*((1-dx)*tap(u,v)+dx*tap(u+1,v))+
            dy*((1-dx)*tap(u,v+1)+dx*tap(u+1,v+1)))


def vertex_layer(mat,mesh):
    """Direct Principled color attributes, including reconstruction point paint."""
    if not mat or not mat.node_tree:
        return None
    bs=next((n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED' and n.outputs[0].is_linked),None)
    if not bs or not bs.inputs['Base Color'].is_linked:
        return None
    link=bs.inputs['Base Color'].links[0]
    if link.from_socket.name!='Color':
        return None
    node=link.from_node
    if node.type=='VERTEX_COLOR':
        name=node.layer_name
    elif node.type=='ATTRIBUTE' and node.attribute_type=='GEOMETRY':
        name=node.attribute_name
    else:
        return None
    layer=mesh.color_attributes.get(name) if name else mesh.color_attributes.active_color
    if layer and layer.domain in ('POINT','CORNER'):
        return layer
    return None

class Part:
    def __init__(self,obj):
        self.obj=obj
        self.name=obj.name
        mesh=obj.data
        self.matrix=np.array(obj.matrix_world)
        self.v=forms.coords(obj)@self.matrix[:3,:3].T+self.matrix[:3,3]
        self.f=forms.faces(obj)
        self.slots=forms.field(mesh.loop_triangles,'material_index',1,'i').ravel()
        self.uv=None
        if mesh.uv_layers.active:
            self.uv=forms.field(mesh.uv_layers.active.data,'uv',2)[forms.field(mesh.loop_triangles,'loops',3,'i')]
        self.tint=np.ones(3)
        self.slots_info=[]
        self.vertex_colors={}
        self.balance={}
        for i,slot in enumerate(obj.material_slots):
            mat=slot.material
            socket,img=material(mat)
            if socket is None:
                layer=vertex_layer(mat,mesh)
                if layer:
                    indices=self.f if layer.domain=='POINT' else forms.field(mesh.loop_triangles,'loops',3,'i')
                    self.vertex_colors[i]=(layer.name,forms.field(layer.data,'color',4),indices)
                if img and mat and mat.node_tree:
                    mix=mat.node_tree.nodes.get('PD | Sheet balance')
                    if (mix and mix.type=='MIX_RGB' and mix.blend_type=='MULTIPLY' and mix.inputs[1].is_linked
                            and not mix.inputs[2].is_linked and not mix.inputs[0].is_linked
                            and mix.inputs[0].default_value==1 and mix.outputs[0].is_linked
                            and getattr(mix.inputs[1].links[0].from_node,'image',None)==img):
                        self.balance[i]=np.array(mix.inputs[2].default_value[:3],'f')
            if slot.link!='DATA':socket=None
            flat=np.array(socket.default_value[:3] if socket is not None else mat.diffuse_color[:3] if mat else [.32]*3)
            self.slots_info.append((socket,img,flat))
        self.fixed=self.v.copy()

    def color(self,tri,bary,cache):
        rgb=np.full((len(tri),3),.32,'f')
        for i,(_,img,flat) in enumerate(self.slots_info):
            ids=np.flatnonzero(self.slots[tri]==i)
            if not len(ids):continue
            if i in self.vertex_colors:
                _,colors,indices=self.vertex_colors[i]
                rgb[ids]=np.einsum('nik,ni->nk',colors[indices[tri[ids]],:3],bary[ids])
            elif img and self.uv is not None:
                uv=np.einsum('nij,ni->nj',self.uv[tri[ids]],bary[ids])
                rgb[ids]=sample(img,uv,cache)
                if i in self.balance:rgb[ids]*=self.balance[i]
            else:
                rgb[ids]=flat
        return srgb(rgb*self.tint)

    def apply(self):
        if (np.any(self.v!=self.fixed) or not np.allclose(self.tint,1.)) and self.obj.data.users>1 and not clothing.single_source(self.obj):
            self.obj.data=self.obj.data.copy()
        if np.any(self.v!=self.fixed):
            mat=self.matrix[:3,:3]
            forms.key(self.obj,(self.v-self.fixed)@np.linalg.inv(mat).T,'Sheet fit')
        if not np.allclose(self.tint,1.):
            for i,mat in enumerate(list(self.obj.data.materials)):
                dup=mat.copy()
                dup.name='PD | Matched '+mat.name
                self.obj.data.materials[i]=dup
                socket,img=material(dup)
                if img:
                    tree=dup.node_tree
                    src=socket.links[0].from_socket
                    mix=tree.nodes.new('ShaderNodeMixRGB')
                    mix.name='PD | Sheet balance'
                    mix.blend_type='MULTIPLY'
                    mix.inputs[0].default_value=1.
                    mix.inputs[2].default_value=(*self.tint,1.)
                    mix.location=socket.node.location+Vector((-220,160))
                    tree.links.new(src,mix.inputs[1])
                    tree.links.new(mix.outputs[0],socket)
                else:
                    socket.default_value=(*np.minimum(1,self.tint*np.array(socket.default_value[:3])),1.)

def foreground(ref,threshold):
    if np.any(ref[:,:,3]<.2):
        return ref[:,:,3]>.55
    rgb=ref[:,:,:3]
    edge=np.concatenate([rgb[:,0],rgb[:,-1],rgb[0],rgb[-1]])
    background=np.median(edge,0)
    spread=np.percentile(np.linalg.norm(edge-background,axis=1),60)
    dist=np.linalg.norm(rgb-background,axis=2)
    # Keep low-contrast highlights when neighboring threads identify fabric.
    cut=max(threshold,spread*1.75)
    fg=dist>cut
    inside=projection._box_sum(fg.astype(float),2)>=10
    return fg | (inside & (dist>cut*.36))


class Camera:
    def __init__(self,item,parts,forward,px):
        self.name=item['view']
        axis,sign,depth,near=projection._AXES[self.name]
        s=-1 if forward=='+Y' else 1
        self.axis,self.sign,self.depth,self.near=axis,sign*s,depth,near*s
        patch=projection._read(dict(item,crop=item.get('crop',[0,0,1,1])),4096**2)
        h,w=patch.shape[:2]
        self.h,self.w=hh,ww=max(32,round(h*px/max(w,h))),max(32,round(w*px/max(w,h)))
        ref=patch[np.linspace(0,h-1,hh).astype(int)[:,None],np.linspace(0,w-1,ww).astype(int)]
        # _read premultiplies encoded RGB by alpha. Undo that premultiplication
        # for color comparisons while retaining alpha for foreground masking.
        self.target=np.clip(ref[:,:,:3]/np.maximum(ref[:,:,3:],1e-6),0,1)
        self.mask=foreground(ref,number(item,'threshold',.055,.002,.8))
        self.visible=np.ones((hh,ww),bool)
        for x,y,r,b in item.get('ignore',[]):
            if not 0<=x<r<=1 or not 0<=y<b<=1:raise ValueError('Check ignore rectangle')
            self.visible[round(hh*(1-b)):round(hh*(1-y)),round(x*ww):round(r*ww)]=False
        if not .015<self.mask.mean()<.94 or (self.mask&self.visible).sum()<60:
            raise ValueError('Choose an isolated figure on a plain or transparent background')
        if 'frame' in item:
            self.x,self.z,r,t=item['frame']
            if r<=self.x or t<=self.z:raise ValueError('Check fixed frame')
            self.sx,self.sz=ww/(r-self.x),hh/(t-self.z)
        else:
            # Align once to the incoming rest mesh. Never normalize away a subsequent edit.
            v=np.vstack([p.v for p in parts])
            y,x=np.nonzero(self.mask)
            lo,hi=v[:,2].min(),v[:,2].max()
            self.sx=self.sz=(np.ptp(y)+1)/(hi-lo)
            self.z=lo-y.min()/self.sz
            middle=item.get('center',.5*(v[:,axis].min()+v[:,axis].max())*self.sign)
            self.x=middle-item.get('anchor',float((x.min()+x.max()+1)*.5/ww))*ww/self.sx

    def project(self,v):
        return np.column_stack(((self.sign*v[:,self.axis]-self.x)*self.sx-.5,(v[:,2]-self.z)*self.sz-.5))

    def render(self,parts,cache,paint=True,moving=None):
        """Cache only the current trial's static occluders, preserving tie order."""
        if moving is not None:
            if paint:
                raise ValueError('Depth cache is only for silhouette trials')
            if getattr(self,'_moving',None)!=moving:
                self._background=self._depth(parts,cache,False,omit=moving)
                self._moving=moving
            z,ids,rgb=self._depth(parts,cache,False,only=moving,base=self._background)
        else:
            self._moving=self._background=None
            z,ids,rgb=self._depth(parts,cache,paint)
        mask=ids>=0
        union=np.count_nonzero((mask|self.mask)&self.visible)
        score=np.count_nonzero(mask&self.mask&self.visible)/max(1,union)
        return dict(ids=ids,rgb=rgb,mask=mask,iou=score)

    def _depth(self,parts,cache,paint,omit=None,only=None,base=None):
        h,w=self.h,self.w
        z=base[0].copy() if base else np.full((h,w),-np.inf)
        ids=base[1].copy() if base else np.full((h,w),-1,int)
        rgb=np.full((h,w,3),.13,'f') if paint else None
        capture=paint and getattr(self,'capture',False)
        if capture:self.faces,self.bary=np.zeros((h,w),'i'),np.zeros((h,w,3),'f')
        for index,p in enumerate(parts):
            if index==omit or (only is not None and index!=only):continue
            uv=self.project(p.v)
            for start in range(0,len(p.f),50000):
                f=p.f[start:start+50000]
                for tri,x,y,bary in projection._samples(uv[f],w,0,h):
                    dist=(p.v[f[tri],self.depth]*bary).sum(1)*self.near
                    np.maximum.at(z,(y,x),dist)
                    selected=dist>=z[y,x]
                    if base:
                        selected &= (dist>base[0][y,x]) | (index>=base[1][y,x])
                    i,j=y[selected],x[selected]
                    ids[i,j]=index
                    if capture:self.faces[i,j],self.bary[i,j]=start+tri[selected],bary[selected]
                    if paint:rgb[i,j]=p.color(start+tri[selected],bary[selected],cache)
        return z,ids,rgb

    def shift(self,p,result,index):
        """Compare the nearest exposed outlines in each scanline, including negative space."""
        mask=result['mask']
        edge=mask & ~(np.roll(mask,-1,1)&np.roll(mask,1,1))
        contour=self.mask & ~(np.roll(self.mask,-1,1)&np.roll(self.mask,1,1))
        delta=np.zeros_like(mask,float)
        valid=np.zeros_like(mask)
        for y in range(self.h):
            x=np.flatnonzero(edge[y]&self.visible[y]&(result['ids'][y]==index))
            target=np.flatnonzero(contour[y]&self.visible[y])
            if not len(x) or not len(target):continue
            nearest=target[np.abs(x[:,None]-target).argmin(1)]
            diff=nearest-x
            good=abs(diff)<self.w*.14
            for a,d in zip(x[good],diff[good]):
                row=slice(max(0,a-3),a+4)
                delta[y,row]=d
                valid[y,row]=True
        xy=np.rint(self.project(p.v)).astype('i')
        x=xy[:,0].clip(0,self.w-1)
        y=xy[:,1].clip(0,self.h-1)
        return delta[y,x]*self.sign/self.sx*valid[y,x]

    def overlay(self,row):
        m=row['mask']
        rgb=np.full((self.h,self.w,3),.12,'f')
        rgb[m]=(.98,.42,.2)
        rgb[self.mask]=(.18,.63,1.)
        rgb[m&self.mask]=(.76,.81,.83)
        rgb[~self.visible]*=.25
        return rgb

def panels(item):
    """Find the two plain gutters on an aligned three-view body or head sheet."""
    mode=item.get('layout','single')
    if mode=='single':return [item]
    if mode not in ('turn_left','turn_right'):
        raise ValueError('Use single, turn_left or turn_right layout')
    sample=projection._read(dict(reference=item['reference'],crop=[0,0,1,1]),1024**2)
    h,w=sample.shape[:2]
    mask=foreground(sample,number(item,'threshold',.055,.002,.8))
    density=mask.mean(0)
    cuts=[0]
    for aim in (1/3,2/3):
        start,stop=int((aim-.106)*w),int((aim+.106)*w)
        width=max(2,w//90)
        span=np.convolve(density,np.ones(2*width+1)/(2*width+1),'same')
        x=np.arange(start,stop)
        best=x[np.argmin(span[x]+abs(x/w-aim)*.14)]
        if span[best]>.085:
            raise ValueError('No clear gaps between views. Set three reference crops instead')
        cuts.append(int(best))
    cuts.append(w)
    out=[]
    for view,l,r in zip(('front','right' if mode=='turn_left' else 'left','back'),cuts,cuts[1:]):
        # Preserve all pixels and scale. Use the central body for alignment when
        # asymmetric accessories extend beyond one side.
        crop=mask[:,l:r]
        y,x=np.nonzero(crop)
        if len(y)<.015*crop.size:raise ValueError('Empty reference panel')
        mid=x[(y>h*.46)&(y<h*.86)]
        anchor=float(np.median(mid)+.5)/(r-l) if len(mid) and view in ('front','back') else .5
        q=dict(item,layout='single',view=view,crop=[l/w,0,r/w,1],anchor=anchor)
        if view in ('front','back'):q.setdefault('center',0)
        else:q.pop('center',None)
        out.append(q)
    return out


def contacts(parts,pairs):
    objects={p.name:p for p in parts}
    trees={}
    def tree(name):
        if name not in trees:
            p=objects[name]
            trees[name]=forms.tree(p.v,p.f)
        return trees[name]
    return [len(tree(a).overlap(tree(b))) for a,b in pairs]


def surfaces(parts):
    # Shader properties are inspection hints. A lit reference does not uniquely
    # determine roughness or metalness, so do not infer either from brightness.
    result={}
    for p in parts:
        slots=[]
        for i,(slot,(socket,img,flat)) in enumerate(zip(p.obj.material_slots,p.slots_info)):
            m=slot.material
            bs=next((n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None) if m and m.use_nodes else None
            def field(name):
                if not bs or name not in bs.inputs:return None
                s=bs.inputs[name]
                return 'linked' if s.is_linked else round(float(s.default_value),3)
            slots.append(dict(material=m.name if m else None,color='vertex' if i in p.vertex_colors else 'approximation' if socket is None else
                              'uv' if img and p.uv is not None else 'missing_uv' if img else 'constant',
                              roughness=field('Roughness'),metallic=field('Metallic'),
                              anisotropy=field('Anisotropic IOR Level')))
        result[p.name]=slots
    return result


def paint_stats(cameras,renders,index):
    samples=[]
    for c,r in zip(cameras,renders):
        inside=(r['ids']==index)&c.mask&c.visible
        valid=inside&(projection._box_sum(inside.astype('f'),1)>=8)
        if valid.sum()<20:continue
        samples.append((r['rgb'][valid],c.target[valid]))
    if not samples:return None
    src=np.vstack([v[0] for v in samples])
    ref=np.vstack([v[1] for v in samples])
    error=np.abs(src-ref).mean()*255
    ratio=(np.median(ref,axis=0)+.04)/(np.median(src,axis=0)+.04)
    return float(error),ratio


def match(objects,views,spec,root,refine=None):
    if not 1<=len(views)<=4:raise ValueError('Choose one to four reference views')
    views=[panel for v in views for panel in panels(v)]
    if not 1<=len(views)<=4:raise ValueError('Choose one to four reference views')
    names=spec.get('show',[o.name for o in objects if not o.hide_render])
    visible=[o for o in objects if o.type=='MESH' and o.name in names and len(o.data.polygons)]
    if sum(len(o.data.loop_triangles) for o in visible)>3000000:raise ValueError('Use up to 3 million review triangles')
    parts=[Part(o) for o in visible]
    if not parts or len(parts)!=len(set(names)):
        raise ValueError('Choose the visible surfaces from the selected meshes')
    cams=[Camera(item,parts,spec.get('forward','-Y'),int(number(spec,'resolution',360,128,768))) for item in views]
    if refine:
        for camera in cams:camera.capture=True
    cache={}
    start=[c.render(parts,cache) for c in cams]
    eligible=spec.get('auto',[])
    if not isinstance(eligible,list) or set(eligible)-set(names):
        raise ValueError('Auto must list allowed visible mesh names')
    selected=list(spec.get('fit',[]))
    colors=list(spec.get('paint',[]))
    decisions={}
    for i,p in enumerate(parts):
        if p.name not in eligible:continue
        count=sum(int(((r['ids']==i)&~c.mask&c.visible).sum()) for c,r in zip(cams,start))
        stats=paint_stats(cams,start,i)
        if count>6 and len(p.f)<150000 and p.name not in selected:selected.append(p.name)
        if stats and stats[0]>6 and p.name not in colors:colors.append(p.name)
        decisions[p.name]=dict(excess_px=count,fit=p.name in selected,paint=p.name in colors)
    if set(selected+colors)-set(names):raise ValueError('Fit only visible parts')
    steps=int(number(spec,'passes',3,1,6))
    cap=number(spec,'limit_mm',3,.05,15)/(1000*bpy.context.scene.unit_settings.scale_length)
    pairs=spec.get('checks',[])
    if len(pairs)>32:raise ValueError('Use up to 32 protected contact pairs')
    original=guard=contacts(parts,pairs)
    history=[]
    last=start
    initial=best=np.array([r['iou'] for r in start])
    scores={}
    moves={}
    recommendations=[]
    for idx,p in enumerate(parts):
        if p.name not in selected:continue
        if min(best)<.45:
            recommendations.append('Check reference scale and orientation before fitting')
            continue
        mask=forms.bounds(p.obj,forms.coords(p.obj),dict(action='studio',strength=1.,design=spec.get('masks',{}).get(p.name,{})))
        for step in range(steps):
            d=np.zeros_like(p.v)
            for axis in (0,1):
                ds=[c.shift(p,r,idx) for c,r in zip(cams,last) if c.axis==axis]
                if ds:
                    for col in ds:d[:,axis]+=col/len(ds)
                    d[:,axis]=forms.smooth(d[:,axis],p.f,4)
            if np.max(abs(d))<1e-9:break
            old=p.v
            accepted=False
            for amt in (.65,.3):
                motion=(old-p.fixed)+amt*d
                motion*=np.minimum(1,cap/np.maximum(1.e-10,np.linalg.norm(motion,axis=1,keepdims=True)))
                p.v=p.fixed+forms.safe(p.fixed,p.f,motion*mask[:,None])
                new=[c.render(parts,cache,False,moving=idx) for c in cams]
                s=np.array([r['iou'] for r in new])
                if np.all(s>=best-1e-8) and s.mean()>best.mean()+1e-6:
                    test=contacts(parts,pairs)
                    if all(x<=y for x,y in zip(test,guard)):
                        guard=test
                        best=s
                        last=new
                        history.append([p.name,step,round(float(s.mean()),6)])
                        accepted=True
                        break
                p.v=old
            if not accepted:break
        peak=float(np.linalg.norm(p.v-p.fixed,axis=1).max())
        moves[p.name]=round(peak*1000*bpy.context.scene.unit_settings.scale_length,3)
    last=[c.render(parts,cache) for c in cams] if history else start
    color_limit=number(spec,'color_limit',.12,0,.3)
    # Only pixels of this part can change. Fit bounded gains on the existing
    # part-ID pass instead of re-rasterizing an entire character per material.
    if last is start:last=[dict(row,rgb=row['rgb'].copy()) for row in start]
    for i,p in enumerate(parts):
        st=paint_stats(cams,last,i)
        if not st:continue
        old,ratio=st
        scores[p.name]=[round(old,2)]*2
        if p.name not in colors or old<2 or min(best)<.45:continue
        if not p.slots_info or any(x[0] is None or (x[1] and p.uv is None) for x in p.slots_info):
            recommendations.append('Review the custom material on '+p.name)
            continue
        pixels=[]
        for c,row in zip(cams,last):
            inside=(row['ids']==i)&c.mask&c.visible
            ok=inside&(projection._box_sum(inside.astype('f'),1)>=8)
            if ok.sum()>=20:pixels.append((linear(row['rgb'][ok]),c.target[ok]))
        source=np.vstack([q[0] for q in pixels])
        target=np.vstack([q[1] for q in pixels])
        interval=np.linspace(1-color_limit,1+color_limit,13)
        losses=np.array([np.abs(srgb(source*g)-target).mean(0) for g in interval])
        best_gain=interval[losses.argmin(0)]
        for gain in (best_gain,np.clip(ratio**1.4,1-color_limit,1+color_limit),.5+.5*best_gain):
            error=np.abs(srgb(source*gain)-target).mean()*255
            if error+.02>=scores[p.name][1]:continue
            if any(np.abs(srgb(q*gain)-t).mean()>np.abs(srgb(q)-t).mean()+.0001 for q,t in pixels):
                continue
            p.tint=gain
            scores[p.name][1]=round(float(error),2)
        if not np.allclose(p.tint,1):
            for row in last:
                ids=row['ids']==i
                row['rgb'][ids]=srgb(linear(row['rgb'][ids])*p.tint)
    materials=surfaces(parts)
    for part in parts:part.apply()
    extra={}
    if refine:
        # Both material fitting and the final proof can reuse the same depth
        # winners. This also keeps the original camera alignment after a fit.
        captures=[(c,row['ids'],c.faces,c.bary,row['iou']) for c,row in zip(cams,last)]
        cache.clear()
        extra['surface']=refine(captures)
        if extra['surface']['changed']:
            final=[Part(o) for o in visible]
            materials=surfaces(final)
            for c,row in zip(cams,last):
                for i,p in enumerate(final):
                    inside=row['ids']==i
                    if inside.any():
                        row['rgb'][inside]=p.color(c.faces[inside],c.bary[inside],cache)
            for i,p in enumerate(final):
                st=paint_stats(cams,last,i)
                if st and p.name in scores:scores[p.name][1]=round(st[0],2)
    rows=[]
    boxes=[]
    missing={}
    for c,a,b in zip(cams,start,last):
        far=c.mask&c.visible&(projection._box_sum(b['mask'].astype(float),max(4,c.h//26))==0)
        if far.sum()>.025*(c.mask&c.visible).sum():
            missing[c.name]=int(far.sum())
            recommendations.append('Check missing geometry or camera alignment in '+c.name)
        strip=np.concatenate([c.target,a['rgb'],b['rgb'],c.overlay(b)],axis=1)
        rows.append(strip)
        diff=(b['mask']^c.mask)&c.visible
        if np.any(diff):
            heat=projection._box_sum(diff.astype(float),max(6,c.h//16))
            y,x=np.unravel_index(heat.argmax(),heat.shape)
            w=min(96,c.w,c.h)
            x=int(np.clip(x-w//2,0,c.w-w))
            y=int(np.clip(y-w//2,0,c.h-w))
            crop=np.concatenate([j[y:y+w,x:x+w] for j in (c.target,b['rgb'],c.overlay(b))],1)
            image(root/f'focus-{len(boxes)}.png',crop)
            boxes.append([c.name,x,c.h-y-w,w])
    width=max(r.shape[1] for r in rows)
    image(root/'proof.png',np.concatenate([np.pad(r,((0,0),(0,width-r.shape[1]),(0,0))) for r in rows[::-1]]))
    rank=sorted(scores,key=lambda k:scores[k][-1],reverse=True)[:3]
    if rank:recommendations.append('Inspect color on '+', '.join(rank))
    return dict(cameras=[dict(view=c.name,frame=[c.x,c.z,c.x+c.w/c.sx,c.z+c.h/c.sz],
                              crop=view.get('crop',[0,0,1,1])) for c,view in zip(cams,views)],
                iou=[[c.name,round(float(a),6),round(float(b),6)] for c,a,b in zip(cams,initial,best)],
                materials=materials,decisions=decisions,unmatched=missing,peak_mm=moves,accepted=history,contacts=[original,guard],color_mae=scores,focus=boxes,
                next=recommendations,tints={p.name:p.tint.tolist() for p in parts if not np.allclose(p.tint,1.)},**extra)
