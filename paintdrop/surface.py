"""Material profiles and UV-space baking used only by the isolated worker."""
import os
import re

import numpy as np
from mathutils.bvhtree import BVHTree
import brush
import direction
import kit

# Roughness, relief multiplier, weave amplitude.
PROFILES = {
    'denim': (.71, 1.05, .012), 'canvas': (.78, .93, .009),
    'knit': (.83, 1.1, .014), 'satin': (.38, .40, .003),
    'leather': (.48, .85, 0.), 'skin': (.52, .26, 0.),
    'metal': (.30, .38, 0.), 'hair': (.47, .65, 0.), 'plain': (.6, .8, 0.)
}
LABELS = {
    'denim': 'denim|jeans?|trousers?|indigo', 'leather':'leather|pouch|boots?|belts?',
    'metal':'iron|steel|brass|gold|silver|metal|buckles?', 'skin':'skin|body|head|face',
    'hair':'hair|fur|mane|braids?', 'knit':'knit|wool|sweater', 'satin':'satin|silk',
    'canvas':'canvas|cloth|coat|jacket|scarf|linen|cotton'
}


def resolve(options, root):
    profile = {}
    if options.get('style') or os.getenv('DOTSCULPT_STYLE_SKILL') or os.getenv('DOTSCULPT_STYLE_PROFILE'):
        old = os.environ.copy()
        try:
            if options.get('style'):
                os.environ['DOTSCULPT_STYLE_SKILL'] = options['style']
                os.environ.pop('DOTSCULPT_STYLE_PROFILE',None)
            _,_,profile = direction.style(root)
            if profile is None:
                raise ValueError('Provide a compiled style JSON or one dotsculpt block')
        finally:
            for name in ('DOTSCULPT_STYLE_SKILL','DOTSCULPT_STYLE_PROFILE'):
                if name in old:
                    os.environ[name] = old[name]
                else:
                    os.environ.pop(name,None)
    fabric = options.get('fabric','auto')
    if fabric=='auto':
        labels = options['labels']
        fabric = next((profile.get('materials',{}).get(s) for s in labels
                       if profile.get('materials',{}).get(s)), None)
        if not fabric:
            fabric = next((k for s in labels for k,p in LABELS.items()
                           if re.search(r'\b(?:'+p+r')\b',s.replace('_',' '),re.I)),'plain')
    if fabric not in PROFILES:
        raise ValueError('Unknown fabric profile')
    preset = brush.config(profile.get('painterly'))
    if any(s in preset['quiet'] for s in options['labels']):
        preset['strength'] = 0.
    return fabric, preset, profile.get('relief_mm')


def raster(uv, w, h, values=None):
    """Batched barycentric raster. Limit chunk size even for very large UV faces."""
    image = np.zeros((h,w),dtype=bool if values is None else 'f')
    p = uv.astype(float)*(w,h)-.5
    low = np.maximum(np.ceil(p.min(axis=1)).astype(int),0)
    high = np.minimum(np.floor(p.max(axis=1)).astype(int),(w-1,h-1))
    size = np.maximum(0,high-low+1)
    count = size[:,0].astype('int64')*size[:,1]
    end = count.cumsum()
    if not len(end):
        return image
    if end[-1] > max(w*h*80,50000000):
        raise ValueError('Excessive UV overlap. Separate stacked faces first.')
    a = p[:,0]
    b,c = p[:,1]-a,p[:,2]-a
    det = b[:,0]*c[:,1]-b[:,1]*c[:,0]
    for start in range(0,int(end[-1]),262144):
        pos = np.arange(start,min(start+262144,end[-1]))
        idx = np.searchsorted(end,pos,side='right')
        n = pos - (end[idx]-count[idx])
        x = low[idx,0]+n%size[idx,0]
        y = low[idx,1]+n//size[idx,0]
        dx,dy = x-a[idx,0],y-a[idx,1]
        with np.errstate(divide='ignore',invalid='ignore'):
            u = (dx*c[idx,1]-dy*c[idx,0])/det[idx]
            v = (dy*b[idx,0]-dx*b[idx,1])/det[idx]
            valid = (abs(det[idx])>1e-10)&(u>=-1e-7)&(v>=-1e-7)&(u+v<=1.0000001)
        if values is None:
            image[y[valid],x[valid]] = True
        else:
            tri = values[idx[valid]]
            s,t = u[valid],v[valid]
            image[y[valid],x[valid]] = (1-s-t)*tri[:,0]+s*tri[:,1]+t*tri[:,2]
    return image


def occlusion(data,w,h,mask):
    """Short-range hemisphere visibility at vertices, interpolated across UV charts."""
    v,f,all_f = data['v'],data['f'],data['all_f']
    normals = kit.normals(v,all_f)
    # Cover every selected vertex up to a bounded ray budget.
    ids = np.unique(f)
    limit = max(float(np.linalg.norm(np.ptp(v,axis=0)))*.045,1e-6)
    tree = BVHTree.FromPolygons(v.tolist(),all_f.tolist(),all_triangles=True)
    ao = np.zeros(len(v),'f')
    rays = min(12,max(2,360000//len(ids)))
    n = normals[ids]
    tangent = np.cross(n, np.where((abs(n[:,2])>.95)[:,None],[0,1,0],[0,0,1]))
    tangent /= np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-10)
    bitangent = np.cross(n,tangent)
    origins = (v[ids]+n*limit*.002).tolist()
    for i in range(rays):
        a = 2.39996323*i
        scale = np.sqrt((i+.5)/rays)
        d = n*np.sqrt(1-scale**2)+scale*(np.cos(a)*tangent+np.sin(a)*bitangent)
        hits = (tree.ray_cast(o,r,limit)[3] for o,r in zip(origins,d.tolist()))
        ao[ids] += np.fromiter((0. if x is None else 1-x/limit for x in hits),'f',len(ids))/rays
    avg = kit.around(kit.edges(all_f),len(v))
    for _ in range(2):
        ao = .4*ao+.6*avg(ao[:,None])[:,0]
    atlas = raster(data['uv'],w,h,ao[f])
    atlas[~mask] = 0.
    return 1.-np.clip(atlas,0.,1.)


def bake(root, data, options, image, mask, area, blur, fabric, preset, depth):
    h,w = mask.shape
    rough, bump, weave = PROFILES[fabric]
    rough=float(options.get('design',{}).get('roughness',rough))
    if not .06<=rough<=.95:
        raise ValueError('Roughness must be in 0.06-0.95')
    if 'weave' in options:
        weave = (weave or .010) if options['weave'] else 0.
    elif not options.get('maps') and 'fabric' not in options:
        weave = 0.
    info = dict(fabric=fabric,normal=False)
    luma = image[:,:,:3] @ brush.LUMA
    # Reject high contrast paint boundaries and gutter transitions as geometry.
    smooth = blur(luma,2)
    ridge = np.clip(luma-smooth,-.06,.06)*np.clip(1-abs(luma-blur(luma,1))/.12,0,1)
    ridge *= np.clip(1-abs(blur(mask.astype('f'),2)-1)*5,0,1)
    level = options['relief']*min(1.5,preset['folds'])
    if depth is not None:
        level *= min(2.,depth/.5)
    normal_path = root/('base-normal.npy' if (root/'base-color.npy').exists() else 'normal.npy')
    existing = normal_path.exists()
    if min(h,w)>1 and level and (existing or options.get('maps')):
        n = np.load(normal_path) if existing else np.empty_like(image)
        if not existing:
            n[:] = (.5,.5,1.,1.)
        if n.shape != image.shape:
            raise ValueError('Normal and base color sizes must match')
        height = blur(ridge,1)
        if (root/'hem.npy').exists():
            height+=.32*np.load(root/'hem.npy')
        for y in range(0,h,128):
            sl = slice(y,min(h,y+128))
            yy,xx = np.ogrid[y:sl.stop,:w]
            part = height[max(y-1,0):min(sl.stop+1,h)]
            dy,dx = np.gradient(part)
            keep = slice(int(y>0),int(y>0)+sl.stop-y)
            yarn = 0.
            if weave:
                phase = .19*np.sin(.037*xx+.035*yy)
                yarn = weave*np.sin(1.34*xx+.83*yy+phase)*np.cos(.49*xx-1.19*yy)
            tile = n[sl]
            gate = area[sl]
            for i,grad in enumerate((dx[keep],dy[keep])):
                tile[:,:,i] += (-grad*.82*bump+yarn*(1 if i==0 else -.68))*level*gate
            xy = np.clip(tile[:,:,:2],0,1)
            z = np.sqrt(np.clip(1-((xy*2-1)**2).sum(2),0,1))
            tile[:,:,:2][gate] = xy[gate]
            tile[:,:,2][gate] = .5+.5*z[gate]
        np.save(root/'relief.npy',n)
        del n, tile, height
        info['normal'] = True
    if options.get('maps'):
        values = np.clip(rough+abs(ridge)*1.1+(smooth-luma)*.33,.06,.95)
        values[~area] = options['default_roughness']
        np.save(root/'roughness.npy',values.astype('f'))
        del values
        visibility = occlusion(data,w,h,mask)
        np.save(root/'ao.npy',visibility.astype('f'))
        info.update(roughness=True,ao=True)
    return info


def pack_maps(root):
    """Encode 8-bit maps in worker stripes. Blender can then pack existing bytes."""
    import struct
    import zlib

    def chunk(fp,tag,data):
        fp.write(struct.pack('>I',len(data)))
        fp.write(tag)
        fp.write(data)
        fp.write(struct.pack('>I',zlib.crc32(data,zlib.crc32(tag))))

    for key in ('paint','relief','roughness','ao','wear','glow'):
        raw = root/(key+'.npy')
        if not raw.exists():
            continue
        values = np.load(raw,mmap_mode='r')
        h,w = values.shape[:2]
        if values.ndim==3 and values.shape[2]!=4:
            raise ValueError('Expected RGBA')
        with raw.with_suffix('.png').open('wb') as fp:
            fp.write(b'\x89PNG\r\n\x1a\n')
            chunk(fp,b'IHDR',struct.pack('>IIBBBBB',w,h,8,6 if values.ndim==3 else 0,0,0,0))
            compressor = zlib.compressobj(2)
            for end in range(h,0,-64):
                stripe = values[max(0,end-64):end][::-1]
                if not np.isfinite(stripe).all():
                    raise ValueError('Non-finite texture result')
                q = np.floor(np.clip(stripe,0,1)*255+.5).astype('u1')
                # PNG Sub. Delta bytes keep fabric gradients compact.
                q[:,1:] = q[:,1:]-q[:,:-1]
                runs = np.ones((len(q),q[0].size+1),'u1')
                runs[:,1:] = q.reshape(len(q),-1)
                out = compressor.compress(runs)
                if out:
                    chunk(fp,b'IDAT',out)
            chunk(fp,b'IDAT',compressor.flush())
            chunk(fp,b'IEND',b'')

def paint_layers(root,data,options,image,mask,preset,fabric,blur):
    """Lay marks in object space so UV chart rotation doesn't change the grain."""
    from projection import _samples
    spec=options['design']
    h,w=mask.shape
    if h*w>4096**2:
        raise ValueError('Use a texture up to 4K for object-space layers')
    rgb=image[:,:,:3]
    v,f=data['v'],data['f']
    normals=kit.normals(v,data['all_f'])
    # Half the turn across each edge is a continuous bevel wear signal.
    edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    i,j=edges.T
    edge=np.linalg.norm(normals[i]-normals[j],axis=1)
    convex=(np.sum((v[i]-v[j])*(normals[i]-normals[j]),1)>0)
    bevel=np.zeros(len(v),'f')
    np.maximum.at(bevel,i,edge*convex)
    np.maximum.at(bevel,j,edge*convex)
    bevel=np.clip(bevel*1.5,0,1)
    strength=float(spec.get('paint',.65))*preset['strength']
    wear=float(spec.get('wear',0))
    units=float(spec.get('mm_per_unit',1000))
    along=np.asarray(spec.get('along',[0,0,1]),'f')
    if not (0<=strength<=2 and 0<=wear<=1 and .1<=units<=1.e5 and along.shape==(3,) and np.linalg.norm(along)>0):
        raise ValueError('Check paint, wear, mm_per_unit and along')
    done=np.zeros_like(mask)
    wear_map=np.zeros((h,w),'f')
    middle=np.stack([blur(rgb[:,:,c],3) for c in range(3)],2)
    for ix,x,y,b in _samples(data['uv']*(w,h)-.5,w,0,h):
        valid=mask[y,x]&~done[y,x]
        if not valid.any():
            continue
        ids=f[ix[valid]]
        x,y,b=x[valid],y[valid],b[valid]
        done[y,x]=True
        q=np.einsum('ij,ijk->ik',b,v[ids])
        marks=brush.strokes(q,along,preset['width_mm']/units,preset['length_mm']/units,
                            preset['seed'],preset['mode'])
        curve=(bevel[ids]*b).sum(1)
        aging=wear*curve*np.clip(.65+marks,.02,1)
        wear_map[y,x]=aging
        current=rgb[y,x]
        mid=middle[y,x]
        # Suppress colour bleeding at UV gutters and high contrast linework.
        mid=current+np.clip(mid-current,-.028,.028)
        result=brush.pigment(current,mid,curve*.25,marks,material=fabric,strength=strength,
                             steps=preset['steps'],stroke=.15*preset['stroke'],balance=False)
        rgb[y,x]=np.clip(result+aging[:,None]*np.array([.105,.087,.061]),0,1)
    info=dict(layer_texels=int(done.sum()))
    if spec.get('edges') or spec.get('seams'):
        raised=seams(data,mask,spec)
        np.save(root/'hem.npy',raised)
        rgb[:]=np.clip(rgb+(.085*raised-.035*np.exp(-((raised-.18)/.11)**2)*(raised>.015))[:,:,None],0,1)
        info['hem_texels']=int((raised>.1).sum())
    if wear:
        np.save(root/'wear.npy',wear_map)
        info['wear_texels']=int((wear_map>.01).sum())
    if 'glow_rgb' in spec:
        key=np.asarray(spec['glow_rgb'],'f')
        tol=float(spec.get('tolerance',.16))
        if key.shape!=(3,) or not ((key>=0)&(key<=1)).all() or not .01<=tol<=1:
            raise ValueError('Use normalized sRGB and tolerance')
        glow=np.zeros((h,w),'f')
        glow[mask]=np.clip(1-np.linalg.norm(rgb[mask]-key,axis=1)/tol,0,1)**2
        np.save(root/'glow.npy',glow)
        info['glow_texels']=int((glow>.01).sum())
    return info

def seams(data,mask,spec):
    """Raised hems from true open edges, or user-supplied paths in UV space."""
    h,w=mask.shape
    width=float(spec.get('hem_px',3))
    if not .5<=width<=32:
        raise ValueError('Choose a hem half-width of 0.5-32 pixels')
    pieces=[]
    if spec.get('edges'):
        # Count mesh edges, not texture island outlines. Stitched UV splits stay invisible.
        f=data['f']
        local=np.array([[0,1],[1,2],[2,0]])
        edges=np.sort(f[:,local].reshape(-1,2),axis=1)
        _,first,counts=np.unique(edges,axis=0,return_index=True,return_counts=True)
        ids=first[counts==1]
        pieces.extend(data['uv'][(ids//3)[:,None],local[ids%3]])
    for line in spec.get('seams',[]):
        uv=np.asarray(line,float)
        if uv.ndim!=2 or uv.shape[1]!=2 or len(uv)<2 or uv.min()<0 or uv.max()>1:
            raise ValueError('Specify each seam as an ordered polyline in 0-1 UV space')
        pieces.extend(zip(uv,uv[1:]))
    if len(pieces)>24000:
        raise ValueError('Simplify the boundary or trace the seam directly')
    field=np.zeros((h,w),'f')
    work=0
    for segment in pieces:
        a,b=np.asarray(segment)*(w,h)-.5
        step=b-a
        length=max(1,int(np.ceil(np.linalg.norm(step)/64)))
        for i in range(length):
            origin=a+step*i/length
            end=origin+step/length
            left,bottom=np.maximum(0,np.floor(np.minimum(origin,end)-2.2*width).astype(int))
            right,top=np.minimum([w,h],np.ceil(np.maximum(origin,end)+2.2*width).astype(int)+1)
            work+=(right-left)*(top-bottom)
            if work>80000000:
                raise ValueError('Too many large UV seams')
            y,x=np.ogrid[bottom:top,left:right]
            t=np.clip(((x-a[0])*step[0]+(y-a[1])*step[1])/max(step.dot(step),1.e-12),0,1)
            d2=((x-a[0]-step[0]*t)**2+(y-a[1]-step[1]*t)**2)/(width*width)
            tile=field[bottom:top,left:right]
            np.maximum(tile,np.exp(-d2),out=tile)
    return field*mask
