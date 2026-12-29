"""Worker-side Standard RGB proof cards. Rasterizer shared with multiview paint."""
from pathlib import Path
import bpy
import numpy as np
import projection


def read(path):
    im = bpy.data.images.load(str(path),check_existing=False)
    w,h = im.size
    if not 0<w*h<=40000000:
        raise ValueError('Unreadable/oversized sheet')
    a = np.empty((h,w,4),'f')
    im.pixels.foreach_get(a.ravel())
    return a[::-1,:,:3]


def write(path,rgb):
    h,w = rgb.shape[:2]
    im = bpy.data.images.new('Proof',w,h)
    try:
        im.pixels.foreach_set(np.dstack([rgb,np.ones((h,w),'f')])[::-1].astype('f').ravel())
        im.filepath_raw = str(path)
        im.file_format = 'PNG'
        im.save()
    finally:
        bpy.data.images.remove(im)


BOXES = dict(face=(0,0,1,1),eyeL=(.03,.24,.52,.61),eyeR=(.48,.24,.97,.61),
             brows=(.03,.16,.97,.5),nose=(.28,.36,.72,.78),mouth=(.22,.61,.78,.91),
             jaw=(0,.56,1,1),ears=(0,.25,1,.76))


def grids(doc,folder):
    results = {}
    for name in ('front','side','costume'):
        if name not in doc:
            continue
        view = doc[name]
        image = read(view['image'])
        h,w = image.shape[:2]
        x,y,r,b = view.get('box',[0,0,w,h])
        if not (0<=x<r<=w and 0<=y<b<=h):
            raise ValueError('Bad pixel crop bounds')
        boxes = BOXES.copy()
        if name=='side':
            boxes.update(nose=(0,.3,.55,.8),mouth=(0,.6,.6,.93),eye=(0,.23,.65,.62))
        for k,frac in boxes.items():
            if name=='side' and k in ('eyeL','eyeR'):
                continue
            rect = np.array([x,y,x,y])+np.array(frac)*[r-x,b-y,r-x,b-y]
            l,t,u,v = map(int,view.get('boxes',{}).get(k,rect))
            scale = max(1,min(12,1800//max(u-l,v-t,1)))
            if not (0<=l<u<=w and 0<=t<v<=h and (u-l)*(v-t)*scale**2<12000000):
                raise ValueError('Check crop '+k)
            a = image[t:v,l:u].repeat(scale,0).repeat(scale,1)
            for axis,start,end in ((0,t,v),(1,l,u)):
                m = np.swapaxes(a,0,axis)
                for i in range(start,end):
                    if i%10==0:
                        j = (i-start)*scale
                        m[j] = .56*m[j]+.44*np.array([1,.1,0] if i%50==0 else [0,.8,.6])
            key = name+'-'+k
            write(folder/(key+'.png'),a)
            results[key] = [l,t,scale]
    return dict(folder=str(folder),crops=results)


def raster(v,f,angle,center,span,size,data):
    c,s = np.cos(angle),np.sin(angle)
    p = v@np.array([[c,0,-s],[s,0,c],[0,-1,0]])
    pix = (p[:,:2]-[center[0],-center[1]])*size/span+size/2
    z = np.full((size,size),np.inf)
    rgb = np.full((size,size,3),.18,'f')
    normals = np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]])
    normals = projection._unit(normals)
    smooth = np.zeros_like(p)
    for ids in f.T:
        np.add.at(smooth,ids,normals)
    smooth = projection._unit(smooth)
    uv_all = data['uv'] if 'paint' in data else None
    if uv_all is not None and 'skin_faces' in data:
        uv_all = uv_all[data['skin_faces']]
    tex = data['paint'] if uv_all is not None else None
    for ids,x,y,w in projection._samples(pix[f],size,0,size):
        tri = f[ids]
        depth = (p[tri,2]*w).sum(1)
        np.minimum.at(z,(y,x),depth)
        ok = depth==z[y,x]
        n = (smooth[tri[ok]]*w[ok,:,None]).sum(1)
        col = np.full((len(n),3),.83)
        if 'paint' in data:
            uv = (uv_all[ids[ok]]*w[ok,:,None]).sum(1)%1
            col = tex[(uv[:,1]*len(tex)).astype(int),(uv[:,0]*tex.shape[1]).astype(int),:3]
        rgb[y[ok],x[ok]] = col*(.64+.36*np.maximum(0,n@[-.32,-.5,-.8]))[:,None]
    return rgb,z


def card(doc,v,f,model,data,path):
    from face import calibrate
    h = doc['height_mm']
    rows = []
    size = 360
    for name,angle,focus,span in [('front',0,(0,h*.96),2.64*h),('side',np.pi/2,(h*.36,h*.96),2.64*h),
                                   ('three',np.pi/4,(h*.16,h*.96),2.64*h),('front',0,(0,h),1.28*h)]:
        rgb,z = raster(v,f,angle,focus,span,size,data)
        sheet = np.full_like(rgb,.11)
        if name in doc and doc[name].get('image'):
            view = doc[name]
            image = read(view['image'])
            _,_,basis = calibrate(view,h,[])
            y,x = np.mgrid[:size,:size]
            loc = np.stack([x-size/2,size/2-y],-1)*span/size+focus
            u,t = np.rint(loc@np.linalg.inv(basis)+view['chin']).astype(int).transpose(2,0,1)
            ok = (t>=0)&(t<len(image))&(u>=0)&(u<image.shape[1])
            sheet[ok] = image[t[ok],u[ok]]
        overlay = sheet.copy() if name in doc else rgb.copy()
        mask = np.isfinite(z)
        border = mask & (~np.roll(mask,1,0)|~np.roll(mask,-1,0)|~np.roll(mask,1,1)|~np.roll(mask,-1,1))
        overlay[border] = [0,1,.8]
        for k,points in model.items():
            if name=='three' or k.startswith('side/')!=(name=='side'):
                continue
            xy = (points[:,:2]-focus)*[size/span,-size/span]+size/2
            x,y = np.rint(sample_line(xy)).astype(int).T
            ok = (x>=0)&(x<size)&(y>=0)&(y<size)
            overlay[y[ok],x[ok]] = [0,1,.3]
        rows.append(np.hstack([sheet,rgb,overlay]))
    write(path,np.vstack(rows))


def sample_line(p):
    return np.vstack([np.linspace(a,b,1+min(1000,int(np.linalg.norm(a-b)*2))) for a,b in zip(p,p[1:])]) if len(p)>1 else p
