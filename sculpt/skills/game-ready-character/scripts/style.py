"""Is it still a painting?  Compares patches of a render with the same patches of the reference sheet, and looks through textures for patterns no brush would make. What the words mean and how to cure it: references/style.md
run.sh <folder> style                                   everything in <folder>/style.json (see templates/style.json); writes style.png: reference above, model below, same scale. LOOK AT IT: the numbers only point
run.sh <folder> style texture <paint.png> <tall> ...    only the textures; tall = how many texels the whole figure would be high at the density of this sheet
run.sh <folder> style one <picture> <tall> name=x0,y0,x1,y1 ...    only the numbers of one picture; tall = height of the figure in pixels
All pictures are scaled to a figure 1000 pixels high, so a sheet and a render of another size compare. Lightness is L of Lab (0 to 100). The colour of the ground is left out.
dark-light  mean L of the dark and of the light fifth of the patch      shade  colour (chroma) of the dark fifth
turn   degrees the hue travels from light to shade      middle   light of the middle tone against the reference (linear)
fine        contrast of marks 1 to 6 pixels wide: grain, hairlines, cells      share  fine contrast against the big light and dark: high = many small marks on a flat form"""
import sys, os, json, numpy as np
from pathlib import Path
import brush
F = np.float32
def picture(f):
    import bpy
    i = bpy.data.images.load(os.path.abspath(f), check_existing=False)
    try:
        i.colorspace_settings.name = 'Non-Color'
        w, h = i.size
        a = np.empty(w * h * i.channels, F)
        i.pixels.foreach_get(a)
        a = a.reshape(h, w, i.channels)[::-1]
    finally:
        bpy.data.images.remove(i)
    if not a.size:
        raise SystemExit(f'cannot read {f}')
    rgb = a[...,:3] if a.shape[-1]>=3 else np.repeat(a[...,:1],3,axis=2)
    alpha = a[...,-1] if a.shape[-1] in (2,4) else np.ones(a.shape[:2],F)
    return rgb,alpha
def lab(c):
    c = np.where(c > .04045, ((np.maximum(c, 0) + .055) / 1.055) ** 2.4, c / 12.92) @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]], F) / np.array([.9505, 1, 1.089], F)
    f = np.where(c > .008856, np.cbrt(np.maximum(c, 0)), 7.787 * c + 16 / 116); return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
def soft(a, m, s): # a blur that does not look outside the mask
    def go(q):
        for ax in (0, 1):
            n = int(s * 2.6) + 1; k = np.exp(-.5 * (np.arange(-n, n + 1) / s) ** 2); k /= k.sum(); pad = [(0, 0)] * q.ndim; pad[ax] = (n, n); w = np.pad(q, pad); at = [slice(None)] * q.ndim; o = 0
            for i, v in enumerate(k): at[ax] = slice(i, i + q.shape[ax]); o = o + v * w[tuple(at)]
            q = o
        return q
    d = np.maximum(go(m.astype(F)), 1e-4); return go(a * m) / d if a.ndim == 2 else go(a * m[..., None]) / d[..., None]
def patch(pic, box, tall, ground=None): # -> Lab at 1 pixel = 1/1000 of the figure, mask
    a, al = pic; x0, y0, x1, y1 = [int(v) for v in box]; h, w = a.shape[:2]
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h): raise SystemExit(f'patch {list(box)} lies outside the picture of {w} x {h}')
    if not np.isfinite(tall) or tall<=0 or max(y1-y0,x1-x0)>2*tall:
        raise SystemExit('Check figure height in pixels and patch size.')
    k = tall / 1000; Y, X = np.arange(0, y1 - y0 - .5, k), np.arange(0, x1 - x0 - .5, k); q = lab(a[y0:y1, x0:x1]); m = al[y0:y1, x0:x1] > .5
    if ground is not None: m &= np.sqrt(((q - ground) ** 2).sum(-1)) > 6
    if k > 1.02: q = soft(q, m, k * .5) # made smaller: no false grain
    I, J = Y.astype(int), X.astype(int); u, v = (Y - I)[:, None, None], (X - J)[None, :, None]; I1, J1 = np.minimum(I + 1, q.shape[0] - 1), np.minimum(J + 1, q.shape[1] - 1)
    return ((q[I][:, J] * (1 - v) + q[I][:, J1] * v) * (1 - u) + (q[I1][:, J] * (1 - v) + q[I1][:, J1] * v) * u).astype(F), m[I][:, J] & m[I1][:, J1]
def ground_of(pic, said=None): # said as "#rrggbb", else the colour of the four corners if they agree
    if said: return lab(np.array([[int(said.lstrip('#')[i:i + 2], 16) / 255 for i in (0, 2, 4)]], F))[0]
    a = pic[0]; n = 12; c = lab(np.stack([a[:n, :n], a[:n, -n:], a[-n:, :n], a[-n:, -n:]]).reshape(4, -1, 3)).mean(1); return np.median(c, 0) if np.abs(c - np.median(c, 0)).max() < 14 else None
def flow(L, m, near=1.2, far=9.): # do the marks run together? towards 1 = strokes, folds, strands; under .5 = cells, cracks, grain that point everywhere
    s = soft(L, m, near); gy, gx = np.gradient(s); inner = m.copy()
    for ax in (0, 1):
        for d in (2, -2): inner &= np.roll(m, d, ax)
    inner[:2] = inner[-2:] = False; inner[:, :2] = inner[:, -2:] = False
    e = (gx * gx + gy * gy) * inner; a, b = soft((gx * gx - gy * gy) * inner, inner, far), soft(2 * gx * gy * inner, inner, far); t = soft(e, inner, far); return float((np.hypot(a, b) * inner).sum() / max((t * inner).sum(), 1e-6))
def numbers(q, m):
    if m.sum() < 120 or min(m.shape)<3: return None
    L = q[..., 0]; big = soft(L, m, 6); form = big[m]; wide = float(np.percentile(form, 95) - np.percentile(form, 5)); fine = float((soft(L, m, 1) - big)[m].std())
    c = soft(q, m, 1.5)[m]; o = np.argsort(c[:, 0]); n = len(o); D, M, H = (c[o[int(n * a):int(n * b) + 1]].mean(0) for a, b in ((.03, .22), (.4, .6), (.78, .97))); C = lambda t: float(np.hypot(t[1], t[2]))
    turn = float((np.degrees(np.arctan2(D[2], D[1]) - np.arctan2(H[2], H[1])) + 180) % 360 - 180) if min(C(D), C(H)) > 4 else 0.
    return dict(mid=float(((M[0] + 16) / 116) ** 3 if M[0] > 8 else M[0] / 903.3), dark=float(D[0]), light=float(H[0]), span=float(H[0] - D[0]), shade=C(D), turn=turn, wide=wide, fine=fine, share=fine / max(wide, 1.), flow=flow(L, m))
def judge(r, n): # r reference, n now -> words. Limits set on three finished characters of one game (one dull, two good): a hint, no proof. The middle tone is only printed: it was as far off on the two good ones
    k = n['span'] / max(r['span'], 1); e = n['mid'] / max(r['mid'], .003); say = []
    if r['span'] >= 2 and k < .5: say.append('TOO FLAT')
    elif r['span'] >= 2 and k < .7: say.append('weak')
    if (n['share'] > 2 * r['share'] and n['share'] > .4) or (n['fine'] > 1.8 * r['fine'] and n['fine'] > 4): say.append('TOO NOISY')
    if r['shade'] > 5 and n['shade'] < .55 * r['shade']: say.append('GREY SHADE')
    if abs(n['turn']) > max(40, abs(r['turn']) + 25): say.append('FOREIGN SHADE')
    return ' + '.join(say) or 'OK', k, e
def texture(f, tall, side=32, most=260): # goes over the whole sheet in small windows
    return texture_array(*picture(f),tall,side,most)


def texture_array(a, al, tall, side=32, most=260):
    if side*tall/1000 < 24:
        return None
    q = np.clip(a * 255 + .5,0,255).astype(np.int32)
    code = q[...,0]*65536+q[...,1]*256+q[...,2]
    v, c = np.unique(code[::4,::4],return_counts=True)
    ok = al>.5
    mode = v[c.argmax()]
    rim = np.concatenate([code[0],code[-1],code[:,0],code[:,-1]])
    padding = c.max()>.03*c.sum() and np.mean(rim==mode)>.65
    n = int(side*tall/1000)
    at = [(x,y) for y in range(0,a.shape[0]-n+1,n//2)
          for x in range(0,a.shape[1]-n+1,n//2)
          if ok[y:y+n:3,x:x+n:3].mean()>.98 and
          (not padding or np.mean(code[y:y+n:3,x:x+n:3]==mode)<.8)]
    if len(at) > most: at = [at[i] for i in np.random.default_rng(1).choice(len(at), most, replace=False)]
    if n < 24 or len(at) < 8: return None
    bare, wild = 0, []
    for x, y in at:
        L, m = patch((a, al), (x, y, x + n, y + n), tall); L = L[..., 0]; d = (soft(L, m, 1) - soft(L, m, 6)).std()
        if d < 1.2: bare += 1
        else: wild.append((flow(L, m), x, y))
    w = [t for t in wild if t[0] < .5]; return dict(windows=len(at), bare=bare / len(at), wild=len(w) / max(len(wild), 1), marked=len(wild), where=[t[1:] for t in sorted(w)[:3]])
def tell(name, f, tall):
    r = texture(f, tall)
    if r is None: print(f'{name:14s} too small to judge (tall right?)'); return True
    bad = r['wild'] > .42 and r['marked'] >= 8; odd = r['wild'] > .28 and not bad; print(f"{name:14s} {r['windows']:4d} windows, {100 * r['bare']:3.0f}% nearly bare, of the others {100 * r['wild']:3.0f}% without direction   {('CELLS, CRACKS OR GRAIN, look at ' if bad else 'many small pieces or a pattern? look at ') + str(r['where']) if bad or odd else 'OK'}"); return not bad
LINE = lambda r: f"{r['dark']:3.0f}-{r['light']:2.0f}  shade {r['shade']:4.1f} turn {r['turn']:4.0f}  fine {r['fine']:4.1f} share {r['share']:.2f}"
def save(f, a):
    a = np.ascontiguousarray(np.clip(a, 0, 1).astype(F))
    import bpy
    i = bpy.data.images.new('style',a.shape[1],a.shape[0])
    try:
        i.colorspace_settings.name='Non-Color'
        i.pixels.foreach_set(np.dstack([a,np.ones(a.shape[:2]+(1,),F)])[::-1].ravel())
        i.filepath_raw = str(f)
        i.file_format = 'PNG'
        i.save()
    finally:
        bpy.data.images.remove(i)
def swatch(pic, box, tall, zoom=3): # the patch itself, both pictures at the same scale
    x0, y0, x1, y1 = [int(v) for v in box]; k = tall / 1000 / zoom; q = pic[0][y0:y1, x0:x1]; return q[(np.arange(0, y1 - y0 - .01, k)).astype(int)][:, (np.arange(0, x1 - x0 - .01, k)).astype(int)][:420, :330]
def read_palette(folder):
    """Calibrate only named paint regions, from the user's paired images."""
    doc = json.loads((Path(folder)/'style.json').read_text(encoding='utf-8-sig'))
    samples = {}
    for i, key in enumerate(('reference','render')):
        spec = doc[key]
        pic = picture(str(Path(folder)/spec['file']))
        background = ground_of(pic,spec.get('ground'))
        for label,boxes in doc['materials'].items():
            x,y,u,v = map(int,boxes[i])
            rgb,alpha = pic
            if not (0<=x<u<=rgb.shape[1] and 0<=y<v<=rgb.shape[0]):
                raise ValueError('Invalid palette box for '+label)
            a = rgb[y:v,x:u,:][alpha[y:v,x:u]>.5]
            if background is not None:
                a = a[np.linalg.norm(lab(a)-background,axis=1)>6]
            if len(a)<20:
                raise ValueError('Palette patch too small for '+label)
            samples.setdefault(label,[]).append(brush.palette(brush.linear(a)))
    return samples


def raster(X,T,rgb,labels,scale,view,x0,shape):
    """Orthographic linear vertex colours and label buffer, neutral studio light.

    Render the same triangles in each registered camera, including occlusion.
    This standard-light comparison intentionally omits the game's post-effects,
    extra rolled seams, roughness maps and normal maps.
    """
    height,width = shape
    a,b,sg = {'front':(0,1,-1),'side':(1,0,1),'back':(0,1,1)}[view]
    uv = np.column_stack([X[:,a]/scale-x0, 1030-X[:,2]/scale]).astype(F)
    z = (X[:,b]*sg).astype(F)
    V = X[T]
    face = np.cross(V[:,1]-V[:,0],V[:,2]-V[:,0])
    N = np.zeros_like(X,F)
    for i in range(3):
        for j in range(3):
            N[:,j] += np.bincount(T[:,i],face[:,j],len(X))
    N = brush.unit(N)
    # Camera-relative softbox creates the same lighting in every view.
    light = np.clip(.76*N[:,b]*sg+.55*N[:,2]-.34*N[:,a],0,1)
    colors = np.asarray(rgb,F)*(.72+.42*light[:,None])
    floor = np.ceil(np.min(uv[T],axis=1)).astype(np.int32).clip([0,0],[width,height])
    ceil = (np.floor(np.max(uv[T],axis=1)).astype(np.int32)+1).clip([0,0],[width,height])
    size = np.maximum(0,ceil-floor)
    count = size[:,0]*size[:,1]
    at = np.cumsum(count)
    Z = np.full(height*width,-np.inf,F)
    canvas = np.full((Z.size,3),.14,F)
    parts = np.full(Z.size,-1,np.int32)
    # Bounded memory even for large isolated triangles.
    for start in range(0,int(at[-1]),300000):
        pos = np.arange(start,min(start+300000,int(at[-1])))
        tri = np.searchsorted(at,pos,'right')
        y,x = divmod(pos-at[tri]+count[tri],size[tri,0])
        x += floor[tri,0]
        y += floor[tri,1]
        p,q,r = uv[T[tri]].transpose(1,0,2)
        v,w = q-p,r-p
        sx,sy = x-p[:,0],y-p[:,1]
        det = v[:,0]*w[:,1]-v[:,1]*w[:,0]
        nonzero = abs(det)>1.e-8
        det[~nonzero] = 1.
        u = (sx*w[:,1]-sy*w[:,0])/det
        v = (v[:,0]*sy-v[:,1]*sx)/det
        inside = nonzero&(u>=-1.e-5)&(v>=-1.e-5)&(u+v<=1.00001)
        if not inside.any():
            continue
        pixel = y[inside]*width+x[inside]
        verts = T[tri[inside]]
        B = np.stack([1-u-v,u,v],axis=1)[inside]
        dep = brush.dot(z[verts],B).astype(F)
        np.maximum.at(Z,pixel,dep)
        take = dep==Z[pixel]
        index = pixel[take]
        corners, weights = verts[take],B[take]
        canvas[index] = np.einsum('ij,ijk->ik',weights,colors[corners])
        parts[index] = labels[corners[np.arange(len(index)),weights.argmax(axis=1)]]
    return brush.srgb(canvas.reshape(height,width,3)),parts.reshape(height,width)


def suggest(parts,allowed,limit=14):
    """Largest nearly pure square inside each visible part, deterministic."""
    candidates = {}
    names,count = np.unique(parts[allowed & (parts>=0)],return_counts=True)
    for j in np.argsort(-count,kind='stable')[:limit]:
        if count[j]<230:
            continue
        key = names[j]
        mask = (parts==key)&allowed
        y,x = np.nonzero(mask)
        x0,x1,y0,y1 = x.min(),x.max()+1,y.min(),y.max()+1
        ii = np.pad(mask[y0:y1,x0:x1],((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
        for side in (104,86,72,60,50,42,36,30,24,20,16):
            if side>min(y1-y0,x1-x0):
                continue
            area = ii[side:,side:] + ii[:-side,:-side] - ii[:-side,side:] - ii[side:,:-side]
            if area.max()>=.99*side*side:
                # Prefer the middle of an equally valid region.
                yy,xx = np.nonzero(area==area.max())
                mid = np.argmin((xx-.5*(area.shape[1]-1))**2+(yy-.5*(area.shape[0]-1))**2)
                u,v = int(xx[mid]+x0),int(yy[mid]+y0)
                candidates[int(key)] = [u,v,u+side,v+side]
                break
    return candidates


def automatic(CH,W,original=False):
    """Produce editable patch suggestions and matched pictures from the build."""
    base = Path(W)
    mesh = base/'reconstruction.npz'
    canvas = base/'canvas.npz'
    if not mesh.exists() or not canvas.exists():
        raise SystemExit('Run reconstruct first to make the mesh and registered canvas, or supply style.json.')
    with np.load(mesh) as d:
        X,T,labels,names = d['X'],d['T'],d['part_id'],d['names']
    if (base/'style_surface.npz').exists():
        with np.load(base/'style_surface.npz') as d:
            scale = float(d['scale'])
            rgb = d['original' if original else 'rgb']
            if 'labels' in d:
                labels,names = d['labels'],d['names']
    else:
        # Pre-0.3.3 reconstruction: read its saved vertex paint, never edit it.
        import bpy
        bpy.ops.wm.open_mainfile(filepath=str(base/'reconstruction.blend'))
        obj = bpy.data.objects.get('Reconstruction')
        if obj is None or len(obj.data.vertices)!=len(X):
            raise SystemExit('No matching reconstruction.blend with vertex paint')
        attr = obj.data.color_attributes['Reference']
        rgba = np.empty((len(X),4),F)
        attr.data.foreach_get('color',rgba.ravel())
        rgb = rgba[:,:3]
        scale = float(json.loads((Path(CH)/'dots.json').read_text(encoding='utf-8-sig'))['height'])/1000
    if len(rgb)!=len(X):
        raise SystemExit('Vertex paint and reconstruction differ. Reconstruct again.')
    ref,now,boxes = [],[],{}
    offset = 0
    with np.load(canvas) as cv:
        for view in ('front','side','back'):
            if view not in cv['views']:
                continue
            q = float(cv[view+'_Q'])
            img = cv[view+'_img']
            h,wd = 1060,int(img.shape[1]/q)
            y,x = [np.rint(np.arange(n)*q).astype(int).clip(0,b-1) for n,b in zip((h,wd),img.shape[:2])]
            mask = cv[view+'_mask'][y][:,x]
            ref.append(img[y][:,x,:3])
            rendered, parts = raster(X,T,rgb,labels,scale,view,float(cv[view+'_x0']),(h,wd))
            now.append(rendered)
            save(str(base/('render_'+view+'.png')),rendered)
            for i,(left,top,right,bottom) in suggest(parts,mask).items():
                name = str(names[i])
                box = [left+offset,top,right+offset,bottom]
                if name not in boxes or bottom-top>boxes[name][3]-boxes[name][1]:
                    boxes[name] = box
            offset += wd
    boxes = sorted(boxes.items(),key=lambda item:item[1][1]-item[1][3])[:8]
    if not boxes:
        raise SystemExit('No reliable common patches found. Please supply a style.json with manual boxes.')
    doc = dict(materials={key:[box,box] for key,box in boxes})
    for name,row in [('reference',ref),('render',now)]:
        file = base/('style_'+name+'.png')
        save(str(file),np.concatenate(row,axis=1))
        try:
            display = os.path.relpath(file,CH)
        except ValueError:  # Separate working drive on Windows.
            display = str(file.resolve())
        doc[name] = dict(file=display.replace(os.sep,'/'),tall=1000)
    (base/'style_auto.json').write_text(json.dumps(doc,indent=2)+'\n',encoding='utf-8')
    return doc


def check(CH,W,doc):
    here = lambda f:str(Path(CH)/f)
    good = True
    stats = {'materials':{},'textures':{}}
    side = {}
    if doc.get('materials'):
        for key in ('reference','render'):
            spec = doc[key]
            p = picture(here(spec['file']))
            side[key] = (p,float(spec['tall']),ground_of(p,spec.get('ground')))
        print(f"{'':12s} {'REFERENCE dark-light':47s} NOW dark-light")
        top,low,spans = [],[],[]
        for name,(a,b) in doc['materials'].items():
            (p,t,g),(P,T,G) = side['reference'],side['render']
            r,q = numbers(*patch(p,a,t,g)),numbers(*patch(P,b,T,G))
            top.append(swatch(p,a,t))
            low.append(swatch(P,b,T))
            if not r or not q:
                print(f'{name:12s} patch too small')
                stats['materials'][name] = dict(status='too small')
                continue
            word,k,e = judge(r,q)
            spans.append(k)
            stats['materials'][name] = dict(reference=r,render=q,status=word,contrast_ratio=k,middle_ratio=e)
            print(f'{name:12s} {LINE(r)}  | {LINE(q)}  | span x{k:.2f} middle x{e:.2f}  {word}')
            if 'TOO FLAT' in word or 'GREY SHADE' in word:
                good = False
        cols = [max(s.shape[1],t.shape[1])+8 for s,t in zip(top,low)]
        def board(row):
            height = max(x.shape[0] for x in row)
            return np.concatenate([np.pad(s,((0,height-s.shape[0]),(0,c-s.shape[1]),(0,0)))
                                   for s,c in zip(row,cols)],1)
        a,b = board(top),board(low)
        save(os.path.join(W,'style.png'),np.concatenate([a,np.zeros((10,a.shape[1],3)),b]))
        if not spans:
            print('No usable material patches.')
            good = False
        else:
            print(f'{len(spans)} measured patches. Median span x{np.median(spans):.2f} (picture: {W}/style.png)')
    for name,(file,tall) in doc.get('textures',{}).items():
        info = texture(here(file),float(tall))
        stats['textures'][name] = info
        if info is None:
            print(name,'too small to judge')
            continue
        bad = info['wild']>.42 and info['marked']>=8
        print(name,'CELLS, CRACKS OR GRAIN' if bad else 'OK',info)
        good &= not bad
    stats['pass'] = bool(good)
    out = 'style_report.json' if Path(W).resolve()==Path(CH).resolve() else 'style.json'
    (Path(W)/out).write_text(json.dumps(stats,indent=2)+'\n',encoding='utf-8')
    return good


def main(CH,W,arg):
    here = lambda f:str(Path(CH)/f)
    if arg[:1]==['texture']:
        if len(arg)<3 or len(arg)%2==0:
            raise SystemExit('style texture expects pairs of file and figure height')
        return all([tell(os.path.basename(f)[:14],here(f),float(t)) for f,t in zip(arg[1::2],arg[2::2])])
    if arg[:1]==['one']:
        pic = picture(here(arg[1]))
        g = ground_of(pic)
        for s in arg[3:]:
            name,box = s.split('=')
            r = numbers(*patch(pic,box.split(','),float(arg[2]),g))
            print(f'{name:12s}',LINE(r) if r else 'too small')
        return True
    path = Path(CH)/(arg[0] if arg else 'style.json')
    if arg[:1] in (['auto'],['original']) or (not arg and not path.exists()):
        doc = automatic(CH,W,arg[:1]==['original'])
    else:
        doc = json.loads(path.read_text(encoding='utf-8-sig'))
    if not doc.get('materials') and not doc.get('textures'):
        raise SystemExit('Supply materials or textures in style.json')
    good = check(CH,W,doc)
    print('style:', 'review the patch image' if good else 'see references/style.md for corrections')
    return good


if __name__=='__main__':
    args = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else sys.argv[1:]
    if not main(args[0],args[1],args[2:]):
        raise SystemExit(1)
