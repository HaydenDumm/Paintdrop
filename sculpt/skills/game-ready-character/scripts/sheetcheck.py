"""Read-only orthographic shape audit. Input positions are in canvas units, Y down.
Uses triangle scan conversion, so thin parts and coarse geometry need no resampling.
No Blender dependency until saving an image or opening the rig.
"""
import json
from pathlib import Path
import numpy as np


def runs(row, minimum=5):
    i = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
    return [(int(a), int(b)) for a, b in i if b - a >= minimum]


def trust(mask, variation=None):
    """Measure a floor shadow relative to the last weight-bearing cross sections."""
    rows = np.flatnonzero(mask.any(1))
    if len(rows) < 10:
        return dict(trusted=False, reason='empty or truncated mask')
    first, end = rows[0], rows[-1]+1
    def widest(lo, hi):
        sl = mask[first+int(lo*(end-first)):first+int(hi*(end-first))]
        endpoints = np.where(np.diff(np.pad(sl, ((0,0),(1,1))), axis=1))[1].reshape(-1,2)
        return int(np.diff(endpoints, axis=1).max(initial=1))
    ratio = widest(.96,1.) / widest(.86,.92)
    bad = []
    if ratio > 5:
        bad.append('floor shadow')
    if variation is not None and variation > .05:
        bad.append('unstable segmentation')
    return dict(trusted=not bad, reason=', '.join(bad), shadow_ratio=round(ratio,3),
                changed_fraction=None if variation is None else round(variation,5))


def stability(far, tol, border, gaps, radius):
    """Compare two segmentations, including enclosed holes, on the source grid."""
    from forms import flood_runs
    def morph(a, n, grow):
        for _ in range(n):
            b = a.copy()
            op = np.logical_or if grow else np.logical_and
            for d in (0,1):
                x, z = np.swapaxes(a,0,d), np.swapaxes(b,0,d)
                op(z[1:],x[:-1],out=z[1:])
                op(z[:-1],x[1:],out=z[:-1])
            a = b
        return a
    def segment(t):
        out = flood_runs(far<t,border)
        out |= flood_runs((far<.6*t)&~out, morph((far<.4*t)&~out, gaps,False))
        m = morph(morph(~out,radius,True),radius,False)
        big = flood_runs(m,morph(m,5,False))
        return big if big.any() else m
    low, high = segment(.7*tol), segment(1.4*tol)
    return float((low^high).sum()/max(1,(low|high).sum()))


def _expand(start, stop):
    """Repeat rows by scanline span; return both source and destination."""
    sizes = (stop-start).clip(min=0)
    ids = np.repeat(np.arange(len(sizes),dtype=np.int32),sizes)
    return ids, np.arange(len(ids),dtype=np.int32)+(start-np.cumsum(sizes,dtype=np.int32)+sizes)[ids]


def _draw(verts, faces, width, height):
    # Pixel centres are integral. Include the top/left edge, exclude bottom/right.
    # Each sample retains its winning triangle so labels cannot bleed across parts.
    z = np.full(width*height, -np.inf, np.float32)
    tri = np.full(width*height, -1, np.int32)
    levels = verts[faces,1]
    ordered = np.take_along_axis(faces,levels.argsort(axis=1),axis=1)
    start,mid,end = np.ceil(verts[ordered,1]).clip(0,height).astype(np.int32).T
    active = np.flatnonzero(end>start)
    if len(active):
        # Cap transient arrays even for badly overscaled triangles.
        spans = (end-start)[active]
        cuts = np.flatnonzero(np.diff(np.cumsum(spans)//250000))+1
        for sel in np.split(active, cuts):
            it, row = _expand(start[sel],end[sel])
            it = sel[it]
            a,b,c = ordered[it].T
            lo = row < mid[it]
            def intersect(i,j):
                p = verts[i]
                d = verts[j]-p
                w = (row-p[:,1])/d[:,1]
                return p[:,0]+w*d[:,0], p[:,2]+w*d[:,2]
            u,p = intersect(a,c)
            v,q = intersect(np.where(lo,a,b),np.where(lo,b,c))
            first = np.ceil(np.minimum(u,v)).clip(0,width).astype(np.int32)
            last = np.ceil(np.maximum(u,v)).clip(0,width).astype(np.int32)
            # Include only spans containing actual samples.
            good = np.flatnonzero(last>first)
            cuts2 = np.flatnonzero(np.diff(np.cumsum((last-first)[good])//350000))+1
            for ix in np.split(good,cuts2):
                if not len(ix):
                    continue
                k,col = _expand(first[ix],last[ix])
                k = ix[k]
                at = row[k]*width+col
                val = (p[k]+(col-u[k])*(q[k]-p[k])/(v[k]-u[k])).astype(np.float32)
                np.maximum.at(z,at,val)
                win = val==z[at]
                tri[at[win]] = it[k[win]]
    return z.reshape(height,width),tri.reshape(height,width)


def render(P,T,view,offset,width):
    # front and back share a crop/mask registration, so the back is mirrored.
    side = view=='side'
    a,d = (1,0) if side else (0,1)
    verts = np.column_stack((P[:,a]-offset-.5,P[:,2],P[:,d]*(-1 if view=='front' else 1)))
    return _draw(verts,T,width,1001)


def paired(a,b):
    if len(a)==len(b):
        return list(zip(a,b))
    hits = []
    for (i,j) in a:
        for (u,v) in b:
            overlap = min(v,j)-max(i,u)
            if overlap>0:
                hits.append((overlap/(max(j,v)-min(i,u)),(i,j),(u,v)))
    result = []
    for _,one,two in sorted(hits,reverse=True):
        if not any(x==one or y==two for x,y in result):
            result.append((one,two))
    return sorted(result)


def _delta(a,b,unit):
    return dict(picture_mm=round(a*unit,2),model_mm=round(b*unit,2),
                delta_mm=round((b-a)*unit,2),percent=round(100*(b/a-1),2) if a else None)


def _at(mask, offset, x, y):
    col,row = np.floor(x-offset).astype(int),np.rint(y).astype(int)
    inside = (col>=0)&(col<mask.shape[1])&(row>=0)&(row<len(mask))
    return inside & mask[row.clip(0,len(mask)-1),col.clip(0,mask.shape[1]-1)]


def cross_sections(masks, offset, parts, view, unit):
    """Widths perpendicular to the projected centreline; infer local tilt
    independently from the two neighbouring cross-sections of each silhouette."""
    from dotkit import tube_line
    info = []
    for p in parts:
        if p.get('kind') not in ('limb','tube') or p.get('cut') or len(p.get('dots',[]))<2:
            continue
        if p.get('view','front')!=view:
            continue
        path,r,_,_ = tube_line(dict(p))
        pts = path[:,[int(view=='side'),2]]
        steps = np.linspace(0,len(pts)-1,12).round().astype(int)
        centre = pts[steps]
        axis = np.gradient(centre,axis=0)
        axis /= np.maximum(.0001,np.linalg.norm(axis,axis=1,keepdims=True))
        perp = axis[:,::-1]*[1,-1]
        cap = int(min(600,max(20,r.max()*2.75)))
        x = np.arange(-cap,cap+1)
        sample = centre[:,None,:] + perp[:,None,:]*x[None,:,None]
        values = []
        for mask in masks:
            profile = _at(mask,offset,*np.moveaxis(sample,2,0))
            widths,mid = [],[]
            for row in profile:
                pair = next(((a,b) for a,b in runs(row,2) if 0<a<=cap<b<len(row)),None)
                widths.append(pair[1]-pair[0] if pair else 0)
                mid.append((sum(pair)-1)*.5-cap if pair else np.nan)
            delta = np.gradient(centre+np.array(mid)[:,None]*perp,axis=0)
            values.append((widths,np.degrees(np.arctan2(delta[:,0],delta[:,1]))))
        stations = []
        for j in range(12):
            (u,a),(v,b) = values
            data = dict(station=j+1, y=round(float(centre[j,1]),2))
            if u[j] and v[j]:
                data.update(_delta(u[j],v[j],unit))
                if np.isfinite(a[j]+b[j]):
                    data.update(picture_angle=round(float(a[j]),2), model_angle=round(float(b[j]),2))
            else:
                data['status']='occluded or joined'
            stations.append(data)
        info.append(dict(part=p.get('name','tube'),stations=stations))
    return info


def regions(rows):
    groups = []
    recent = {}
    for row in rows:
        if row.get('joined') or abs(row['percent'])<=5:
            continue
        key = (row['part'],row['segment'],row['percent']>0)
        g = recent.get(key)
        if not g or row['y']>g['to']+5:
            g = dict(part=row['part'],start=row['y'],to=row['y'],peak=row)
            groups.append(g)
            recent[key]=g
        g['to']=row['y']
        if abs(row['delta_mm'])>abs(g['peak']['delta_mm']):
            g['peak']=row
    return sorted(groups,key=lambda g:-abs(g['peak']['delta_mm']))


def leg_check(mask, model, unit, view, lo,hi):
    samples=[]
    for y in np.rint(np.linspace(lo,hi,12)).astype(int):
        row = dict(y=int(y),measure='depth' if view=='side' else 'width')
        def legs(m):
            spans = runs(m[y])
            if len(spans)>2:
                spans = sorted(sorted(spans,key=lambda t:t[0]-t[1])[:2])
            return spans
        a,b=legs(mask),legs(model)
        row['runs']=[dict(**_delta(t-s,w-u,unit),narrow=(w-u)<.97*(t-s))
                     for (s,t),(u,w) in paired(a,b)]
        if len(a)!=len(b):
            for q in row['runs']:
                q['narrow']=None
        if len(a)==len(b)==2 and view!='side':
            row['gap']=_delta(a[1][0]-a[0][1],b[1][0]-b[0][1],unit)
        if len(a)!=len(b):
            row['status']='different run count'
        samples.append(row)
    return samples


def seat_check(P,labels,unit):
    if labels is None:
        return None
    region = P[np.isin(labels,['glutes','pelvis'])]
    if len(region)<30:
        return None
    rows = []
    for y in range(int(region[:,2].min()),int(region[:,2].max())+1,5):
        sl = region[np.abs(region[:,2]-y)<=3.5]
        mid = sl[np.abs(sl[:,0])<=4,1]
        if len(sl) and len(mid):
            rows.append(dict(y=y,peak_mm=round(float(sl[:,1].max()*unit),2),
                             recess_mm=round(float((sl[:,1].max()-mid.max())*unit),2)))
    if not rows:
        return None
    return dict(fullest=max(rows,key=lambda r:r['peak_mm']),rows=rows)

def _border(mask):
    edge = np.zeros_like(mask)
    edge[1:,:] |= mask[1:,:]!=mask[:-1,:]
    edge[:,1:] |= mask[:,1:]!=mask[:,:-1]
    out=edge.copy()
    out[1:] |= edge[:-1]
    out[:,1:] |= edge[:,:-1]
    return out


def _clay(z):
    hit = np.isfinite(z)
    # Screen-space normals for the inspection card only, no geometry change.
    depth = np.where(hit,z,0)
    dy,dx = np.gradient(depth)
    lum = (.85 + .42*dx + .6*dy)/np.sqrt(1+dx*dx+dy*dy)
    lum = .26+.68*np.maximum(lum,0)
    return np.where(hit[...,None],lum[...,None]*np.array([.93,.96,.99],np.float32),
                    np.array([.114,.13,.16],np.float32))


def _card(view,img,mask,z,data,offset):
    from lettering import write
    accent = (.36,.83,1.)
    red = (1.,.39,.32)
    white = (.92,.95,.99)
    H,W=mask.shape
    scale = min(.64,760/W)
    x = np.arange(0,W,1/scale).astype(int)
    y = np.arange(0,H,1/scale).astype(int)
    select = np.ix_(y,x)
    src = np.where(mask[...,None],img[...,:3],np.array([.114,.13,.16],np.float32))
    model = _clay(z)
    outline = _border(mask)
    mesh = _border(np.isfinite(z))
    model[outline] = red
    model[mesh] = accent
    model[mesh&outline] = white
    width = max(164,len(x))
    height = len(y)
    card = np.empty((height+68,width*2+420,3),np.float32)
    card[:] = (.064,.076,.103)
    for j,pic in enumerate((src,model)):
        x0 = 12+j*(width+8)+(width-len(x))//2
        card[46:46+height,x0:x0+len(x)] = pic[select]
        write(card, ('SHEET','MESH')[j],x0,19,(red,accent)[j],2)
    label = width*2+36
    write(card,view.upper()+'   /   MM',label,19,white,2)
    if not data['trusted']:
        for i,msg in enumerate(('MASK NOT TRUSTED',data['reason'].split(',')[0],'ADJUST BOX OR TOLERANCE')):
            write(card,msg,label,53+i*24,red if i==0 else white,2)
        return card
    info = data['summary']
    write(card,f"{info['over_5_pct']:g}% OVER 5%   {info['mean_mm']:g} MM AVG",label,47,white,2)
    write(card,'ROW RANGE AND PART / SHEET MM / MESH MM / CHANGE',label,78,accent,1)
    for i,g in enumerate(data['places'][:max(0,(height-66)//42)]):
        pk = g['peak']
        at=99+i*42
        write(card,f"{g['start']}-{g['to']}  {g['part'][:16]}",label,at,white,2)
        write(card,f"{pk['picture_mm']:.1f} / {pk['model_mm']:.1f}   {pk['percent']:+.1f}%",label,at+18,
              red if abs(pk['percent'])>=10 else accent,2)
    return card


def _write_cards(cards,path,budget):
    from kit import save
    from lettering import write
    width=max(900,max(x.shape[1] for x in cards))
    height=sum(len(x) for x in cards)+64+len(cards)*4
    board=np.empty((height,width,3),np.float32)
    board[:]=(.15,.17,.22)
    at=64
    write(board,'DOTSCULPT / SHAPE CHECK',16,14,(1,.97,.91),2)
    write(board,f"{budget['triangles']:,} SCULPT TRIS / {budget['limit']:,} EXPORT LIMIT",16,38,
          (1.,.61,.36) if budget['over'] else (.68,.86,1),2)
    write(board,'RED SHEET',width-300,14,(1.,.39,.32),2)
    write(board,'BLUE MESH',width-154,14,(.36,.83,1.),2)
    write(board,'WHITE SHARED',width-300,38,(.92,.95,.99),2)
    for image in cards:
        x=(width-image.shape[1])//2
        board[at:at+len(image),x:x+image.shape[1]] = image
        at+=len(image)+4
    save(np.ascontiguousarray(board[::-1]),str(path))


def widths(cv, P, T, *, height=1.7, labels=None, parts=(), variations=None,
           meshes=None, budget=150000, picture=None, mode=None):
    """Return JSON-safe results. One canvas unit equals height millimetres."""
    views, cards = {}, []
    total=sum(meshes.values()) if meshes else len(T)
    budget = dict(preferred=100000,target=120000,limit=int(budget),triangles=int(total),over=bool(total>budget),
                  meshes=meshes or {'surface':int(len(T))})
    labels = np.asarray(labels) if labels is not None else None
    if not len(T) or not np.isfinite(P).all():
        raise ValueError('A finite mesh with triangles is required for a sheet check.')
    legs = mode=='humanoid' or (mode is None and any(q.get('name')=='leg' for q in parts))
    lo,hi = 490,905
    if labels is not None:
        leg = P[np.isin(labels,['thigh','shin','leg']),2]
        if len(leg)>30 and np.ptp(leg)>100:
            lo,hi = np.clip(np.percentile(leg,[2,97]),0,999)
    for view,c in cv.items():
        if view not in ('front','side','back'):
            continue
        axis = int(view=='side')
        offset = int(np.floor(min(c.x0,P[:,axis].min()-6)))
        width = int(np.ceil(max(c.x0+c.mask.shape[1]/c.Q,P[:,axis].max()+6)))-offset
        if width>8192:
            views[view]=dict(trusted=False,reason='implausible crop or model width')
            continue
        j = np.rint((np.arange(1001)-c.y0)*c.Q).astype(int)
        i = np.rint((np.arange(width)+offset+.5-c.x0)*c.Q).astype(int)
        good_i = (i>=0)&(i<c.mask.shape[1])
        good_j = (j>=0)&(j<c.mask.shape[0])
        ix = np.ix_(j.clip(0,c.mask.shape[0]-1),i.clip(0,c.mask.shape[1]-1))
        mask = c.mask[ix] & good_i[None,:] & good_j[:,None]
        data = trust(mask,(variations or {}).get(view))
        views[view]=data
        if not data['trusted'] and picture is None:
            continue
        z,tri = render(P,T,view,offset,width)
        model = tri>=0
        if data['trusted']:
            rows, odd = [], []
            for y in range(20,985,5):
                a,b = runs(mask[y]),runs(model[y])
                if len(a)!=len(b):
                    odd.append(dict(y=y,picture=[[u+offset,v+offset] for u,v in a],
                                    model=[[u+offset,v+offset] for u,v in b]))
                for segment,((u,v),(l,r)) in enumerate(paired(a,b)):
                    edge = l if abs(u-l)>abs(v-r) else r-1
                    k = tri[y,edge]
                    name = 'surface' if labels is None else str(labels[T[k,0]])
                    # A run across joined thighs is a valid overlap match, but
                    # its span is not an estimate of one thigh's thickness.
                    joined=len(a)!=len(b) and (
                        sum(max(i,l)<min(j,r) for i,j in a)>1 or
                        sum(max(i,u)<min(j,v) for i,j in b)>1)
                    rows.append(dict(y=y,segment=segment,part=name,joined=joined,
                                     picture=[u+offset,v+offset],model=[l+offset,r+offset],
                                     **_delta(v-u,r-l,height)))
            measured=[x for x in rows if not x['joined']]
            count=len(measured)
            summary=dict(compared=count,joined=len(rows)-count,different_counts=len(odd),
                         mean_mm=round(sum(abs(x['delta_mm']) for x in measured)/max(count,1),2),
                         over_5_pct=round(100*sum(abs(x['percent'])>5 for x in measured)/max(count,1),1),
                         iou=round(float((model&mask).sum()/max(1,(model|mask).sum())),5))
            if not count:
                data.update(trusted=False,reason='no paired sections')
            else:
                data.update(summary=summary, places=regions(rows), unmatched=odd,
                            sections=rows, limbs=cross_sections([mask,model],offset,parts,view,height))
                if legs:
                    data['legs'] = leg_check(mask,model,height,view,lo,hi)
        if picture is not None:
            cards.append(_card(view,c.img[ix],mask,z,data,offset))
    if picture is not None and cards:
        _write_cards(cards,picture,budget)
    return dict(height_m=height,budget=budget,views=views,
                seat=seat_check(P,labels,height) if legs else None)


def save_check(cv,P,T,D,labels=None,parts=(),mode=None,meshes=None,picture=True,budget=None):
    from kit import w,log
    data=widths(cv,P,T,height=D['height'],labels=labels,parts=parts,mode=mode,
                variations=D.get('_stability'),meshes=meshes,budget=budget if budget is not None else D.get('budget',150000),
                picture=w('sheet.png') if picture else None)
    Path(w('widths.json')).write_text(json.dumps(data,indent=1,allow_nan=False)+'\n',encoding='utf-8')
    summary={}
    for view,q in data['views'].items():
        if q['trusted']:
            summary[view]=dict(trusted=True,**q['summary'])
            log(view, q['summary']['over_5_pct'],'% of widths over 5%, mean',q['summary']['mean_mm'],'mm')
        else:
            summary[view]=q
            log(view,'mask not trusted, set tolerance or box:',q['reason'])
    b=data['budget']
    log('triangles:',b['triangles'],'/ budget',b['limit'],'(over)' if b['over'] else '')
    return summary


def rig_mesh():
    import bpy
    import os
    from kit import settings
    c=settings()
    path=Path(os.environ.get('SCULPT_BLEND',c.art))/(c.NAME+'.blend')
    if not path.is_file():
        raise SystemExit(f'Run rig first. Missing {path}')
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
    for obj in bpy.context.scene.objects:
        if obj.type=='ARMATURE':
            obj.data.pose_position='REST'
    bpy.context.view_layer.update()
    graph=bpy.context.evaluated_depsgraph_get()
    V,F,L,meshes=[],[],[],{}
    count=0
    for o in sorted(bpy.context.scene.objects,key=lambda o:o.name):
        if o.type!='MESH' or o.hide_render:
            continue
        obj=o.evaluated_get(graph)
        me=obj.to_mesh()
        try:
            me.calc_loop_triangles()
            x=np.empty(3*len(me.vertices),np.float32)
            f=np.empty(3*len(me.loop_triangles),np.int32)
            me.vertices.foreach_get('co',x)
            me.loop_triangles.foreach_get('vertices',f)
            A=np.array(obj.matrix_world)
            V.append(x.reshape(-1,3)@A[:3,:3].T+A[:3,3])
            F.append(f.reshape(-1,3)+count)
            L.append(np.repeat(o.name,len(me.vertices)))
            count+=len(me.vertices)
            meshes[o.name]=len(me.loop_triangles)
        finally:
            obj.to_mesh_clear()
    if not F:
        raise SystemExit('No visible mesh in rig')
    return np.vstack(V),np.vstack(F),np.concatenate(L),meshes,c.BUDGET


def check_saved(cv,D,parts,target):
    from kit import w
    mode=None
    meshes=None
    budget=None
    if target=='rig':
        X,T,labels,meshes,budget=rig_mesh()
    else:
        with np.load(w(target+'.npz')) as f:
            X,T=f['X'],f['T']
            if target=='reconstruction':
                labels=f['names'][f['part_id']]
                report=Path(w('recognition.json'))
                if report.is_file():
                    mode=json.loads(report.read_text(encoding='utf-8'))['mode']
            else:
                table=np.array([q['name'] for q in parts]+['unknown'])
                if f['lab'].max(initial=-1)>=len(parts):
                    raise SystemExit('Part list changed. Build again.')
                labels=np.full(len(X),len(parts),int)
                labels[T.ravel()]=np.repeat(f['lab'],3)
                labels=table[labels]
                meshes={str(v):int((f['grp']==i).sum()) for i,v in enumerate(f['names'])}
    P=np.c_[X[:,0],X[:,1],D['height']-X[:,2]]*(1000/D['height'])
    return save_check(cv,P,T,D,labels,parts,mode,meshes,budget=budget)
