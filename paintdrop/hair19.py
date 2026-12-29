"""Compress the face-normal depth of a groom without scaling its silhouette."""
import numpy as np
from . import clothing, forms
from .tailor import number
from .portrait import bounded


def spread(v,d,cell):
    """Splat motion onto a small lattice. Adjacent strands move together
    across topological gaps, even when their meshes are disconnected."""
    pos=(v-v.min(0))/cell+1
    size=np.ceil(pos.max(0)).astype(int)+2
    if np.prod(size.astype(float))>500000:return d
    start=pos.astype(int)
    fract=pos-start
    keys=[]
    out=np.zeros((int(np.prod(size)),4),float)
    values=np.column_stack([d,np.ones(len(d))])
    for corner in np.ndindex(2,2,2):
        index=np.ravel_multi_index((start+corner).T,size)
        w=np.prod(np.where(corner,fract,1-fract),axis=1)
        keys.append((index,w))
        np.add.at(out,index,values*w[:,None])
    out=out[:,:3]/np.maximum(out[:,3:],1.e-10)
    return sum(out[i]*w[:,None] for i,w in keys)


def fit(obj,spec,apply):
    head=clothing._mesh(spec['head_mesh'])
    if clothing._rig(head)!=clothing._rig(obj):
        raise ValueError('Use the same rest rig for hair and head')
    tree=forms.guide(obj,head)
    v=forms.coords(obj)
    f=forms.faces(obj)
    mm=1000*clothing._scale(obj)
    clearance=number(spec,'gap_mm',3.,.2,25)/mm
    cap=number(spec,'limit_mm',10,.1,30)/mm
    strength=number(spec,'strength',.38,.01,1.)
    weight=forms.bounds(obj,v,dict(action='hair_depth',design=spec))
    positions=np.array([tree.find_nearest(p)[0][:] for p in v])
    offset=v-positions
    distance=np.linalg.norm(offset,axis=1)
    normals=offset/np.maximum(distance,1.e-9)[:,None]
    # A continuous field keeps broad clumps and the hairline intact across
    # ears and temples. Fade before reaching a dangling tip or a cowlick.
    w=weight*forms.ramp(80,45,distance*mm)
    w*=1-.9*forms.ramp(.32,.96,abs(normals[:,2]))
    gap=np.maximum(distance-clearance,0)
    amount=np.minimum(cap,gap*strength)*w
    move=-normals*amount[:,None]
    # Shrink strand thickness along the face normal while retaining width.
    # Keep motion continuous at the scalp and preserve zero-weight vertices.
    near=np.column_stack([forms.smooth(q,f,6) for q in v.T])
    squeeze=np.clip(((near-v)*normals).sum(1),-cap,cap)
    move=spread(v,move,14/mm)+.6*strength*normals*squeeze[:,None]
    move*=forms.ramp(clearance+2/mm,clearance+12/mm,distance)[:,None]
    length=np.linalg.norm(move,axis=1)
    limit=np.minimum(cap,gap*.74)*weight*forms.ramp(80,45,distance*mm)
    move*=np.minimum(1,limit/np.maximum(length,1.e-10))[:,None]
    move[(move*offset).sum(1)>=0]=0
    initial=set(forms.tree(v,f).overlap(tree))
    for _ in range(12):
        move=bounded(v,f,move)
        extra=set(forms.tree(v+move,f).overlap(tree))-initial
        if not extra:break
        move[np.unique(f[[a for a,b in extra]])]*=.35
    else:raise ValueError('New contact with scalp. Use a smaller strength or protect roots.')
    changed=np.linalg.norm(move,axis=1)*mm>.01
    if not changed.any():raise ValueError('No hair near this guide with room to compress')
    after=np.array([tree.find_nearest(p)[3] for p in (v+move)[changed]])
    def stats(values):return np.percentile(values*mm,[50,90]).round(3).tolist()
    result=dict(vertices=int(changed.sum()),median_p90_mm=[stats(distance[changed]),stats(after)],
                max_move_mm=round(float(np.linalg.norm(move,axis=1).max()*mm),3),
                new_head_intersections=len(extra),space='rest')
    if apply:result['layer']=forms.key(obj,move,'Hair depth')
    return result
