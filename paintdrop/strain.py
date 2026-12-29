"""Rest-space compensators from a small local skinning simulation, without posing the scene."""
import numpy as np
from mathutils import Matrix
from . import forms


def solve(obj,bone,axis,angle,v,faces,envelope,base,limit,cycles=24):
    # Aggregate descendants, keeping a constant rest pivot. Mirror helper
    # weights that remain on the pelvis or chest are intentionally excluded.
    groups={g.index for child in [bone]+list(bone.children_recursive)
            if (g:=obj.vertex_groups.get(child.name)) is not None}
    w=np.array([sum(g.weight for g in p.groups if g.group in groups)
                for p in obj.data.vertices]).clip(0,1)
    pivot=np.array(bone.head_local)
    rot=np.array(Matrix.Rotation(angle,3,axis))
    jac=np.eye(3)+(rot-np.eye(3))*w[:,None,None]
    def pose(q):
        return np.einsum('nij,nj->ni',jac,q-pivot)+pivot
    edges=forms.field(obj.data.edges,'vertices',2,'i')
    a,b=edges[(envelope[edges].max(1)>.001)].T
    rest=np.linalg.norm(v[a]-v[b],axis=1)
    if not len(rest):
        return base
    a,b,rest=a[rest>1.e-7],b[rest>1.e-7],rest[rest>1.e-7]
    moving=envelope[:,None]
    start=pose(v+base)
    q=start.copy()
    def lengths(p):
        r=p[a]-p[b]
        return r,np.maximum(1.e-9,np.linalg.norm(r,axis=1))
    def cost(p):
        err=np.abs(np.log(np.maximum(lengths(p)[1]/rest,1.e-6)))
        return float(np.mean(np.maximum(0,err-.17)**2))
    prior=cost(pose(v))
    # Project overly stretched/compressed edges towards their rest lengths.
    # Give short crease edges comparable influence to long quad diagonals.
    j=np.concatenate([a,b])
    rel=np.clip(np.median(rest)/rest,.35,4)
    den=np.maximum(1.,np.bincount(j,np.tile(rel,2),minlength=len(v)))[:,None]
    for _ in range(cycles):
        r,d=lengths(q)
        err=(d-rest)
        pull=r*((err-.04*rest*np.tanh(err/(.04*rest)))*rel/d)[:,None]
        avg=np.column_stack([np.bincount(j,np.concatenate([-col,col]),minlength=len(v)) for col in pull.T])/den
        delta=(q-start)*.975+.84*avg*moving
        q=start+delta*np.minimum(1,limit*moving/np.maximum(1.e-10,np.linalg.norm(delta,axis=1,keepdims=True)))
    # A rotation blend at these angles has a nonsingular inverse.
    active=np.flatnonzero(envelope>.001)
    result=base.copy()
    result[active]+=np.linalg.solve(jac[active],(q-start)[active,:,None])[:,:,0]
    score=cost(pose(v+result))
    if not np.isfinite(result).all() or score>=prior:
        return np.zeros_like(base)
    return result
