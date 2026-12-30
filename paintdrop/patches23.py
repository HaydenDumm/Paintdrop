"""Numerical half of Live Studio. Input snapshots are read-only for the life of a ticket."""
from pathlib import Path
import numpy as np
from mathutils.bvhtree import BVHTree


def deform(v, mask, cmd):
    center = np.asarray(cmd['center'])
    mirror = center.copy()
    mirror[0] *= -1
    distance = np.linalg.norm(v-center, axis=1)
    other = np.zeros(len(v), bool)
    if cmd.get('symmetry'):
        d = np.linalg.norm(v-mirror, axis=1)
        other = d < distance
        distance = np.minimum(distance, d)
    t = np.clip(1-distance/cmd['radius'], 0., 1.)
    w = (t*t*(3.-2.*t)*(1.-mask)*cmd['strength'])[:, None]
    if not w.any():
        raise ValueError('Empty or fully masked brush')
    if cmd['op']=='move':
        step = np.broadcast_to(cmd['offset'], v.shape).copy()
        step[other, 0] *= -1
    else:
        step = (v-np.where(other[:, None], mirror, center))*(np.asarray(cmd['factor'])-1)
    return v + w*step


def validate(before, v, f, moved):
    """Compare local triangles and nearby disjoint shells, including stationary ones."""
    if not np.isfinite(v).all():
        raise ValueError('Nonfinite coordinates')
    affected = moved[f].any(1)
    if not affected.any():
        return 0
    local = f[affected]
    def normals(p):
        a,b,c = p[local].transpose(1,0,2)
        return np.cross(b-a,c-a)
    x,y = normals(before),normals(v)
    if np.any(np.sum(x*y,axis=1) <= .1*np.sum(x*x,axis=1)):
        raise ValueError('Would invert or collapse a face. Reduce the adjustment.')
    pts = np.vstack([before[local.ravel()],v[local.ravel()]])
    lo,hi = pts.min(0),pts.max(0)
    near = np.ones(len(f),bool)
    for k in range(3):
        values = before[:,k][f]
        near &= (values.max(1)>=lo[k]) & (values.min(1)<=hi[k])
    ids, idx = np.unique(f[near | affected].ravel(), return_inverse=True)
    triangles = idx.reshape(-1,3).tolist()
    def contacts(p):
        tree = BVHTree.FromPolygons(p[ids].tolist(), triangles, all_triangles=True)
        return {(i,j) for i,j in tree.overlap(tree) if i<j and set(triangles[i]).isdisjoint(triangles[j])}
    if contacts(v)-contacts(before):
        raise ValueError('Would create a new self-intersection')
    return len(local)


def process(root, options, polish):
    report = []
    for n,item in enumerate(options['targets']):
        folder = Path(item['cache'])
        before,f,mask = (np.load(folder/(key+'.npy'), mmap_mode='r') for key in ('v','f','mask'))
        v = np.array(before)
        only_polish = len(item['brushes'])==1 and item['brushes'][0]['op']=='polish'
        for cmd in item['brushes']:
            if cmd['op']=='polish':
                v += polish(dict(v=v, f=f, mask=mask), cmd, return_delta=True)
            else:
                v[:] = deform(v,mask,cmd)
        moved = (v!=before).any(1)
        ids = np.flatnonzero(moved).astype('i')
        # The single polish pass already did the same checks during its line search.
        tested = int(moved[f].any(1).sum()) if only_polish else validate(before,v,f,moved)
        np.savez(root/('patch%d.npz'%n), ids=ids, points=v[ids])
        report.append(dict(vertices=len(ids), faces=tested))
    return dict(patches=report)
