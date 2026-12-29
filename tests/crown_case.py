"""A fresh reconstruction compared at the same scale with the fixed polish fixture."""
import json
from pathlib import Path

import numpy as np


def compare(bench):
    from mathutils.bvhtree import BVHTree
    root, output = bench['root'], bench['output']
    folder = root/'branch-test'/'work'
    old = root/'leshra'/'work'
    h,w = 300,600
    with np.load(old/'canvas.npz') as sheet:
        mask = sheet['front_mask']
        x = np.rint((np.arange(w)-300.-sheet['front_x0'])*sheet['front_Q']).astype(int)
        y = np.rint((np.arange(h)-sheet['front_y0'])*sheet['front_Q']).astype(int)
        goal = mask[np.ix_(y.clip(0,len(mask)-1),x.clip(0,mask.shape[1]-1))]
        goal[:,(x<0)|(x>=mask.shape[1])] = False
    frames = []
    scores = {}
    for key,work in (('010',old),('011',folder)):
        with np.load(work/'reconstruction.npz') as a:
            v,f = a['X'],a['T']
            tines = len([n for n in a['names'] if n.startswith('antler.')])
        tree = BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
        normals = np.zeros_like(v)
        a,b,c = v[f].transpose(1,0,2)
        n = np.cross(b-a,c-a)
        for i in range(3):
            np.add.at(normals,f[:,i],n)
        normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-8)
        hit = np.zeros_like(goal,bool)
        frame = np.full((h,w,3),[.08,.09,.12],'f')
        for j in range(h):
            for i in range(w):
                pos,_,face,_ = tree.ray_cast(((i-300)*.002286,-3,(1000-j)*.002286),(0,1,0))
                if face is not None:
                    hit[j,i] = True
                    q = normals[f[face]].mean(0)
                    light = np.clip(.56 + q @ [-.37,-.24,.43],.17,1.)
                    frame[j,i] = light*np.array([.89,.90,.97])
        frames.append(frame)
        top = slice(0,145)
        iou = (hit[top]&goal[top]).sum()/(hit[top]|goal[top]).sum()
        e = np.sort(f[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1)
        _,counts = np.unique(e,axis=0,return_counts=True)
        scores[key] = dict(iou=round(float(iou),4),branches=tines,
                           irregular_edges=int((counts!=2).sum()),triangles=len(f),
                           export=json.loads((work/'export_budget.json').read_text())['triangles'])
    bench['write_rgb']('crown.png',np.column_stack(frames))
    (output/'crown.json').write_text(json.dumps(scores,indent=2))
    print('Measured crown',scores)
    if scores['011']['iou']<=scores['010']['iou'] or scores['011']['irregular_edges']:
        raise AssertionError('Inspect crown trace')


def section(output):
    path = Path(output)/'crown.json'
    if not path.exists():
        return ''
    scores = json.loads(path.read_text())
    a,b = scores['010'],scores['011']
    return f"""<h3>Fresh reconstruction from the same artwork</h3>
<p>Front silhouette overlap across the upper 14.5% of the figure improved from
{a['iou']:.1%} to {b['iou']:.1%}. Both traces below use the same scale.</p>
<figure><img style="width:100%" src="011/crown.png" alt="Original broad head on left and traced antlers on right">
<figcaption>Left · 0.1.0 &nbsp;&nbsp; Right · 0.1.1</figcaption></figure>
<p>The new trace estimates depth and mirrors {b['branches']} branches per side. Check side depth and finer
details by hand. The editable sculpt has {b['triangles']:,} triangles and the
<a href="branch-test/work/reconstruction.glb">GLB</a> has {b['export']:,}. The
<a href="branch-test/work/reconstruction.blend">Blender file</a> is an automatic first pass.</p>"""
