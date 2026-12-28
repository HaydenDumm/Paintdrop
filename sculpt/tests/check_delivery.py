"""Check actual reconstruction GLBs against their editable surfaces, using Blender.
blender -b --factory-startup --python-exit-code 1 -P tests/check_delivery.py -- output.json project ...
The files contain one main object at the origin and optional separate edge trim.
"""
import json
from pathlib import Path
import struct
import sys
import tempfile

import numpy as np


def geometry(path):
    with path.open('rb') as f:
        magic,ver,size,n,tag=struct.unpack('<4sIII4s',f.read(20))
        assert magic==b'glTF' and ver==2 and tag==b'JSON'
        data=json.loads(f.read(n))
        count,tag=struct.unpack('<I4s',f.read(8))
        assert tag==b'BIN\0'
        buf=f.read(count)
        assert len(buf)==count and f.tell()==size

    def array(i):
        a=data['accessors'][i]
        b=data['bufferViews'][a['bufferView']]
        dtype=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
        k={'VEC3':3,'SCALAR':1}[a['type']]
        offset=b.get('byteOffset',0)+a.get('byteOffset',0)
        return np.ndarray((a['count'],k),dtype=dtype,buffer=buf,offset=offset,
                          strides=(b.get('byteStride',dtype.itemsize*k),dtype.itemsize))
    for node in data['nodes']:
        if 'mesh' not in node:
            continue
        assert not set(node).intersection(('translation','rotation','scale','matrix'))
        mesh=data['meshes'][node['mesh']]
        pts,faces=[],[]
        offset=0
        for p in mesh['primitives']:
            assert p.get('mode',4)==4
            x=array(p['attributes']['POSITION'])
            t=array(p['indices']).astype(np.int64).reshape(-1,3)
            assert np.isfinite(x).all() and t.max()<len(x)
            pts.append(x)
            faces.append(t+offset)
            offset+=len(x)
        # Accessors split at UVs, sharp normals and materials. Only weld exact twins.
        x,ids=np.unique(np.vstack(pts),axis=0,return_inverse=True)
        tri=ids.ravel()[np.vstack(faces)]
        yield node['name'], x[:,[0,2,1]]*[1,-1,1],tri


def topology(x,t):
    edges=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    _,counts=np.unique(edges[:,0]*len(x)+edges[:,1],return_counts=True)
    a,b,c=x[t].transpose(1,0,2)
    area=np.linalg.norm(np.cross(b-a,c-a),axis=1)*5e5
    return dict(triangles=len(t),boundary=int((counts==1).sum()),
                nonmanifold=int((counts>2).sum()),degenerate=int((area<=1e-10).sum()),
                smallest_mm2=float(area.min()))


def distance(src,x,t):
    from mathutils.bvhtree import BVHTree
    b=BVHTree.FromPolygons(x.tolist(),t.tolist(),all_triangles=True)
    pts=src[np.linspace(0,len(src)-1,min(len(src),8192),dtype=int)]
    d=np.array([b.find_nearest(v)[3] for v in pts.tolist()])*1000
    return dict(samples=len(d),mean_mm=float(d.mean()),p95_mm=float(np.percentile(d,95)),max_mm=float(d.max()))


def check(project):
    w=project/'work'
    source=np.load(w/'reconstruction.npz',allow_pickle=False)
    a,b=source['X'],source['T']
    report=json.loads((w/'recognition.json').read_text(encoding='utf-8'))
    result={'objects':{},'source_boundary_edges':report['boundary_edges']}
    for name,x,t in geometry(w/'reconstruction.glb'):
        result['objects'][name]=topology(x,t)
        if name!='Reconstruction':
            continue
        result['source_to_glb']=distance(a,x,t)
        result['glb_to_source']=distance(x,a,b)
        if project.name=='Demo':
            sys.path.insert(0,str(Path(__file__).resolve().parent))
            from body_benchmark import measure
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)
                (p/'work').mkdir()
                np.savez(p/'work'/'base.npz',X=x,T=t)
                measure(p)
                result['development']=json.loads((p/'distances.json').read_text())
    assert 'glb_to_source' in result
    total=sum(q['triangles'] for q in result['objects'].values())
    meta=json.loads((w/'export_budget.json').read_text(encoding='utf-8'))
    assert total==meta['triangles'] and total<=meta['limit']<=150000
    return result


if __name__=='__main__':
    dst,*projects=map(Path,sys.argv[sys.argv.index('--')+1:])
    data={}
    for project in projects:
        data[project.name]=check(project)
        print(project.name,data[project.name],flush=True)
        dst.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    for q in data.values():
        for name,o in q['objects'].items():
            # Multi-layer authored garments can be intentionally open sheets.
            assert o['nonmanifold']==o['degenerate']==0, (name,o)
            if o['boundary']:
                assert name=='Reconstruction' and q['source_boundary_edges']>0, (name,o)
