"""Run inside Blender. Verify that saved regions, quad topology and GLB survive.
blender -b --factory-startup --python-exit-code 1 --python tests/verify_reconstruction.py -- project [...]
Optional project/probes.json contains [view, column, row, expected_label] samples.
"""
import json
from pathlib import Path
import struct
import sys
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree


def check(folder):
    path = folder/'work'
    info = json.loads((path/'recognition.json').read_text(encoding='utf-8'))
    with (path/'reconstruction.glb').open('rb') as stream:
        magic,ver,size,n,chunk = struct.unpack('<4sIII4s',stream.read(20))
        assert magic==b'glTF' and ver==2 and size==(path/'reconstruction.glb').stat().st_size and chunk==b'JSON'
        gltf = json.loads(stream.read(n))
    base = next(m for m in gltf['meshes'] if m.get('name')=='DotSculpt')
    assert all({'COLOR_0','POSITION','NORMAL'}<=f['attributes'].keys() for f in base['primitives'])
    actual={m['name']:sum(gltf['accessors'][f['indices']]['count'] for f in m['primitives'])//3 for m in gltf['meshes']}
    if 'export' in info:
        assert actual==info['export']['meshes']
        assert 0<sum(actual.values())==info['export']['triangles']<=info['export']['limit']<=150000
        assert actual['DotSculpt']<=info['triangles']
    else:
        assert actual['DotSculpt']==info['triangles']
    for key,settings in info.get('materials',{}).items():
        if not settings['faces']:
            continue
        mat = next(m for m in gltf['materials'] if m.get('name')=='DotSculpt '+key)
        assert 'normalTexture' in mat and 'metallicRoughnessTexture' in mat['pbrMetallicRoughness']
        if settings.get('binding_hems',settings['rolled_hems']):
            assert any(m.get('name')=='DotSculpt '+key+'_binding' for m in gltf['materials'])
    bpy.ops.wm.open_mainfile(filepath=str(path/'reconstruction.blend'))
    obj = bpy.data.objects['Reconstruction']
    me = obj.data
    assert not me.validate(verbose=True,clean_customdata=False)
    assert len(me.polygons)==info['quads']+info['remaining_triangles']
    assert all(p['name'] in obj.vertex_groups for p in info['parts'])
    assert me.attributes['part_confidence'].domain=='POINT'
    labels = np.empty(len(me.vertices),np.int32)
    me.attributes['part_id'].data.foreach_get('value',labels)
    with np.load(path/'reconstruction.npz') as data:
        assert np.array_equal(labels,data['part_id'])
        names = data['names']
        X = data['X']
        assert np.isfinite(X).all() and np.isfinite(data['confidence']).all()
        assert data['confidence'].min()>=0 and data['confidence'].max()<=1
    tris = np.empty((len(me.loop_triangles),3),np.int32)
    me.loop_triangles.foreach_get('vertices',tris.ravel())
    assert len(tris)==info['triangles']
    p,q,r = X[tris].transpose(1,0,2)
    area = np.linalg.norm(np.cross(q-p,r-p),axis=1)
    assert np.min(area)>0
    tree = BVHTree.FromPolygons(X.tolist(),tris.tolist(),all_triangles=True)
    tests = []
    samples = folder/'probes.json'
    if samples.exists():
        scale = json.loads((folder/'dots.json').read_text())['height']/1000
        for v,u,y,expect in json.loads(samples.read_text()):
            origin = {'front':[u,-3000,1000-y],'back':[u,3000,1000-y],'side':[3000,u,1000-y]}
            direction = {'front':[0,1,0],'back':[0,-1,0],'side':[-1,0,0]}
            _,_,i,_ = tree.ray_cast(np.array(origin[v])*scale,direction[v])
            got = str(names[np.bincount(labels[tris[i]]).argmax()]) if i is not None else 'miss'
            tests.append(dict(view=v,column=u,row=y,expected=expect,actual=got))
    result = dict(verified=True,probes=tests,measured_height_m=float(np.ptp(X[:,2])),
                  min_triangle_area_mm2=float(area.min()*5.e5),quads=info['quads'],
                  triangles=info['remaining_triangles'])
    (path/'verification.json').write_text(json.dumps(result,indent=2))
    print(folder.name,'verified',info['quads'],'quads,',
          sum(t['expected']==t['actual'] for t in tests),'of',len(tests),'label probes.',
          [t for t in tests if t['expected']!=t['actual']])


if __name__=='__main__':
    for name in sys.argv[sys.argv.index('--')+1:]:
        check(Path(name).resolve())
