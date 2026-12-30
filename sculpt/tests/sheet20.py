"""Small deterministic character-sheet checks in the Blender Python runtime."""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'skills/game-ready-character/scripts'))
import atlas19, branches, envelope20, recognition, response20


def main():
    mask=np.zeros((115,144),bool)
    mask[3:80,10:26]=True
    mask[15:80,70:92]=True
    side=SimpleNamespace(mask=mask,Q=1.,x0=-48,y0=0,x1=96)
    paths=[[(0,90,4),(10,16,3)],[(0,90,4),(40,3,3)]]
    pair=branches.profile(side,paths,95.)
    assert pair[0][0][1]>0 and pair[1][0][1]<0
    assert not branches.profile(None,paths,95.)
    assert not branches.profile(side,[[(0,90,4),(10,60,3)]]*2,95.)
    assert envelope20.overlap(mask,mask)==1 and envelope20.overlap(mask,~mask)==0
    xyz=np.array([[0.,10.,0.],[24.,10.,0.],[0.,10.,24.],[0.,-10.,0.],[24.,-10.,0.],[0.,-10.,24.]])
    tri=np.array([[0,2,1],[3,5,4]],dtype=int)
    score=atlas19.depth_field(xyz,tri)(0,-1)
    assert not score[:3].any() and score[3:].min()>.99
    labels=np.array(['eye','head','foot','torso','skirt','hair.temple'])
    fields=response20.fields(xyz,tri,labels)
    assert np.isfinite(fields).all() and fields[0,0]<fields[1,0]<fields[4,0]
    assert np.allclose(fields[:,1],0.)
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'recognition.json'
        path.write_text('{"maps": false, "multiview": false}')
        assert not recognition.config(folder,{})['maps']
        path.write_text('{"maps": "false"}')
        try:recognition.config(folder,{})
        except ValueError:pass
        else:raise AssertionError('Invalid map switch')
    print('sheet20: all fine')


if __name__=='__main__':main()
