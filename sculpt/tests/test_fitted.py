"""blender -b --factory-startup --python-exit-code 1 --python tests/test_fitted.py -- . .
Tests use an original curved, two-lobed surface with a known hollow.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'skills'/'game-ready-character'/'scripts'))
import fitted
import sheets


def test():
    # A torso with a hollow, uniform along the top half, tapered at the waist.
    theta=np.linspace(0,2*np.pi,96,endpoint=False)
    y=np.arange(175,360,2.5)
    Y,A=np.meshgrid(y,theta,indexing='ij')
    X=75*np.sin(A)
    Z=-46*np.cos(A)-20*np.exp(-((abs(X)-28)/19)**2)*np.clip(np.cos(A),0,1)
    P,T=sheets.skin(np.stack((X,Z,Y),axis=2),False,True,False)
    T=sheets.outward(P,T,[0,0,260])
    args=(P,T,np.zeros(len(T),int),np.zeros(len(P),int),['body'],[dict(name='torso')])
    before=P.copy()
    for mode in (dict(rows=[188,349]),dict(dots=[[-55,210],[0,232],[55,210],[55,312],[-55,312]])):
        panel=dict(kind='fitted',on=['torso'],name='knit top',thick=1.5,taut=.95,hem=1.25,
                   seams=[[[-25,275],[0,282],[25,275]]],**mode)
        assert not fitted.validate(panel)
        V,F=fitted.make(panel,*args)
        assert np.isfinite(V).all() and panel['_bridge']>6.
        assert panel['_hem_count']==(2 if 'rows' in mode else 1)
        E=np.sort(np.stack([F,F[:,[1,2,0]]],axis=-1),axis=2).reshape(-1,2)
        _,count=np.unique(E,axis=0,return_counts=True)
        assert (count==2).all()
        A,B,C=V[F].transpose(1,0,2)
        assert np.min(np.linalg.norm(np.cross(B-A,C-A),axis=1))>1.e-8
        assert np.array_equal(P,before)
        alt=dict(panel,taut=0)
        fitted.make(alt,*args)
        assert alt['_bridge']==0
        print(panel['name'],len(F),'triangles,',panel['_hem_count'],'hems, bridge',round(panel['_bridge'],2))
    assert fitted.validate(dict(name='bad',rows=[100,20],on='torso'))
    assert fitted.validate(dict(name='bad',rows=[20,100],on='torso',taut=2))
    try:
        fitted.make(dict(panel,on=['unknown']),*args)
    except ValueError as ex:
        assert 'no body' in str(ex)
    else:
        raise AssertionError('missing owner accepted')
    print('fitted: all fine')


if __name__=='__main__':
    test()
