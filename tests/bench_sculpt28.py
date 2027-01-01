"""Read-only local acceptance harness. Append mesh copies into an empty factory session."""
import sys,hashlib,json,time,statistics,base64
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import boot26
import bpy
import numpy as np
from paintdrop import live,sculpt28,proof28
ROOT=Path(sys.argv[sys.argv.index('--')+1]).resolve()
OUT=Path(sys.argv[sys.argv.index('--')+2]).resolve()
OUT.mkdir(parents=True,exist_ok=True)
data={}
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def recovery(obj,d,anchor):
    """Introduce a known localized error on a disposable head, never on the artist file."""
    m=obj.data
    xyz=lambda:live.array(m.vertices,'co',3)
    original=xyz()
    blocks=sculpt28.keys(m)
    def all_keys():
        return [live.array(b.data,'co',3) for b in blocks]
    center=np.asarray(anchor,'f')
    # Select the skin surface at the left peak of the upper lip, away from the mouth seam.
    center=original[np.argmin(np.square(original-(center+[.004,0,.005])).sum(1))]
    print('LIP AIM',center)
    r2=np.square(original-center).sum(1)
    delta=np.zeros_like(original)
    delta[:,1]=.00085*np.exp(-r2/.000013)
    delta[r2>.0065**2]=0
    for k,a in zip(blocks,all_keys()):
        k.data.foreach_set('co',(a+delta).ravel())
    m.vertices.foreach_set('co',(original+delta).ravel())
    m.update()
    before=xyz()
    prior=all_keys()
    def save(label,result):
        (OUT/(label+'.png')).write_bytes(base64.b64decode(result['data']))
        report=json.loads(result['note'])
        (OUT/(label+'.json')).write_text(json.dumps(report,indent=2))
        print('RECOVERY',label,report['state'],report.get('blockers'),report.get('warnings'))
        return report
    simple=dict(forward='+Y',views=d['views'],include=d['include'],size=256,
                protect='front',focus=center.tolist(),crop=[.36,.36,.64,.64],max_mm=3)
    simple['expressions']=['blink','open','smile']
    initial=live.dispatch(dict(action='sculpt_review',object=obj.name,design=simple))
    spec=dict(steps=[dict(op='move',center=(center+[0,.00085,0]).tolist(),radius=.0065,
                          offset=[0,-.0008,0],lock='xz')],
              findings=[dict(region='lips',observed='Profile projects past the approved form',
                     cause='Extra depth in lip center',preserve='Front smile outline',check='Profile and expression keys')])
    proposal=lambda job:live.dispatch(dict(action='sculpt_preview',job=job,design=spec))
    review=json.loads(initial['note'])
    candidate=save('Lip_correction',proposal(review['job']))
    moving=dict(motion_view='three_quarter',crop=[.24,.24,.76,.76])
    motion_check=save('Lip_expressions',live.dispatch(dict(action='proof',job=candidate['job'],design=moving)))
    assert candidate['job']==motion_check['job']
    assert np.array_equal(before,xyz())
    if '--verify-rollback' not in sys.argv:
        return
    assert motion_check['state']=='ready'
    output=live.dispatch(dict(action='apply',confirmed=True,job=candidate['job'],
                         design=dict(verdict='Profile recovery verified against known synthetic offset, front locked')))
    assert output['state']=='applied'
    changed=xyz()
    assert np.array_equal(before[:,[0,2]],changed[:,[0,2]])
    def rms(v):
        diff=v[delta[:,1]>0,1]-original[delta[:,1]>0,1]
        return float(np.sqrt(np.mean(diff**2))*1000)
    error=max(float(np.abs((b-a)-(changed-before)).max()) for a,b in zip(prior,all_keys()))
    print('ERROR',error,rms(before),rms(changed))
    assert error<1.e-6 and rms(changed)<rms(before)
    undo=live.dispatch(dict(action='rollback',confirmed=True,job=candidate['job']))
    assert undo['state']=='reverted' and np.array_equal(before,xyz())
    assert all(np.array_equal(a,b) for a,b in zip(prior,all_keys()))
    data['recovery']=dict(changed=output['changed'],rms_before_mm=rms(before),rms_after_mm=rms(changed),
        protected_xz_drift_mm=0,relative_error_mm=1000*error,exact_rollback_keys=len(prior))

def run(name,path,target,parts,ref,forward,face=False):
    boot26.empty()
    sculpt28.close()
    source=ROOT/path
    sha=digest(source)
    with bpy.data.libraries.load(str(source)) as (old,new):
        wanted=[n for n in old.objects if n==target or n in parts]
        new.objects=wanted.copy()
    for o in new.objects:
        if o.type=='MESH':
            bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.update()
    obj=bpy.context.scene.objects[target]
    m=obj.data
    print('OBJECT',target,'users',m.users,'keys',[(k.name,k.lock_shape) for k in sculpt28.keys(m)])
    print('OBJECTS',wanted)
    d=dict(character=name.split('_')[0],forward=forward,include=[o for o in wanted if o!=target],
           views=['front','side','three_quarter'],size=224,anatomy='human',protect='front',shared=True)
    if face:
        d['eyes']=[n for n in wanted if n.startswith('Shared Eye')]
    if ref:
        file=str(ROOT/'references/champions'/ref)
        d['references']={v:dict(path=file,crop=[n/3,0,(n+1)/3,1]) for n,v in enumerate(['front','side'])}
    timing=[]
    for i in range(6):
        start=time.perf_counter()
        proof=live.dispatch(dict(action='sculpt_review',object=target,design=d,detail=True))
        timing.append(round((time.perf_counter()-start)*1000,2))
        result=json.loads(proof['note'])
        if not i:
            (OUT/(name+'.png')).write_bytes(base64.b64decode(proof['data']))
            (OUT/(name+'.json')).write_text(json.dumps(result,indent=2))
            print('MARKS',result.get('face',{}).get('anchors',{}))
        assert result['state']=='awaiting_review'
    data[name]=dict(sha256=sha,object=target,proof_ms=timing,warm_median_ms=statistics.median(timing[1:]),
                    triangles=len(m.loop_triangles),revision=result['revision'])
    print('TIME',data[name])
    if name=='Elizabeth_Huntress':
        recovery(obj,d,result['face']['anchors']['lip_centre'])
    assert digest(source)==sha

for skin in ['The Huntress','The Hunted']:
    run('Elizabeth_'+skin[4:], 'art/elizabeth/0.3.4/work/Elizabeth.blend','Shared Head | '+skin,
        [n+' | '+skin for n in ['Shared Eye.L','Shared Eye.R','Brows','Lashes']],
        'elizabeth/'+skin+('/elizabeth_costume_head.png' if skin=='The Huntress' else '/elizabeth_the_hunted_costume_head.png'),'+Y',True)
run('Draken_body','art/draken/Draken.blend','Killer • Body',[],None,'-Y')
(OUT/'timing.json').write_text(json.dumps(data,indent=2))
