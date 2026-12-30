"""Run with blender -b --factory-startup --python-exit-code 1 -P tests/test_passes22.py.
improve, brief and lesson with stand-in modules on a synthetic head. No character files, no user settings."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types

import bpy
import numpy as np


def refuse(call, words):
    try:
        call()
    except ValueError as error:
        assert words in str(error),str(error)
        return
    raise AssertionError('should have been refused: '+words)


def coords(obj):
    out=np.empty(len(obj.data.vertices)*3,np.float32)
    obj.data.vertices.foreach_get('co',out)
    return out


def scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    made={}
    for name,size,where in (('Head',.12,(2,0,1.6)),('Hair',.13,(2,0,1.62)),('Eye',.012,(2.03,-.11,1.62)),('Lash',.013,(2.03,-.11,1.62))):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16,ring_count=8,radius=size,location=where)
        obj=bpy.context.object
        obj.name=obj.data.name=name
        made[name]=obj
    for name in ('Head','Lash'):
        made[name].shape_key_add(name='Basis')
        made[name].shape_key_add(name='open').data[3].co.z-=.01
    # A lash follows the lid through the head's key block.
    curve=made['Lash'].data.shape_keys.key_blocks['open'].driver_add('value')
    var=curve.driver.variables.new()
    var.targets[0].id_type='KEY'
    var.targets[0].id=made['Head'].data.shape_keys
    var.targets[0].data_path='key_blocks["open"].value'
    curve.driver.expression='var'
    made['Head'].vertex_groups.new(name='head').add([1,2],.5,'REPLACE')
    return made


class Stage:
    """Stand-ins: the faults and what every repair does to them."""

    def __init__(self, module, faults, effects):
        self.faults,self.effects,self.sent=dict(faults),effects,[]
        self.extra=0
        for name,run in (('check22',self.check),('scalp22',self.fix),('face22',self.fix)):
            fake=types.ModuleType(module.__name__+'.'+name)
            fake.run=run
            sys.modules[fake.__name__]=fake
            setattr(module,name,fake)

    FIX={'fringe_gap':('hair_fit',{'mode':'fringe'}),'floating_root':('hair_fit',{'mode':'roots'}),
         'no_teeth':('mouth',{'parts':['teeth','bag']}),'hole':None}

    def check(self, action, design):
        assert action=='face_check' and 'passes' not in design
        self.saw=design
        rows=[]
        for name,severity in self.faults.items():
            if severity>0:
                fix=self.FIX[name]
                rows.append({'id':name,'severity':severity,'value':severity*20,'limit':8,'unit':'mm','where':[0,0,0],
                             'fix':{'action':fix[0],'design':fix[1]} if fix else None,'note':''})
        rows.sort(key=lambda r:-r['severity'])
        return {'ok':not any(r['severity']>.1 for r in rows),'score':max(0,100-30*sum(self.faults.values())+self.extra),
                'faults':rows,'metrics':{}}

    def fix(self, action, design):
        self.sent.append((action,design))
        fault=next(k for k,v in self.FIX.items() if v and v[0]==action and all(design.get(a)==b for a,b in v[1].items()))
        return self.effects[fault](self,design)


def main():
    assert bpy.app.background
    pack=types.ModuleType('pd_passes_test')
    pack.__path__=[str(Path(__file__).resolve().parents[1]/'paintdrop')]
    sys.modules[pack.__name__]=pack
    passes=importlib.import_module(pack.__name__+'.passes22')
    brief=importlib.import_module(pack.__name__+'.brief22')
    folder=tempfile.TemporaryDirectory()
    brief.lesson_file=lambda:Path(folder.name)/'lessons22.json'

    def sink(stage, design):
        bpy.data.objects['Hair'].data.vertices[5].co.y+=.01
        stage.faults['fringe_gap']=.05
        return {}

    def teeth(stage, design):
        mesh=bpy.data.meshes.new('Teeth')
        obj=bpy.data.objects.new('Teeth',mesh)
        bpy.context.scene.collection.objects.link(obj)
        stage.faults['no_teeth']=0
        return {'created':['Teeth']}

    def wreck(stage, design):
        """Touches everything, then leaves a new hole."""
        head=bpy.data.objects['Head']
        head.shape_key_add(name='junk')
        head.data.shape_keys.key_blocks['open'].data[9].co.x+=.5
        head.data.materials.append(bpy.data.materials.new('Junk'))
        head.vertex_groups.new(name='junk')
        head.modifiers.new('Junk','SMOOTH')
        head.location.x+=1
        bpy.context.scene.collection.objects.link(bpy.data.objects.new('Junk',bpy.data.meshes.new('Junk')))
        stage.saved=dict(stage.faults)
        stage.faults.update(no_teeth=0,hole=.4)
        return {'created':['Junk']}

    # 1. two faults, both repaired, stops by itself
    scene()
    stage=Stage(pack,{'fringe_gap':.8,'no_teeth':.6},{'fringe_gap':sink,'no_teeth':teeth})
    out=passes.run('improve',{'head':'Head','hair':'Hair'})
    json.dumps(out,allow_nan=False)
    assert out['ok'] and out['stop']=='all checks pass' and [r['fault'] for r in out['log']]==['fringe_gap','no_teeth'],out
    assert all(r['kept'] for r in out['log']) and stage.saw['teeth']=='Teeth' and out['created']==['Teeth']
    assert set(out['log'][0])>={'pass','fault','before','after','kept','seconds'}
    assert not any(m.name.endswith('.001') or m.name.endswith(' old') for m in bpy.data.meshes),'copies left behind'
    print('PASS repairs in order of severity',out['score'],out['seconds'],'s')

    # 2. a repair that tears a hole is undone exactly
    made=scene()
    was=coords(made['Head']); key=[c for v in made['Head'].data.shape_keys.key_blocks['open'].data for c in v.co]
    counts={p:len(getattr(bpy.data,p)) for p in passes.POOLS}
    stage=Stage(pack,{'no_teeth':.6},{'no_teeth':wreck})
    out=passes.run('improve',{'head':'Head','hair':'Hair'})
    head=bpy.data.objects['Head']
    assert not out['log'][0]['kept'] and out['log'][0]['why']=='new fault hole',out['log']
    assert np.array_equal(was,coords(head)) and key==[c for v in head.data.shape_keys.key_blocks['open'].data for c in v.co]
    assert [k.name for k in head.data.shape_keys.key_blocks]==['Basis','open'] and not head.modifiers
    assert [g.name for g in head.vertex_groups]==['head'] and abs(head.data.vertices[1].groups[0].weight-.5)<1e-6
    assert counts=={p:len(getattr(bpy.data,p)) for p in passes.POOLS},'leftovers'
    assert head.data.name=='Head' and abs(head.location.x-2)<1e-6 and not head.data.materials
    lash=bpy.data.objects['Lash'].data.shape_keys
    assert lash.animation_data.drivers[0].driver.variables[0].targets[0].id==head.data.shape_keys
    head.data.shape_keys.key_blocks['open'].value=.7
    bpy.context.view_layer.update()
    seen=bpy.data.objects['Lash'].evaluated_get(bpy.context.evaluated_depsgraph_get()).data.shape_keys
    assert abs(lash.key_blocks['open'].value-.7)<1e-4 or seen and abs(seen.key_blocks['open'].value-.7)<1e-4
    print('PASS exact undo with keys, weights, drivers, new data')

    # 3. nothing helps: two misses end it. Small gains, errors and protected meshes are refused.
    def nothing(stage, design):
        bpy.data.objects['Hair'].data.vertices[5].co.y+=.01
        return {}

    def broken(stage, design):
        bpy.data.objects['Hair'].data.vertices[5].co.y+=.01
        raise ValueError('No locks found')

    made=scene(); was=coords(made['Hair'])
    stage=Stage(pack,{'fringe_gap':.8,'floating_root':.7,'no_teeth':.6},{'fringe_gap':nothing,'floating_root':broken,'no_teeth':teeth})
    out=passes.run('improve',{'head':'Head','hair':'Hair','passes':6})
    assert [r['why'] for r in out['log']]==['no gain','error: No locks found'] and out['stop'].startswith('two repairs'),out
    assert np.array_equal(was,coords(bpy.data.objects['Hair']))
    small=lambda stage,design:stage.faults.update(fringe_gap=.78) or {}
    stage=Stage(pack,{'fringe_gap':.8,'hole':.3},{'fringe_gap':small})
    out=passes.run('improve',{'head':'Head','hair':'Hair'})
    assert out['log'][0]['why']=='score rose less than 1' and out['stop'].startswith('nothing left'),out
    assert next(f for f in out['faults'] if f['id']=='hole')['fix']=='by hand'
    scene(); was=coords(bpy.data.objects['Hair'])
    stage=Stage(pack,{'fringe_gap':.8},{'fringe_gap':sink})
    out=passes.run('improve',{'head':'Head','hair':'Hair','never_change':['Hair']})
    assert out['log'][0]['why']=='protected: Hair' and np.array_equal(was,coords(bpy.data.objects['Hair']))
    crawl=lambda stage,design:stage.faults.update(fringe_gap=stage.faults['fringe_gap']-.05) or {}
    stage=Stage(pack,{'fringe_gap':.9},{'fringe_gap':crawl})
    assert len(passes.run('improve',{'head':'Head','hair':'Hair'})['log'])==4
    stage=Stage(pack,{'fringe_gap':.9},{'fringe_gap':crawl})
    out=passes.run('improve',{'head':'Head','hair':'Hair','passes':6})
    assert len(out['log'])==6 and out['stop']=='pass limit'
    for bad in (0,7,True,2.5):
        refuse(lambda:passes.run('improve',{'head':'Head','passes':bad}),'passes is')
    refuse(lambda:passes.run('improve',{}),'head mesh')
    print('PASS limits, errors, protection')

    # 4. brief
    scene()
    full={'character':'Test Person','head':'Head','hair':'Hair','eyes':['Eye'],'forward':'-Y','sheets':['C:/art/sheet one.png'],
          'colours':{'hair':'#3a2a24'},'decisions':['The brow scar stays on the left.'],'never_change':['Eye'],'budget':100000}
    out=brief.dispatch('brief',full,False)
    assert out['state']=='preview' and not bpy.data.texts
    assert brief.dispatch('brief',full,True)['state']=='saved' and 'Paintdrop brief | Test Person' in bpy.data.texts
    out=brief.dispatch('brief',{'character':'test person'})
    assert out['sheets']==['sheet one.png'] and out['budget']==100000
    whole=brief.complete({'character':'test person','hair':'Other'})
    assert whole['hair']=='Other' and whole['head']=='Head' and whole['never_change']==['Eye'] and brief.protected(whole)=={'Eye'}
    assert brief.complete({'head':'Head'})=={'head':'Head'} and brief.protected({})==set()
    brief.dispatch('brief',{'character':'Test Person','parts':['Lash']},True)
    assert brief.complete({'character':'Test Person'})['parts']==['Lash'] and 'parts' not in brief.complete({'character':'Test Person'},'mouth')
    assert 'state' not in brief.dispatch('brief',{'character':'Test Person','head':'Head'})
    many=['Decision number %d keeps something about the shape of the hair and the face.'%i for i in range(30)]
    brief.dispatch('brief',{'character':'Test Person','decide':many},True)
    out=brief.dispatch('brief',{'character':'Test Person'})
    assert len(json.dumps(out))<=900 and out['more']['decisions'] and out['decisions'][-1]==many[-1] and out['never_change']==['Eye']
    assert len(brief.read('Test Person')['decisions'])==31
    brief.dispatch('brief',{'character':'Test Person','never_change':['Part with a long name number %d'%i for i in range(40)]},True)
    out=brief.dispatch('brief',{'character':'Test Person'})
    assert len(json.dumps(out))<=900 and out['more']['never_change'] and len(brief.protected({'character':'Test Person'}))==40
    path=str(Path(folder.name)/'t.blend')
    bpy.ops.wm.save_as_mainfile(filepath=path); bpy.ops.wm.open_mainfile(filepath=path)
    assert brief.names()==['Test Person']
    refuse(lambda:brief.dispatch('brief',{'character':'X','hat':'Y'}),'no field hat')
    refuse(lambda:brief.dispatch('brief',{'character':'X','hair':'Y'}),'head mesh')
    refuse(lambda:brief.complete({'character':'Nobody'}),'no brief')
    print('PASS brief: preview, save, complete, 900 characters, reload')

    # 5. lessons
    def one(name, **design):
        scene()
        stage=Stage(pack,{'fringe_gap':.8},{'fringe_gap':sink})
        return passes.run('improve',{'head':'Head','hair':'Hair','character':name,**design}),stage
    own={'fringe_gap':{'gap':4}}
    out,_=one('Anna',settings=own)
    ident=out['lessons'][0]
    out,stage=one('Berta')
    assert 'gap' not in stage.sent[0][1],'a trial was used'
    out=brief.dispatch('lesson',{'mode':'approve','id':ident,'character':'Anna'},True)
    assert out['status']=='trial' and out['needs']
    refuse(lambda:brief.dispatch('lesson',{'mode':'approve','id':ident,'character':'Berta'},True),'never kept')
    out,_=one('Berta',settings=own)
    assert out['lessons']==[ident]
    assert brief.dispatch('lesson',{'mode':'approve','id':ident,'character':'Berta'},False)['state']=='preview'
    assert not brief.rule_for('fringe_gap')
    brief.dispatch('lesson',{'mode':'approve','id':ident,'character':'anna'},True)
    assert not brief.rule_for('fringe_gap'),'the same character counted twice'
    assert brief.dispatch('lesson',{'mode':'approve','id':ident,'character':'Berta'},True)['status']=='rule'
    out,stage=one('Clara')
    assert stage.sent[0][1]['gap']==4 and stage.sent[0][1]['mode']=='fringe'
    out,stage=one('Clara',settings={'fringe_gap':{'gap':6}})
    assert stage.sent[0][1]['gap']==6
    rows=brief.dispatch('lesson',{})['lessons']
    row=next(r for r in rows if r['id']==ident)
    assert row['characters']==['Anna','Berta'] and 'Hair' not in json.dumps(row['settings'])
    brief.dispatch('lesson',{'mode':'forget','id':ident},True)
    assert not brief.rule_for('fringe_gap')
    out,_=one('')
    assert 'lessons' not in out
    folder.cleanup()
    print('PASS lessons need two characters\nPASSES 0.2.2 OK')


main()
