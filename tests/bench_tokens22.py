"""How much text does one job cost: 'lay the fringe on the forehead and add teeth'.

Run with blender -b --factory-startup --python-exit-code 1 -P tests/bench_tokens22.py [-- improve-reply.json]
The 0.2.2 side is real text: the requests as an assistant sends them and the replies of the modules.
The 0.2.1 side is a table of sizes, because those scripts were one-off work and are not part of the package.
Tokens are estimated as characters / 4. Code usually needs more tokens per character than that.
"""
import importlib
import json
from pathlib import Path
import sys
import types

import bpy

# Characters of the Python files written by hand for this job on 29 December 2026, read with `stat`. Two rounds for the
# fringe, three for the teeth. Only the versions that still exist on disk are counted, not the edits between them.
# They treated two costumes of one character in one go. The 0.2.2 side below treats one.
SCRIPTS=[('fringe, first version',4599),('fringe, second version',5735),
         ('teeth, first version',4866),('teeth, second version',6097),('teeth, third version',6663)]
# Estimates, not measured: a request around each script, its printed lines, and the check that followed.
WRAP,PRINTED=120,350
PICTURES=5      # one look after each round. Counted, not converted into tokens.


def tokens(characters):
    return round(characters/4)


def ask(design, action='improve', **more):
    return json.dumps({'action':action,'design':design,**more})


def stand_in():
    """A measured course with invented faults. Only the length of the reply matters here."""
    pack=types.ModuleType('pd_bench22')
    pack.__path__=[str(Path(__file__).resolve().parents[1]/'paintdrop')]
    sys.modules[pack.__name__]=pack
    passes=importlib.import_module(pack.__name__+'.passes22')
    brief=importlib.import_module(pack.__name__+'.brief22')
    brief.record=lambda *a:'fringe_gap-000000'      # never writes into the artist's settings
    brief.rule_for=lambda fault:{}
    left={'fringe_gap':(.78,18.9,14,'mm','hair_fit',{'mode':'fringe'}),'no_teeth':(.6,0,1,'count','mouth',{'parts':['teeth','bag','tongue']}),
          'mouth_membrane':(.45,31,0,'faces','mouth',{'parts':['membrane']}),'floating_root':(.12,4.6,4,'mm','hair_fit',{'mode':'roots'})}

    def check(action, design):
        rows=[dict(id=k,severity=v[0],value=v[1],limit=v[2],unit=v[3],where=[0,0,0],fix={'action':v[4],'design':v[5]},
                   note='a short remark of the check about this place') for k,v in left.items()]
        return {'ok':all(r['severity']<.2 for r in rows),'score':100-30*sum(r['severity'] for r in rows),'faults':rows,'metrics':{}}

    def fix(action, design):
        name=next(k for k,v in left.items() if v[4]==action and all(design.get(a)==b for a,b in v[5].items()))
        del left[name]
        return {'created':['Teeth','Tongue'] if name=='no_teeth' else []}
    for name,run in (('check22',check),('scalp22',fix),('face22',fix)):
        module=types.ModuleType(pack.__name__+'.'+name)
        module.run=run
        sys.modules[module.__name__]=module
        setattr(pack,name,module)
    return passes,brief


def main():
    assert bpy.app.background
    passes,brief=stand_in()
    for name in ('Head','Hair','Eye.L','Eye.R','Scarf'):
        bpy.context.scene.collection.objects.link(bpy.data.objects.new(name,bpy.data.meshes.new(name)))
    given={'character':'Test Person','head':'Head','hair':'Hair','eyes':['Eye.L','Eye.R'],'parts':['Scarf'],'forward':'-Y',
           'sheets':['references/head sheet.png'],'colours':{'hair':'#3a2a24','eyes':'#5c7d92'},
           'decisions':['The fringe lies on the forehead.','The brow scar stays on the left.'],'never_change':['Scarf'],'budget':100000}
    talk=[]
    talk.append(('brief, preview (once)',ask(given,'brief'),brief.dispatch('brief',given)))
    # The confirmation repeats the design, so it is counted twice.
    talk.append(('brief, save (once)',ask(given,'brief',confirmed=True),brief.dispatch('brief',given,True)))
    talk.append(('brief, read',ask({'character':'Test Person'},'brief'),brief.dispatch('brief',{'character':'Test Person'})))
    reply=passes.run('improve',brief.complete({'character':'Test Person'}))
    source='reply built from invented faults'
    extra=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    if extra:
        reply=json.loads(Path(extra[0]).read_text(encoding='utf8'))
        source='reply read from the file given'
    job='pt-0123456789ab'
    talk.append(('improve',ask({'character':'Test Person'}),{'job':job,'state':'running'}))
    talk.append(('result',json.dumps({'action':'status','job':job}),{'job':job,'state':'ready','report':reply}))
    talk.append(('apply',json.dumps({'action':'commit','job':job,'confirmed':True}),
                 {'state':'applied','changed':['Head','Hair'],'created':['Teeth','Tongue']}))

    old=sum(n for _,n in SCRIPTS)+len(SCRIPTS)*(WRAP+PRINTED)
    print('Paintdrop 0.2.1, scripts written for the job')
    for name,size in SCRIPTS:
        print('  %-26s %6d characters (+ %d around it, estimated)'%(name,size,WRAP+PRINTED))
    print('  %-26s %6d characters, about %d tokens, and about %d pictures (estimated)'%('total',old,tokens(old),PICTURES))
    print('Paintdrop 0.2.2, %s'%source)
    total=once=0
    for name,request,answer in talk:
        size=len(request)+len(json.dumps(answer))
        total+=size
        once+=size if '(once)' in name else 0
        print('  %-26s %6d sent, %5d received'%(name,len(request),size-len(request)))
    print('  %-26s %6d characters, about %d tokens, pictures only if a fault is unclear'%('total, first time',total,tokens(total)))
    print('  %-26s %6d characters, about %d tokens'%('total, brief exists',total-once,tokens(total-once)))
    print('Ratio %.0f to 1 the first time, %.0f to 1 after that.'%(old/total,old/(total-once)))
    print('This is an estimate for one job. Reading the skill, thinking and talk with the artist are left out on both sides.')
    assert total<old


main()
