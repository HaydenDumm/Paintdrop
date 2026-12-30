"""Portrait actions: background jobs, a short confirmation and short answers."""
import json
import re

import bpy
from . import jobs22, wardrobe21

INSTANT=('brief','lesson')
ACTIONS=tuple(jobs22.MODULES)+INSTANT
HEADLESS=('contact','game_export')  # These may work without a named head.
SHORT=600
NOTE='Finish the stroke in Object Mode'


def handles(data):
    return data['action'] in ACTIONS or (data['action'] in ('status','apply','cancel') and
                                         str(data.get('job')).startswith('pt-'))


# ---- short answers ----

def compact(value,digits=3):
    if isinstance(value,float):
        return round(value,digits)
    if isinstance(value,dict):
        return {k:compact(v,digits) for k,v in value.items()}
    return [compact(v,digits) for v in value] if isinstance(value,(list,tuple)) else value


def size(value):
    return len(json.dumps(value,separators=(',',':'),ensure_ascii=False))


def fault(row):
    out={k:compact(row[k],2) for k in ('id','value','limit','unit') if row.get(k) is not None}
    if row.get('fix'):
        out['fix']=row['fix']['action']
    return out


def shorten(report,limit=SHORT-120):
    """Counts and the worst faults first, then whatever small values still fit."""
    if not isinstance(report,dict):
        return report if size(report)<=limit else str(report)[:limit]
    out,left={},[]
    faults=report.get('faults')
    if isinstance(faults,list):
        out.update({k:compact(report[k],1) for k in ('ok','score') if k in report},count=len(faults),faults=[])
        for row in faults[:4]:
            out['faults'].append(fault(row) if isinstance(row,dict) else row)
            if size(out)>limit:
                out['faults'].pop()
                break
    for key,value in report.items():
        if key in out or key=='faults' or value is None:
            continue
        value=compact(value)
        if isinstance(value,str) and len(value)>200:
            value=value[:197]+'...'
        if size({**out,key:value})<=limit:
            out[key]=value
        else:
            left.append(key)
    if left:
        out['more']=len(left)
    return out


# ---- names ----

def suffix(name):
    return name.rsplit(' | ',1)[1] if ' | ' in name else ''


def guess(head):
    """Hair and eyes of the same character, by name, collection and place."""
    out=dict(hair=[],eyes=[])
    here=head.matrix_world.translation
    reach=max(head.dimensions)
    centre=lambda o:sum((o.matrix_world@type(here)(c) for c in o.bound_box),type(here)())/8
    middle=centre(head)
    for obj in bpy.context.scene.objects:
        if obj==head or obj.type!='MESH' or suffix(obj.name)!=suffix(head.name):
            continue
        words=set(re.findall('[a-z]+',re.sub('([a-z])([A-Z])',r'\1 \2',obj.name).lower()))
        kind='hair' if 'hair' in words and not words&{'pin','pins','clip','band','tie','bow','cap'} else \
             'eyes' if words&{'eye','eyes','eyeball','eyeballs'} and not words&{'brow','brows','lash','lashes','lid','lids','socket','shadow'} else ''
        if kind and (suffix(head.name) or (centre(obj)-middle).length<reach):
            out[kind].append(obj.name)
    return out


def prepare(action,data):
    from . import brief22
    d=brief22.complete(data.get('design'),action)
    if data.get('object'):
        d.setdefault('head',data['object'])
    used={}
    if action in HEADLESS and not d.get('head'):
        return d,used
    if not isinstance(d.get('head'),str):
        raise ValueError('Name the head mesh')
    head=bpy.context.scene.objects.get(d['head'])
    if not head or head.type!='MESH':
        raise ValueError('Name the head mesh')
    if action not in HEADLESS:
        found=guess(head)
        for key in ('hair','eyes'):
            if key not in d and found[key]:
                d[key]=used[key]=found[key]
    return d,used


# ---- dispatch ----

def idle(action=None,d=None):
    from . import live, portrait23
    if live.busy():
        return False
    if bpy.context.mode=='OBJECT':
        return True
    if bpy.context.mode!='SCULPT' or not portrait23.supported(action) or not d:
        return False
    active=bpy.context.sculpt_object
    if not active:
        return False
    try:
        return all(o.mode=='OBJECT' and o.data!=active.data for o in portrait23.sources(action,d))
    except (KeyError,ValueError):
        return False


def job(data):
    key,action=data.get('job',''),data['action']
    if key not in jobs22.jobs:
        raise ValueError('Unknown or expired job')
    j=jobs22.jobs[key]
    if action=='cancel':
        jobs22.cancel(key)
    state=jobs22.state(key)
    if state=='failed':
        return dict(job=key,state=state,error=j['error'][:SHORT-100])
    if state!='ready':
        return dict(job=key,state=state)
    if not idle(j['action'] if 'marker' in j else None,j['design']):
        return dict(job=key,state='busy',note=NOTE)
    changed=jobs22.stale(j)
    if changed:
        return dict(job=key,state='stale',note='Changed meanwhile: '+changed+'. Start the job again.')
    result=j['result']
    count=len(result['changes'])
    if action!='apply':
        out=dict(job=key,state='ready',task=j['action'],changes=count)
        out['result']=result['report'] if data.get('detail') else shorten(result['report'])
        return out
    if not count:
        raise ValueError('Nothing to apply')
    from . import brief22
    protected=brief22.protected(j['design'])
    touched={row['object'] for row in result['changes'] if row['mode']!='new'}
    if 'marker' in j:
        meshes={bpy.data.objects[n].data for n in touched}
        touched.update(o.name for o in bpy.data.objects if o.type=='MESH' and o.data in meshes)
    kept=protected&touched
    if kept:
        raise ValueError('The brief protects '+', '.join(sorted(kept)))
    if data.get('confirmed') is not True:
        return dict(job=key,state='confirmation',changes=count,note='Repeat with confirmed=true')
    from . import after
    if bpy.context.mode=='SCULPT':
        # Coordinate-only patches on unrelated meshes between strokes. No
        # operators, undo pushes or mode switches on an artist's sculpt stack.
        out=dict(state='applied',result=jobs22.apply(j))
        after.changed()
    else:
        out=wardrobe21.change(lambda:jobs22.apply(j))
        if out['state']!='applied':
            return dict(job=key,**out)
    after.revision-=1  # No additional bridge undo entry.
    j['applied']=True
    jobs22.clean(j)
    names=out['result']
    out=dict(job=key,state='applied',changed=len(names['changed']),created=names['created'])
    if data.get('detail') or size(names)<SHORT-120:
        out.update(names)
    elif size(out)>SHORT:
        out['created']=len(names['created'])
    return out


def dispatch(data):
    action=data['action']
    if action in ('status','apply','cancel'):
        return job(data)
    if action in INSTANT:
        from . import brief22
        d=dict(data.get('design') or {})
        if data.get('object'):
            d.setdefault('head',data['object'])
        out=brief22.dispatch(action,d,data.get('confirmed') is True)
        return out if isinstance(out,dict) else dict(result=out)
    from . import live
    if live.busy() or bpy.context.mode not in ('OBJECT','SCULPT'):
        return dict(state='busy',note=NOTE)
    d,used=prepare(action,data)
    if not idle(action,d):
        return dict(state='busy',note=NOTE)
    out=jobs22.start(action,d)
    if used:
        out['using']=used
    return out
