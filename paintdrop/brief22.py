"""One short brief per character, kept inside the blend file, and the lessons learned from kept repairs.

dispatch('brief', design, confirmed) and dispatch('lesson', design, confirmed) run in the live Blender.
complete(design) fills a design from the brief, protected(design) names the meshes nobody may change.
"""
import hashlib
import json
import os
from pathlib import Path

import bpy

PREFIX='Paintdrop brief | '
REPLY=900   # characters of one brief reply, JSON included
FIELDS=('head','hair','eyes','teeth','parts','forward','keys','sheets','colours','decisions','never_change','budget')
LISTS=('eyes','parts','sheets','decisions','never_change')
FILL=('head','hair','eyes','teeth','parts','forward','keys')
# Names and places belong to one character. Everything else in a fix is a setting that can be learned.
PERSONAL={'character','head','hair','eyes','teeth','parts','forward','keys','landmarks','sheet','sheets','names','name',
          'objects','locks','region','collection','never_change','settings','passes','seconds','path','file'}


# ---- brief ---------------------------------------------------------------------------------------------------------

def _name(design):
    name=' '.join(str(design.get('character') or '').split())
    if not name:
        raise ValueError('Name the character')
    if len(name)>40:
        raise ValueError('Keep the character name under 40 characters')
    return name


def _text(name):
    want=(PREFIX+name).casefold()
    return next((t for t in bpy.data.texts if t.name.casefold()==want),None)


def names():
    return sorted(t.name[len(PREFIX):] for t in bpy.data.texts if t.name.startswith(PREFIX))


def read(name):
    """The whole stored brief, or None."""
    text=_text(name)
    if not text:
        return None
    try:
        data=json.loads(text.as_string())
    except ValueError:
        raise ValueError('The brief of %s is not valid JSON. Correct or delete the text "%s"'%(name,text.name))
    if not isinstance(data,dict):
        raise ValueError('The text "%s" is not a brief'%text.name)
    return data


def _clean(field, value):
    if value in (None,'',[],{}):
        return None
    if field in LISTS or field=='hair' and isinstance(value,(list,tuple)):
        items=[value] if isinstance(value,str) else list(value)
        if not all(isinstance(v,str) and v.strip() for v in items):
            raise ValueError('%s needs a list of names or short sentences'%field)
        items=list(dict.fromkeys(v.strip() if field=='decisions' else v for v in items))
        if field=='decisions' and any(len(v)>160 for v in items):
            raise ValueError('Keep each decision to one sentence of at most 160 characters')
        if len(items)>40:
            raise ValueError('Keep %s to 40 entries'%field)
        return items
    if field=='forward' and value not in ('+Y','-Y'):
        raise ValueError("forward is '+Y' or '-Y'")
    if field in ('keys','colours'):
        if not isinstance(value,dict):
            raise ValueError('%s needs names with values, for example {"hair":"#3a2a24"}'%field)
        return {str(k):v for k,v in value.items()}
    if field=='budget':
        if isinstance(value,bool) or not isinstance(value,(int,float)) or value<=0:
            raise ValueError('budget is a number of triangles')
        return int(value)
    if not isinstance(value,str):
        raise ValueError('%s needs a name'%field)
    return value


def _missing(data):
    wanted=[]
    for field in ('head','hair','eyes','teeth','parts','never_change'):
        value=data.get(field) or []
        wanted+=[value] if isinstance(value,str) else value
    return sorted({n for n in wanted if n not in bpy.data.objects})


def _short(name, data):
    """At most REPLY characters. What does not fit is counted under 'more', never dropped in silence."""
    out={'character':name,**{k:data[k] for k in FIELDS if data.get(k)}}
    if 'sheets' in out:
        out['sheets']=[s.replace('\\','/').rsplit('/',1)[-1] for s in out['sheets']]
    more={}
    size=lambda:len(json.dumps({**out,'more':more} if more else out))
    # The newest decisions stay longest, then what a repair needs: names and protection.
    for field in ('decisions','sheets','colours','parts','keys','never_change','hair','eyes'):
        while size()>REPLY and isinstance(out.get(field),(list,dict)) and out[field]:
            kept=out[field]
            if isinstance(kept,dict):
                out[field]=dict(list(kept.items())[:-1])
            else:
                out[field]=kept[1:] if field=='decisions' else kept[:-1]
            more[field]=more.get(field,0)+1
            if not out[field]:
                del out[field]
    for field in ('teeth','head'):
        if size()>REPLY and field in out:
            out[field]=out[field][:60]+'...'
    if more:
        out['more']=more
    return out


def _brief(design, confirmed):
    if not design.get('character'):
        found=names()
        return {'briefs':found[:20],'count':len(found)}
    name=_name(design)
    old=read(name)
    if design.get('mode')=='forget':
        if old is None:
            raise ValueError('There is no brief for %s'%name)
        if not confirmed:
            return {'state':'preview','character':name,'forget':True,'next':'repeat with confirmed'}
        bpy.data.texts.remove(_text(name))
        return {'state':'forgotten','character':name}
    unknown=set(design)-set(FIELDS)-{'character','mode','decide'}
    if unknown:
        raise ValueError('A brief has no field %s. Use %s'%(', '.join(sorted(unknown)),', '.join(FIELDS)))
    given={k:_clean(k,design[k]) for k in FIELDS if k in design}
    if design.get('decide'):
        # Adds sentences and keeps the older ones.
        extra=design['decide']
        extra=[extra] if isinstance(extra,str) else list(extra)
        given['decisions']=_clean('decisions',(given.get('decisions') or (old or {}).get('decisions') or [])+extra)
    # The panel names the active mesh with every call. That alone is a question, not a change.
    if not given or old and given=={'head':old.get('head')}:
        if old is None:
            raise ValueError('There is no brief for %s. Known: %s'%(name,', '.join(names()[:8]) or 'none'))
        return _short(name,old)
    data={k:v for k,v in {**(old or {}),**given}.items() if v is not None}
    if not data.get('head'):
        raise ValueError('Name the head mesh')
    changed=[k for k in given if given[k]!=(old or {}).get(k)]
    missing=_missing(data)
    out={'state':'saved' if confirmed else 'preview','character':name,'changed':changed}
    if missing:
        out['not_in_scene']=missing[:6]
    if not confirmed:
        out['brief']={k:data.get(k) for k in changed}
        if len(json.dumps(out))>REPLY:
            out['brief']='%d fields, too long to repeat'%len(changed)
        out['next']='repeat with confirmed'
        return out
    text=_text(name) or bpy.data.texts.new(PREFIX+name)
    text.use_fake_user=True
    text.clear()
    text.write(json.dumps(data,indent=1,ensure_ascii=False))
    return out


def complete(design, action=None):
    """A copy of the design with the fields it leaves out taken from the brief of design['character'].

    In a brief, parts are meshes to stay clear of. mouth and game_export mean something else by parts,
    so name the action for those two and the field stays empty."""
    out=dict(design or {})
    if not out.get('character'):
        return out
    name=_name(out)
    data=read(name)
    if data is None:
        if out.get('head'):
            return out
        raise ValueError('There is no brief for %s. Save one or name the head mesh'%name)
    out['character']=_text(name).name[len(PREFIX):]
    for field in FILL:
        if field=='parts' and action in ('mouth','game_export'):
            continue
        if out.get(field) is None and data.get(field):
            out[field]=data[field]
    keep=protected(out)
    if keep:
        out['never_change']=sorted(keep)
    return out


def protected(design):
    """Names of objects that may not be changed: those in the design and those in the character's brief."""
    design=design or {}
    given=design.get('never_change') or []
    keep={given} if isinstance(given,str) else set(given)
    if design.get('character'):
        keep|=set((read(_name(design)) or {}).get('never_change') or [])
    return keep


# ---- lessons -------------------------------------------------------------------------------------------------------

def lesson_file():
    return Path(bpy.utils.user_resource('CONFIG',path='paintdrop',create=True))/'lessons22.json'


def lessons():
    path=lesson_file()
    if not path.exists():
        return []
    try:
        rows=json.loads(path.read_text(encoding='utf8'))
        return [r for r in rows if isinstance(r,dict) and r.get('id') and r.get('fault')]
    except (ValueError,TypeError):
        raise ValueError('The lessons file cannot be read: %s'%path)


def _store(rows):
    path=lesson_file()
    fresh=path.with_name(path.name+'.%d.new'%os.getpid())
    fresh.write_text(json.dumps(rows,indent=1,ensure_ascii=False),encoding='utf8')
    os.replace(fresh,path)


def settings_of(design):
    """The part of a fix that can be true for another character: numbers, switches and modes, never names."""
    simple=(bool,int,float,str)
    out={}
    for key,value in (design or {}).items():
        if key in PERSONAL or key.startswith('_'):
            continue
        if isinstance(value,simple) or isinstance(value,(list,tuple)) and all(isinstance(v,simple) for v in value):
            out[key]=list(value) if isinstance(value,tuple) else value
    return out


def record(fault, settings, character):
    """A repair was kept on this character. This is only a trial: improve never reads it."""
    character=_name({'character':character})
    settings=settings_of(settings)
    key=fault+'-'+hashlib.sha1(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:6]
    rows=lessons()
    row=next((r for r in rows if r['id']==key),None)
    if row is None:
        row={'id':key,'fault':fault,'settings':settings,'characters':[],'kept':[],'status':'trial'}
        rows.append(row)
    if character.casefold() not in [c.casefold() for c in row.setdefault('kept',[])]:
        row['kept'].append(character)
        _store(rows)
    return key


def rule_for(fault):
    """Settings of the rule with the most approvals for this fault. Trials do not count."""
    found=[r for r in lessons() if r['fault']==fault and r.get('status')=='rule' and len(r.get('characters',[]))>1]
    return dict(max(found,key=lambda r:len(r['characters']))['settings']) if found else {}


def _lesson(design, confirmed):
    mode=design.get('mode') or 'list'
    rows=lessons()
    if mode=='list':
        if design.get('fault'):
            rows=[r for r in rows if r['fault']==design['fault']]
        rows=sorted(rows,key=lambda r:r['status']!='rule')
        return {'lessons':[{k:r.get(k) for k in ('id','fault','settings','kept','characters','status')} for r in rows[:12]],
                'count':len(rows)}
    if mode not in ('approve','forget'):
        raise ValueError('Lessons can be listed, approved or forgotten (mode list, approve, forget)')
    row=next((r for r in rows if r['id']==design.get('id')),None)
    if row is None:
        raise ValueError('Name the id of a lesson from the list')
    if mode=='forget':
        if confirmed:
            _store([r for r in rows if r is not row])
        return {'state':'forgotten' if confirmed else 'preview','id':row['id']}
    name=_name(design)
    if name.casefold() not in [c.casefold() for c in row.get('kept',[])]:
        raise ValueError('This repair was never kept on %s'%name)
    seen=row.setdefault('characters',[])
    if name.casefold() not in [c.casefold() for c in seen]:
        seen.append(name)
    row['status']='rule' if len(seen)>1 else 'trial'
    if confirmed:
        _store(rows)
    out={'state':'approved' if confirmed else 'preview','id':row['id'],'characters':seen,'status':row['status']}
    if row['status']=='trial':
        out['needs']='approval on a second character'
    return out


def dispatch(action, design, confirmed=False):
    design=dict(design or {})
    if action=='brief':
        return _brief(design,confirmed is True)
    if action=='lesson':
        return _lesson(design,confirmed is True)
    raise ValueError('brief22 knows brief and lesson')
