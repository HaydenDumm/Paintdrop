"""One short request per local change. No retained RNA pointers or executable prompt."""
from collections import OrderedDict
import hashlib
import re
import secrets
import time

import bpy

from . import forms

_pending = OrderedDict()
_edits = OrderedDict()
REGIONS = {
    'shoulder':'shoulders','upper arm':'upper_arm','forearm':'forearm','chest':'chest',
    'bust':'chest','rib':'ribs','waist':'waist','hip':'hips','seat':'seat','thigh':'thigh',
    'calf':'calf','calves':'calf','ankle':'ankle','hand':'hand','palm':'hand','finger':'fingers',
    'thumb':'thumb','index finger':'index','middle finger':'middle','ring finger':'ring',
    'pinky':'little','feet':'foot','foot':'foot','heel':'heel','arch':'arch','toe':'toes',
    'jawline':'jaw','jaw':'jaw','cheek':'cheek','nose':'nose','lip':'lips','chin':'chin',
}
MODES = {
    'wider':('width',1),'widen':('width',1),'broader':('width',1),
    'narrower':('width',-1),'narrow':('width',-1),'slimmer':('width',-1),
    'taller':('height',1),'longer':('height',1),'lengthen':('height',1),
    'shorter':('height',-1),'shorten':('height',-1),
    'deeper':('depth',1),'thicker':('depth',1),'flatter':('depth',-1),'thinner':('depth',-1),
    'larger':('volume',1),'bigger':('volume',1),'fuller':('volume',1),'smaller':('volume',-1),
    'width':('width',1),'depth':('depth',1),'volume':('volume',1),'height':('height',1),
}


def parse(text):
    text=' '.join(text.lower().strip(' .!').split())
    if not text or len(text)>180 or re.search(r"\b(not|never|don't|dont|except|and|then|without|or)\b",text):
        return None
    side='L' if re.search(r'\bleft\b',text) else 'R' if re.search(r'\bright\b',text) else 'both'
    if 'left' in text and 'right' in text:return None
    if re.fullmatch(r'(?:add|create|generate|build) (?:a |two )?(?:left |right |both )?(?:hand|hands|foot|feet)',text):
        return dict(task='extremity',kind='hand' if 'hand' in text else 'foot',side=side)
    if re.fullmatch(r'(?:create|add|make) (?:a )?(?:denim |leather |silk |cotton |armor )?(?:tee|shirt|long sleeve|vest|pants|trousers|shorts)',text):
        name=text.split()[-1]
        return dict(task='garment',pattern={'pants':'trousers','shirt':'tee','sleeve':'long'}.get(name,name),
                    fabric=next((f for f in ('denim','leather','silk','armor') if f in text),'cotton'))
    if re.fullmatch(r'(?:(?:fit|tighten) )?(?:garment|jacket|shirt|pants|clothing|vest|sleeves) (?:gap |to )?\d+(?:\.\d+)? ?mm',text):
        return dict(task='outfit_fit',gap_mm=float(re.search(r'\d+(?:\.\d+)?',text)[0]))
    if re.fullmatch(r'(?:add |create )?(hybrid|sculpted|realistic) hair',text):
        return dict(task='hair_studio',mode=text.split()[-2])
    if re.fullmatch(r'(?:hair closer|hair depth|flatten hair|thin hair) \d+%',text):
        return dict(task='hair_depth',head_mesh='Face',strength=float(text.split()[-1][:-1])/100)
    nouns=r'|'.join(sorted(REGIONS,key=len,reverse=True))
    match=re.search(r'\b('+nouns+r')s?\b',text)
    if not match:return None
    name=REGIONS[match[1]]
    rest=text[:match.start()]+' '+text[match.end():]
    rest=re.sub(r'\b(make|the|her|his|both|left|right|a|bit|please|by|slightly|my|its)\b',' ',rest)
    nums=re.findall(r'([+-]?\d+(?:\.\d+)?)\s*%',rest)
    if len(nums)>1:return None
    rest=re.sub(r'[+-]?\d+(?:\.\d+)?\s*%',' ',rest).strip()
    if rest not in MODES:return None
    mode,sign=MODES[rest]
    value=float(nums[0]) if nums else (3. if 'slightly' in text else 5.)
    if value<0 and rest!=mode:return None
    return dict(task='proportion',region=name,mode=mode,percent=sign*value,side=side)


def remember(store,record):
    key=secrets.token_hex(6)
    if len(store)>=32:store.popitem(last=False)
    store[key]=record
    return key


def stamp(obj):
    return bpy.context.scene.session_uid,obj.session_uid,obj.data.session_uid


def digest(key):
    return hashlib.blake2s(forms.field(key.data).tobytes(),digest_size=12).digest()


def edit(data):
    from . import quick,live
    ref=data.get('since')
    confirm=data.get('confirmed') is True
    if data.get('region')=='undo':
        record=_edits.get(ref)
        if not record:return dict(state='expired')
        name,identity,layer,signature=record
        obj=live.target(name)
        keys=obj.data.shape_keys
        key=keys and keys.key_blocks.get(layer)
        if (data.get('object',name)!=name or stamp(obj)!=identity or not key or digest(key)!=signature
                or key.value!=1 or key.mute):
            return dict(state='changed',note='Inspect the edited layer before muting it')
        if confirm:
            key.mute=True
            keys.update_tag()
            _edits.pop(ref)
        return dict(state='applied' if confirm else 'preview',mute=layer)
    if confirm:
        rec=_pending.pop(ref,None)
        if not rec or time.monotonic()-rec[0]>300:return dict(state='expired')
        _,identity,name,design,revision=rec
        if 'region' in data or 'design' in data or data.get('object',name)!=name:
            raise ValueError('Confirm with only the preview token or preview the new request')
        obj=live.target(name)
        if stamp(obj)!=identity:return dict(state='changed')
        result=quick.run(obj,dict(design=design,confirmed=True,since=revision))
        if result['state']!='applied':return result
        layer=result.get('layer')
        if layer and obj.data.shape_keys:
            k=obj.data.shape_keys.key_blocks.get(layer)
            if k:result['undo']=remember(_edits,(name,stamp(obj),layer,digest(k)))
        if design['task']=='proportion':
            return {k:result[k] for k in ('state','layer','undo') if k in result}
        return result
    obj=live.target(data.get('object'))
    if data.get('design') and data.get('region'):raise ValueError('Use design or one short edit')
    design=data.get('design') or parse(data.get('region',''))
    if not design:return dict(state='clarify',example='left hand 5% wider',object=obj.name)
    if design.get('task') not in ('proportion','extremity','hair_studio','hair_depth','outfit_fit','textile','garment'):
        raise ValueError('Use quick for other tools')
    result=quick.run(obj,dict(design=design))
    token=remember(_pending,(time.monotonic(),stamp(obj),obj.name,design.copy(),result['since']))
    if design['task']=='proportion':
        change=f"{result['side']} {result['region']} {result['mode']} {result['percent']:+g}%"
        return dict(state='preview',object=obj.name,since=token,change=change,vertices=result['vertices'],peak_mm=result['peak_mm'])
    return dict(state='preview',object=obj.name,since=token,**design,
                **{k:result[k] for k in ('vertices','peak_mm','max_move_mm','warning','triangles') if k in result})
