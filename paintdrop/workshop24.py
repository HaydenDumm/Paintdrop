"""Workshop actions: look, compare, check, bring back, rebuild, armor, slim. One call each, short answers."""
import bpy

from . import keep24

READS = ('picture', 'compare', 'check')
WRITES = ('bring_back', 'recipe', 'rebuild', 'armor', 'slim')
ACTIONS = READS+WRITES
KNOWN = dict(
    picture='parts character hide angles elevation center size tall pose shading height save file_only',
    compare='sheet parts character hide angles crops tolerance levels height pose shading save file_only',
    check='parts character hide poses detail depth_mm show budget shading',
    bring_back='parts file shared', recipe='character folder steps parts', rebuild='character folder steps detail check picture',
    armor='name around bone from to front pieces materials mirror soft reach replace', slim='body waist legs reach fade depth off')


def dispatch(data):
    from . import live, picture24, check24, parts24, armor24, wardrobe21, after
    action, d = data['action'], dict(data.get('design') or {})
    confirmed = data.get('confirmed') is True
    if data.get('object') and action in READS+('bring_back',):
        d.setdefault('parts', [data['object']])
    if data.get('parts') and action!='rebuild':
        d.setdefault('parts', data['parts'])
    known = KNOWN[action].split()
    odd = sorted(set(d)-set(known))
    if odd:
        raise ValueError('%s does not know %s. It takes %s'%(action, ', '.join(odd), ', '.join(known)))
    if live.busy():
        return dict(state='busy', note='Finish the stroke first')
    if d.get('pose') or d.get('poses'):
        if bpy.context.mode!='OBJECT':
            return dict(state='busy', note='Test poses need Object Mode')
    if action=='picture':
        return picture24.picture(d)
    if action=='compare':
        return picture24.compare(d)
    if action=='check':
        return check24.run(d)
    if action=='recipe':
        return parts24.recipe(d, confirmed)
    if action=='rebuild':
        look, test = d.pop('picture', None), d.pop('check', None)
        out = parts24.rebuild(d)
        if out['state']!='applied':
            return out
        after.changed()
        after.revision -= 1                      # rebuild has its own undo step
        base = {'parts': out['parts']} if out.get('parts') else {}
        out.pop('parts', None)
        if test:
            out['check'] = {k: v for k, v in check24.run({**base, **(test if isinstance(test, dict) else {})}).items() if k in ('ok', 'poking', 'turned', 'posed', 'shared_mesh', 'seconds')}
        if look:
            import json
            image = picture24.picture({**base, **(look if isinstance(look, dict) else {})})
            if image.get('type')=='image':
                image['note'] = json.dumps(dict(out, picture=json.loads(image['note'])), separators=(',', ':'), ensure_ascii=False)
                return image
            out['picture'] = image
        return out
    work = dict(bring_back=parts24.bring_back, armor=armor24.armor, slim=armor24.slim)[action]
    if not confirmed:
        return work(d, False)
    out = wardrobe21.change(lambda: work(d, True))
    if out.get('state')!='applied':
        return out
    after.revision -= 1
    return out['result']
