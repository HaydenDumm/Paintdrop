"""One validated dispatch for the full and compact MCP routes."""
import bpy
from . import jobs21, links21, parts21, colour21

ACTIONS=jobs21.TASKS+('skin_link','apply_parts','share_item','persona_profile','colour_match','model_versions')
_pending=None


class PAINTDROP_OT_wardrobe_change(bpy.types.Operator):
    bl_idname='paintdrop.wardrobe_change'
    bl_label='Paintdrop Wardrobe'
    bl_options={'UNDO','INTERNAL'}

    def execute(self,context):
        if not _pending:
            return {'CANCELLED'}
        try:
            _pending['result']=_pending['fn']()
        except Exception as exc:
            _pending['error']=exc
            return {'CANCELLED'}
        return {'FINISHED'}


def change(fn):
    global _pending
    from . import live
    if _pending or live.busy() or bpy.context.mode!='OBJECT':
        return dict(state='busy',note='Keep sculpting. Apply when back in Object Mode.')
    try:
        _pending={'fn':fn}
        state=bpy.ops.paintdrop.wardrobe_change('EXEC_DEFAULT',True)
        if 'error' in _pending:
            raise _pending['error']
        if 'FINISHED' not in state:
            raise ValueError('Wardrobe operation cancelled')
        from . import after
        after.changed()
        return dict(state='applied',result=_pending['result'])
    finally:
        _pending=None


def dispatch(data):
    from . import live
    action=data['action']
    key=data.get('job','')
    d=dict(data.get('design') or {})
    confirmed=data.get('confirmed') is True
    if action=='model_versions':
        from . import versions21
        return versions21.listing(d.get('library'))
    if action in ('status','cancel','apply'):
        if action!='cancel' and (live.busy() or bpy.context.mode!='OBJECT'):
            return dict(job=key,state='busy',note='Job stays isolated until you finish editing')
        if key not in jobs21.jobs:
            raise ValueError('Unknown Wardrobe job')
        report=jobs21.status(key,action=='cancel')
        if action!='apply' or report['state']!='ready':
            return report
        j=jobs21.jobs[key]
        if not confirmed or data.get('since')!=j['revision']:
            return dict(state='confirmation',since=j['revision'],job=key)
        result=j['result']
        if j['action']=='poke':
            from . import poke21
            out=change(lambda:poke21.apply(j['design'],result))
        elif j['action'] in ('garment_kit','accessory_kit'):
            cfg={**j['design'],'names':result['names'],'file':result['file'],'remove':[]}
            out=change(lambda:parts21.apply_parts(cfg))
        else:
            raise ValueError('Read-only result. Use the returned file.')
        if out['state']=='applied':
            j['applied']=True
        return out
    if action=='persona_profile':
        return dict(profile=jobs21.profile(d,confirmed))
    if action in jobs21.TASKS:
        if live.busy() or bpy.context.mode!='OBJECT':
            return dict(state='busy',note='Snapshot requires an idle Object Mode scene')
        return jobs21.start(action,d)
    if live.busy() or bpy.context.mode!='OBJECT':
        return dict(state='busy',note='Preview or apply after finishing your edits')
    if action=='colour_match' and not confirmed:
        result=colour21.match(d,False)
        d['_samples']=result['matches']
        result['since']=jobs21.fingerprint(d)
        return result
    if action=='clothing':
        d['body']=data['object']
        action='skin_link'
    if action=='skin_link':
        def update():
            obj=bpy.data.objects[d['body']]
            return links21.link(bpy.data.objects[d['garment']],obj,obj.modifiers[d['mask']],d.get('policy','export only'))
        fn=update
    elif action=='share_item':
        fn=lambda:parts21.share(d)
    elif action=='apply_parts':
        fn=lambda:parts21.apply_parts(d)
    elif action=='colour_match':
        d['_samples']=colour21.match(d,False)['matches']
        fn=lambda:colour21.match(d,True)
    else:
        raise ValueError('Unknown Wardrobe action')
    rev=jobs21.fingerprint(d)
    if not confirmed:
        return dict(state='confirmation',since=rev,action=action)
    if data.get('since')!=rev:
        return dict(state='stale',note='Repeat preview before applying')
    return change(fn)
