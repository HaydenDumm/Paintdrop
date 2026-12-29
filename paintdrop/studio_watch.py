"""One opt-in, debounced reference review for the current file.

Dependency callbacks only flag edits. Selection, serialization and worker
launches happen in the existing main-thread pump after the stroke ends.
"""
import time
import bpy

_watch={}
_warning=''


def stop(warning=''):
    global _warning
    _warning=warning
    _watch.clear()
    handlers=bpy.app.handlers.depsgraph_update_post
    if edited in handlers:handlers.remove(edited)
    return info()


def info():
    return dict(watching=bool(_watch),job=_watch.get('job'),pending=bool(_watch.get('dirty')),
                reviews=_watch.get('count',0),full=_watch.get('full',False),warning=_warning)


def start(config,key):
    stop()
    # Repeat only visual comparisons. Avoid redoing rig surgery or training
    # on every change. Do not retain motion frames in the monitoring config.
    allowed={'views','forward','resolution','show','auto','paint','fit','limit_mm','color_limit',
             'protect_pairs','profile','masks','passes'}
    spec={k:v for k,v in config['design'].items() if k in allowed}
    if not spec.get('views'):raise ValueError('Watch requires reference views')
    track={}
    for name in [config['object']]+config.get('parts',[]):
        o=bpy.context.scene.objects[name]
        track[name]=o.session_uid
    _watch.update(config=dict(config,design=spec),objects=track,job=key,
                  last=time.monotonic(),count=1,dirty=0.)
    refresh()
    bpy.app.handlers.depsgraph_update_post.append(edited)


def refresh():
    ids=set()
    for name,uid in _watch['objects'].items():
        o=bpy.context.scene.objects.get(name)
        if not o or o.session_uid!=uid:raise ValueError('A watched object was replaced or renamed')
        ids.update([uid,o.data.session_uid])
        if o.data.shape_keys:ids.add(o.data.shape_keys.session_uid)
        for slot in o.material_slots:
            mat=slot.material
            if not mat:continue
            ids.add(mat.session_uid)
            if mat.node_tree:
                ids.add(mat.node_tree.session_uid)
                for node in mat.node_tree.nodes:
                    if node.type=='TEX_IMAGE' and node.image:ids.add(node.image.session_uid)
    _watch['ids']=ids


def edited(scene,graph):
    if not _watch or getattr(bpy.context.screen,'is_animation_playing',False):return
    for update in graph.updates:
        item=update.id.original
        if item.session_uid not in _watch['ids']:continue
        if isinstance(item,bpy.types.Object) and not (update.is_updated_geometry or update.is_updated_transform):
            continue
        _watch['dirty']=time.monotonic()
        break


def tick():
    if not _watch:return
    from . import live,quick
    try:
        key=_watch['job']
        if key not in live._jobs:
            stop('Original review finished or was dismissed')
            return
        now=time.monotonic()
        if not _watch['dirty'] or now-_watch['dirty']<2. or now-_watch['last']<8.:return
        if bpy.context.mode!='OBJECT' or live.busy() or getattr(bpy.context.screen,'is_animation_playing',False):return
        if bpy.app.is_job_running('RENDER') or bpy.app.is_job_running('OBJECT_BAKE'):return
        if any(j['proc'].poll() is None for j in live._jobs.values()):return
        if live.status(key)['state']=='failed':
            stop('Check the last worker error before restarting')
            return
        # Recycle only old automatic reviews. Never evict another user's edit.
        if len(live._jobs)>=4:
            discard=next((k for k,j in live._jobs.items() if k!=key and j.get('automatic')),None)
            if discard is None:
                _watch['full']=True
                return
            live.forget(discard)
        refresh()
        result=live.dispatch(_watch['config'])
        token=result['job']
        live._jobs[token]['automatic']=True
        live._jobs[key]['refresh']='A newer automatic review is available'
        _watch.update(dirty=0.,full=False,last=time.monotonic(),job=token,count=_watch['count']+1)
        quick._last_job=token
    except Exception as exc:
        stop(str(exc)[:160])
