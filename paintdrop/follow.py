"""Optional one-object follow mode. Handlers never change scene data."""
from pathlib import Path
import os
import shutil
import time

import bpy

key = None
due = 0.


def stop():
    global key, due
    key,due = None,0.


def track(job_id):
    global key, due
    key,due = job_id,0.


@bpy.app.handlers.persistent
def changed(scene,graph):
    global due
    if not key:
        return
    from . import live
    job = live._jobs.get(key)
    if not job:
        stop()
        return
    for u in graph.updates:
        if u.is_updated_geometry and u.id.original.session_uid in (job['uid'],job['mesh']):
            due = time.monotonic()+1.5
            return


def baseline(source,path):
    # Reuse the unprojected original. Repeated bakes must not accumulate
    # correction, twill, or sharpening. Files are private to these two jobs.
    for name in ('color','normal'):
        old = source/('base-'+name+'.npy')
        if not old.is_file() and not (source/'base-color.npy').exists():
            old = source/(name+'.npy')
        if old.is_file():
            out = path/('base-'+name+'.npy')
            try:
                os.link(old,out)
            except OSError:
                shutil.copyfile(old,out)


def tick():
    global due
    if not key or not due or time.monotonic()<due:
        return
    from . import live
    job = live._jobs.get(key)
    if not job or job.get('reverted'):
        stop()
        return
    if live.runner._active or bpy.context.mode not in ('OBJECT','SCULPT') or live.busy():
        due = time.monotonic()+1
        return
    due = 0.
    try:
        o = live.target(job['name'])
        if o.session_uid!=job['uid'] or o.data.session_uid!=job['mesh']:
            raise ValueError('Object replaced')
        slot = job['options']['slot']
        mat = o.data.materials[slot]
        if not mat or mat.session_uid!=job['installed']:
            raise ValueError('Material replaced')
        data = live.mapping(o.data,slot,True)
        if live.texture_revision(data)==job['revision']:
            return
        if live.digest(data['uv'],data['other'])!=job['layout']:
            raise ValueError('UVs changed. Start a new pass.')
        if live.history.material_key(mat,live.digest,live.pixels)!=job['painted']:
            raise ValueError('New paint detected. Start a new pass.')
        # Review before applying. No scene writes from a timer.
        token = live.submit(o,job['options'],source=job['path'])['job']
        job['refresh'] = token
    except Exception as error:
        job['paused'] = str(error)[:140]
    stop()
