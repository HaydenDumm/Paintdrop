"""Opt-in scene cleanup. Revalidate every selected item before writing a recovery copy."""
from hashlib import blake2b
from pathlib import Path
import re

import bpy
import numpy as np


def local(block):
    return not (block.library or block.override_library or block.use_fake_user or block.asset_data)


def fingerprint(image):
    """Only ordinary, loaded, single pictures. Include interpretation, flags and actual stored pixels."""
    if (image.source not in {'FILE', 'GENERATED'} or image.type not in {'IMAGE','UV_TEST'} or
            not image.has_data or not local(image) or not len(image.pixels)):
        return
    digest = blake2b(digest_size=24)
    digest.update(repr((tuple(image.size), image.colorspace_settings.name, image.alpha_mode,
                        image.is_float, image.use_half_precision, image.channels)).encode())
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    digest.update(memoryview(pixels))
    return digest.hexdigest()


def inventory():
    """Keys include session identity so an old checkbox cannot refer to a recreated item."""
    rows = {}

    def add(kind, obj, desc, *more):
        key = blake2b(repr((kind, obj.session_uid, obj.name, more)).encode(), digest_size=10).hexdigest()
        rows[key] = dict(id=key, kind=kind, name=obj.name, description=desc)

    instances = {o.instance_collection for o in bpy.data.objects if o.instance_collection}
    for c in bpy.data.collections:
        if not local(c) or c.children or c.instance_offset.length>0:
            continue
        if not c.objects or re.search(r'\b(old|archive|obsolete|backup|unused)\b', c.name.replace('_',' '), re.I):
            if c in instances:
                continue
            add('collection', c, 'Unlink collection (%d objects)'%len(c.objects),
                sorted((o.name, o.session_uid) for o in c.objects), c.users)
    for m in bpy.data.materials:
        if not local(m) or not m.node_tree or m.node_tree.animation_data:
            continue
        for node in m.node_tree.nodes:
            if (node.type=='TEX_IMAGE' and node!=m.node_tree.nodes.active and
                    not any(p.is_linked for p in (*node.inputs, *node.outputs))):
                add('node', m, node.name, node.name, node.as_pointer(), node.image.session_uid if node.image else 0)
    seen = {}
    for image in sorted(bpy.data.images, key=lambda i:(-i.users,i.name)):
        if not image.users:
            continue
        digest = fingerprint(image)
        if not digest:
            continue
        if digest in seen:
            keeper = seen[digest]
            add('duplicate', image, keeper.name, keeper.session_uid, digest, image.users)
        else:
            seen[digest] = image
    for group in ('meshes', 'materials', 'images', 'curves', 'armatures', 'actions', 'node_groups'):
        for data in getattr(bpy.data, group):
            if not data.users and local(data) and (group!='images' or data.type in {'IMAGE','UV_TEST'}):
                add(group, data, 'Unused '+group)
    return rows


def scene_tidy(d, stage):
    items = inventory()
    ids = d.get('remove') or []
    if not ids:
        return dict(count=len(items), candidates=list(items.values()))
    if not isinstance(ids, list) or not all(isinstance(k, str) and k in items for k in ids):
        raise ValueError('Select current IDs from the scene_tidy inventory')
    ids = list(dict.fromkeys(ids))
    path = Path(d.get('backup') or '')
    if not path.is_absolute() or path.suffix.lower()!='.blend' or not path.parent.is_dir() or path.exists():
        raise ValueError('Choose a new absolute .blend backup in an existing directory')
    chosen = [items[k] for k in ids]
    if any(x['kind']=='materials' and any(y['kind']=='node' and y['name']==x['name'] for y in chosen) for x in chosen):
        raise ValueError('Choose the unused material or its nodes separately')

    def apply():
        if bpy.context.mode!='OBJECT':
            raise ValueError('Finish editing before cleaning up the scene')
        current = inventory()
        if path.exists() or not set(ids)<=current.keys():
            raise ValueError('The scene or backup destination changed. Review the list again')
        # A copy keeps the artist on the same working file, including unsaved changes.
        # Blender normally drops zero-user IDs when saving. Preserve them in
        # the recovery copy only, including unchecked candidates.
        keep = []
        try:
            for row in current.values():
                if row['kind'] in {'collection','duplicate','node'}:
                    continue
                block = getattr(bpy.data, row['kind'])[row['name']]
                if not block.use_fake_user:
                    keep.append(block)
                    block.use_fake_user = True
            result = bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True, relative_remap=True,
                                                  check_existing=False)
        finally:
            for block in keep:
                block.use_fake_user = False
        if 'FINISHED' not in result or not path.is_file() or not path.stat().st_size:
            raise ValueError('Recovery copy failed. No items removed')
        for item in chosen:
            kind, name, desc = item['kind'], item['name'], item['description']
            if kind=='node':
                nodes = bpy.data.materials[name].node_tree.nodes
                nodes.remove(nodes[desc])
            elif kind=='collection':
                bpy.data.collections.remove(bpy.data.collections[name])
            elif kind=='duplicate':
                image = bpy.data.images[name]
                image.user_remap(bpy.data.images[desc])
                if not image.users:
                    bpy.data.images.remove(image, do_unlink=False)
            else:
                group = getattr(bpy.data, kind)
                if group.get(name) and not group[name].users:
                    group.remove(group[name], do_unlink=False)

    def restore():
        # Never reload the artist's open project automatically.
        raise ValueError('Use Blender Undo for cleanup or open the recovery copy at '+str(path))

    stage.also(apply, restore)
    return dict(selected=len(ids), backup=str(path), recovery='Blender Undo or recovery copy')


OPS = dict(scene_tidy=scene_tidy)
READS = set()
