"""Fast local rest-space brush bounds. Never store Blender data across calls."""
import re

import bmesh
import numpy as np

from . import anatomy, clothing, forms


# (anchor, position along bone, radius in bone lengths) in the rest mesh.
_GUIDE = {
    'head':('head',.43,.62), 'neck':('neck',.47,.78),
    'thigh':('thigh',.47,.43), 'calf':('calf',.35,.34),
    'seat':('thigh',.09,.27),
    'shoulder':('upper_arm',.03,.33), 'upper_arm':('upper_arm',.48,.42),
    'elbow':('forearm',.02,.28), 'forearm':('forearm',.46,.43),
    'wrist':('forearm',.96,.22), 'hand':('hand',.50,.81),
    'knee':('calf',0.,.24), 'ankle':('calf',.95,.19),
    'foot':('foot',.53,.59), 'toe':('foot',.9,.27),
    'hips':('hips',.05,.90), 'chest':('chest',.55,.74),
    'abdomen':('spine',.50,.73), 'spine':('spine',.67,.78),
}
_PAIRED = {'thigh','calf','upper_arm','forearm','hand','foot'}
_EXTRA = {'deltoid':'shoulder', 'deltoids':'shoulder', 'gluteal':'seat',
          'shins':'calf', 'legs':'calf', 'biceps':'upper_arm', 'forearms':'forearm'}


def _parse(region):
    """Normalize a user selection strictly. Never change 'nose tip' into 'head'."""
    words = re.findall('[a-z]+', re.sub('([a-z])([A-Z])',r'\1 \2',str(region)).lower())
    sides = [s[0].upper() for s in words if s in ('left','right','l','r')]
    key = ''.join(s for s in words if s not in ('left','right','l','r','both'))
    part = _EXTRA.get(key, anatomy._ALIASES.get(key))
    if not part or len(sides)>1 or (sides and 'both' in words):
        raise ValueError('Choose an anatomical region, e.g. neck or calf.L')
    return part, sides[0] if sides else ''


def _anchors(obj, rig):
    # A rig may carry an old body and a separately weighted base. Prefer
    # the bound deformation chain, then regular controls over helper bones.
    groups = set(obj.vertex_groups.keys())
    choices = {}
    for b in rig.data.bones:
        label = anatomy._label(b.name)
        if not label:
            continue
        name = b.name.lower().split(':')[-1]
        priority = (b.name in groups, b.use_deform, not name.startswith(('h_', 'mch-', 'org-')),
                    name.startswith('base_'), -len(name))
        if label not in choices or priority>choices[label][0]:
            choices[label] = (priority, b)
    return {k:value[1] for k,value in choices.items()}


def limb_bones(obj, rig, bones, aliases):
    """Prefer this mesh's actual leg/arm chain over an unweighted legacy rig."""
    result = dict(bones)
    anchors = None
    for base, region in [('thigh','thigh'), ('shin','calf'), ('uarm','upper_arm'),
                         ('farm','forearm'), ('hand','hand'), ('foot','foot')]:
        for side in 'LR':
            key = base+side
            if key in aliases or (key in result and result[key].name in obj.vertex_groups):
                continue
            if anchors is None:
                anchors = _anchors(obj,rig)
            candidate = anchors.get(region+'.'+side)
            if candidate and candidate.name in obj.vertex_groups:
                result[key] = candidate
    return result


def group_weights(obj, names):
    """Extract a small set of dense weights once without retaining RNA pointers.

    Reading the deform layer is faster than creating a Python RNA wrapper per
    membership. Use direct reads for tiny meshes or where duplicating all faces
    and key blocks would require a large temporary buffer.
    """
    mesh = obj.data
    count = len(mesh.vertices)
    out = {g.name:np.zeros(count) for g in obj.vertex_groups if g.name in names}
    if not out:
        return out
    slots = {obj.vertex_groups[name].index:a for name,a in out.items()}
    keys = len(mesh.shape_keys.key_blocks) if mesh.shape_keys else 0
    if (obj.mode!='OBJECT' or count<1024 or count>220_000 or len(mesh.loops)>1_300_000
            or keys*count>3_000_000):
        for v in mesh.vertices:
            for w in v.groups:
                values = slots.get(w.group)
                if values is not None:
                    values[v.index] = w.weight
        return out
    bm = bmesh.new(use_operators=False)
    try:
        bm.from_mesh(mesh,use_shape_key=False)
        layer = bm.verts.layers.deform.active
        if layer is not None:
            for v in bm.verts:
                for group,weight in v[layer].items():
                    values = slots.get(group)
                    if values is not None:
                        values[v.index] = weight
    finally:
        bm.free()
    return out


def _balls(obj, rig, part, side):
    if part not in _GUIDE:
        return []
    label, fraction, ratio = _GUIDE[part]
    anchors = _anchors(obj, rig)
    if side and label not in _PAIRED:
        return []
    sides = side or ('LR' if label in _PAIRED else '')
    names = [label+'.'+s for s in sides] if sides else [label]
    if not side and not any(key in anchors for key in names):
        names = [label]
    try:
        matrix = obj.matrix_world.inverted() @ rig.matrix_world
    except ValueError as exc:
        raise ValueError('Check the mesh scale') from exc
    balls = []
    if part=='seat':
        # Leg orientation supplies the back axis even on a rotated rest mesh.
        legs = [anchors.get('thigh.'+s) for s in 'LR']
        if not all(legs):
            return []
        across = legs[0].head_local - legs[1].head_local
        down = sum((b.tail_local-b.head_local for b in legs),across*0.)
        back = across.cross(down)
        if back.length<1.e-9:
            return []
        back.normalize()
    for key in names:
        b = anchors.get(key)
        if not b:
            continue
        start = np.asarray(matrix @ b.head_local)
        end = np.asarray(matrix @ b.tail_local)
        axis = end-start
        radius = float(np.linalg.norm(axis))*ratio
        if not np.isfinite(radius) or radius<1.e-8:
            continue
        center = start+axis*fraction
        if part=='seat':
            center += np.asarray(matrix.to_3x3() @ back)*(.16*b.length)
        balls.append((center, radius))
    return balls


def _group_bounds(obj, part, side, coords):
    # Explicit guides work for imported meshes without a matching rig.
    keys = {part+'.'+side} if side else {part,part+'.L',part+'.R'}
    selected = {g.index for g in obj.vertex_groups
                if anatomy._label(g.name.replace('gluteal','glute')) in keys}
    if selected:
        ids = [v.index for v in obj.data.vertices
               if any(w.group in selected and w.weight>=.25 for w in v.groups)]
        coords = coords[ids]
    elif anatomy._label(obj.name) not in keys:
        return None
    if len(coords)<3:
        return None
    center = np.median(coords,axis=0)
    radius = float(np.quantile(np.linalg.norm(coords-center,axis=1),.88))*1.22
    return (center,radius) if radius>1.e-8 else None


def brush_bounds(obj, region):
    """Return local brush spheres. Separate paired sides to spare the torso."""
    if obj is None or obj.type!='MESH' or obj.data.is_editmode or len(obj.data.vertices)<3:
        raise ValueError('Choose a mesh outside Edit mode')
    if obj.mode=='SCULPT' and getattr(obj,'use_dynamic_topology_sculpting',False):
        raise ValueError('Finish dynamic topology before locating a brush')
    part, side = _parse(region)
    rig = clothing._rig(obj)
    if rig is None and obj.parent and obj.parent.type=='ARMATURE':
        rig = obj.parent
    balls = _balls(obj,rig,part,side) if rig else []
    v = forms.field(obj.data.vertices)
    def covered(center,radius):
        d = v-center.astype('f')
        return np.count_nonzero(np.einsum('ij,ij->i',d,d)<radius**2)>=3

    valid = [(c,r) for c,r in balls if covered(c,r)]
    if not valid and not side and _GUIDE.get(part,('',))[0] in _PAIRED:
        for suffix in 'LR':
            match = _group_bounds(obj,part,suffix,v)
            if match is not None:
                valid.append(match)
    if not valid:
        match = _group_bounds(obj,part,side,v)
        if match is None:
            raise ValueError('Cannot locate '+str(region)+' on '+obj.name)
        valid = [match]
    if len(valid)==2:
        # Keep falloffs from stacking at the centerline on narrow stances.
        half = float(np.linalg.norm(valid[0][0]-valid[1][0]))*.5
        valid = [(c,min(r,half)) for c,r in valid]
        if not all(covered(c,r) for c,r in valid):
            raise ValueError('Paired regions overlap. Specify a local center and radius')
    if not all(np.isfinite(c).all() and np.isfinite(r) for c,r in valid):
        raise ValueError('Invalid anatomy bounds')
    return [(c.tolist(),r) for c,r in valid]


def bounds(obj, region):
    """One enclosing local-space sphere for inspection or explicit symmetry."""
    balls = brush_bounds(obj,region)
    if len(balls)==1:
        return balls[0]
    center = np.mean([p for p,r in balls],axis=0)
    radius = max(float(np.linalg.norm(p-center))+r for p,r in balls)
    return center.tolist(),radius
