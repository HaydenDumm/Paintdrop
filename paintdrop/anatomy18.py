"""Studio anatomy review. Rig-informed brushes, creature hints and optional cages.

Only writes on a detached Studio copy. Region weights are sculpt guides, never
deforming bones. Estimates are labelled separately from supplied landmarks.
"""
import re

import bpy
import numpy as np

from . import anatomy23, forms, motion, portrait, tailor
from .forms import ramp

PREFIX = 'PD region | '


def region(obj, name, weights, report, source):
    """Leave hand-edited guides intact if the same recipe is run twice."""
    values = np.clip(np.asarray(weights, float), 0., 1.)
    if not np.isfinite(values).all() or values.shape != (len(obj.data.vertices),):
        raise ValueError('Invalid anatomical region on ' + obj.name)
    ids = np.flatnonzero(values > .12)
    if len(ids) < 3:
        return
    label = PREFIX + name
    if len(label.encode('utf-8')) > 63:
        raise ValueError('Choose a shorter region name')
    group = obj.vertex_groups.get(label)
    if group:
        source = 'existing'
    else:
        group = obj.vertex_groups.new(name=label)
        # Sort the occupied subset, preserving the original 32 -> 255
        # quantization. Avoid 32 full mesh scans for every small region.
        levels = np.rint(values * 32.).astype(np.uint8)
        active = np.flatnonzero(levels)
        order = active[np.argsort(levels[active], kind='stable')]
        starts = np.r_[0,1+np.flatnonzero(np.diff(levels[order])),len(order)]
        for a,b in zip(starts,starts[1:]):
            amount = round(int(levels[order[a]])*255/32)/255
            group.add(order[a:b].tolist(), amount, 'REPLACE')
    report.setdefault(obj.name, {})[name] = dict(vertices=len(ids), source=source)


def rig_regions(obj, rig, bones, aliases, sign, report, hands_only=False):
    """Blend landmark-relative distances with the actual skin weights."""
    q, _ = motion.local(obj, rig)
    bones = anatomy23.limb_bones(obj,rig,bones,aliases)
    digits = {f'f{s}{i}_{j}' for s in 'LR' for i in range(5) for j in range(3)}
    names = {aliases.get(k,k) for k in digits if aliases.get(k,k) in rig.data.bones}
    if not hands_only:
        names.update(bones[k+s].name for k in ('thigh','uarm','shin','farm')
                     for s in 'LR' if k+s in bones)
    weights = anatomy23.group_weights(obj,names)
    def add(name, value):
        region(obj, name, value, report, 'rig')
    for side in 'LR':
        for i, label in enumerate(('thumb', 'index', 'middle', 'ring', 'little')):
            digits = [f'f{side}{i}_{j}' for j in range(3)]
            finger = [weights[aliases.get(k,k)] for k in digits if aliases.get(k,k) in weights]
            if finger:
                add(label+'.'+side, sum(finger))
        if hands_only:
            continue
        for kind, near, far in [('thigh', 'hip', 'knee'), ('uarm', 'deltoid', 'elbow'),
                                ('shin', 'knee', 'ankle'), ('farm', 'elbow', 'wrist')]:
            b = bones.get(kind+side)
            if not b or b.length < 1.e-7:
                continue
            w = weights.get(b.name)
            if w is None or not w.any():
                continue
            direction = np.array((b.tail_local-b.head_local).normalized())
            p = (q - np.array(b.head_local)) / b.length
            t = p @ direction
            y = (p[:,1] - t*direction[1]) * sign
            if kind in ('thigh','uarm'):
                distance = np.sqrt(np.einsum('ij,ij->i',p,p))
            band = ramp(.035,.32,t) * ramp(1.05,.76,t) * w
            if kind == 'thigh':
                add('quadriceps.'+side, band * ramp(-.045,.10,y))
                add('hamstrings.'+side, band * ramp(.045,-.095,y))
                add('gluteal.'+side, ramp(.05,-.16,y)*ramp(.53,.16,distance))
            elif kind == 'uarm':
                add('biceps.'+side, band * ramp(-.08,.06,y))
                add('triceps.'+side, band * ramp(.08,-.06,y))
            elif kind == 'shin':
                add('calf.'+side, band * ramp(.08,-.06,y))
            if kind in ('thigh','uarm'):
                add(near+'.'+side, ramp(.41,.13,distance))
            p -= direction
            add(far+'.'+side, ramp(.31,.11,np.sqrt(np.einsum('ij,ij->i',p,p))))


def facial_regions(face, opts, sign, report):
    """Measure in eye-spacing units, adapting mouth, ears and socket guides."""
    origin, span, _, eyes = portrait.eye_frame(face, opts)
    axes = np.array([1., sign, 1.])
    q = (forms.coords(face) - origin) * axes / span
    x, y, z = q.T
    visible = ramp(-.23,.15,y)
    guides = []
    def add(name, value):
        region(face, name, value, report, 'eye frame estimate')
    for center, size in eyes:
        cx, cy, cz = (center - origin) * axes / span
        label = '.L' if cx*sign<0 else '.R'
        rx = .25 if size is None else float(np.clip(size[0]/span,.18,.325))
        rx *= 1.02
        ry = rx*.43
        u = (x-cx)/rx
        v = (z-cz)/ry
        ring = ramp(2.,1.,np.hypot(u,v)) * visible
        add('upper lid'+label, ring*ramp(-.35,.18,v))
        add('lower lid'+label, ring*ramp(.35,-.18,v))
        guides.append(dict(label='Eye'+label, center=[float(cx),float(cz)],
                           radii=[rx,ry], side=0, axis='front'))
        # Ear position follows the lateral relief of this head, never the eyes' depth.
        side = int(np.sign(cx))
        local = q[(x*side>.82) & (z<.38) & (z>-.8) & (y<.15) & (y>-1.85)]
        if len(local)>8:
            ridge=local[local[:,0]*side > max(.9,np.max(local[:,0]*side)*.90)]
            if len(ridge)>2:
                _,ey,ez = np.median(ridge,axis=0)
                spread = ridge[:,2]-ez
                slope = float(np.dot(spread,ridge[:,1]-ey)/max(1.e-6,np.dot(spread,spread)))
                width = np.clip(np.percentile(abs(ridge[:,1]-ey-spread*slope),78),.045,.19)
                height = np.clip(np.percentile(abs(spread),78),.13,.36)
                ear = ramp(.84,1.13,x*side) * ramp(1.3,.72,np.hypot((y-ey)/.46,(z-ez)/.55))
                add('ear'+label, ear)
                guides.append(dict(label='Ear'+label, center=[float(ey),float(ez)],
                                   radii=[float(width),float(height)], side=side, slope=slope))
    # Favor actual lip relief below the nose. The artist can override the level.
    ids = np.flatnonzero((abs(x)<.16) & (z<-.72) & (z>-1.04))
    level = -.86
    if len(ids)>3:
        level = float(z[ids[np.argmax(y[ids] - .8*(z[ids]+.86)**2)]])-.04
    level = tailor.number(opts, 'lip_level', level, -1.6, -.35)
    add('lips', ramp(1.4,.74,np.hypot(x/.38,(z-level)/.17))*visible)
    add('nose', ramp(1.2,.38,np.hypot(x/.22,(z+.34)/.42))*visible)
    add('jaw', ramp(-.64,-.98,z)*ramp(-1.65,-1.27,z)*ramp(-.72,-.13,y))
    guides.append(dict(label='Lips', center=[0.,level], radii=[.31,.091], side=0, axis='front'))
    return q, origin, span*axes, guides


CREATURE = {'paw','paws','hoof','hooves','talons','claws','horn','horns','tail','tails',
            'wing','wings','antler','antlers','fang','fangs','muzzle','snout','beak','flipper'}


def words(name):
    return re.findall('[a-z]+', re.sub('([a-z])([A-Z])', r'\1 \2', name).lower())


def creature_regions(parts, sign, report):
    """No human height bands. Preserve named appendages and symmetric pairs."""
    found = set()
    labels = CREATURE | {'foot','feet','head','ear','ears','nose','arm','arms','leg','legs','fin','fins'}
    for obj in parts:
        for g in list(obj.vertex_groups):
            if not g.name.startswith(PREFIX) and set(words(g.name)) & labels:
                region(obj,g.name,forms.weights(obj,g.name),report,'weight group')
        tag = next((k for k in words(obj.name) if k in labels), None)
        if not tag and obj != parts[0]:
            continue
        v = forms.coords(obj)
        if not len(v):
            continue
        low, high = v.min(0), v.max(0)
        x, y, z = ((v-low)/np.maximum(high-low,1.e-10)).T
        if tag:
            found.add(tag)
            region(obj,tag,np.ones(len(v)),report,'part')
        for side, value in (('L',-sign),('R',sign)):
            w = (x-.5)*value
            if tag in ('feet','paws','claws','talons','hooves','wings','horns','ears','legs','arms','fins'):
                region(obj, tag+'.'+side, ramp(-.02,.05,w), report, 'lateral estimate')
            elif tag == 'head':
                # Isolate upper lateral tufts only where the contour extends
                # past the middle band. Do not assume human ear positions.
                mid = w[(z>.28)&(z<.63)]
                if len(mid):
                    base = np.percentile(mid,98)
                    if np.any((w>base+.022)&(z>.66)):
                        region(obj,'ear candidate.'+side,ramp(base-.17,base,w)*ramp(.57,.82,z),report,'silhouette')
                region(obj,'cheek.'+side,ramp(.01,.27,w)*ramp(.71,.37,z)*ramp(.0,.25,z)
                       * ramp(-.09,.23,(y-.5)*sign),report,'silhouette')
            elif not tag and high[0]-low[0] > 1.55*(high[2]-low[2]):
                region(obj,'forelimb candidate.'+side,ramp(.12,.36,w),report,'silhouette')
    return sorted(found)


def run(parts, rig, spec):
    """Called by studio.process in a Blender background worker."""
    if not bpy.app.background or bpy.context.mode != 'OBJECT':
        raise ValueError('Use Studio in Object mode for an isolated anatomy copy')
    options = spec['anatomy']
    if not isinstance(options,dict):
        raise ValueError('Supply an anatomy settings object')
    kind = options.get('type','auto')
    if kind not in ('auto','human','creature'):
        raise ValueError('Choose auto, human or creature')
    lookup = {obj.name:obj for obj in parts}
    bones = motion.mapped(rig,spec) if rig else {}
    if kind=='auto':
        named = any(set(words(obj.name)) & CREATURE for obj in parts)
        kind = 'creature' if named and 'thighL' not in bones else 'human'
    sign = 1 if spec.get('forward','-Y')=='+Y' else -1
    report = dict(type=kind,regions={})
    regions = report['regions']
    if kind=='creature':
        report['parts'] = creature_regions(parts,sign,regions)
    elif rig:
        aliases = spec.get('bones',{})
        rig_regions(parts[0],rig,bones,aliases,sign,regions)
        for obj in parts[1:]:
            if {'hands','hand'} & set(words(obj.name)):
                rig_regions(obj,rig,bones,aliases,sign,regions,True)
        if options.get('guides'):
            from . import quadguide
            report['fingers'] = quadguide.fingers(lookup[options.get('hand_mesh',parts[0].name)],rig,aliases)
    if options.get('face'):
        name = options['face']
        if name not in lookup:
            raise ValueError('Include the face in parts')
        face = lookup[name]
        cfg = dict(options,forward=spec.get('forward','-Y'))
        if 'centers' not in cfg and not all(n in lookup for n in cfg.get('eyes',['Eyeball.L','Eyeball.R'])):
            raise ValueError('Include the eye meshes or supply two local XYZ centers')
        frame = facial_regions(face,cfg,sign,regions)
        if options.get('guides'):
            from . import quadguide
            report['features'] = quadguide.features(face,frame)
    for entry in options.get('regions',[]):
        obj = lookup[entry['object']]
        p = np.array(entry['center'],float)
        axes = np.broadcast_to(entry['radii'],(3,))
        if p.shape!=(3,) or not np.isfinite(p).all() or not np.isfinite(axes).all() or min(axes)<=0:
            raise ValueError('Enter local XYZ center and positive anatomical radii')
        region(obj,entry['name'],ramp(1.,.5,np.linalg.norm((forms.coords(obj)-p)/axes,axis=1)),regions,'artist')
    if options.get('hips'):
        from . import thigh
        report['hips'] = thigh.train(parts,rig,spec,options)
    if options.get('quads'):
        from . import quadguide
        target = int(tailor.number(options,'quads',3000,200,50000))
        obj = lookup[options.get('cage',parts[0].name)]
        report['cage'] = quadguide.generate(obj,target,PREFIX,options.get('method','collapse'))
    return report
