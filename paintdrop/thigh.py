"""Pose-space upper-leg support. Solve on the worker's copy only.

Train against the actual evaluated skin and clothing, with existing correctives
enabled. Compare the anterior surface with a rolling hinge, allowing
compression near the pelvis. The artist's rest shape is never overwritten.
"""
import bpy
import numpy as np
from mathutils import Matrix, Vector
from . import forms, motion, clearance, playback, clothing
from .portrait import bounded, apply_keys
from .tailor import number

ANGLES = (38, 64, 90)
PREFIX = 'PD | Thigh roll '


def bend(bone, angle, sign):
    r = bone.matrix_local.to_3x3().normalized()
    turn = Matrix.Rotation(np.deg2rad(angle * sign), 3, 'X')
    return {bone.name: (r.transposed() @ turn @ r).to_4x4()}


def drive(key, rig, bone, sign, index):
    """Linear interpolation of adjacent correctives in local quaternion space."""
    driver = key.driver_add('value').driver
    driver.type = 'SCRIPTED'
    axis = bone.matrix_local.to_3x3().normalized().transposed() @ Vector((sign, 0, 0))
    terms = []
    for letter, coefficient in zip('xyz', axis):
        var = driver.variables.new()
        var.type = 'TRANSFORMS'
        var.name = letter
        target = var.targets[0]
        target.id = rig
        target.bone_target = bone.name
        target.transform_type = 'ROT_' + letter.upper()
        target.rotation_mode = 'QUATERNION'
        target.transform_space = 'LOCAL_SPACE'
        terms.append(f'{letter}*{coefficient:.7f}')
    t = '(' + '+'.join(terms) + ')'
    a = np.sin(np.deg2rad((10, *ANGLES)) / 2)
    left = f'({t}-{a[index]:.7f})/{a[index + 1] - a[index]:.7f}'
    right = '1' if index == len(ANGLES) - 1 else (
        f'({a[index+2]:.7f}-{t})/{a[index+2]-a[index+1]:.7f}')
    driver.expression = f'max(0,min({left},{right}))'


class Section:
    """All measurements in a hip frame, in units of femur length."""

    def __init__(self, obj, rig, bone, center_x, sign, options):
        if not any(m.type == 'ARMATURE' and m.object == rig and m.show_viewport for m in obj.modifiers):
            raise ValueError('Hip response needs a visible Armature modifier on ' + obj.name)
        if not clothing.single_source(obj):
            raise ValueError('Make single-user data before fitting ' + obj.name)
        self.broad = options.get('roll','auto') != 'subtle'
        self.obj = obj
        self.inner = bool(options.get('layers')) and obj.name not in options['layers']
        self.f = forms.faces(obj)
        self.v = forms.coords(obj)
        m = np.array(rig.matrix_world.inverted() @ obj.matrix_world)
        units = np.array([1., sign, 1.]) / bone.length
        self.linear = units[:, None] * m[:3, :3]
        self.shift = (m[:3, 3] - np.array(bone.head_local)) * units
        self.mm = forms.cf._scale(rig) * 1000 * bone.length
        self.neutral = self.sample()
        x, y, z = self.neutral.T
        side = (bone.head_local.x - center_x) / bone.length
        if abs(side) < .01:
            raise ValueError('Thigh pivots must be separated from the pelvis centre')
        d = -z
        r = forms.ramp
        support = forms.bounds(obj, self.v, dict(action='studio', design=options))
        # Fade across the pelvis centre, the lateral thigh and the groin.
        band = r(.01, .62, 1 + x / side) * r(.42, .25, abs(x))
        lateral = r(.17,.015,y)*r(.085,.18,x*np.sign(side))
        band *= r(-.20, -.025, y) * r(.60, .41, y) * r(.016-.126*lateral,.155-.055*lateral,d) * r(.68, .42, d)
        if not self.broad:
            band = r(.01,.62,1+x/side)*r(.36,.12,abs(x))
            band *= r(.025,.17,y)*r(.60,.41,y)*r(-.04,.13,d)*r(.68,.42,d)
        self.band = band * support
        self.active = self.band > .10
        self.edges = forms.field(obj.data.edges, 'vertices', 2, 'i')
        self.edges = self.edges[self.active[self.edges].all(axis=1)]
        self.edges = self.edges[self.edge_length(self.neutral) > 1.e-6]
        self.lengths = self.edge_length(self.neutral)

    def sample(self):
        return clearance.sample(self.obj) @ self.linear.T + self.shift

    def edge_length(self, p):
        a, b = self.edges.T
        return np.maximum(1.e-8, np.linalg.norm(p[a] - p[b], axis=1))

    def loss(self, p, angle):
        # Large positive loss means the front surface collapsed toward the bone.
        t = np.deg2rad(angle)
        x, y, z = self.neutral.T
        d = -z
        c, s = np.cos(t), np.sin(t)
        if not self.broad:
            target = np.column_stack((x, y*c+d*s, y*s-d*c))
            lift = target-p
            lift[:,0] = 0.
            lift[:,1] = np.maximum(lift[:,1], y*.97-p[:,1])
            lift[:,2] *= forms.ramp(.10,.42,d)
            return np.maximum(0.,lift)*self.band[:,None]
        # Near the lateral seam the leg can rotate much earlier than at the
        # front. Keep the projected thigh in front of the abdomen during flexion.
        front=forms.ramp(-.025,.22,y)
        blend = forms.ramp(-.185+.213*front, .19+.15*front, d)
        phi = t * blend
        lift = np.zeros_like(p)
        lift[:,1] = y*np.cos(phi) + d*np.sin(phi) + .028*np.sin(np.pi*blend)*s - p[:,1]
        lift[:,2] = y*np.sin(phi) - d*np.cos(phi) - p[:,2]
        lift[:,1] = np.maximum(y - p[:,1],lift[:,1])
        lift[:,2] += .084*s*forms.ramp(.47,.19,d)*forms.ramp(-.105,.125,d)*(1.-front)
        return np.maximum(0.,lift)*self.band[:,None]

    def score(self, p, angle):
        samples = np.linalg.norm(self.loss(p, angle)[self.active], axis=1)
        error = np.abs(np.log(self.edge_length(p) / self.lengths))
        return dict(dip_mm=round(float(samples.mean()*self.mm), 4),
                    strain=round(float(np.mean(np.maximum(0., error-.2)**2)), 6),
                    severe=int(np.sum(error > .40)))

    def relax(self, p, d, cap):
        """Project the desired motion toward edge-length constraints in pose space."""
        a, b = self.edges.T
        rest = self.lengths
        # Compact the stencil. Ignore seams and duplicate points with zero length.
        active, ids = np.unique(np.concatenate([a, b]), return_inverse=True)
        a, b = np.split(ids, 2)
        weight = np.clip(np.median(rest)/rest, .4, 4.)
        den = np.bincount(ids, np.tile(weight, 2))[:, None]
        src = p[active]
        target = d[active]
        movement = target.copy()
        limit = self.band[active, None]
        base = np.linalg.norm(src[a]-src[b], axis=1)
        if self.broad:
            # Let fabric compress across a fold but limit tensile stretch.
            floors = np.minimum(.84*rest, 1.15*base)
            ceilings = 1.06*rest
            pull, tension, bend = .035, .72, .18
        else:
            floors = np.minimum(.89*rest, 1.06*base)
            ceilings = np.maximum(1.12*rest, .94*base)
            pull, tension, bend = .15, .58, .27
        for _ in range(18 if self.broad else 12):
            q = src + movement
            edge = q[a] - q[b]
            length = np.maximum(1.e-8, np.linalg.norm(edge, axis=1))
            error = length - np.clip(length, floors, ceilings)
            force = edge * (weight * error / length)[:, None]
            avg = np.column_stack([np.bincount(ids, np.concatenate([-x, x])) for x in force.T]) / den
            smooth = (movement[b] - movement[a])*weight[:,None]
            smooth = np.column_stack([np.bincount(ids, np.concatenate([x,-x])) for x in smooth.T]) / den
            movement += (pull*(target - movement) + tension*avg + bend*smooth)*limit
            movement *= np.minimum(1., cap/self.mm / np.maximum(1.e-10, np.linalg.norm(movement, axis=1, keepdims=True)))
        d[active] = movement
        return d

    def solve(self, angle, strength, cap):
        p = self.sample()
        d = self.loss(p, angle)
        # Redistribute compression forward into the rolling edge. Restoring
        # height alone would drive the thigh into the lower abdomen.
        if not self.broad:
            d[:,1] += .64*d[:,2]
            d[:,2] *= .56
            d *= forms.ramp(.045,.30,-self.neutral[:,2])[:,None]
            d = .59*d+.41*np.column_stack([forms.smooth(t,self.f,2) for t in d.T])
            d *= strength*forms.ramp(0.,.16,self.band)[:,None]
            d *= np.minimum(1.,cap/self.mm/np.maximum(1.e-10,np.linalg.norm(d,axis=1,keepdims=True)))
            d = self.relax(p,d,cap)
            delta = clearance.unpose(self.obj,d@np.linalg.inv(self.linear).T)
            norm = np.linalg.norm(delta@self.linear.T,axis=1,keepdims=True)
            delta *= np.minimum(1.,cap/self.mm/np.maximum(1.e-10,norm))
            return bounded(self.v,self.f,delta),self.score(p,angle)
        x,y,z=self.neutral.T
        u=forms.ramp(.06,.24,y)
        d[:,2] *= 1.-.265*u
        # Broaden the crest toward the lateral seam instead of concentrating
        # the lifted fabric on the front midline.
        d[:,2] -= u*forms.ramp(.198,.402,-z)*forms.ramp(.68,.44,-z)*(.055-.149*(1.-u))*self.band
        d[:,1] += u*forms.ramp(.425,.18,-z)*.016*self.band
        if self.inner:
            d[:,0] -= .023*forms.ramp(.095,.17,abs(x))*np.sign(x)*self.band
            d[:,1] -= .036*forms.ramp(.0,.18,y)*self.band
            d[:,2] -= .026*forms.ramp(.0,.18,y)*self.band
        d *= (.97-.41*forms.ramp(66.,90.,angle))*forms.ramp(1.,60.,angle)
        d = .85*d + .15*np.column_stack([forms.smooth(t, self.f, 2) for t in d.T])
        # Restore compression in the broad thigh while keeping the crease mobile.
        d *= strength*forms.ramp(0., .16, self.band)[:, None]
        d *= np.minimum(1., cap/self.mm / np.maximum(1.e-10, np.linalg.norm(d, axis=1, keepdims=True)))
        d = self.relax(p, d, cap)
        delta = clearance.unpose(self.obj, d @ np.linalg.inv(self.linear).T)
        # Inverse skinning can amplify displacement in a collapsed region.
        norm = np.linalg.norm(delta @ self.linear.T, axis=1, keepdims=True)
        delta *= np.minimum(1., cap/self.mm / np.maximum(1.e-10, norm))
        return delta, self.score(p, angle)


def clear(s, others, key, angle, cap):
    """A limited inward displacement, only on observed crossings under fabric."""
    x,y,z=s.neutral.T
    t=np.deg2rad(angle)*forms.ramp(.015,.36,-z)
    norm=np.stack((x,y*np.cos(t),y*np.sin(t)),1)
    norm/=np.maximum(1.e-9,np.linalg.norm(norm,axis=1,keepdims=True))
    p=s.sample()
    trees=[forms.tree(k.sample(),k.f) for k in others]
    def hits(q):
        b=forms.tree(q,s.f)
        return [i for t in trees for i,j in b.overlap(t)]
    prev=hits(p)
    best=len(prev)
    win=None
    w=np.zeros(len(x))
    for _ in range(7):
        if not prev: break
        a=np.unique(s.f[prev])
        ww=np.zeros(len(x))
        ww[a]=1.
        w=np.minimum(1.,w+.21*(.26*ww+1.24*forms.smooth(ww,s.f,4)))
        move=-norm*(w*forms.ramp(0.,.45,s.band)*min(.052,cap/s.mm))[:,None]
        prev=hits(p+move)
        if len(prev)<best:
            win=move.copy()
            best=len(prev)
    if win is not None:
        delta=clearance.unpose(s.obj,win@np.linalg.inv(s.linear).T)
        co=forms.field(key.data)
        base = forms.field(s.obj.data.shape_keys.reference_key.data)
        total = co + delta - base
        length = np.linalg.norm(total@s.linear.T,axis=1,keepdims=True)
        total *= np.minimum(1.,cap/s.mm/np.maximum(1.e-10,length))
        key.data.foreach_set('co',(base+total).astype('f').ravel())
        s.obj.data.update()
        bpy.context.view_layer.update()


def train(parts, rig, spec, options):
    """Install only after validating each angle and checking existing channels."""
    if not rig:
        raise ValueError('A skinned character is required for thigh folds')
    bones = motion.mapped(rig, spec)
    if not all(n in bones for n in ('thighL', 'thighR', 'hips')):
        raise ValueError('Map hips, thighL and thighR')
    forward = spec.get('forward', '+Y' if bones['thighL'].head_local.x < bones['hips'].head_local.x else '-Y')
    sign = 1 if forward == '+Y' else -1
    strength = number(options, 'strength', 1., .05, 1.25)
    roll = options.get('roll','auto')
    if roll not in ('auto','full','subtle'):
        raise ValueError('Choose auto, full or subtle for thigh roll')
    if any(bones['thigh'+s].length<1.e-6 for s in 'LR'):
        raise ValueError('Check leg length before fitting')
    if roll == 'auto':
        # Avoid a large reprofiling when the rig already holds leg volume.
        with playback.preview(rig) as pose:
            bone = bones['thighL']
            pose({})
            probe = Section(parts[0], rig, bone, bones['hips'].head_local.x, sign, options)
            if len(probe.edges) < 8:
                raise ValueError('Insufficient front-thigh geometry')
            pose(bend(bone,64,sign))
            loss = probe.score(probe.sample(),64)['dip_mm']/probe.mm
        roll = 'full' if loss>.032 else 'subtle'
    return fit(parts, rig, bones, sign, strength, dict(options,roll=roll))


def fit(parts, rig, bones, sign, strength, options):
    broad = options['roll']=='full'
    cap = number(options, 'limit_mm', 92. if broad else 24., .1, 110.)
    names = options.get('layers', [])
    if not isinstance(names, list) or len(names) > 6:
        raise ValueError('Select at most six fitted layers')
    targets = [parts[0]]
    lookup = {obj.name: obj for obj in parts}
    for name in names:
        if name not in lookup or lookup[name] in targets:
            raise ValueError('Include a distinct fitted layer in parts for ' + str(name))
        targets.append(lookup[name])
    for obj in targets:
        if obj.data.shape_keys and any(k.name.startswith(PREFIX) for k in obj.data.shape_keys.key_blocks):
            raise ValueError('Thigh response already exists on ' + obj.name)
    report = dict(roll=options['roll'],keys=0, poses={}, metric='Mean front-thigh shortfall to a rounded hinge target, mm')
    with playback.preview(rig) as pose:
        def guard():
            if not names:
                return {}
            pairs = [(targets[0].name, name) for name in names]
            total = np.zeros(len(names), int)
            for s in 'LR':
                for angle in (38, 51, 64, 77, 90):
                    pose(bend(bones['thigh'+s], angle, sign))
                    total += playback.measure(lookup, pairs)
            return dict(zip(names, total.tolist()))

        initial = guard()
        for side in 'LR':
            b = bones['thigh'+side]
            if b.length < 1.e-6 or (b.tail_local-b.head_local).z > -.5*b.length:
                raise ValueError('Map the upper legs in an upright rest stance')
            pose({})
            sections = [Section(obj, rig, b, bones['hips'].head_local.x, sign, options) for obj in targets]
            if any(len(s.edges)<8 for s in sections):
                raise ValueError('Insufficient unmasked front-thigh geometry on ' +
                                 ', '.join(s.obj.name for s in sections if len(s.edges)<8))
            # Collect every target before enabling drivers so the training
            # samples never accidentally contain part of an earlier correction.
            samples = []
            for angle in ANGLES:
                pose(bend(b, angle, sign))
                samples.append([s.solve(angle, strength, cap) for s in sections])
            pose({})
            for i, angle in enumerate(ANGLES):
                keyname = f'{PREFIX}{side} {angle}'
                pose(bend(b, angle, sign))
                info = report['poses'][f'{side}{angle}'] = {}
                for s, (delta, before) in zip(sections, samples[i]):
                    obj = s.obj
                    row = info[obj.name] = dict(before=before, after=before)
                    if np.max(np.abs(delta)) < 1.e-7:
                        continue
                    apply_keys(obj, {keyname:delta}, False)
                    key = obj.data.shape_keys.key_blocks[keyname]
                    drive(key, rig, b, sign, i)
                    after = s.score(s.sample(), angle)
                    limit = max(.105,1.6*before['strain']) if broad else 1.15*before['strain']+.002
                    if after['dip_mm'] >= before['dip_mm'] or after['strain'] > limit:
                        key.driver_remove('value')
                        obj.shape_key_remove(key)
                        row['rejected'] = after
                    else:
                        report['keys'] += 1
                        row['after'] = after
                if broad and names:
                    key=targets[0].data.shape_keys.key_blocks.get(keyname)
                    if key:
                        clear(sections[0],sections[1:],key,angle,cap)
                        info[targets[0].name]['after']=sections[0].score(sections[0].sample(),angle)
        final = guard()
        if any(final[name] > initial[name] for name in names):
            # Don't buy a rounder fold by pushing the leg through a fitted shell.
            for obj in targets:
                if obj.data.shape_keys:
                    for key in reversed(list(obj.data.shape_keys.key_blocks)):
                        if key.name.startswith(PREFIX):
                            key.driver_remove('value')
                            obj.shape_key_remove(key)
            for row in report['poses'].values():
                for obj in row.values():
                    obj['after'] = obj['before']
            report.update(keys=0, rejected_contacts=final)
            final = initial
        report.update(contacts=[initial, final])
    if broad and not report['keys']:
        fallback = fit(parts,rig,bones,sign,strength,dict(options,roll='subtle'))
        fallback['fallback'] = 'Full thigh response did not pass the guards'
        return fallback
    return report
