"""Small, reversible regional edits in a measured rest frame.

Axes are local to a joint or shared torso, not the scene. The proposal uses
actual skin weights or named reconstruction regions and respects artist masks.
"""
import numpy as np

from . import clothing as cf, forms, motion, portrait
from .forms import ramp
from .tailor import number

FACE = ('jaw', 'cheek', 'nose', 'lips', 'chin')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')
FOOT = ('foot', 'heel', 'arch', 'toes')
HAND = ('hand', 'fingers', *DIGITS)
LIMBS = dict(upper_arm='uarm', forearm='farm', thigh='thigh', calf='shin', ankle='shin')
# Peak and half-band in hip-to-shoulder units.
TRUNK = dict(shoulders=(1., .32), chest=(.768, .32), ribs=(.56, .32),
             waist=(.334, .30), hips=(.055, .37), seat=(-.106, .38))
REGIONS = (*TRUNK, *LIMBS, *HAND, *FOOT, *FACE)
MODES = ('width', 'depth', 'height', 'volume')


def _side(spec):
    side = spec.get('side', 'both')
    if side not in ('L', 'R', 'both'):
        raise ValueError('Choose L, R or both')
    return side


def _unit(d):
    length = np.linalg.norm(d)
    if length < 1.e-7:
        raise ValueError('Check coincident joint anchors')
    return d / length


def _frame(axis, across=None):
    z = _unit(axis)
    if across is None or abs(z @ _unit(across)) > .96:
        across = np.eye(3)[0 if abs(z[0]) < .92 else 1]
    y = _unit(np.cross(z, across))
    return np.vstack((np.cross(y, z), y, z))


def _direction(bones, spec):
    f = spec.get('forward', 'auto')
    if f not in ('auto', '-Y', '+Y'):
        raise ValueError('Choose +Y or -Y')
    if f == 'auto':
        for base in ('thigh', 'uarm', 'hand', 'foot'):
            if base+'L' in bones and base+'R' in bones:
                return 1 if bones[base+'L'].head_local.x < bones[base+'R'].head_local.x else -1
        return -1
    return 1 if f == '+Y' else -1


def _scale(q, origin, mode, axes=None):
    d = q - origin
    if mode == 'volume':
        return d
    u = (np.eye(3) if axes is None else axes)[MODES.index(mode)]
    return (d @ u)[:,None] * u


def _face(obj, q, spec, name, mode, side):
    origin, span, sign, _ = portrait.eye_frame(obj, spec)
    coords = (q-origin)*[1, sign, 1]/span
    x,y,z = coords.T
    # Isolate the front of the cranium. Preserve eyelids and the ear roots.
    lateral, up, width, height = {
        'jaw': (.57, -.89, .55, .47), 'chin': (0., -1.16, .51, .39),
        'cheek': (.64, -.38, .46, .33), 'lips': (0., -.86, .43, .19),
        'nose': (0., -.39, .255, .43)}[name]
    w = ramp(1.14, .32, np.hypot((abs(x)-lateral)/width, (z-up)/height))
    w *= ramp(-.67 if name=='jaw' else -.27, .12, y)
    w *= ramp(.95, .78, abs(x)) if name=='cheek' else 1.
    if side != 'both':
        w *= ramp(-.04, .12, x*sign*(-1 if side=='L' else 1))
    # Depth operates relative to the feature's base, not to the skull center.
    roots = y[w>.1]
    if len(roots)<4:
        raise ValueError('Region misses the measured face. Check the eyes and front axis')
    depth = np.percentile(roots, 14)-.08
    d = _scale(coords, [0., depth, up], mode)
    return d*[1,sign,1]*span*w[:,None], 'eyes'


def _torso(q, bones, region, mode, side, sign):
    if any(k not in bones for k in ('hips', 'uarmL', 'uarmR')):
        raise ValueError('Map hips, uarmL and uarmR or supply a named region')
    hip = np.array(bones['hips'].head_local)
    l,r = (np.array(bones['uarm'+k].head_local) for k in 'LR')
    shoulders = .5*(l+r)
    frame = _frame(shoulders-hip, r-l)
    length = np.linalg.norm(shoulders-hip)
    breadth = np.linalg.norm(r-l)/2
    p = (q-hip) @ frame.T
    x,y,z = p.T
    t = z/length
    center,half = TRUNK[region]
    w = ramp(1.,.31,abs(t-center)/half)
    # Right-handed body frame has X toward anatomical right, Y forward.
    w *= ramp(1.81 if region=='shoulders' else 1.55,1.30 if region=='shoulders' else 1.09,
              np.abs(x)/breadth)
    if region=='shoulders':
        w *= ramp(.25,.90,abs(x)/breadth)
    if region=='seat':
        w *= ramp(.06,-.29,y/breadth)
    if region=='chest':
        w *= ramp(-.55,.28,y/breadth)
    if side!='both':
        w *= ramp(0,.32,x/breadth*(-1 if side=='L' else 1))
    return (_scale(p,[0.,0.,length*center],mode)*w[:,None]) @ frame, 'torso'


def _groups(obj, names):
    """One Blender RNA pass regardless of how many named digits are requested."""
    index = {g.index:g.name for g in obj.vertex_groups if g.name in names}
    groups = {name:np.zeros(len(obj.data.vertices)) for name in index.values()}
    if not index:
        return groups
    for i,v in enumerate(obj.data.vertices):
        for slot in v.groups:
            name = index.get(slot.group)
            if name is not None:
                groups[name][i] = slot.weight
    return groups


def _center(q, mask):
    part = q[mask>.18]
    if len(part)<4: return None
    return np.percentile(part,[2,98],axis=0).mean(0)


def _arms_legs(q, bones, obj, name, mode, sides):
    result = np.zeros_like(q)
    ids = [bones.get(LIMBS[name]+s) for s in sides]
    if not all(ids):
        raise ValueError('Map the arm or leg bones first')
    groups = _groups(obj, {b.name for b in ids})
    for b in ids:
        if b.name not in groups: continue
        slope = np.array(b.tail_local-b.head_local)
        axes = _frame(slope)
        t = ((q - np.array(b.head_local)) @ axes[2])/b.length
        peak,span = {'ankle':(.91,.25),'calf':(.355,.51)}.get(name,(.485,.61))
        w = ramp(1.,.24,abs(t-peak)/span) * groups[b.name]
        result += _scale(q,np.array(b.head_local)+peak*slope,mode,axes)*w[:,None]
    return result, 'joint'


def _parts(q, bones, obj, spec, name, mode, sides, sign):
    """Use a distinct axis per finger to prevent scaling adjacent knuckles apart."""
    finger = name in ('fingers', *DIGITS)
    hand = name in HAND
    aliases = spec.get('bones',{})
    roots = {}
    candidates = set()
    for s in sides:
        key = ('hand' if hand else 'foot')+s
        b = bones.get(key)
        roots[s] = b
        if b: candidates.add(b.name)
        for i,word in enumerate(DIGITS if hand else ('toes',)):
            candidates.add('PD region | '+word+'.'+s)
            if hand:
                candidates.update(aliases.get('f%s%d_%d'%(s,i,j),'f%s%d_%d'%(s,i,j)) for j in range(3))
            else:
                candidates.add(aliases.get('toe'+s,'toe'+s))
    groups = _groups(obj,candidates)
    d = np.zeros_like(q)
    for side in sides:
        root = roots[side]
        envelope = np.zeros(len(q))
        if root and root.name in groups:
            envelope += groups[root.name]
        digits = {}
        for i,word in enumerate(DIGITS if hand else ('toes',)):
            anchor = 'PD region | '+word+'.'+side
            labels = ['f%s%d_%d'%(side,i,j) for j in range(3)] if hand else ['toe'+side]
            ids = [aliases.get(k,k) for k in labels]
            weight = sum((groups[k] for k in ids if k in groups), np.zeros(len(q)))
            if not weight.any() and anchor in groups:
                weight = groups[anchor]
            center = _center(q,weight)
            if center is None: continue
            digits[word] = (weight,center,ids)
            envelope += weight
        if obj.get('pd_extremity')==('hand' if hand else 'foot') and obj.get('pd_side')==side:
            envelope.fill(1.)
        if finger:
            for word,(weight,center,ids) in digits.items():
                if name not in ('fingers',word): continue
                rig = cf._rig(obj)
                chain = [rig.data.bones[k] for k in ids if rig and k in rig.data.bones]
                if len(chain)>=2:
                    origin = np.array(chain[0].head_local)
                    axis = np.array(chain[-1].tail_local)-origin
                else:
                    cloud = q[weight>.18]
                    axis = np.linalg.eigh(np.cov(cloud.T))[1][:,-1]
                    origin = center
                across = None
                if 'index' in digits and 'little' in digits:
                    across = digits['index'][1]-digits['little'][1]
                frame = _frame(axis,across)
                pivot = origin if mode=='height' else center
                d += _scale(q,pivot,mode,frame)*weight[:,None]
            continue
        center = _center(q,envelope)
        if center is None: continue
        if hand:
            w = np.clip(envelope,0.,1.)
            if root is not None and 'middle' in digits:
                center = np.array(root.head_local)
                axis = digits['middle'][1]-center
                across = (digits['index'][1]-digits['little'][1]) if 'index' in digits and 'little' in digits else None
                axes = _frame(axis,across)
            else:
                axes = None
        else:
            cloud = q[envelope>.25]
            low, high = np.percentile(cloud[:,1]*sign,[1,99])
            t = (q[:,1]*sign-low)/max(high-low,1.e-6)
            w = np.clip(envelope,0.,1.)
            if name=='heel':
                w *= ramp(.36,.12,t)
            elif name=='toes':
                w *= digits['toes'][0] if 'toes' in digits else ramp(.68,.85,t)
            elif name=='arch':
                lo,hi = np.percentile(cloud[:,2],[2,97])
                w *= ramp(1.,.25,abs(t-.46)/.32) * ramp(.75,.25,(q[:,2]-lo)/max(hi-lo,1.e-6))
                # Increase arch height with positive values.
                if mode=='height':
                    d[:,2] += (hi-lo)*w
                    continue
            center = _center(q,w)
            if center is None: continue
            axes = None
        d += _scale(q,center,mode,axes)*w[:,None]
    return d, 'digits' if finger else 'extremity'


def _named(obj, q, region, mode, sides, sign):
    """Unrigged reconstructions expose semantic groups, not joint anchors."""
    names = dict(shoulders='shoulder',waist='torso',ribs='torso',hips='pelvis',
                 calf='shin',seat='glutes',arch='foot',heel='foot',toes='foot',ankle='shin')
    name = names.get(region,region)
    if name not in obj.vertex_groups:
        raise ValueError('Choose a rigged mesh, marked reconstruction or generated extremity')
    mask = forms.weights(obj,name)
    d = np.zeros_like(q)
    for side in (['both'] if region in TRUNK and len(sides)==2 else sides):
        m = mask.copy()
        if side!='both':
            m *= ramp(0., max(np.ptp(q[:,0])*.035,1.e-6), q[:,0]*sign*(-1 if side=='L' else 1))
        center = _center(q,m)
        if center is None: continue
        if region in ('waist','ribs','ankle','calf','toes','heel','arch'):
            i = 1 if region in ('toes','heel','arch') else 2
            a = q[:,i]*(sign if i==1 else 1.)
            low,high = np.percentile(a[m>.18],[2,98])
            t = (a-low)/max(high-low,1.e-6)
            mid,r = {'waist':(.25,.5),'ribs':(.78,.5),'ankle':(.09,.29),'calf':(.62,.55),
                     'toes':(.96,.32),'heel':(.03,.31),'arch':(.49,.31)}[region]
            m *= ramp(1.,.24,abs(t-mid)/r)
        m = forms.smooth(m,forms.faces(obj),4)
        d += _scale(q,center,mode)*m[:,None]
    return d, 'region'


def proportion(obj, spec, apply):
    """Create one independently reversible shape key at the current rest mix."""
    name = spec.get('region')
    mode = spec.get('mode', 'width')
    if name not in REGIONS or mode not in MODES:
        raise ValueError('Set region and choose width, height, depth or volume')
    percent = number(spec,'percent',5,-20,20)
    if abs(percent)<.01:
        raise ValueError('Use a nonzero signed percentage')
    side = _side(spec)
    sides = ('L','R') if side=='both' else (side,)
    v = forms.coords(obj)
    rig = cf._rig(obj)
    if name in FACE:
        delta,source = _face(obj,v,spec,name,mode,side)
    else:
        bones = motion.mapped(rig,spec) if rig else {}
        sign = _direction(bones,dict(forward=obj.get('pd_forward','auto')) if 'forward' not in spec else spec)
        if rig:
            mat = np.array(rig.matrix_world.inverted() @ obj.matrix_world)
            q = v @ mat[:3,:3].T + mat[:3,3]
            inv = np.linalg.inv(mat[:3,:3])
        else:
            q,inv = v,np.eye(3)
        if name in TRUNK and rig:
            d,source = _torso(q,bones,name,mode,side,sign)
        elif name in LIMBS and rig:
            d,source = _arms_legs(q,bones,obj,name,mode,sides)
        elif name in (*HAND,*FOOT) and (rig or obj.get('pd_extremity')):
            d,source = _parts(q,bones,obj,spec,name,mode,sides,sign)
        else:
            d,source = _named(obj,q,name,mode,sides,sign)
        delta = d @ inv.T
    mask = forms.bounds(obj,v,dict(action='proportion',design=spec))
    delta *= (mask*percent/100.)[:,None]
    active = np.linalg.norm(delta,axis=1)>1.e-10
    if active.sum()<3:
        raise ValueError('No editable vertices in this region. Check side, weights and masks.')
    # Only the affected triangles and their one-ring neighbors can change.
    f = forms.faces(obj)
    delta = portrait.bounded(v,f[active[f].any(1)],delta)
    mm = np.linalg.norm(delta,axis=1)*cf._scale(obj)*1000
    count = int((mm>.00001).sum())
    if count<3:
        raise ValueError('This adjustment is too small or would invert the surface')
    result = dict(region=name,side=side,mode=mode,source=source,percent=percent,
                  vertices=count,peak_mm=round(float(mm.max()),4))
    if apply:
        result['layer'] = forms.key(obj,delta,f'{name} {mode} {percent:+g}% {side}')
    return result


def extremity(obj, spec, apply):
    from . import digits20
    return digits20.build(obj,spec,apply)
