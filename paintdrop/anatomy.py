"""Local anatomical hints, adaptive smoothing and small opt-in artist preferences.

Inputs are numeric, in the object's local coordinates. Regions are brush hints;
a garment can carry a body's weights. Never replace an artist's selection.
"""
import re

import numpy as np


_ALIASES = {}
for _labels in (
    'head face skull', 'nose', 'mouth lips', 'eye eyes eyelid eyeball', 'ear ears',
    'chin jaw', 'neck', 'shoulder shoulders clavicle collarbone',
    'chest breast breasts bust pectoral pec', 'torso trunk ribcage',
    'abdomen abs stomach belly waist', 'spine back', 'hips pelvis hip',
    'seat glute glutes butt buttocks gluteus', 'upper_arm upperarm arm uarm bicep',
    'elbow', 'forearm lowerarm farm', 'wrist', 'hand hands', 'finger fingers thumb',
    'thigh thighs upperleg upleg', 'knee knees', 'calf calves shin lowerleg leg',
    'ankle', 'foot feet', 'toe toes', 'wing wings wingtip', 'tail tails',
    'antler antlers', 'horn horns', 'fin fins', 'paw paws', 'hoof hooves',
    'muzzle snout', 'claw claws talon talons', 'beak', 'tentacle tentacles',
    'fur', 'hair', 'scarf', 'jacket coat', 'trousers jeans pants leggings',
    'boot boots', 'belt belts', 'glove gloves', 'skirt', 'sleeve sleeves',
):
    for _item in _labels.split():
        _ALIASES[_item] = _labels.split()[0]


def _label(name):
    # Support both DEF-upper_arm.L and mixamorig:LeftUpLeg / h_thighR.
    name = re.sub(r'([a-z])([A-Z])', r'\1 \2', str(name))
    words = re.findall('[a-z]+', name.lower())
    side = next(('.'+w[0].upper() for w in words if w in ('left','right','l','r')), '')
    words = [w for w in words if w not in ('left','right','l','r')]
    if 'scarf' in words:
        return 'scarf'
    for i in range(len(words)-1, -1, -1):
        if i and words[i-1]+words[i] in _ALIASES:
            return _ALIASES[words[i-1]+words[i]]+side
        if words[i] in _ALIASES:
            return _ALIASES[words[i]]+side
    return ''


def classify(v, f, name, groups):
    """Suggest local-space brush spheres. Use actual groups before proportions.

    Only infer human landmarks from a plausibly upright, split-legged surface.
    A best-effort proposal is marked 'estimate' and is never silently applied.
    """
    v, f = np.asarray(v), np.asarray(f)
    if not len(v) or not f.size:
        return []
    surface = np.zeros(len(v), bool)
    surface[f.ravel()] = True
    p = v[surface]
    low, high = p.min(0), p.max(0)
    width, depth, height = high-low
    scale = max(width, depth, height)
    if not scale:
        return []
    found = {}

    def add(region, pts, source):
        if not region or region in found or len(pts)<3:
            return
        center = np.median(pts, axis=0)
        dist = np.linalg.norm(pts-center,axis=1)
        # Favor the body of the region over stray small rig weights.
        radius = max(float(np.quantile(dist, .88))*1.22, scale*.018)
        found[region] = dict(region=region, center=[float('%.6g'%c) for c in center],
                             radius=float('%.6g'%radius), source=source)

    grouped = {}
    for key, ids in (groups or {}).items():
        region = _label(key)
        if region and len(ids):
            grouped.setdefault(region, []).append(np.asarray(ids, dtype=np.intp).ravel())
    for region, parts in grouped.items():
        ids = np.unique(np.concatenate(parts))
        ids = ids[(ids>=0)&(ids<len(v))]
        add(region, v[ids[surface[ids]]], 'group')

    label = _label(name)
    base = label.split('.')[0]
    # A named garment may share the character's rig. Expose the actual
    # anatomical groups and the garment itself without inventing a new mesh.
    if not found or base in ('trousers','jacket','wing','tail','antler','horn','paw','hoof'):
        add(label, p, 'object')

    if height>0 and width>0 and len(p)>=100:
        z = (p[:,2]-low[2])/height
        mid = .5*(high[0]+low[0])
        x = (p[:,0]-mid)/width
        def band(region, z0, z1, extra=True):
            if not any(k.split('.')[0]==region for k in found):
                add(region, p[(z>=z0)&(z<z1)&extra], 'estimate')

        # Derive shoulder and knee from the limb groups even on separate clothing.
        for limb, joint in [('upper_arm','shoulder'), ('thigh','knee')]:
            for suffix in ('.L','.R',''):
                key = limb+suffix
                if key not in found or key not in grouped or joint+suffix in found:
                    continue
                if limb=='thigh' and 'calf'+suffix in found:
                    knee = .5*(np.array(found[key]['center'])+found['calf'+suffix]['center'])
                    nearest = np.linalg.norm(p-knee,axis=1)
                    add(joint+suffix,p[nearest<height*.085], 'estimate')
                elif limb=='upper_arm':
                    ids = np.concatenate(grouped[key])
                    pts = v[ids[(ids>=0)&(ids<len(v))]]
                    if len(pts)>8:
                        add(joint+suffix,pts[pts[:,2]>=np.quantile(pts[:,2],.8)], 'estimate')
        if base=='trousers':
            band('hips',.81,.99)
            band('thigh',.41,.74)
            band('knee',.21,.37)
            band('calf',.01,.18)
        elif base=='jacket':
            band('chest',.4,.78,abs(x)<.28)
            band('shoulder',.78,1.01,abs(x)>.22)
        elif not label and not grouped and .19<width/height<1.22 and .04<depth/height<.42:
            legs = x[(z>.09)&(z<.34)]
            trunk = x[(z>.54)&(z<.73)]
            if (len(legs)>20 and len(trunk)>10 and (legs<0).mean()>.22
                    and (legs>0).mean()>.22 and (abs(legs)<.028).mean()<.14
                    and (abs(trunk)<.09).mean()>.18):
                band('head', .86,1.01,abs(x)<.24)
                band('chest', .67,.79,abs(x)<.24)
                band('abdomen',.56,.65,abs(x)<.23)
                band('hips',.46,.55,abs(x)<.26)
                for sign,suffix in ((-1,'.x-'),(1,'.x+')):
                    band('thigh'+suffix,.32,.45,sign*x>0)
                    band('knee'+suffix,.235,.30,sign*x>0)
                    band('foot'+suffix,0,.065,sign*x>0)
    return list(found.values())[:20]


def _field(v, f):
    """Area-weighted normals, local edge scale and fold score."""
    i, j, k = np.ascontiguousarray(f.T,dtype=np.intp)
    # Gather each corner once. Reuse these edges for spacing and normal.
    a, b, c = v[i], v[j], v[k]
    ab, ac = b-a, c-a
    faces = np.cross(ab, ac)
    def norm(t):
        return np.sqrt(np.einsum('ij,ij->i',t,t))
    area = norm(faces)
    n = len(v)

    def scatter(a):
        return sum(np.bincount(idx, a, minlength=n) for idx in (i,j,k))

    normal = np.column_stack([scatter(t) for t in faces.T])
    length = norm(normal)
    eps = np.finfo(float).tiny
    unit = normal/np.maximum(length[:,None],eps)
    # Concentration of one-ring normals drops rapidly at a fold.
    crease = np.clip((1.-length/np.maximum(scatter(area),eps)-.009)/.085,0.,1.)
    crease = crease*crease*(3.-2.*crease)
    spacing = scatter((norm(ab)+norm(b-c)+norm(ac))/3.)/np.maximum(scatter(None),1)
    return unit,spacing,crease,area


def _diffusion(corners, area, active):
    """Use the same scatter and denominator for each field on this brush."""
    i,j,k = corners
    def scatter(s):
        w = area*(s[i]+s[j]+s[k])
        return sum(np.bincount(g,w,minlength=len(active)) for g in corners)
    denom = scatter(active)
    valid = denom>0.
    def mean(values):
        for _ in range(3):
            total = scatter(values*active)
            values = np.divide(total,denom,out=np.zeros_like(total),where=valid)
        return values
    return mean


def _mirror(v, delta, weight, spacing, plane):
    """Average displacements of mutual nearest pairs only, never weld points."""
    from mathutils.kdtree import KDTree
    if not np.isfinite(plane):
        raise ValueError('Expected a finite local symmetry plane')
    active = np.flatnonzero(weight>0)
    if not len(active):
        return 0
    tree = KDTree(len(v))
    for idx, point in enumerate(v):
        tree.insert(point, idx)
    tree.balance()
    lookup = np.full(len(v),-1,dtype=np.intp)
    for idx in active:
        x,y,z = v[idx]
        _,other,dist = tree.find((2.*plane-x,y,z))
        if dist<.65*min(spacing[idx],spacing[other]):
            lookup[idx]=other
    mirror = lookup[active]
    good = (mirror>=0)&(lookup[mirror]==active)&(active<=mirror)
    left, right = active[good],mirror[good]
    sign = np.array([-1.,1.,1.])
    avg = .5*(delta[left]+sign*delta[right])
    # Respect the more restrictive falloff in a partially masked pair.
    avg *= (np.minimum(weight[left],weight[right])/
            np.maximum(weight[left],weight[right]))[:,None]
    delta[left] = avg
    delta[right] = sign*avg
    return int((left!=right).sum())


def _prefs(options):
    learned = options.get('learned') or {}
    def coefficient(key):
        value = float(learned.get(key,0))
        return float(np.clip(value,-1.,1.)) if np.isfinite(value) else 0.
    return tuple(coefficient(key) for key in ('fullness','folds','vertical','center_bias'))


def _brush_axes(v, options):
    """Low-frequency shape coordinates transferable between brush sizes."""
    center = options.get('center')
    radius = options.get('radius')
    if center is None or not radius or radius<=0:
        return None
    dx = abs(v[:,0]-center[0])
    if options.get('symmetry'):
        reflected = 2.*float(options.get('symmetry_plane',0.))-center[0]
        dx = np.minimum(dx,abs(v[:,0]-reflected))
    vertical = (v[:,2]-center[2])/radius
    center_bias = 1.-2.*dx/radius
    return np.clip(np.column_stack((vertical,center_bias)),-1.,1.)


def refine(v, f, x, weight, options):
    """Filter a preliminary Taubin pass. Keep folds and undo broad shrinkage.

    The input displacement already includes the brush falloff. Do not multiply
    by it again, except for any new motion introduced by this filter.
    """
    v, x = np.asarray(v, float), np.asarray(x, float)
    f = np.ascontiguousarray(np.asarray(f).T,dtype=np.intp).T
    weight = np.clip(np.asarray(weight,float).reshape(-1), 0., 1.)
    normals, spacing, crease, area = _field(v,f)
    label = _label(options.get('region') or options.get('object','')).split('.')[0]
    if label in ('seat','hips','chest','thigh','calf','abdomen','upper_arm','shoulder','torso','paw'):
        profile, restore, protect = 'rounded', .96, .86
    elif label in ('nose','eye','mouth','finger','ear','wing','tail','antler','horn',
                   'claw','fin','tentacle','hair','beak','muzzle','fur'):
        profile, restore, protect = 'detail', .80, .98
    elif label in ('jacket','trousers','skirt','sleeve','boot','glove','scarf','belt'):
        profile, restore, protect = 'fabric', .87, .96
    else:
        profile, restore, protect = 'surface', .88, .89

    fullness, folds, vertical, center_bias = _prefs(options)
    motion = x-v
    # Irregular tessellation can shift a vertex along an already smooth
    # surface by several millimeters. Limit sliding of painted landmarks
    # while still allowing a little tangential relaxation of the edge flow.
    normal_move = np.einsum('ij,ij->i',motion,normals)
    retention = np.clip(protect+.25*folds,.45,.995)
    keep = 1.-retention*crease
    # Hard creases should not inflate their smooth neighbors.
    mean_field = _diffusion(f.T,area,weight*keep)
    mean = mean_field(normal_move)
    # Distinguish broad curvature from alternating surface roughness. Use a
    # dimensionless fraction of the local edge spacing, so world scale and
    # tessellation do not dictate a fixed distance. Back off near creases.
    residual = normal_move-weight*mean
    noise = np.divide(abs(residual),spacing,out=np.zeros_like(residual),where=spacing>0.)
    rough = mean_field(noise)
    nearby_fold = _diffusion(f.T,area,weight)(crease)
    confidence = (1.-np.exp(-(rough/.018)**2))*np.exp(-12.*nearby_fold)
    gain = .65+1.15*confidence
    # At high brush strengths avoid amplifying high frequencies past the
    # safe range of a single Taubin pass.
    gain = np.minimum(gain,1.2/max(.01,float(options.get('strength',1.))))
    correction = -restore*mean
    # Learned fullness is a signed fraction of a local edge, not world units.
    bias = fullness
    if vertical or center_bias:
        axes = _brush_axes(v,options)
        if axes is not None:
            bias = np.clip(bias+vertical*axes[:,0]+center_bias*axes[:,1],-1.,1.)
    correction += bias*.055*spacing
    slide = .12
    normal_delta = (1.-slide)*normal_move + weight*correction + (gain-1.)*residual
    delta = slide*motion + normals*normal_delta[:,None]
    delta *= keep[:,None]
    delta[weight<=0.] = 0.
    size = np.sqrt(np.einsum('ij,ij->i',delta,delta))
    cap = spacing*weight*.28
    delta *= np.divide(cap,size,out=np.ones_like(size),where=size>cap)[:,None]

    pairs = 0
    if options.get('symmetry'):
        pairs = _mirror(v,delta,weight,spacing,float(options.get('symmetry_plane',0.)))
    return v+delta, dict(profile=profile,pairs=pairs,
                         protected=int(np.count_nonzero((crease>.5)&(weight>0))))


def learn(v, f, applied, edited, options):
    """Infer dimensionless local preferences only on a confirmed brush pass.

    No geometry is persisted. Unrelated edits outside the original displacement
    and large changes such as translations or extreme outliers are excluded.
    """
    v = np.asarray(v,float)
    f = np.asarray(f)
    applied,edited = np.asarray(applied,float),np.asarray(edited,float)
    if applied.shape!=v.shape or edited.shape!=v.shape:
        raise ValueError('Topology changed since polish')
    fullness,folds,vertical,center_bias = _prefs(options)
    unit, spacing, crease, _ = _field(v,f)
    moved = applied-v
    artist = edited-applied
    size = np.linalg.norm(artist,axis=1)
    # Disregard a rigid translation of the whole object.
    if len(artist) and np.allclose(artist,artist[:1],rtol=1.e-4,atol=1.e-8):
        artist = np.zeros_like(artist)
        size.fill(0.)
    touched = ((spacing>0.) & (np.linalg.norm(moved,axis=1)>1.e-6*spacing)
               & (size<spacing*.65) & (size>spacing*1.e-5))
    broad = touched & (crease<.35)
    if broad.sum()>=8:
        outward = np.einsum('ij,ij->i',artist[broad],unit[broad])/spacing[broad]
        # A median resists isolated outliers. A sufficiently varied local
        # brush can additionally learn low-frequency spatial differences,
        # e.g. a lifted upper contour rather than uniform expansion.
        axes = _brush_axes(v[broad],options)
        if axes is not None and len(outward)>=24:
            design = axes-axes.mean(0)
            # A small ridge penalty guards narrow selections. Fit two
            # numbers, no stored landmarks, object transforms or vertices.
            signal = np.clip(outward,-.11,.11)
            gram = design.T@design+np.eye(2)*(.025*len(outward))
            slope = np.linalg.solve(gram,design.T@(signal-signal.mean()))
            slope = np.clip(slope,-.055,.055)
            vertical += .5*slope[0]/.055
            center_bias += .5*slope[1]/.055
            outward -= axes@slope
        fullness += .5 * np.clip(np.median(outward)/.055,-1.,1.)
    edges = touched & (crease>=.35)
    if edges.sum()>=4:
        # A hand correction against our original movement indicates a desire
        # to keep the fold. A correction along it asks for more smoothing.
        m = moved[edges]
        retention = -(artist[edges]*m).sum(1)/(m*m).sum(1)
        folds += .5 * np.clip(np.median(retention),-1.,1.)
    return {key:round(float(np.clip(value,-1.,1.)),4)
            for key,value in [('fullness',fullness),('folds',folds),
                              ('vertical',vertical),('center_bias',center_bias)]}
