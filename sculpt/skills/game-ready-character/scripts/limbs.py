"""Anatomical section guides for DotSculpt. All distances are in canvas units
except the rig helpers, which use Blender metres. The guides are drawn by hand,
not learned. Their job is to distribute a measured span, never enlarge it.
"""
import numpy as np


# From shoulder to wrist or upper thigh to ankle. Each row gives front, back,
# inside, outside offsets about the bone and the superellipse exponent.
_ARM = [0, .08, .17, .28, .39, .47, .52, .61, .70, .82, .92, 1]
_LEG = [0, .1, .21, .31, .40, .46, .51, .60, .68, .77, .91, 1]
_PROFILES = {
    'arm': {
        'soft': [
            (1,1,.92,1.08,2), (1,1,.91,1.09,2), (1,1,.95,1.05,2),
            (1.06,.94,1,1,2), (1.04,.96,1,1,2), (.95,1.05,1,1,2.08),
            (.91,1.09,1.03,.97,2.09), (1,1,.95,1.05,2.04), (1,1,.93,1.07,2),
            (1.02,.98,.96,1.04,2.05), (1,1,1,1,2.15), (1,1,1,1,2.25)],
        'fit': [
            (.98,1.02,.85,1.15,2), (1,1,.83,1.17,2.04), (1,1,.91,1.09,2.03),
            (1.12,.88,1.03,.97,2.04), (1.08,.92,1.05,.95,2), (.92,1.08,1,1,2.10),
            (.84,1.16,1.06,.94,2.17), (.97,1.03,.91,1.09,2.04), (1,1,.88,1.12,2),
            (1.04,.96,.94,1.06,2.12), (1,1,1,1,2.24), (1,1,1.03,.97,2.36)],
        'strong': [
            (.97,1.03,.78,1.22,2.05), (1,1,.77,1.23,2.12), (1,1,.88,1.12,2.05),
            (1.2,.8,1.05,.95,2.06), (1.15,.85,1.08,.92,2), (.9,1.1,1,1,2.17),
            (.77,1.23,1.06,.94,2.2), (.96,1.04,.86,1.14,2.08), (1,1,.79,1.21,2.04),
            (1.04,.96,.89,1.11,2.18), (1,1,1,1,2.32), (1,1,1.05,.95,2.45)]},
    'leg': {
        'soft': [
            (1,1,1,1,2), (.97,1.03,1.08,.92,2.07), (1.06,.94,1.09,.91,2.08),
            (1.05,.95,1.06,.94,2.02), (1.01,.99,1.02,.98,2), (1.08,.92,1,1,2.11),
            (1.06,.94,1,1,2.14), (.95,1.05,.96,1.04,2.03), (.92,1.08,1,1,2),
            (.94,1.06,1.04,.96,2), (1,1,1,1,2.05), (1,1,.98,1.02,2.14)],
        'fit': [
            (1,1,1,1,2), (.96,1.04,1.13,.87,2.07), (1.1,.9,1.14,.86,2.1),
            (1.08,.92,1.12,.88,2.04), (1.02,.98,1.07,.93,2), (1.15,.85,1,1,2.17),
            (1.1,.9,1,1,2.18), (.89,1.11,.94,1.06,2.04), (.84,1.16,1,1,2),
            (.92,1.08,1.07,.93,2), (1,1,1,1,2.11), (1,1,.96,1.04,2.18)],
        'strong': [
            (1,1,1,1,2), (.94,1.06,1.16,.84,2.13), (1.17,.83,1.2,.8,2.16),
            (1.14,.86,1.16,.84,2.06), (1.04,.96,1.1,.9,2), (1.2,.8,1,1,2.2),
            (1.15,.85,1,1,2.21), (.83,1.17,.89,1.11,2.07), (.78,1.22,1,1,2.03),
            (.84,1.16,1.11,.89,2), (1,1,1,1,2.14), (1,1,.94,1.06,2.22)]}}


def sections(p, t):
    """Asymmetry and exponent at normalized path stations. A zero bulge is
    exactly a circular section in normalized coordinates, even at the wrist."""
    form = p.get('form', 'fit')
    segment = p.get('segment', 'leg' if 'leg' in p.get('name', '') else 'arm')
    amount = float(p.get('bulge', 1))
    if form not in ('soft', 'fit', 'strong') or segment not in _PROFILES or not 0 <= amount <= 1:
        raise ValueError("limb needs segment arm or leg, form soft, fit or strong and bulge 0..1")
    axis = _LEG if segment == 'leg' else _ARM
    table = np.array(_PROFILES[segment][form])
    front, back, inside, outside, exponent = [np.interp(t, axis, v) for v in table.T]
    return ((inside-outside)*(.5*amount), (front-back)*(.5*amount), 2.+amount*(exponent-2.))


def skew(x, offset):
    # Join two half-ellipses at the local bone line. The end points stay at
    # -1 and 1, and the tangent on each axis agrees across the join.
    return (x-offset)/np.where(x<offset, 1+offset, 1-offset)


def loft(p):
    """Upright traces measure rows directly. Using row sections avoids the
    widening of a rotated tube under a sloped shoulder or at the hip crease."""
    if p.get('view') == 'side' or p.get('twist'):
        raise ValueError('row sections need a front view without twist')
    rows = []
    for dot in p['dots']:
        x, y, r, d, rd = [*dot, None, None][:5]
        d = p.get('d', 0.) if d is None else d
        rd = r*p.get('flat', 1.) if rd is None else rd
        if r <= 0 or rd <= 0 or (rows and y <= rows[-1][0]):
            raise ValueError('row section radii must be positive and rows must increase')
        rows.append([y,x-r,x+r,d-rd,d+rd])
    return dict(p, rings=rows)


def tube_offsets(p, C, A):
    """Project the anatomical axes into the plane of a bent segment."""
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]
    u, v, e = sections(p,length/max(length[-1],1.e-6))
    normal = np.gradient(C,axis=0)
    normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-8)
    delta = np.column_stack((u*np.sign(np.mean(C[:,0]) or 1), v, np.zeros(len(C))))
    return np.column_stack(((A*delta).sum(1),(np.cross(normal,A)*delta).sum(1),e)).astype('f')


def pectorals(X, Y, y, hx, hd, guides):
    """Two broad shallow planes following the thorax, with a softer top
    blend at the collar than the lower fold above the abdomen."""
    peak, radius, gap = guides
    u = np.abs(X)/hx
    v = (y-peak)/max(1.,radius)
    t = np.clip(-Y/hd,0.,1.)
    spread = np.exp(-((v+.25)/np.where(v<-.25,1.25,.84))**4)
    plane = .142*np.exp(-((u-.58)/.31)**2)-.048*np.exp(-(u/(.07+.5*gap/hx))**2)
    return Y+(hd*spread*plane)*t*t*(3.-2.*t)


def seat(X, Y, y, hd, guides):
    """Roll the rear of one solid loft into two rounded volumes, keeping
    the center closed. The lower fold dies out before the leg split."""
    peak, fold, width = guides
    u = np.abs(X)/max(width, 1.)
    v = (y-peak)/max(1.,fold-peak)
    t = np.clip(Y/hd,0.,1.)
    falloff = np.exp(-((v-.12)/.85)**2) * np.clip((1.-v)*4.,0.,1.)
    # Raised flanks restore the depth lost to the elliptical rib section.
    # A shallow central groove replaces the peak of that ellipse.
    contour = .082*np.exp(-((u-.445)/.29)**2)-.078*np.exp(-(u/.14)**2)
    return Y-(width*falloff*contour)*t*t*(3.-2.*t)


def hinges(P, joints):
    """Local bend planes through each elbow and knee. Distances in metres."""
    for side in 'LR':
        for parent, child, tip, radius in [('uarm','farm','hand',.24), ('thigh','shin','foot',.24)]:
            root, pivot, end = (np.asarray(joints[k+side]) for k in (parent,child,tip))
            vector = end-root
            length = np.linalg.norm(vector)
            if length<1.e-5:
                continue
            vector = vector/length
            q = P-pivot
            along = q @ vector
            distance = np.sqrt(np.maximum(0.,np.einsum('ij,ij->i',q,q)-along*along))
            reach = radius*length*.5
            yield parent+side, child+side, along, distance, reach, np.clip(.066*length,.030,.050)


def ease(t):
    t = np.clip(t,0.,1.)
    return t*t*(3.-2.*t)


def bend_density(P, joints, density):
    # Retain a band on both sides of each pivot through decimation. A
    # coarser strip on the outside is still needed when a bend reverses.
    for _,_,along,radial,radius,bend in hinges(P,joints):
        select = (np.abs(along)<.85*bend)&(radial<radius)
        density[select] = np.minimum(density[select],.20)


def bend_weights(P, joints, W, index):
    """Keep the central ring on the existing half bone. Only redistribute
    nearby parent-child weights, before the artist's own rig overrides."""
    for parent,child,along,radial,radius,bend in hinges(P,joints):
        i,j = index[parent],index[child]
        pair = W[:,i]+W[:,j]
        influence = ease((pair-.5)*3.) * ease((radius-radial)/(.24*radius))
        influence *= ease((2.*bend-np.abs(along))/bend)
        # A small neutral region at the pivot avoids a crease in the seam.
        angle = .5+.5*np.sign(along)*ease((np.abs(along)/bend-.12)/.88)
        change = (pair*angle-W[:,j])*influence
        W[:,j] += change
        W[:,i] -= change
    # Spread the seat's downward transition over the back of both thighs.
    # Preserve the hip share around the centre so a running step cannot drag
    # the middle of the pelvis to one side. Front leg flexion stays free.
    a,b = np.asarray(joints['thighL']),np.asarray(joints['thighR'])
    middle = (a+b)/2
    span = np.linalg.norm(a-b)
    if span<1.e-6:
        return
    x,d,z = ((P-middle)/span).T
    rear = ease((d-.03)/.29)
    band = ease((z+.9)/.38)*ease((.77-z)/.55)*ease((1.45-np.abs(x))/.38)
    keep = (.95-.47*ease(np.abs(x)/.85))*rear*band
    pelvis = index['hips']
    left,right = index['thighL'],index['thighR']
    legs = W[:,left]+W[:,right]
    amount = np.maximum(keep*(legs+W[:,pelvis])-W[:,pelvis],0.)
    blend = np.minimum(1.,amount/np.maximum(legs,1.e-12))
    W[:,left] *= 1.-blend
    W[:,right] *= 1.-blend
    W[:,pelvis] += blend*legs



def sole(X,Y,hx,hd,y,top,end,sign,guides):
    """Heel, instep and ball of the foot from a pair of running widths.

    Keep the length measured in profile. The heel continues the ankle axis.
    The widest span lies forward on the ball, never across the arch.
    """
    splay, heel, rise, toe = guides
    t = ease((y-top)/max(end-top,1.))
    v = Y/hd
    rear = ease((v+.42)/1.06)
    blend = ease((t-.12)/.65)
    arch = np.exp(-((v-.025)/.32)**2)
    width = 1.-blend*(rear*(1.-heel)+.12*arch)
    # Move the midfoot outwards to leave room under the inner arch.
    offset = sign*blend*(.077*hx*arch-splay*rear)
    u = (X-offset)/(hx*width)
    # Round the ends in plan and flatten the sides towards the sole.
    power = 2.16+blend*(.76-.45*rear)
    floor = rise*ease((t-.69)/.28)*(.41*rear+.59*arch*ease(.66-sign*u))
    if toe:
        # Very shallow grooves on a bare forefoot. They fade out on
        # the ball, leaving one manifold surface even at preview resolution.
        on = ease((-v-.58)/.33)*ease((t-.40)/.30)
        toes = sum(np.exp(-((sign*u-a)/.05)**2) for a in (-.39,.03,.38,.69))
        v = v-on*toe*(toes+.34*ease(sign*u))
    return u,v,power,floor



def pads(u,v,w,count):
    """One continuous paw with metacarpal pad and shallow digit separations."""
    if type(count)!=int or count not in range(2,6):
        raise ValueError('pads must be a count from 2 through 5.')
    u = u*(.93+.075*np.clip(v,-1.,1.))
    t = ease((.13-v)/.68)
    # The weight-bearing underside is flat. Keep the cuts off the sole.
    w = np.where(w>0,w*(.69+.31*w*w),w)
    seam = sum(np.exp(-((u-x)*count*3.25)**2) for x in np.linspace(-.94,.94,count+1)[1:-1])
    groove = seam*t*ease((.72-w)/.7)
    v = v*(1.-.10*t)+.007-t*.135*groove
    w = w-.16*groove
    return u,v,w
