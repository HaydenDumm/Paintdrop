"""A first editable volume for an upright character, from the silhouettes alone.
The mask determines the station widths, leg split, shoulder and wrist. No learned
weights. Overlap cannot reveal the hidden contours, so keep that guess editable.
"""
import numpy as np
from mold import fair


def runs(row):
    return np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)


def outlines(canvas, flood):
    # One sample per canvas unit. Start on the widest connected run near the
    # middle. Labels, detached effects and crop fragments cannot set the height.
    mask = canvas.mask
    j = np.clip(np.rint((np.arange(1001) - canvas.y0) * canvas.Q).astype(int), 0, len(mask)-1)
    step = max(1, int(canvas.Q))
    m = mask[j, ::step]
    widths = [(b-a, y, a, b) for y in range(350, 651, 10) for a, b in runs(m[y])]
    if not widths:
        raise ValueError('No figure crosses the centre of the image. Check the crop.')
    _, y, a, b = max(widths)
    seed = np.zeros_like(m)
    seed[y, a:b] = True
    main = flood(m, seed)
    scale = step / canvas.Q
    rows = []
    for line in main:
        spans = runs(line)
        spans = spans[np.diff(spans, axis=1)[:, 0] * scale >= 2]
        rows.append((spans - .5) * scale + canvas.x0)
    return rows


def smooth(x, window=4):
    # Trim tiny holes and sharp pixel steps. Leave the extremes editable.
    x = np.asarray(x, float)
    valid = np.flatnonzero(np.isfinite(x))
    if not len(valid):
        raise ValueError('No continuous body contour. Use a front view with a plain background.')
    v = np.interp(np.arange(len(x)), valid, x[valid])
    w = np.hanning(2*window+3)[1:-1]
    return np.convolve(np.pad(v, window, mode='edge'), w/w.sum(), mode='valid')


def longest(mask, minimum):
    # Join interruptions of a few rows, never span a long occlusion.
    filled = np.convolve(mask.astype(int), np.ones(7), mode='same') >= 4
    bands = [(b-a, a, b) for a, b in runs(filled) if b-a >= minimum]
    return max(bands)[1:] if bands else None


def stations(a, b, step):
    return np.unique(np.linspace(a, b, max(5, int((b-a)/step)+1)).round().astype(int))


def separate_arm(intervals):
    """Split at the torso-arm gap. A hole in a dark garment can otherwise
    be mistaken for a gap, pulling the wrist inward by an entire forearm."""
    if len(intervals) < 3:
        return intervals
    gaps = np.array([c-b for (_,b),(c,_) in zip(intervals,intervals[1:])])
    j = int(gaps.argmax())
    if not j or gaps[j] < .13*intervals[-1][1]:
        return intervals
    return [(intervals[0][0], intervals[j][1]), *intervals[j+1:]]


def profile(rows):
    """The outside of the same connected silhouette defines the profile.
    Highlights and shadows can open holes inside the largest run."""
    return np.array([[r[0,0],r[-1,1]] if len(r) else [np.nan,np.nan] for r in rows])


def recover_gap(front, split, inner):
    """Follow the exposed background up between the thighs. A gray render
    over a gray backdrop can fill this gap in the threshold mask. Require
    narrow colour variance, paired edges and a continuous run to the fork."""
    if not 450<split<690 or not hasattr(front,'at') or not hasattr(front,'img'):
        return split
    rows = np.arange(max(410,split-112),split+171)
    mid = front.at(front.img,0.,rows)
    sample = mid[(rows>split+45)&(rows<split+140)]
    bg = np.median(sample,axis=0)
    if np.percentile(np.abs(sample-bg),90)>.012:
        return split
    x = np.arange(66)
    edges = []
    for s in (-1,1):
        swatch = front.at(front.img,s*x[None,:],rows[:,None])
        match = np.max(np.abs(swatch-bg),axis=2)<.016
        edges.append(np.cumprod(match,axis=1).sum(1))
    a,b = edges
    radius = (a+b-1.)*.5
    runs_ok = runs((np.minimum(a,b)>=3)&(np.abs(a-b)<11)&(radius<63))
    for j,k in runs_ok:
        if rows[j]>=split-12 or rows[k-1]<split+7 or k-j<28:
            continue
        if np.median(radius[j:j+7])>10 or np.median(radius[j+15:k])<7:
            continue
        # Modify only the inferred contour. The original masks and images
        # remain available to the projection check and manual reviewers.
        gate = np.clip((k-np.arange(j,k))/20.,0.,1.)
        idx = rows[j:k]
        inner[idx] += gate*(smooth(radius[j:k],7)-inner[idx])
        return int(rows[j])
    return split


def trace(cv, flood, robust=False, measures=None):
    if 'front' not in cv:
        raise ValueError('Trace needs a front view.')
    rows = outlines(cv['front'], flood)
    y = np.arange(len(rows))
    occupied = np.flatnonzero([len(row) for row in rows])
    if not len(occupied) or np.ptp(occupied) < 400:
        raise ValueError('The main silhouette covers less than 40% of the frame. Check the crop.')
    top, bottom = map(int, occupied[[0, -1]])
    h = bottom - top
    fraction = (y - top) / h
    at = lambda f: int(round(top+h*f))
    # Locate the body's axis independently of a prop extending to one side.
    measured_mid = np.median([max(row, key=lambda p: p[1]-p[0]).mean()
                     for row in rows[at(.32):at(.55)] if len(row)])
    # Mirrors in the native file format revolve around x=0. Respect that
    # axis for a centred character, even when a sleeve is a little wider.
    if abs(measured_mid) > .08*h:
        raise ValueError('Front view is off centre. Set its middle on the spine before tracing.')
    mid = 0.
    half = np.full((len(rows), 5), np.nan)
    for k, row in enumerate(rows):
        if not len(row):
            continue
        # Intervals on either side of the centre, measured outwards.
        spans = row - mid
        left, right = -spans[::-1, ::-1], spans
        def outward(s):
            return [(max(0., a), b) for a, b in s if b > 0 and b-max(0., a) >= 3]
        l, r = outward(left), outward(right)
        if not l or not r:
            continue
        if robust and .22<fraction[k]<.66:
            l,r = separate_arm(l), separate_arm(r)
        half[k, :2] = np.mean([l[0], r[0]], axis=0)
        half[k, 2] = (l[-1][1] + r[-1][1]) / 2
        if len(l) > 1 and len(r) > 1:
            # Pick the widest detached run per side, ignoring props and
            # taking the hand as one envelope even if the fingers separate.
            arm = np.mean([max(s[1:], key=lambda p: p[1]-p[0]) for s in (l, r)], axis=0)
            if arm[0] - half[k, 1] > 2 and arm[1] - arm[0] > 6:
                half[k, 3:] = arm
    inner, outer, widest = [smooth(half[:, j], 6) for j in range(3)]
    legs = longest((fraction > .35) & (half[:, 0] > 1.5), .085*h)
    split = legs[0] if legs and legs[1] > at(.8) else None
    if robust and split:
        # A shadow or a stray pixel can postpone the longest continuous
        # leg gap. Look back for the first stable separation above it.
        early = runs((fraction>.41) & (y<split) & (half[:,0]>2.))
        split = next((int(a) for a,b in early if b-a>.018*h and a>split-.13*h),split)
        split = recover_gap(cv['front'],split,inner)
    arms = longest((fraction > .16) & (fraction < .85) & np.isfinite(half[:, 3]), .045*h)
    # Neck is a valley before the shoulders. A scarf may fill it in.
    last = min(at(.46), arms[0]-8 if arms else at(.31))
    first = min(at(.09), last-12)
    peak = np.maximum.accumulate(widest)
    neck = first + int(np.argmax((peak - widest)[first:last]))
    if peak[neck] - widest[neck] < 4:
        neck = min(at(.16), last-5)
    mantle = False
    if robust and arms and neck>at(.21) and arms[0]<at(.36):
        # A high pauldron or a mantle often hides the neck valley. The
        # outer edge of the head should not include the shoulder shelf.
        w0 = np.median(widest[at(.055):at(.11)])
        shelf = np.flatnonzero(widest[at(.11):at(.21)]>1.42*w0)
        if len(shelf) and 32<w0<91:
            neck = int(np.clip(at(.11)+shelf[0]-.028*h, at(.10),at(.175)))
            mantle = True
    notes = []
    if mantle:notes.append('Derived the chin above a wide shoulder shelf. Check the side hair.')
    if 'side' in cv:
        side = outlines(cv['side'], flood)
        spans = np.array([max(row, key=lambda p: p[1]-p[0]) if len(row) else (np.nan, np.nan)
                          for row in side])
        if robust:
            torso = (fraction>.16) & (fraction<.67)
            spans[torso] = profile(side)[torso]
        near, far = [smooth(col, 6) for col in spans.T]
        centre, depth = (near+far)*.5, np.maximum(3., (far-near)*.5)
    else:
        notes.append('No side view. Depth uses width ratios.')
        centre = np.zeros(len(rows))
        depth = np.where(y < neck, widest*.94, outer*.67)
        if split:
            depth[split:] = (outer[split:]-inner[split:])*.53
    # Do not extrude a tiny hair curl or a belt buckle around a whole
    # cross-section. Use a broader fit for the volumes than for gap detection.
    centre = smooth(centre, 20)
    depth = smooth(depth, 19)
    parts = []

    def add(name, ring_rows, cap, mirror=False):
        rings = np.array(ring_rows, float)
        if len(rings) < 3 or not np.isfinite(rings).all() or np.any(np.diff(rings[:, 0]) <= 0):
            raise ValueError('Cannot separate the ' + name + '. Try a clearer front view.')
        # Reject noisy widths and depth jumps from protruding accessories.
        # Caps keep the silhouette endpoints while the profile can relax.
        fixed = np.zeros(len(rings), bool)
        fixed[[0, -1]] = True
        strength = {'torso': .65, 'leg': .45, 'head': .38, 'foot': .12}[name]
        for j in range(1, 5):
            rings[:, j] = fair(rings[:, 0], rings[:, j], fixed, strength)
        rings[:, 2] = np.maximum(rings[:, 2], rings[:, 1]+3.)
        rings[:, 4] = np.maximum(rings[:, 4], rings[:, 3]+3.)
        spec = dict(name=name, kind='rings', group='body', rings=np.round(rings, 2).tolist(),
                    cap=cap, snap=False, square=2., blend=14, fit_limit=1. if name == 'head' else 2.)
        if mirror:
            spec['mirror'] = True
        parts.append(spec)

    # Exposed head is one volume including hair. A separate hairstyle and
    # facial landmarks should be placed on the close-up by the artist.
    def ring(k, width, d, radius):
        width = max(width, 3.)
        return [k, mid-width, mid+width, d-radius, d+radius]
    head_y = stations(top, neck+5, max(11, (neck-top)/13))
    width_head = smooth(outer, max(16, int((neck-top)*.13)))
    nose = smooth(centre - depth, max(24, int((neck-top)*.12)))
    skull = smooth(centre + depth, max(20, int((neck-top)*.10)))
    # A rounded prior prevents a fringe, ears or a high collar from
    # becoming a hard groove around the cranium.
    shape = np.maximum(0., 1 - ((head_y-top)/(neck+5-top)*1.84 - 1.)**2)**.47
    wx = .5*width_head[head_y] + .5*np.percentile(width_head[head_y], 85)*shape
    wz = .5*(skull[head_y]-nose[head_y])
    wz = .5*wz + .5*np.percentile(wz, 85)*shape
    add('head', [ring(k, w, (nose[k]+skull[k])*.5, d)
                 for k, w, d in zip(head_y, wx, wz)], [9, 8])
    end = split+3 if split else bottom
    body_y = stations(neck-10, end, 21)
    breadth = outer.copy()
    if arms:
        a, b = arms
        # Estimate the hidden part of the trunk from the neck and the first
        # exposed ribs. The arm begins inside the shoulder for a solid join.
        ax, bx = smooth(half[:, 3], 8), smooth(half[:, 4], 8)
        shoulder = int(np.clip(neck + .45*(a-neck), neck+4, a-2))
        ribs = float(outer[min(a+7, b-1)])
        if robust:
            exposed = outer[a:min(a+45,b)]
            ribs = float(np.clip(np.median(exposed), .50*widest[a], .80*widest[a]))
        shoulder_w = min(widest[shoulder], ribs*1.1)
        breadth[shoulder:a+1] = np.linspace(shoulder_w, ribs, a-shoulder+1)
        breadth[neck:shoulder] = np.minimum(breadth[neck:shoulder], shoulder_w)
        start = max(shoulder, a-int(.17*h))
        radius0 = max(5., (bx[a]-ax[a])*.5)
        if robust:
            start = max(neck+3,int(a-.77*(a-neck)))
            # Begin in the shoulder, using the first exposed upper-arm width.
            radius0 = max(6.,np.median((bx-ax)[a:min(b,a+36)])*.50)
            start = max(start,neck+int(radius0*1.48))
            start = min(start,a-2)
        centre0 = min(breadth[start]*.87, widest[start]-.58*radius0)
        wrist = max(a+3, b-int(max(5., (bx[b-1]-ax[b-1])*.5)))
        path = []
        arm_centre = smooth(centre, 47)
        for k in stations(start, wrist, 28):
            if k < a:
                t = (k-start)/max(a-start, 1)
                x = centre0*(1-t) + (ax[a]+bx[a])*.5*t
                radius = max(radius0*.8, min(widest[k]-x, radius0*1.15))
            else:
                x, radius = (ax[k]+bx[k])*.5, max((bx[k]-ax[k])*.5, 3.)
            path.append([mid+x, k, radius, arm_centre[k], min(radius, depth[k]*.9)])
        parts.append(dict(name='arm', kind='tube', group='body', mirror=True,
                          dots=np.round(path, 2).tolist(), snap=False, blend=17, fit_limit=5.))
        notes.append('Upper arms overlap the torso. Review the shoulder and wrist depths.')
    else:
        notes.append('Arms do not separate on both sides. Kept them in the outline.')
    if split:
        hip = split-int(min(.09*h, outer[split]*.8))
        # Round the pelvis into the two legs. Do not let a calf gap propagate up.
        leg_rows = []
        ankle = max(at(.86), int(split+.55*(bottom-split)))
        search = np.arange(ankle, bottom-9)
        # A widening depth profile near the sole identifies a separate foot.
        # With a lone front view there is no evidence for toe direction.
        if 'side' in cv and len(search) >= 20:
            base = np.percentile(depth[search], 20.)
            expanded = search[depth[search] > base*1.36]
            foot = int(expanded[0]) if len(expanded) and expanded[0] > ankle+3 else None
        else:
            foot = None
        if foot:
            foot_rows = []
            for k in stations(foot-10, bottom, 10):
                sample = min(k, bottom-9)
                foot_rows.append([k, inner[sample], outer[sample],
                                  centre[sample]-depth[sample], centre[sample]+depth[sample]])
            add('foot', foot_rows, [10, 3], True)
        for k in stations(hip, foot+5 if foot else bottom, 24):
            low = max(0., inner[k]) if k >= split else 0.
            high = max(low+5., outer[k])
            thickness = depth[k] if k >= split else min(depth[k], max(depth[split], high*.5))
            leg_rows.append([k, mid+low, mid+high, centre[k]-thickness, centre[k]+thickness])
        add('leg', leg_rows, [20, 3], True)
    else:
        notes.append('No clear leg gap. Kept the lower silhouette together.')
    if measures is not None:
        measures.update(top=top, bottom=bottom, neck=neck, split=split,mantle=mantle,
                        inner=inner, outer=outer, widest=smooth(half[:,2],3))
        if arms:
            measures.update(armpit=arms[0], last=arms[1], ax=ax, bx=bx, ribs=ribs)
    breadth = smooth(breadth, 23)
    add('torso', [ring(k, breadth[k], centre[k], depth[k]) for k in body_y],
        [8, 20 if split else 4])
    notes.append('Hair, clothing and digits are part of this first volume. Add separate details by hand.')
    return parts, notes
