"""Face-local sculpt layers and reusable expression channels. Z up, either Y front."""
import bpy
import numpy as np
from . import forms, clothing as cf
from .tailor import number

# Fractions of measured pupil spacing. Signed offsets can be overridden.
STYLES = {
    'natural': (.023, .012, .009, .008),
    'stylized': (.032, .018, .015, .012),
    'angular': (.048, .013, .012, .014),
}


def eye_frame(obj, spec):
    eyes = []
    if 'centers' in spec:
        centers = np.asarray(spec['centers'],float)
        if centers.shape != (2,3) or not np.isfinite(centers).all():
            raise ValueError('Use two local XYZ eye centers')
        for c in centers:
            eyes.append((c,None))
    else:
        for name in spec.get('eyes', ['Eyeball.L','Eyeball.R']):
            eye = cf._mesh(name)
            if eye == obj or cf._rig(eye) not in (None,cf._rig(obj)):
                raise ValueError('Choose two eye meshes on the same figure')
            mat = np.array(obj.matrix_world.inverted() @ eye.matrix_world)
            q = forms.coords(eye) @ mat[:3,:3].T + mat[:3,3]
            lo, hi = q.min(0), q.max(0)
            eyes.append(((hi+lo)/2,(hi-lo)/2))
    if len(eyes)!=2:
        raise ValueError('Choose two eyes or supply local centers')
    eyes.sort(key=lambda pair:pair[0][0])
    a,b = (e[0] for e in eyes)
    origin = (a+b)/2
    span = b[0]-a[0]
    if span<1e-6 or np.linalg.norm((a-b)[1:])>.23*span:
        raise ValueError('Use aligned eye centers, X across and Z up')
    front = spec.get('forward','auto')
    if front not in ('-Y','+Y','auto'):
        raise ValueError('Choose +Y or -Y')
    if front == 'auto':
        v = forms.coords(obj)
        head = v[(abs(v[:,2]-origin[2])<.52*span)&(abs(v[:,0]-origin[0])<1.35*span)]
        if not len(head):
            raise ValueError('Face misses the supplied eye centers')
        mid = (np.percentile(head[:,1],2)+np.percentile(head[:,1],98))*.5
        if abs(origin[1]-mid)<.03*span:
            raise ValueError('Set forward to +Y or -Y for this head')
        front = '+Y' if origin[1]>mid else '-Y'
    sign = 1 if front=='+Y' else -1
    return origin,span,sign,eyes


def bell(x,c,w):
    return np.exp(-((x-c)/w)**2)


def apply_keys(obj, changes, active):
    # Only add keys. Existing actions and relative-key dependencies remain untouched.
    data = obj.data
    old = data.shape_keys
    previous = obj.active_shape_key_index
    if old and any(k in old.key_blocks for k in changes):
        raise ValueError('These controls exist. Adjust their sliders or rename before rebuilding')
    added = []
    try:
        basis = old.reference_key if old else obj.shape_key_add(name='Basis',from_mix=False)
        co = forms.field(basis.data)
        for name, delta in changes.items():
            if not np.isfinite(delta).all():
                raise ValueError('Invalid face deformation')
            k = obj.shape_key_add(name=name,from_mix=False)
            added.append(k)
            k.relative_key = basis
            k.data.foreach_set('co', (co+delta).astype('f').ravel())
            k.value = 1. if active else 0.
        data.update()
    except Exception:
        for k in reversed(added):
            obj.shape_key_remove(k)
        if not old:
            obj.shape_key_clear()
        raise
    finally:
        obj.active_shape_key_index = previous


def bounded(v,faces,d):
    # Attenuate the whole gesture first if a very fine region cannot move safely.
    for factor in (1, .75, .5, .25, .125):
        try:
            return forms.safe(v,faces,d*factor)
        except ValueError:
            if factor == .125:
                raise


def portrait(obj,spec,apply):
    origin, span, sign, eyes = eye_frame(obj,spec)
    v = forms.coords(obj)
    axes = np.array([1,sign,1])
    x,y,z = ((v-origin)*axes/span).T
    ax = abs(x)
    rr = forms.ramp
    mask = forms.bounds(obj,v,dict(action='portrait',design=spec,strength=spec.get('strength',1.)))
    mask *= rr(-.50,.03,y)*rr(1.24,1.05,ax)*rr(-1.55,-1.24,z)*rr(.77,.46,z)
    if (mask>.05).sum()<12:
        raise ValueError('Check face landmarks, front axis and sculpt mask')
    style = spec.get('style','natural')
    if style not in STYLES:
        raise ValueError('Choose natural, stylized or angular')
    jaw, cheek, rim, chin = [number(spec,k,val,-.09,.09)
        for k,val in zip(('jaw','cheek','rim','chin'),STYLES[style])]
    # Jaw angle at the masseter, taper through chin. Keep mouth and ear tips fixed.
    base = bell(z,-.89,.29)*rr(.29,.69,ax)*rr(1.08,.82,ax)
    malar = bell(z,-.33,.205)*bell(ax,.69,.265)
    mental = bell(z,-1.14,.145)*bell(ax,0,.34)
    ridge = bell(z,.266,.12)*bell(ax,.5,.37)
    d = np.zeros_like(v)
    d[:,0] = np.sign(x)*(jaw*base + cheek*.45*malar + chin*.5*mental*rr(.02,.25,ax))
    d[:,1] = cheek*malar + chin*mental + rim*ridge
    d[:,2] = -.42*jaw*base + .26*cheek*malar
    # The sockets stay relative to each observed globe, including asymmetric lids.
    for c,r in eyes:
        local = (v-c)*axes/span
        dx,dy,dz = local.T
        orbit = np.hypot(dx/.34,dz/.185)
        near = rr(-.05,.14,dy)*rr(1.62,1.05,orbit)
        d[:,1] += near*rim*(.65*bell(orbit,1.08,.23)-.34*bell(orbit,.70,.28))
        d[:,2] += near*number(spec,'tilt',0,-.045,.045)*np.clip(dx/.34,-1,1)*np.sign(c[0]-origin[0])
        if r is not None and r.min()>0:
            # Do not sink skin into the measured eye envelope.
            surface = (r[1]/span)*np.sqrt(np.maximum(0,1-(dx*span/r[0])**2-(dz*span/r[2])**2))
            d[:,1] += near*np.clip(surface+.004-dy-d[:,1],0,.012)
    d *= (mask*span)[:,None]*axes
    delta = bounded(v,forms.faces(obj),d)
    changes = {'PD | Face '+style:delta}
    if spec.get('expressions',True):
        changes.update(expressions(obj, spec, v, eyes, axes, span, mask, x,y,z))
    changes = {k:d for k,d in changes.items() if np.max(abs(d))>1e-9}
    if not changes:
        raise ValueError('No usable face shapes')
    if apply:
        apply_keys(obj,changes,False)
        if 'PD | Face '+style in changes:
            obj.data.shape_keys.key_blocks['PD | Face '+style].value=1.
    mm = cf._scale(obj)*1000
    return dict(style=style, forward='+Y' if sign>0 else '-Y', spacing_mm=round(span*mm,2),
                peak_mm=round(float(np.linalg.norm(delta,axis=1).max())*mm,3),
                controls=list(changes), guided=eyes[0][1] is not None)


def expressions(obj,spec,v,eyes,axes,span,mask,x,y,z):
    old = obj.data.shape_keys
    keys = old.key_blocks if old else {}
    def authored(name):
        k = keys.get(name)
        if not k:
            return None
        delta = forms.field(k.data)-forms.field(k.relative_key.data)
        if k.vertex_group:
            delta *= forms.weights(obj,k.vertex_group)[:,None]
        return delta
    out = {}
    faces = forms.faces(obj)
    names = spec.get('channels',{})
    def add(name, delta, source=None, split=1.):
        if name in keys:
            return
        ref = authored(names.get(source,source)) if source else None
        if ref is not None and np.max(abs(ref))>1.e-8:
            out[name] = ref * np.asarray(split)[...,None] * mask[:,None]
        else:
            out[name] = bounded(v,faces,delta*span*axes*mask[:,None])
    rr = forms.ramp
    mouth = number(spec,'mouth_z',-.78,-1.12,-.40)
    for c,r in eyes:
        side = np.sign(c[0]-np.mean([a[0][0] for a in eyes]))
        suffix = 'Left' if side*axes[1]<0 else 'Right'
        dx,dy,dz = ((v-c)*axes/span).T
        lateral = rr(-.12,.12,x*side)
        field = bell(dx,0,.30)*bell(dz,.27,.14)*rr(-.05,.165,dy)
        blink = np.zeros_like(v)
        fall = rr(.385,.192,abs(dx))*rr(.315,.115,abs(dz))*rr(-.02,.115,dy)
        blink[:,2] = -(dz+.024)*fall
        if r is not None and min(r)>0:
            ball = (r[1]/span)*np.sqrt(np.maximum(0,1-(dx*span/r[0])**2-((dz+blink[:,2])*span/r[2])**2))
            blink[:,1] = fall*np.clip(ball+.006-dy,0,.06)
        add('eyeBlink'+suffix,blink,'blink',lateral)
        brow = np.zeros_like(v)
        brow[:,2] = field*.072
        add('browOuterUp'+suffix,brow,'brows',lateral)
        brow[:,2] = -field*.053
        brow[:,0] = -side*field*.027
        add('browDown'+suffix,brow,'knit',lateral)
        corner = bell(x,side*.32,.196)*bell(z,mouth,.153)*rr(.05,.27,y)
        lift = np.zeros_like(v)
        lift[:,2] = .079*corner
        lift[:,0] = side*.041*corner
        add('mouthSmile'+suffix,lift,'smile',lateral)
        add('mouthFrown'+suffix,-.68*lift)
        squint = np.zeros_like(v)
        squint[:,2] = .041*bell(dx,0,.307)*bell(dz,-.144,.107)*rr(-.03,.115,dy)
        add('eyeSquint'+suffix,squint)
    # Small hinge motion around the jaw joint. Sealed lips need a modeled mouth.
    fall = rr(mouth+.04,mouth-.14,z)*rr(.95,.43,abs(x))
    angle = .131*fall
    dy,dz = y+.32,z+.42
    jaw = np.zeros_like(v)
    jaw[:,1] = dy*(np.cos(angle)-1)+dz*np.sin(angle)
    jaw[:,2] = dz*(np.cos(angle)-1)-dy*np.sin(angle)
    add('jawOpen',jaw,'open')
    return out


def pose(obj,spec,apply):
    """Apply a sparse MediaPipe-style score map. No evaluation or driver scripts."""
    data = obj.data.shape_keys
    if not data:
        raise ValueError('Create expression channels first')
    scores = spec.get('scores',{})
    if 'landmarker' in spec:
        from .landmarks import scores as read_scores
        scores=read_scores(spec['landmarker'],spec.get('face_index',0))
    if not scores or len(scores)>64:
        raise ValueError('Supply a score map of at most 64 entries')
    channels = {k:number(scores,k,0,0,1) for k in scores
                if k in data.key_blocks and k.startswith(('eye','jaw','mouth','brow','cheek'))}
    if not channels:
        raise ValueError('No matching expression keys')
    if apply:
        for name,value in channels.items():
            data.key_blocks[name].value = value
    return dict(matched=len(channels),ignored=len(scores)-len(channels))
