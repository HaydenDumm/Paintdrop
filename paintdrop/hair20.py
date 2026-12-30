"""Scalp-fitted locks and UV-flow cards. All geometry is authored in rest space."""
import math
import bpy
import numpy as np
from . import clothing, forms, groom17, motion, vision
from .tailor import number, mask
from mathutils.bvhtree import BVHTree

TAU = math.tau
ROOTS = 'PD | Pinned roots'
MODES = ('sculpted', 'hybrid', 'realistic')


def _integer(spec, key, default, lo, hi):
    value = number(spec, key, default, lo, hi)
    if not value.is_integer():
        raise ValueError('Use a whole number for '+key)
    return int(value)


def _layout(spec, mode):
    count = _integer(spec,'locks',24,8,72)
    budget = _integer(spec,'triangles',9000,1200,55000)
    cards = {'sculpted':0,'hybrid':2,'realistic':5}[mode]
    # Budget includes end caps, ribbons and shared foundation.
    for rows in range(16,6,-1):
        fan = max(6,round(rows*.7))
        for sides in (8,6):
            cost = (2*fan-1)*2+6+rows*2*(sides+cards)+2*(sides-2)
            if count*cost <= budget:
                return count,rows,sides,cards,fan
    raise ValueError('Raise triangle budget or reduce lock count')


def _directions(a,t):
    a,t = np.broadcast_arrays(a,t)
    return np.stack([np.cos(a)*np.sin(t),np.sin(a)*np.sin(t),np.cos(t)],axis=-1)


class _Scalp:
    """Shared upper hull, with an ellipsoid fallback for gaps in a face mesh."""
    def __init__(self,head,guide,spec):
        self.mm = 1000*bpy.context.scene.unit_settings.scale_length
        v = groom17.world(head)
        lo,hi = v.min(0),v.max(0)
        span = hi-lo
        h = span[2]
        if min(span)<1e-6 or h>2.5*min(span[:2]) or max(span[:2])>2.3*h:
            raise ValueError('Select an isolated head, excluding neck, torso and hair')
        self.origin = (hi+lo)/2
        band = v[(v[:,2]>hi[2]-.36*h)&(v[:,2]<hi[2]-.12*h)]
        if len(band)>=16:
            self.origin[:2] = np.mean(np.percentile(band[:,:2],[2,98],axis=0),axis=0)
        self.origin[2] = hi[2]-.415*h
        self.tree = forms.tree(v,forms.faces(head))
        self.pace = .415*h
        self.gap = number(spec,'gap_mm',2.4,.4,12)/self.mm
        self.length = number(spec,'length_mm',85,12,480)/self.mm
        self.depth = number(spec,'depth_mm',5.,.8,16)/self.mm
        self.wave = number(spec,'wave',.55,0,1)
        self.dynamic = spec.get('physics',False)
        forward = spec.get('forward','-Y')
        if forward not in ('+Y','-Y'):
            raise ValueError('Use +Y or -Y for the face direction')
        self.front = 1 if forward=='+Y' else -1
        # Fixed sampling grid keeps preview and commit deterministic.
        self.n,self.m = 80,22
        a = np.arange(self.n)*TAU/self.n
        t = np.linspace(0,math.pi/2,self.m+1)
        rays = _directions(a[None,:],t[:,None])
        radii = np.minimum(span*(.45,.47,.415),[h*.58,h*.57,h*.415])
        default = 1/np.linalg.norm(rays/radii,axis=2)

        def profile(tree):
            distance = h*1.65
            values = [tree.ray_cast(self.origin+d*distance,-d,distance)[3] for d in rays.reshape(-1,3)]
            return distance-np.array([distance if d is None else d for d in values]).reshape(default.shape)

        envelope = np.maximum(profile(self.tree),default*.92)
        self.crest = None
        if guide:
            guide_vertices = groom17.world(guide)
            source = forms.tree(guide_vertices,forms.faces(guide))
            # Reject projecting tufts and dangling ornaments.
            fit = np.clip(profile(source)-envelope-self.depth,0,.145*h)
            envelope += number(spec,'influence',.68,0,1)*fit
        # Account for temples below the equator. Ignore chin and nose.
        q = v[v[:,2]<self.origin[2]]-self.origin
        a = np.arctan2(q[:,1],q[:,0])%TAU
        away = (np.sin(a)*self.front<.73)&(q[:,2]>-.32*h)
        np.maximum.at(envelope[-1],np.rint(a[away]*self.n/TAU).astype(int)%self.n,
                      np.hypot(q[:,0],q[:,1])[away])
        base = envelope.copy()
        for _ in range(3):
            u = np.pad(envelope,((1,1),(0,0)),mode='edge')
            near = [np.roll(envelope,1,1),np.roll(envelope,-1,1),u[2:],u[:-2]]
            envelope = .5*envelope+.1*sum(near)+.1*np.maximum.reduce(near)
        # Blend local peaks with neighbours to avoid a sharp radius kink
        # where temple rays first catch the ear.
        for _ in range(4):
            envelope = np.maximum(envelope,base)
            u = np.pad(envelope,((1,1),(0,0)),mode='edge')
            envelope = (.35*envelope+.1625*(np.roll(envelope,1,1)+np.roll(envelope,-1,1)+u[:-2]+u[2:]))
        for _ in range(2):
            u = np.pad(envelope,((1,1),(0,0)),mode='edge')
            envelope += np.maximum(0,base-envelope)*.75
            envelope = (4*envelope+np.roll(envelope,1,1)+np.roll(envelope,-1,1)+u[:-2]+u[2:])/8
        envelope[0] = envelope[0].max()
        self.hull = envelope
        if guide and spec.get('crest',True):
            self.crest = _arch(guide_vertices-self.point(0.,0.,0.),self.pace)

    def point(self,theta,polar,lift):
        """Spherical cap blending into gently waved free ends."""
        angle = np.minimum(polar,math.pi/2)
        tail = np.maximum(0,polar-math.pi/2)
        sweep = .68*np.cos(angle*2.24)+.22*np.sin(4.1*tail)
        part = .19*np.sin(2*theta+.09)*np.cos(2.5*angle)
        # Split the fringe, taper through the temples and offset the side part.
        a = theta+self.wave*(sweep+part+.084*np.sin(theta*4-.5))
        x = (a%TAU)*(self.n/TAU)
        y = angle*(2*self.m/math.pi)
        i,j = np.floor(x).astype(int),np.minimum(np.floor(y).astype(int),self.m-1)
        dx,dy = x-i,y-j
        left,right = i%self.n,(i+1)%self.n
        r = ((1-dy)*((1-dx)*self.hull[j,left]+dx*self.hull[j,right])+
             dy*((1-dx)*self.hull[j+1,left]+dx*self.hull[j+1,right]))
        r = r+lift+self.gap+self.pace*self.wave*(1-np.cos(6*tail))*.076
        p = self.origin+_directions(a,angle)*np.expand_dims(r,-1)
        p[...,2] -= self.pace*tail
        return p

    def ends(self,angle):
        front = np.sin(angle-.58*self.wave)*self.front
        forehead = forms.ramp(.49,.90,front)
        back = math.pi/2+self.length/self.pace
        cap = (1.-forehead)*(1.56+.43*self.length/self.pace)+forehead*(.92+.037*np.sin(5*angle-.4))
        cap += (1.-forehead)*(.053*np.cos(angle*8+.21)+.068*np.sin(angle*3.9+.18))
        end = (1.-forehead)*back+forehead*(1.41+.122*np.sin(angle*8.))
        return cap,end


class _Layer:
    def __init__(self):
        self.blocks,self.faces,self.tex,self.material,self.pin = [],[],[],[],[]
        self.groups = {}
        self.total = 0

    def add(self,vertices,weights,group):
        start = self.total
        v = vertices.reshape(-1,3)
        self.blocks.append(v)
        self.total += len(v)
        self.pin.extend(np.broadcast_to(weights,vertices.shape[:-1]).ravel().tolist())
        ids = np.arange(start,self.total).reshape(vertices.shape[:-1])
        self.groups.setdefault(group,[]).extend(range(start,self.total))
        return ids

    def face(self,ids,uv,slot=0):
        self.faces.append(tuple(map(int,ids)))
        self.tex.extend(uv)
        self.material.append(slot)

    def strip(self,ids,slot,closed):
        rows,sides = ids.shape
        for i in range(rows-1):
            y1,y2 = i/(rows-1),(i+1)/(rows-1)
            width = sides if closed else sides-1
            for j in range(width):
                k = (j+1)%sides
                x1,x2 = j/width,(j+1)/width
                self.face((ids[i,j],ids[i+1,j],ids[i+1,k],ids[i,k]),
                          ((x1,y1),(x1,y2),(x2,y2),(x2,y1)),slot)
        if closed:
            angles = np.arange(sides)*TAU/sides
            disk = list(zip(.5+.39*np.cos(angles),.5+.39*np.sin(angles)))
            self.face(ids[0],disk)
            self.face(ids[-1,::-1],disk[::-1])

    def triangles(self):
        return sum(len(f)-2 for f in self.faces)


def _arch(q,unit):
    """Detect one isolated overhanging crown curl. Wide hats, loose spikes
    and flat caps have neither a dominant axis nor a hollow centre."""
    peak = q[q[:,2]>.24*unit]
    if len(peak)<18 or len(peak)>.15*len(q):
        return
    values,vectors = np.linalg.eigh(np.cov(peak[:,:2].T))
    if values[1]<7*values[0]:
        return
    director = vectors[:,1]
    if director@peak[:,:2].mean(0)<0:
        director *= -1
    u = peak[:,:2]@director
    low,high = np.percentile(u,[4,96])
    rise = np.percentile(peak[:,2],99)
    if not (.66*unit<high-low<2.*unit and .35*unit<rise<unit):
        return
    mid = peak[(u>low+.33*(high-low))&(u<low+.67*(high-low))]
    ends = peak[(u<low+.15*(high-low))|(u>low+.85*(high-low))]
    if len(mid)<4 or len(ends)<4 or np.median(mid[:,2])<np.median(ends[:,2])+.12*unit:
        return
    return np.r_[director,0],float(low),float(high),float(rise)


def _curl(layer,head,extra):
    axis,low,high,rise = head.crest
    up = np.array([0.,0.,1.])
    tangent = np.cross(up,axis)
    t = np.linspace(0.,1.,19)[:,None]
    phi = np.arange(6)[None,:]*TAU/6
    start = head.point(0.,0.,extra+.6/head.mm)
    # Smooth arc with vertical root and an inward turning, pointed end.
    u = (3*t*(1-t)**2*low+3*t**2*(1-t)*high*1.27+t**3*high*.85)
    z = rise*(3*t*(1-t)**2*1.26+3*t**2*(1-t)*1.13+t**3*.08)
    centers = start+axis*u+up*z
    normal = np.cross(np.gradient(centers,axis=0),tangent)
    normal /= np.maximum(np.linalg.norm(normal,axis=1),1e-9)[:,None]
    width = .088*head.pace*(.38+.62*forms.ramp(0.,.22,t))*(1.-.945*forms.ramp(.5,1.,t))
    curve = (centers[:,None,:]+(width*np.cos(phi))[:,:,None]*normal[:,None,:]
             +(.78*width*np.sin(phi))[:,:,None]*tangent)
    layer.strip(layer.add(curve,1.-.85*forms.ramp(.2,1.,t),'Crown curl'),0,True)


def _generate(head,layout,seed,extra,separation=0):
    count,rows,sides,ncard,fan = layout
    layer = _Layer()
    rng = np.random.default_rng(seed)
    step = TAU/count
    angles = np.arange(count*2)*step*.5
    cap,_ = head.ends(angles)
    t = cap[None,:]*np.arange(1,fan+1)[:,None]/fan
    pole = layer.add(head.point(0.,0.,extra)[None,:],1.,'Foundation')[0]
    panel = layer.add(head.point(angles,t,extra),1.,'Foundation')
    for i in range(fan):
        for j in range(count*2):
            k = (j+1)%(2*count)
            u,v = j/2,(j+1)/2
            s,e = i/fan,(i+1)/fan
            if i==0:
                layer.face((pole,panel[0,j],panel[0,k]),(((u+v)/2,0.),(u,e),(v,e)))
            else:
                layer.face((panel[i-1,j],panel[i,j],panel[i,k],panel[i-1,k]),((u,s),(u,e),(v,e),(v,s)))
    # Each crown panel breaks into an asymmetrical lower tongue. The
    # foundation stays continuous across the crown without a blunt hem.
    center = (np.arange(count)+.5)*step
    cap0,end = head.ends(center)
    edge = np.stack([cap[::2],cap[1::2],np.roll(cap[::2],-1)],axis=1)
    tail = np.clip((.50+.16*np.sin(7*center))*(end-cap0),.085,.74)
    finish = cap0+tail
    u = np.arange(3)*step*.5
    theta = center[:,None]+(u[None,:]-.5*step)*.74+(.06*step)*np.sin(center*7)[:,None]
    end0 = .74*edge+.26*cap0[:,None]+.48*tail[:,None]
    mid = layer.add(head.point(theta,end0,extra),.96,'Underlocks')
    tips = layer.add(head.point(center+.28*step*np.sin(5*center),finish,extra),.58,'Underlocks')
    for k in range(count):
        last = [panel[-1,(k*2+j)%(2*count)] for j in range(3)]
        for j in range(2):
            a,b = j/2,(j+1)/2
            layer.face((last[j],mid[k,j],mid[k,j+1],last[j+1]),((a,1.),(a,1.18),(b,1.18),(b,1.)))
            layer.face((mid[k,j],tips[k],mid[k,j+1]),((a,1.18),(.5,1.42),(b,1.18)))
    t = np.linspace(0.,1.,rows+1)[:,None]
    phi = np.arange(sides)[None,:]*TAU/sides
    # One angular slot per primary lock. The shared sweep keeps the
    # neighbouring locks in order even with asymmetrical lengths.
    for k in range(count):
        theta = (k+.5)*step+.54*head.wave
        cap,end = head.ends(theta)
        end += rng.uniform(-.23,.24)*min(1.7,max(.38,end-cap+.34))
        start = rng.uniform(.10,.19)
        angle = start+(end-start)*t
        thickness = head.depth*rng.uniform(.78,1.08)
        width = (1-.04*separation)*(.469-.44*forms.ramp(.51+.15*(k%3)/2,1.,t))*(.94+.06*forms.ramp(0.,.25,t))
        pivot = theta+step*(.5-width)*rng.uniform(-.82,.82)*forms.ramp(.5,1.,t)
        deep = thickness*(.46+.54*forms.ramp(0.,.25,t))*(1-.89*forms.ramp(.64,1.,t))
        flick = rng.uniform(.10,.46)*head.pace*(1-forms.ramp(.32,.87,np.sin(theta)*head.front))
        flare = head.wave*flick*forms.ramp(.67,1.,t)
        flare += head.pace*head.wave*.077*np.sin(math.pi*t)*(1+.9*np.sin(theta*9))
        lift = (2.3+separation)/head.mm+extra+deep*.5+flare
        pin = 1.-.91*forms.ramp(cap-.04,end,angle)
        position = head.point(pivot+step*width*np.sin(phi),angle,lift+.5*deep*np.cos(phi))
        primary = layer.add(position,pin,'Locks')
        layer.strip(primary,0,True)
        for card in range(ncard):
            # Accent ribbons follow the same root and pin curve as the main lock.
            lane = ((card+.5)/ncard-.5)*1.43
            phase = rng.uniform(0,TAU)
            bend = (.09/ncard)*np.sin(phase+5*t)
            frac = lane+bend+np.array([[-1,1]])*(.62/ncard)
            # Ribbons fan away from their parent near the tip. Keep each
            # in its own slot so it cannot cross an adjacent strand.
            fanout = forms.ramp(.45,.96,t)
            spread = width+fanout*(.44-width)
            sweep = theta+(pivot-theta)*(1.-.9*fanout)+step*spread*frac
            reach = (.022+.024*(card%3))*head.pace*np.sin(math.pi*t)**2
            # Thin ribbons bend more easily than the solid parent mesh.
            # Leave room for relative motion in the final unpinned section.
            if head.dynamic: reach += 1.2*fanout/head.mm
            detail = head.point(sweep,angle,lift+.5*deep+reach+(1.+.25*separation)/head.mm)
            group = 'Accents' if card==0 else 'Wisps'
            layer.strip(layer.add(detail,pin,group),1,False)
    if head.crest: _curl(layer,head,extra)
    return layer

def _tree(layer):
    return BVHTree.FromPolygons(np.vstack(layer.blocks).tolist(),layer.faces)


def _clear(hull,layout,seed,avoid):
    """Bounded refit. Do not modify the face, guides or existing hair."""
    extra = separation = 0.
    initial_wave = hull.wave
    for step in range(6):
        layer = _generate(hull,layout,seed,extra/hull.mm,separation)
        bvh = _tree(layer)
        hits = len(bvh.overlap(hull.tree))
        own = sum(1 for a,b in bvh.overlap(bvh)
                  if a<b and set(layer.faces[a]).isdisjoint(layer.faces[b]))
        if hits+own==0:
            blocked = [name for name,tree in avoid if bvh.overlap(tree)]
            if blocked:
                raise ValueError('Hair intersects '+', '.join(blocked)+'. Try shorter locks or a smaller wave.')
            return layer,dict(extra_mm=round(extra,3),spacing_mm=round(separation,3),
                              wave=round(hull.wave,4),retries=step,head_contacts=0,self_contacts=0)
        if hits: extra += 1.4
        if own:
            # Under-resolved long waves can fold back into their own ribbon.
            # Ease curvature before adding any more distance from the face.
            if step>=2:
                hull.wave *= .61
            else:
                separation += 1.1
    hull.wave = initial_wave
    raise ValueError(f'Groom failed clearance ({hits} head, {own} self). Increase budget, shorten locks or reduce wave.')


def _color(guide,spec):
    value = spec.get('color')
    if value is None and guide and guide.data.materials:
        source = vision.Part(guide)
        ids = np.arange(0,len(source.f),max(1,len(source.f)//2048))
        samples = source.color(ids,np.full((len(ids),3),1/3),{})
        return np.median(samples,axis=0)
    if value is None:
        value = '#51354B'
    if not isinstance(value,str) or len(value)!=7 or not value.startswith('#'):
        raise ValueError('Hair color should be #RRGGBB')
    rgb = bytes.fromhex(value[1:])
    if len(rgb)!=3: raise ValueError('Hair color should be #RRGGBB')
    return np.frombuffer(rgb,dtype=np.uint8)/255.


def _strokes(color,card,mode,seed):
    """Paint broken, root-to-tip colour strokes once into the exportable map."""
    rng = np.random.default_rng(seed+int(card))
    w,h = 256,256
    x = (np.arange(w)[None,:]+.5)/w
    y = (np.arange(h)[:,None]+.5)/h
    u = x+.009*np.sin(y*6.)+.002*np.sin(y*17+1.)
    strokes = np.zeros((h,w))
    for count,weight in ((6,.115),(21,.087),(86,.059)):
        pattern = rng.uniform(-1,1,count)
        reps = u*count
        k = np.floor(reps).astype(int)
        t = forms.ramp(0,1,reps-k)
        strokes += weight*((1-t)*pattern[k%count]+t*pattern[(k+1)%count])
    cap = .77+.23*forms.ramp(.03,.36,y)+.09*forms.ramp(.45,1.,y)
    # Wide, offset pigment variation. Specular lighting stays in the BSDF.
    tone = cap+strokes
    alpha = np.ones((h,w))
    if card:
        tone += .15
        dx = np.abs((x-.5+.033*np.sin(y*15.))*2)
        fade = forms.ramp(1.,.54,dx)*forms.ramp(0.,.17,y)*forms.ramp(1.,.865,y)
        detail = np.cos(TAU*(u*(4 if mode=='realistic' else 7)))
        alpha = fade*forms.ramp(-.85,.3,detail+strokes*5)*.85
    rgba = np.empty((h,w,4),'f')
    rgba[:,:,:3] = np.clip(tone[:,:,None]*color+.012*strokes[:,:,None],0,1)
    rgba[:,:,3] = alpha
    return rgba


def _material(color,spec,mode,card,seed,mats,images):
    name = 'PD | Hair '+('wisps' if card else 'locks')
    m = bpy.data.materials.new(name)
    mats.append(m)
    m.use_nodes = True
    m.diffuse_color = (*vision.linear(color),1.)
    nodes,links = m.node_tree.nodes,m.node_tree.links
    bs = nodes.get('Principled BSDF')
    img = bpy.data.images.new(name,256,256,alpha=card)
    images.append(img)
    img.colorspace_settings.name = 'sRGB'
    img.alpha_mode = 'STRAIGHT'
    img.pixels.foreach_set(_strokes(color,card,mode,seed).ravel())
    img.update()
    img.pack()
    if not img.packed_file:
        raise RuntimeError('Could not embed hair texture')
    img.filepath_raw = '//Paintdrop/'+img.name.replace(' | ','-')+'.png'
    tex = nodes.new('ShaderNodeTexImage')
    tex.image = img
    tex.location = (-620,380)
    links.new(tex.outputs['Color'],bs.inputs['Base Color'])
    if card:
        links.new(tex.outputs['Alpha'],bs.inputs['Alpha'])
        m.surface_render_method = 'DITHERED'
    # Strands run in the V direction. Rotate the U tangent by a quarter turn.
    tangent = nodes.new('ShaderNodeTangent')
    tangent.direction_type = 'UV_MAP'
    tangent.uv_map = 'Hair flow'
    tangent.location = (-620,-20)
    links.new(tangent.outputs[0],bs.inputs['Tangent'])
    for key,val in [('Anisotropic',.61),('Anisotropic IOR Level',.61),('Anisotropic Rotation',.25),
                    ('Sheen Weight',.14),('Roughness',.38),('Specular IOR Level',.40),
                    ('Thin Film Thickness',number(spec,'iridescence',.18,0,1)*470)]:
        if key in bs.inputs: bs.inputs[key].default_value = val
    return m


def _deploy(layer,head,spec,mode,color,rig,bone,seed):
    mesh = bpy.data.meshes.new('PD | '+mode.title()+' hair')
    obj = None
    materials,images = [],[]
    try:
        # Keep the new object at the rest head's frame. No transforms or
        # modifier applications on the source, including during rollback.
        inv = np.array(head.matrix_world.inverted())
        local = np.vstack(layer.blocks)@inv[:3,:3].T+inv[:3,3]
        mesh.from_pydata(local.tolist(),[],layer.faces)
        mesh.update()
        if mesh.validate():
            raise ValueError('Invalid geometry in groom. Decrease lock count.')
        for card in range(max(layer.material)+1):
            mesh.materials.append(_material(color,spec,mode,bool(card),seed,materials,images))
        mesh.polygons.foreach_set('material_index',np.asarray(layer.material,dtype='i'))
        mesh.polygons.foreach_set('use_smooth',np.ones(len(layer.faces),bool))
        flow = mesh.uv_layers.new(name='Hair flow')
        flow.data.foreach_set('uv',np.asarray(layer.tex,dtype='f').ravel())
        mesh.update()
        obj = bpy.data.objects.new('PD | '+head.name+' | '+mode.title(),mesh)
        bpy.context.scene.collection.objects.link(obj)
        # An unrigged root follows the head directly. Rigged locks share the
        # head bone instead of inheriting a second transform from the face.
        obj.parent = rig or head
        obj.matrix_parent_inverse = obj.parent.matrix_world.inverted()
        obj.matrix_world = head.matrix_world.copy()
        for tag,ids in layer.groups.items():
            obj.vertex_groups.new(name='PD | '+tag).add(ids,1.,'REPLACE')
        pins = mask(obj,ROOTS,np.asarray(layer.pin))
        if rig:
            obj.vertex_groups.new(name=bone.name).add(list(range(layer.total)),1.,'REPLACE')
            obj.modifiers.new('PD | Follow head','ARMATURE').object = rig
        if spec.get('physics'):
            cloth = obj.modifiers.new('PD | Hair tips','CLOTH')
            settings = cloth.settings
            settings.vertex_group_mass = pins
            settings.pin_stiffness = 1.
            settings.quality = 6
            settings.mass = .045
            settings.bending_stiffness = 4.
            settings.tension_stiffness = 25.
            settings.compression_stiffness = 25.
            settings.effector_weights.gravity = .15
            cloth.collision_settings.use_collision = True
            cloth.collision_settings.distance_min = .002
            cloth.point_cache.frame_start = bpy.context.scene.frame_start
            cloth.point_cache.frame_end = bpy.context.scene.frame_end
        obj['pd_hair_mode'] = mode
        obj['pd_hair_head'] = head.name
        obj['pd_hair_seed'] = seed
        return obj.name
    except Exception:
        if obj: bpy.data.objects.remove(obj,do_unlink=True)
        if not mesh.users: bpy.data.meshes.remove(mesh)
        for m in materials:
            if not m.users: bpy.data.materials.remove(m)
        for img in images:
            if not img.users: bpy.data.images.remove(img)
        raise


def create(obj,spec,apply):
    """Generate a separate groom from a head or an existing hair envelope."""
    mode = spec.get('mode','hybrid')
    if mode not in MODES:
        raise ValueError('Use sculpted, hybrid or realistic')
    layout = _layout(spec,mode)
    seed = _integer(spec,'seed',0,0,2**31-1)
    head = clothing._mesh(spec.get('head_mesh') or obj.name)
    guide = obj if obj!=head else None
    rig = clothing._rig(head)
    if guide and clothing._rig(guide)!=rig:
        raise ValueError('Use a shared rest rig for hair and head')
    bone = motion.mapped(rig,spec).get('head') if rig else None
    if rig and not bone:
        raise ValueError('Map the head bone before creating rigged locks')
    for key in ('physics','crest'):
        if not isinstance(spec.get(key,False),bool):
            raise ValueError('Set '+key+' to true or false')
    number(spec,'iridescence',.18,0,1)
    avoid = []
    for name in spec.get('avoid',[]):
        other = clothing._mesh(name)
        if other in (head,guide):
            raise ValueError('Avoid only additional layers such as collars')
        avoid.append((name,forms.tree(groom17.world(other),forms.faces(other))))
    color = _color(guide,spec)
    hull = _Scalp(head,guide,spec)
    if hull.crest:
        try:
            layout = _layout(dict(spec,triangles=int(float(spec.get('triangles',9000)))-224),mode)
        except ValueError:
            hull.crest = None
    try:
        layer,report = _clear(hull,layout,seed,avoid)
    except ValueError:
        if not hull.crest: raise
        hull.crest = None
        layout = _layout(spec,mode)
        layer,report = _clear(hull,layout,seed,avoid)
    report['crest'] = hull.crest is not None
    if layer.triangles()>float(spec.get('triangles',9000)):
        raise ValueError('Hair budget exceeded. Use fewer locks.')
    report.update(mode=mode,locks=layout[0],cards=layout[0]*layout[3],
                  triangles=layer.triangles(),segments=layout[1],space='rest',
                  color='#'+bytes(np.clip(np.rint(color*255),0,255).astype('u1')).hex().upper(),
                  physics=spec.get('physics',False))
    if guide: report['note'] = 'Original hair remains visible. Toggle it off to inspect the new groom.'
    if apply:
        report['groom'] = _deploy(layer,head,spec,mode,color,rig,bone,seed)
    return report
