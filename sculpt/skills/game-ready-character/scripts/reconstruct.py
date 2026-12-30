"""The integrated reconstruction pass. Leave sources and built bases alone by default."""
import json
import colorsys
import time
from pathlib import Path
import bpy
import numpy as np

import direction
import forms
import fabric
import brush
import recognition as sem
from kit import (CHAR, REST, read, add, around, edges, empty, log, normals,
                 pieces, sheet, shot, studio, w)


def prepare(D, cv, flood, sheets=None):
    defaults, guidance = direction.resolve(CHAR)
    if guidance and 'PAINTERLY' in D:
        defaults = direction.merge(defaults,{'painterly':D['PAINTERLY']})
    options = sem.config(CHAR, dict(arg.split('=',1) for arg in REST[1:] if arg.startswith('mode=')),defaults)
    if 'no-prior' in REST:
        options.update(_no_prior=True,drapery=False,fringe=False)
    if guidance:
        options['_direction'] = guidance
        log('Direction:',guidance['source'])
    options['_height_m']=float(D['height'])
    if 'PAINTERLY' in D:
        options.setdefault('painterly',D['PAINTERLY'])
    import delivery
    delivery.settings(D)
    fabric.validate(options)
    auto = not D.get('parts')
    if auto and list((Path(CHAR)/'parts').glob('*.json')):
        raise ValueError('No solids in the regional files. Check parts/*.json before reconstruction.')
    if auto:
        proposed, notes = forms.describe(cv, flood, options)
        D['parts'] = proposed
        D['order'] = list(dict.fromkeys(p['group'] for p in proposed))
        if options.get('face') and not D.get('face'):
            D['face'] = options['face']
        if 'hair' in D['order']:
            D['keep'] = D['order'][:]
            D['carve'] = []
        # Creature dimensions are wider and deeper than upright figures.
        if options.get('_plume'):
            D.setdefault('voxel', {}).setdefault('body', 3.12)
        elif (options['mode']=='humanoid' and not options.get('_no_prior') and 'full' not in REST
              and not options.get('_direction') and not options.get('fitted')):
            # Allocate density to the face, fingers and hair rather than flat panels.
            D.setdefault('voxel', {}).setdefault('body', 1.86)
        if options['mode']=='quadruped':
            D.setdefault('voxel', {}).setdefault('body', 3.2)
        import fitted
        if sheets is None:
            sheets=[]
        if (options['mode']=='humanoid' and options.get('skirts',True) and not options.get('_no_prior')
                and not options.get('fitted') and not options.get('_direction')):
            import skirt20
            skirt=skirt20.propose(cv,flood,proposed,options)
            if skirt:
                sheets.append(skirt)
                if 'fast' not in REST:
                    options.setdefault('materials',{}).setdefault('skirt',None)
                notes.append('Estimated legs under a long skirt. Inspect the bias of the hem and boot clearance.')
        for panel in options.get('fitted',[]):
            if not isinstance(panel,dict) or not panel.get('name'):
                raise ValueError('Each fitted garment needs a name and outline.')
            p=dict(panel,kind='fitted',fit=False,group=panel.get('group',panel['name']))
            error=fitted.validate(p)
            if error:
                raise ValueError(error)
            if any(u['name']==p['name'] for u in proposed+sheets):
                raise ValueError('Duplicate fitted part: '+p['name'])
            sheets.append(p)
        proposed_doc = {k:v for k,v in D.items() if not k.startswith('_')}
        proposed_doc['parts']=[*proposed,*sheets]
        proposed_doc['order']=list(dict.fromkeys(p['group'] for p in proposed_doc['parts']))
        proposal = json.dumps(proposed_doc, indent=2, ensure_ascii=False)+'\n'
        Path(w('proposal.json')).write_text(proposal,encoding='utf-8')
        Path(w('proposal_inputs.json')).write_text(json.dumps(inputs()),encoding='utf-8')
    else:
        notes = []
        if options.get('mode','auto')=='auto':
            owners = {p['name'] for p in D['parts']}
            if {'foreleg','hindleg','trunk'}<=owners:
                options['mode'] = 'quadruped'
            else:
                options['mode'] = 'humanoid' if {'arm','leg'} & owners and 'head' in owners else 'parts'
    log('1/3 volumes:', options['mode'], len(D['parts']), 'proposed' if auto else 'authored')
    return options, auto, notes


def paint(P, N, cv, seen, E, labels, mode, clean=False, landmarks=None):
    # Project only visible pixels, and propagate colours through unobserved
    # patches on the surface, never across a gap between two nearby limbs.
    accum = np.zeros_like(P)
    weight = np.zeros(len(P))
    visibility = seen(P,N,cv)
    frontal = brush.face_view(P,labels,landmarks)
    nose = None
    if mode=='quadruped' and 'front' in cv:
        nose = brush.nose_registration(P,labels,cv['front'])
        if nose is not None:
            frontal = np.maximum(frontal,nose[1])
            log('Registered muzzle, vertical shift',round(float(nose[0]),2))
    if 'front' in visibility:
        frontal *= brush.smooth((visibility['front'][0]-.02)/.09)
    else:
        frontal[:] = 0.
    for v,(score,c) in visibility.items():
        x = P[:,int(v.startswith('side'))]
        y = P[:,2]
        if nose is not None and v=='front':
            y = y+nose[0]*nose[1]
        good = score*c.at(c.mask.astype(np.float32),x,y)**4
        color = c.at(c.img,x,y)
        if v.startswith('side'):
            good *= 1.-frontal
        elif v=='front':
            good *= 1.+frontal
        if clean:
            good *= brush.projection_mask(c,x,y,color)
        if v.startswith('side') and 'front' in cv and mode=='humanoid':
            # The hand photographed in profile often lands on the hip.
            # Compare against that part's unobscured swatch in the front.
            body = np.isin(labels,['thigh','pelvis','glutes','torso'])
            front = cv['front']
            swatch = front.at(front.img,P[:,0]*.82,y)
            mismatch = np.linalg.norm(swatch-color,axis=1)>.27
            mask = front.at(front.mask.astype(np.float32),P[:,0]*.82,y)
            use = body & mismatch & (mask>.95)
            if clean:
                use &= brush.projection_mask(front,P[:,0]*.82,y,swatch)
            color[use] = swatch[use]
        accum += good[:,None]*color
        weight += good
    nb = around(E,len(P))
    valid = weight>.025
    rgb = accum/np.maximum(weight[:,None],1.e-8)
    coverage = valid.mean()
    for _ in range(18):
        if valid.all():
            break
        fill = nb(np.column_stack([rgb*valid[:,None],valid]))
        hit = ~valid & (fill[:,3]>.01)
        if not hit.any():
            break
        rgb[hit] = fill[hit,:3]/fill[hit,3:]
        valid |= hit
    rgb[~valid] = np.median(rgb[valid],axis=0) if valid.any() else .5
    rgb = np.clip(rgb,0,1)
    # Canvas samples are display (sRGB) values. Blender vertex colors are linear.
    rgb = np.where(rgb<=.04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    return rgb,float(coverage)


def to_mesh(X, T, names, ids, confidence, rgb):
    empty()
    quads, tris = sem.quad_faces(X,T,ids)
    me = bpy.data.meshes.new('DotSculpt')
    me.vertices.add(len(X))
    me.vertices.foreach_set('co',X.astype(np.float32).ravel())
    indices = np.concatenate([quads.ravel(), tris.ravel()]).astype(np.int32)
    starts = np.r_[np.arange(len(quads))*4,quads.size+np.arange(len(tris))*3]
    me.loops.add(len(indices))
    me.loops.foreach_set('vertex_index',indices)
    me.polygons.add(len(starts))
    me.polygons.foreach_set('loop_start',starts.astype(np.int32))
    me.update(calc_edges=True)
    me.shade_smooth()
    obj = add('Reconstruction',me)
    for i,name in enumerate(names):
        group = obj.vertex_groups.new(name=str(name))
        group.add(np.flatnonzero(ids==i).tolist(),1.,'REPLACE')
    for label,kind,data in [('part_id','INT',ids.astype(np.int32)),
                            ('part_confidence','FLOAT',confidence.astype(np.float32))]:
        me.attributes.new(name=label,type=kind,domain='POINT').data.foreach_set('value', data)
    for name,val in [('Parts',palette(len(names))[ids]),('Reference',rgb)]:
        layer = me.color_attributes.new(name=name,type='FLOAT_COLOR',domain='POINT')
        layer.data.foreach_set('color',np.c_[val,np.ones(len(X))].astype(np.float32).ravel())
    me.color_attributes.active_color_index = 1
    me.color_attributes.render_color_index = 1
    mat = bpy.data.materials.new('Projected reference')
    mat.use_nodes = True
    graph = mat.node_tree
    node = graph.nodes.new('ShaderNodeVertexColor')
    node.layer_name = 'Reference'
    graph.links.new(node.outputs['Color'], graph.nodes['Principled BSDF'].inputs['Base Color'])
    obj.data.materials.append(mat)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    return obj, len(quads)


def palette(n):
    return np.array([colorsys.hsv_to_rgb((.51+i*.618034)%1,.86,.92) for i in range(n)])


def previews(obj,X):
    size = np.ptp(X,axis=0)
    mid = (X.min(axis=0)+X.max(axis=0))/2
    ratio = np.hypot(size[0],size[1])/max(size[2],1e-6)
    wide = ratio>1.1
    for mode,layer,file in [('vertex',0,'recognition'),('clay',1,'reconstruction'),('vertex',1,'projection')]:
        studio(mode)
        obj.data.color_attributes.active_color_index = layer
        obj.data.color_attributes.render_color_index = layer
        views = []
        for a in ((0,48,90) if wide else (0,40,90,150)):
            s = np.radians(a)
            width = abs(np.cos(s))*size[0]+abs(np.sin(s))*size[1]
            wd, h = (max(350,int(510*width/size[2])),510) if wide else (560,960)
            extent = max(width/wd,size[2]/h)*max(wd,h)*1.06
            views.append(shot((*mid, a,2,extent,wd,h,max(3.,2*extent))))
        sheet([views],w(file+'.png'))


def finish(P,T,who,parts,cv,conf,D,seen,registration):
    options, auto, notes = conf
    start = time.perf_counter()
    E = edges(T)
    N = -normals(P,T)
    votes = None
    if options.get('masks'):
        votes = vote_masks(P,E,seen(P,N,cv),options,registration,D)
    names,ids,trust,landmarks,warnings = sem.classify(P,N,who,parts,options,cv.get('front'),D.get('face'),votes)
    notes.extend(warnings)
    log('2/3 regions:', ', '.join(names))
    stage = time.perf_counter()
    refine = None
    contour_report = {}
    fit = auto and options['mode']=='humanoid' and D.get('fit',True) and options.get('contours',True)
    strokes = options.get('sculpt')
    detail = options.get('relief_mm',0.)
    if fit or strokes or detail:
        import contours
        def refine(Q,T,labels,nb):
            if fit:
                seat = next((p['seat'] for p in parts if p.get('seat')),None)
                contours.refine(Q,T,labels,nb,cv,D.get('_stability',{}),contour_report,seat)
            if strokes or detail:
                normal = -normals(Q,T)
                if detail:
                    Q += contours.relief(Q,normal,labels,nb,seen(Q,normal,cv),detail,D['height'],contour_report)
                if strokes:
                    Q += contours.corrections(Q,normal,labels,strokes,D['height'],contour_report)
                    if contour_report['sculpt']['missed']:
                        notes.append('Sculpt strokes missed the surface: '+str(contour_report['sculpt']['missed']))
    Q,irregular,nonmanifold = sem.cleanup(P,T,E,names,ids,trust,options,parts,who,auto,landmarks,refine)
    if auto and not options.get('protect'):
        # Keep a rounded crown, ear or foot from silently changing the
        # declared scale. Fade the correction out over the nearest 8%.
        y = Q[:,2].copy()
        low, high = y.min(), y.max()
        if abs(low)<20 and abs(1000-high)<20:
            for dist,change in [(y-low,-low),(high-y,1000-high)]:
                a = np.clip(1-dist/80.,0.,1.)
                Q[:,2] += change*a*a*(3-2*a)
        else:
            notes.append('Surface misses a height endpoint by over 2%. Review crop and controls.')
    if (auto and fit and not options.get('_no_prior') and not options.get('protect')
            and not strokes and not options.get('_direction') and options.get('multiview',True)
            and not any(p.get('kind')=='fitted' or p.get('mold_pins') for p in parts)):
        import envelope20
        contour_report['envelope'] = envelope20.fit(Q,T,cv,D.get('_stability',{}))
        log('Multi-view fit', contour_report['envelope'])
    scale = D['height']/1000
    X = np.c_[Q[:,0],Q[:,1],1000-Q[:,2]]*scale
    components = len(np.unique(pieces(T,len(P))))
    if irregular:
        notes.append(f'Inspect {irregular} open or nonmanifold edges. Some clothing sheets are intentionally open.')
    if components>1:
        notes.append(f'Inspect {components} disconnected islands before rigging.')
    elapsed = time.perf_counter()
    move = np.linalg.norm(Q-P,axis=1)*scale*1000
    log('3/3 clean:', len(T), 'triangles,',components,'islands,',irregular,'irregular edges')
    shading_normals = -normals(Q,T)
    visibility = seen(Q,shading_normals,cv)
    rgb,coverage = paint(Q,shading_normals,cv,lambda *args:visibility,E,names[ids],options['mode'],
                         brush.config(options.get('painterly'))['strength']>0,landmarks)
    if auto and options['mode']=='humanoid':
        options['_fabric_views'] = cv
    for i,p in enumerate(parts):
        if p.get('kind')=='fitted' and p.get('color'):
            color=bytes.fromhex(p['color'].lstrip('#'))
            if len(color)!=3:
                raise ValueError('Use #RRGGBB for fitted fabric.')
            # A named swatch replaces skin sampled from an unclothed body sheet.
            swatch=np.frombuffer(color,np.uint8)/255.
            zone=who==i
            tone=rgb[zone]@[.2126,.7152,.0722]
            if len(tone):
                rgb[zone]=np.clip(np.maximum(swatch,0.)**2.2*np.clip(tone/max(.02,np.median(tone)),.6,1.4)[:,None],0,1)
    report = dict(version='0.3.4',paintdrop='0.2.0',height_m=float(np.ptp(X[:,2])), mode=options['mode'], automatic=auto, views=list(cv),
                  prior=sem.PRIOR['source'] if options['mode']=='humanoid' and not options.get('_no_prior') else None,
                  vertices=len(Q),triangles=len(T),components=components,boundary_edges=irregular-nonmanifold,
                  nonmanifold_edges=nonmanifold, direct_projection_fraction=coverage,
                  movement_mm=dict(mean=float(move.mean()),max=float(move.max())),
                  seconds=dict(recognition=stage-start, cleanup=elapsed-stage),
                  landmarks={k:v.tolist() for k,v in landmarks.items()},
                  parts=[dict(id=i,name=str(name),vertices=int((ids==i).sum()),
                              support=float(trust[ids==i].mean()),color_linear=col.tolist())
                         for i,(name,col) in enumerate(zip(names,palette(len(names))))],
                  notes=notes)
    np.savez(w('reconstruction.npz'),X=X,T=T,names=names,part_id=ids,confidence=trust,owner=who,
             groups=np.asarray([p['group'] for p in parts]),part_names=np.asarray([p['name'] for p in parts]),
             before=np.c_[P[:,0],P[:,1],1000-P[:,2]]*scale)
    obj, pairs = to_mesh(X,T,names,ids,trust,rgb)
    if D.get('_hand_joints'):
        obj['pd_hand_joints']=json.dumps(D['_hand_joints'])
    if options.get('_direction'):
        g = options['_direction']
        available = set(names) | {part['name'] for part in parts}
        missing = set(options.get('materials',{})) | set(options.get('protect',[]))
        missing.update(options.get('aliases',{}))
        missing.update(r['name'] for r in options.get('regions',[]))
        missed = sorted(missing - available)
        if missed:
            notes.append('Check direction labels with no match: '+', '.join(missed))
        if g['project_edited_after_guide']:
            notes.append('Project edited after guide. Review regional controls against the current dots.')
        applied = {k:options[k] for k in direction.merge(g['profile'],g['recognition']) if k in options}
        report['direction'] = dict(g, effective=applied, unmatched=missed)
        direction.save(Path(w('direction.json')),report['direction'])
    else:
        Path(w('direction.json')).unlink(missing_ok=True)
    report['materials'] = fabric.finish(obj,X,T,names[ids],who,parts,options,rgb,scale)
    if (auto and options['mode']=='humanoid' and 'fast' not in REST and not options.get('_no_prior')
            and not options.get('_direction') and not report['materials'] and len(obj.data.materials)==1
            and not obj.data.uv_layers and not any(p.get('kind')=='fitted' for p in parts)):
        import atlas19
        report['uv_detail']=atlas19.project(obj,Q,visibility,rgb,brush.face_view(Q,names[ids],landmarks),names[ids],maps=options.get('maps',True))
        log('Reference atlas',report['uv_detail'])
    report['contours'] = contour_report
    report['fitted']=[dict(name=p['name'],hems=p.get('_hem_count',0),bridge_mm=round(p.get('_bridge',0)*D['height'],2)) for p in parts if p.get('kind')=='fitted']
    if hasattr(fabric,'paint_report'):
        report['painterly']=fabric.paint_report()
    if report['materials']:
        log('fabric:', report['materials'])
    report.update(quads=pairs,remaining_triangles=len(T)-2*pairs)
    log(f'editable mesh: {pairs:,} quads, {len(T)-2*pairs:,} triangles')
    bpy.ops.wm.save_as_mainfile(filepath=w('reconstruction.blend'))
    import sheetcheck
    meshes={o.name:len(o.data.loops)-2*len(o.data.polygons) for o in bpy.context.scene.objects if o.type=='MESH'}
    report['widths']=sheetcheck.save_check(cv,Q,T,D,names[ids],parts,options['mode'],meshes,picture='fast' not in REST)
    if 'fast' not in REST:
        previews(obj,X)
    import delivery
    report['export']=delivery.game_copy(obj,D,names[ids])
    Path(w('recognition.json')).write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    return Q


def fair_field(field, h):
    """A compact low-pass filter on signed distances before polygonization.
    Avoid resampling the signs of distant voxels across a thin finger or ear."""
    width = min(.22, .6/max(h,1.))
    np.clip(field,-2.5*h,2.5*h,out=field)
    for ax in range(3):
        v = np.moveaxis(field,ax,0)
        v[1:-1] += width*(v[2:]+v[:-2]-2*v[1:-1])


def inputs():
    """Capture only inputs to this proposal. Never auto-apply over another edit."""
    folder = Path(CHAR)
    doc = (folder/'dots.json').read_text(encoding='utf-8-sig')
    parsed = json.loads(doc)
    keys = ('pictures','close_ups','body_pictures')
    files = [folder/(v if isinstance(v,str) else v['file'])
             for k in keys for v in (parsed.get(k) or {}).values() if v]
    files.append(folder/'recognition.json')
    if files[-1].is_file():
        opts = json.loads(files[-1].read_text(encoding='utf-8-sig'))
        files.extend(folder/p for p in opts.get('masks',{}).values())
    return dict(document=doc, direction=direction.resolve(folder)[1], modified=[p.stat().st_mtime_ns if p.exists() else None for p in files])


def adopt():
    import tempfile
    folder = Path(CHAR)
    target = folder/'dots.json'
    stamp = Path(w('proposal_inputs.json'))
    path = Path(w('proposal.json'))
    if not stamp.exists() or not path.exists():
        raise SystemExit('Reconstruct an empty project first.')
    expected = json.loads(stamp.read_text(encoding='utf-8'))
    proposal = json.loads(path.read_text(encoding='utf-8-sig'))
    if not proposal.get('parts') or json.loads(expected['document']).get('parts'):
        raise SystemExit('Use an empty project and a non-empty proposal.')
    with tempfile.NamedTemporaryFile(dir=folder,delete=False,mode='w',encoding='utf-8') as out:
        tmp = Path(out.name)
        json.dump(proposal,out,ensure_ascii=False,indent=2)
        out.write('\n')
    try:
        if inputs()!=expected or list((folder/'parts').glob('*.json')):
            raise SystemExit('The project has changed since reconstruction. Review the dots first.')
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    print('Trace: loaded editable proposal.')


def vote_masks(P,E,visibility,options,registration,D):
    """Lift registered RGB class masks supplied by a human or vision model.
    Mirror side evidence only onto the opposite side of the same surface.
    """
    masks = options['masks']
    if not masks.keys()<=registration.keys():
        raise SystemExit('Segmentation view missing from pictures. Check recognition.json.')
    colors = {int(code,16):name for code,name in options['palette'].items()}
    labels = list(dict.fromkeys(colors.values()))
    result = np.zeros(len(P),np.int16)
    best, total = np.zeros(len(P)), np.zeros(len(P))
    votes = []
    for view,file in masks.items():
        path = Path(CHAR)/file
        if not path.is_file() or path.suffix.lower()!='.png':
            raise SystemExit(f'Missing segmentation PNG: {file}')
        im = read(str(path))[::-1]
        spec = D['pictures'][view]
        spec = {} if isinstance(spec,str) else spec
        if 'box' in spec:
            a,b,c,d = spec['box']
            im = im[b:d,a:c]
        shape,top,bottom,mid = registration[view]
        if tuple(shape)!=im.shape[:2]:
            raise SystemExit(f'{file}: mask must match the picture size and crop.')
        if spec.get('flip') or (view=='back' and 'flip' not in spec):
            im = im[:,::-1]
        h,wid = im.shape[:2]
        offset = registration.get('shift',0) if view=='back' else 0
        u = np.rint((P[:,int(view=='side')]-offset)*(bottom-top)/1000+mid).astype(int)
        v = np.rint(P[:,2]*(bottom-top)/1000+top).astype(int)
        pixel = im[v.clip(0,h-1),u.clip(0,wid-1)]
        codes = np.rint(255*pixel[:,:3]).astype(np.int32) @ np.array([65536,256,1])
        weight = visibility[view][0].copy()
        if view=='side':
            weight += visibility['side_'][0]
        weight *= (u>=0)&(v>=0)&(u<wid)&(v<h)&(pixel[:,3]>.5)
        votes.append((codes,weight))
    # O(vertices) extra memory regardless of the number of classes.
    nb = around(E,len(P))
    for i,label in enumerate(labels):
        keys = [code for code,name in colors.items() if name==label]
        score = sum(q*np.isin(c,keys) for c,q in votes)
        score = score*.70+nb(score[:,None])[:,0]*.30
        result[score>best] = i
        best = np.maximum(score,best)
        total += score
    if not np.any(best):
        raise SystemExit('No visible mask votes. Check the palette and mask alignment.')
    return np.array(labels)[result], best/np.maximum(total,.22)
