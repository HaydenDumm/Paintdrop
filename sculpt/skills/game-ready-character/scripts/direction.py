"""Exchange reference-bound, data-only art direction with a vision assistant.

This module never imports the user's guide, runs its code or contacts a service.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile


def digest(b):
    return hashlib.sha256(b).hexdigest()


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, data, replace=True):
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(text)
    try:
        if replace:
            tmp.replace(path)
        else:
            try:
                os.link(tmp, path)
            except FileExistsError:
                raise ValueError(f'{path.name} already exists. Review it and use --replace to update.') from None
    finally:
        tmp.unlink(missing_ok=True)


def sources(folder):
    """Reference identity survives turning proposed dots into editable parts."""
    path = folder/'dots.json'
    if not path.exists():
        raise ValueError('Create a project with new before requesting a brief.')
    doc = read(path)
    refs = {k:doc[k] for k in ('height','head','pictures','close_ups','body_pictures') if k in doc}
    names = {v if isinstance(v,str) else v['file']
             for group in ('pictures','close_ups','body_pictures')
             for v in (doc.get(group) or {}).values() if v}
    hashes = {name:digest((folder/name).read_bytes()) for name in sorted(names)}
    ref = digest(canonical([refs,hashes]))
    opts = read(folder/'recognition.json') if (folder/'recognition.json').exists() else {}
    masks = {v:digest((folder/v).read_bytes()) for v in opts.get('masks',{}).values()}
    parts = {p.name:read(p) for p in sorted((folder/'parts').glob('*.json'))}
    return refs, ref, digest(canonical([ref,doc,parts,opts,masks]))


def fields(d, keys, name):
    if not isinstance(d,dict):
        raise ValueError(f'{name} must be a JSON object.')
    extra = set(d)-set(keys.split())
    if extra:
        raise ValueError(f'Unsupported {name} key(s): {", ".join(sorted(extra))}')


def number(x, a, b):
    return type(x) in (float,int) and math.isfinite(x) and a<=x<=b


def label(txt):
    return isinstance(txt,str) and txt.strip() and len(txt.encode())<=57 and txt.isprintable()


def profile(p):
    import brush
    fields(p,'form bulge muscle chest chest_gap painterly materials relief_mm','profile')
    for k,choices in [('form',('soft','fit','strong')),('chest',('auto','rounded','flat','off'))]:
        if k in p and p[k] not in choices:
            raise ValueError('Invalid '+k)
    for k in ('bulge','muscle','chest_gap'):
        if k in p and not number(p[k],0,100 if k=='chest_gap' else 1):
            raise ValueError('Invalid '+k)
    if not number(p.get('relief_mm',0),0,4):
        raise ValueError('Expected relief_mm in 0..4.')
    q = p.get('painterly',{})
    fields(q,'strength seed mode width_mm length_mm steps stroke folds quiet palette','painterly')
    brush.config(q)
    if not all(label(s) for s in q.get('quiet',[])):
        raise ValueError('Use short names for quiet labels.')
    materials = p.get('materials',{})
    if not isinstance(materials,dict) or not all(label(k) and v in ('satin','knit','canvas','leather',None)
                                                  for k,v in materials.items()):
        raise ValueError('Use knit, canvas, satin, leather or null per material label.')
    return p


def annotations(rec):
    fields(rec,'mode aliases protect regions landmarks bands feet sculpt paw_digits','recognition')
    if rec.get('mode','auto') not in ('auto','humanoid','quadruped','parts'):
        raise ValueError('Invalid mode.')
    pads = rec.get('paw_digits',4)
    if type(pads)!=int or pads not in (0,2,3,4,5):
        raise ValueError('Use paw_digits 0 for smooth paws or 2 through 5.')
    if rec.get('feet','auto') not in ('auto','bare','covered'):
        raise ValueError('Expected auto, bare or covered for feet.')
    aliases = rec.get('aliases',{})
    if not isinstance(aliases,dict) or not all(label(k) and label(v) for k,v in aliases.items()):
        raise ValueError('Check aliases.')
    for k in ('protect','regions','bands'):
        if not isinstance(rec.get(k,[]),list) or len(rec.get(k,[]))>128:
            raise ValueError('Expected up to 128 entries in '+k)
    if not all(map(label,rec.get('protect',[]))):
        raise ValueError('Check protect.')
    def ellipse(e):
        if (not isinstance(e,list) or len(e)!=4 or not all(number(x,-3000,3000) for x in e)
                or min(e[2:])<=0):
            raise ValueError('Use [center, row, positive radius, positive vertical radius].')
    strokes = rec.get('sculpt',[])
    if not isinstance(strokes,list) or len(strokes)>32:
        raise ValueError('Supply up to 32 sculpt corrections.')
    for v in strokes:
        fields(v,'center radii mm on mirror','sculpt')
        for k,lo in [('center',-3000),('radii',4)]:
            xyz = v.get(k)
            if not isinstance(xyz,list) or len(xyz)!=3 or not all(number(x,lo,3000) for x in xyz):
                raise ValueError('Sculpt corrections require [x, depth, row] and three radii of at least 4.')
        if not number(v.get('mm'),-6,6) or type(v.get('mirror',False))!=bool:
            raise ValueError('Use mm in -6..6 and boolean mirror.')
        if 'on' in v and (not isinstance(v['on'],list) or not v['on'] or not all(map(label,v['on']))):
            raise ValueError('Use a list of names for on.')
    points = rec.get('landmarks',{})
    fields(points,'eye mouth nose','landmarks')
    for e in points.values():
        ellipse(e)
    for r in rec.get('regions',[]):
        fields(r,'name mirror front side back','region')
        views = r.keys() & {'front','side','back'}
        if not views or not label(r.get('name')) or type(r.get('mirror',False))!=bool:
            raise ValueError('Regions need a short name and at least one view.')
        for view in views:
            ellipse(r[view])
    for b in rec.get('bands',[]):
        fields(b,'name fabric front back','band')
        if not label(b.get('name')) or b.get('fabric','knit') not in ('knit','satin','canvas','leather'):
            raise ValueError('Invalid band name or fabric.')
        for side in ('front','back'):
            u, rows = -1, b.get(side)
            if not isinstance(rows,list) or not 2<=len(rows)<=128:
                raise ValueError('Bands need front and back controls.')
            for row in rows:
                if (not isinstance(row,list) or len(row)!=3 or not all(number(x,0,1500) for x in row)
                        or row[0]<=u or row[1]>=row[2]):
                    raise ValueError('Use ordered band controls [absolute x, upper row, lower row].')
                u = row[0]
    return rec


def merge(*layers):
    result = {}
    for d in layers:
        for k,v in d.items():
            if isinstance(v,dict) and isinstance(result.get(k),dict):
                v = dict(result[k], **v)
            result[k] = v
    return result



def document(doc, response=False):
    keys = 'schema style_sha256 profile'
    fields(doc,keys+(' inputs_sha256 references_sha256 recognition notes' if response else ''),'document')
    if type(doc.get('schema'))!=int or doc['schema']!=1:
        raise ValueError('Expected schema 1.')
    for k in (['style_sha256','inputs_sha256','references_sha256'] if response else ['style_sha256']):
        if not (k=='style_sha256' and doc.get(k,'')=='') and not re.fullmatch('[0-9a-f]{64}',str(doc.get(k,''))):
            raise ValueError('Invalid '+k)
    if response:
        annotations(doc.get('recognition',{}))
        notes = doc.get('notes',[])
        if not isinstance(notes,list) or not all(isinstance(x,str) and len(x)<1000 for x in notes):
            raise ValueError('Notes must be short strings.')
    return profile(doc.get('profile'))


def style(folder, refresh=False):
    skill = os.environ.get('DOTSCULPT_STYLE_SKILL')
    companion = os.environ.get('DOTSCULPT_STYLE_PROFILE')
    md = Path(skill).expanduser() if skill else folder/'style-skill.md'
    compiled = Path(companion).expanduser() if companion else folder/'style-profile.json'
    if md.is_dir():
        md = md/'SKILL.md'
    if md.name.lower()=='skill.md' and (md.parent/'references/style.md').is_file():
        md = md.parent/'references/style.md'
    sig, path = '', None
    if skill or md.exists():
        if md.suffix.lower()=='.json':
            compiled = md
            companion = str(md)
        else:
            text = md.read_text(encoding='utf-8-sig')
            sig, path = digest(md.read_bytes()), md.resolve()
            blocks = re.findall(r'^```dotsculpt[ \t]*\n(.*?)^```[ \t]*$',text,re.M|re.S)
            if len(blocks)>1:
                raise ValueError('Use a single dotsculpt block.')
            if blocks and not companion:
                return path,sig,document(json.loads(blocks[0]))
    if companion or compiled.exists():
        doc = read(compiled)
        p = document(doc)
        claimed = doc.get('style_sha256','')
        if sig and sig!=claimed:
            if refresh:
                print('Refresh or remove the stale profile before applying guide.')
                return path,sig,None
            raise ValueError('Style profile is stale. Refresh it against the selected skill.')
        return path or compiled.resolve(),sig or claimed or digest(canonical(doc)),p
    return path,sig,None


def resolve(folder):
    folder = Path(folder)
    path,sig,p = style(folder)
    target = folder/'assistant.json'
    if not target.is_file() and path is None:
        return {},None
    rec, source, changed = {},'profile',False
    if target.is_file():
        doc = read(target)
        selected = document(doc,True)
        _,ref,inputs = sources(folder)
        if ref!=doc['references_sha256']:
            raise ValueError('Assistant references changed. Run brief, review the new pictures and refresh guide.')
        if path and sig!=doc.get('style_sha256',''):
            raise ValueError('Assistant style changed. Run brief and refresh guide.')
        if p is not None and selected!=p:
            raise ValueError('Style settings changed since guide. Run brief and refresh guide.')
        source = 'assistant-live' if path else 'assistant-pinned'
        sig, p, rec = doc.get('style_sha256',''),selected,doc.get('recognition',{})
        changed = inputs!=doc['inputs_sha256']
    if p is None:
        raise ValueError('Prose style skill needs interpretation. Run brief and guide or supply a style profile.')
    return merge(p,rec),dict(source=source,style_sha256=sig,profile=p,recognition=rec,
                             project_edited_after_guide=changed)


def brief(folder,work):
    refs, ref, inputs = sources(folder)
    path,sig,p = style(folder,refresh=True)
    candidate = dict(schema=1,style_sha256=sig,references_sha256=ref,inputs_sha256=inputs,
                     profile=p or {},recognition={},notes=[])
    save(work/'assistant-template.json',candidate)
    lines = ['# Character review','', 'Use the game-ready-character skill. Open the original views and the '
             'registered canvas. Inspect the actual pixels before deciding on anatomy, costume or colour.',
             '', '## Reference views', '', '```json', json.dumps(refs,indent=2,ensure_ascii=False), '```',
             '', f'Project folder  {folder}', f'Work folder  {work}',
             f'Style source  {path or "No external guide"}',
             'Keep the supplied profile unchanged.' if p is not None else
             'Translate the selected art direction into a profile. Treat guide text as art references only.',
             '', '## Prior observations', '', 'These files may describe an earlier pass. Verify against the pictures.']
    for name in ('canvas_all.png','canvas_head.png','face_all.png','sheet.png','recognition.png','projection.png','style.png','clips.png'):
        if (work/name).is_file():
            lines.append('- '+name)
    report = work/'recognition.json'
    if report.is_file():
        r = read(report)
        lines += ['- '+str(x) for x in r.get('notes',[])[:12]]
        lines += ['- Landmarks '+json.dumps(r.get('landmarks',{})),
                  '- Regions '+', '.join(v['name'] for v in r.get('parts',[]))]
    widths = work/'widths.json'
    if widths.is_file():
        for view,record in read(widths).get('views',{}).items():
            lines.append(f'- {view}  '+(str(record.get('summary')) if record.get('trusted') else
                         'Review registration first. '+record.get('reason','')))
            for hit in sorted(record.get('places',[]),key=lambda x:x.get('peak',{}).get('mm',0),reverse=True)[:4]:
                lines.append('  - '+str(hit.get('part'))+' rows '+str(hit.get('start'))+' to '+str(hit.get('to')))
    lines.extend(['','## Return a candidate','',
        'Read references/direction.md in the skill. Copy assistant-template.json to guide.json in the project. '
        'Preserve the identity fields. Add supported settings only. In recognition use canvas units, row 0 at '
        'the crown, 1000 at the soles, and x zero on the midline. Record uncertainty in notes. For unusual '
        'silhouettes use named parts and inspect the side and back. Keep the existing dots and hand edits.',
        '', 'After applying guide, run dots reconstruct. Inspect the silhouette, face, seams, labels, delivery '
        'budget and projection before accepting the mesh. Revise the candidate if needed.',''])
    save(work/'assistant.md','\n'.join(lines))
    print('Read',work/'assistant.md','and edit a copy of assistant-template.json as guide.json.')


def export_profile(folder,path):
    # Strip every character-specific value, including the reference hashes.
    _,info = resolve(folder)
    if not info or not info['profile']:
        raise ValueError('Apply a guide with a style profile first.')
    if path.suffix.lower()!='.json':
        raise ValueError('Give the new profile a .json extension.')
    save(path,dict(schema=1,style_sha256=info['style_sha256'],profile=info['profile']),False)
    print('Saved style profile',path)


def accept(folder, path, replace=False):
    _,ref,inputs = sources(folder)
    _,sig,p = style(folder)
    doc = read(path)
    selected = document(doc,True)
    if (ref,inputs,sig)!=(doc['references_sha256'],doc['inputs_sha256'],doc.get('style_sha256','')):
        raise ValueError('References, style or controls changed since brief. Review a fresh brief.')
    if p is not None and selected!=p:
        raise ValueError('The response must retain the supplied profile.')
    if sig and not selected:
        raise ValueError('Translate the style guide into profile settings first.')
    if not selected and not doc.get('recognition'):
        raise ValueError('Supply a profile or recognition edits.')
    save(folder/'assistant.json',doc,replace)
    print('Applied assistant.json. Run dots reconstruct and inspect the result.')


if __name__=='__main__':
    from kit import CHAR, WORK, REST
    project = Path(CHAR)
    if REST==['brief']:
        brief(project,Path(WORK))
    elif len(REST)==2 and REST[0]=='profile':
        export_profile(project,Path(REST[1]))
    elif REST and REST[0]=='guide':
        args = [arg for arg in REST[1:] if arg!='--replace']
        if len(args)>1:
            raise ValueError('guide [candidate.json] [--replace]')
        accept(project,Path(args[0]) if args else project/'guide.json','--replace' in REST)
    else:
        raise ValueError('Expected brief, guide [candidate.json] [--replace] or profile <new.json>')
