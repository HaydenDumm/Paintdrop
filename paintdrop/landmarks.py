"""Convert a local MediaPipe Face Landmarker result to a Paintdrop front trace.

No detector or network service runs here. Image coordinates are unmirrored,
screen left to right. Mesh landmarks are not automatically inferred from them.
"""
import math
import json
from pathlib import Path


def read(path):
    source=Path(path).resolve()
    if source.suffix.lower()!='.json' or not source.is_file() or source.stat().st_size>4000000:
        raise ValueError('Supply a local JSON result under 4 MB')
    result=json.loads(source.read_text(encoding='utf-8-sig'))
    if not isinstance(result,dict):
        raise ValueError('Expected a Face Landmarker object')
    return result


def front(result,width,height,face_index=0):
    if not 1<=width<=100000 or not 1<=height<=100000:
        raise ValueError('Supply source image width and height')
    people=result.get('faceLandmarks',result.get('face_landmarks'))
    if not people or not 0<=face_index<len(people):
        raise ValueError('Select one detected face')
    points=people[face_index]
    if len(points)<468:
        raise ValueError('Expected a Face Landmarker result')
    def pixel(index):
        p=points[index]
        u,v=(p['x'],p['y']) if isinstance(p,dict) else p[:2]
        if not 0<=u<=1 or not 0<=v<=1:
            raise ValueError('Face is cropped or not in normalized image coordinates')
        return [float(u)*width,float(v)*height]
    def poly(*ids):
        return [pixel(i) for i in ids]
    # Side labels here are sheet-space, matching face.trace and faceproof.
    curves={
        'upper.L':poly(133,173,157,158,159,160,161,246,33),
        'lower.L':poly(133,155,154,153,145,144,163,7,33),
        'upper.R':poly(362,398,384,385,386,387,388,466,263),
        'lower.R':poly(362,382,381,380,374,373,390,249,263),
        'brow.L':poly(107,66,105,63,70),'brow.R':poly(336,296,334,293,300),
        'jaw.L':poly(148,176,149,150,136,172,58,132),
        'jaw.R':poly(377,400,378,379,365,397,288,361),
        'mouth':poly(61,78,13,308,291),'tip':poly(1),
        'bridge':poly(168,6,197,195,5,4),'nose':poly(98,2,327)}
    if len(points)>=478:
        curves.update({'iris.L':poly(469,470,471,472),'iris.R':poly(474,475,476,477)})
    left,right=poly(33,263)
    if right[0]<=left[0] or pixel(152)[1]<=pixel(10)[1]:
        raise ValueError('Use a frontal upright image')
    return dict(chin=pixel(152),line=pixel(10),level=[left,right],
                box=[0,0,width,height],points=curves)


def scores(result,index=0):
    people=result.get('faceBlendshapes',result.get('face_blendshapes',[]))
    if not 0<=index<len(people):
        raise ValueError('Enable face blendshapes in your landmarker')
    entries=people[index]
    if isinstance(entries,dict):
        entries=entries['categories']
    out={}
    for entry in entries:
        label=entry.get('categoryName',entry.get('category_name'))
        value=float(entry['score'])
        if not label or not math.isfinite(value):
            raise ValueError('Unknown expression score')
        out[label]=max(0.,min(1.,value))
    return out
