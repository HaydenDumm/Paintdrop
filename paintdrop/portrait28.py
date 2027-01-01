"""Per-head observations. No universal beauty ratios and no geometry writes."""
import numpy as np
from . import core26, lids26, marks26


def describe(obj, before, after, design):
    eyes = design.get('eyes')
    if not eyes or len(eyes)!=2:
        raise ValueError('List the two eyeball meshes in eyes for facial measurements')
    stage=core26.Stage()
    if after is not None:
        ids=np.flatnonzero((after!=before).any(1))
        stage.edit(obj,ids,after[ids]-before[ids])
    result={}
    try:
        face=marks26.Face(stage,obj,eyes)
        # Use actual skin vertices as anchors. A pupil marker is on the eye, not the head.
        result['anchors']={name:after_or_before[face.near(p)].round(7).tolist()
                           for after_or_before in [before if after is None else after]
                           for name,p in face.marks.items() if not name.startswith('pupil')}
    except (ValueError,IndexError,RuntimeError,np.linalg.LinAlgError) as err:
        result['landmarks_unavailable']=str(err)[:180]
    try:
        result['eyes']=lids26.eyes_check(dict(head=obj.name,eyes=eyes),stage)
    except (ValueError,IndexError,RuntimeError,np.linalg.LinAlgError) as err:
        result['eyes_unavailable']=str(err)[:180]
    return result
