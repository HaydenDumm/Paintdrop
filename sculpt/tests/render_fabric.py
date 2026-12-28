"""Render the fabric close up in Blender Cycles with all packed maps active.
blender -b --factory-startup --python tests/render_fabric.py -- project x y z width angle
All positions and widths in metres, angle in degrees, 0 is front.
"""
import bpy
from pathlib import Path
import math
import sys
from mathutils import Vector

args = sys.argv[sys.argv.index('--')+1:]
folder = Path(args[0]).resolve()/'work'
bpy.ops.wm.open_mainfile(filepath=str(folder/'reconstruction.blend'))
x,y,z,width,angle = map(float,args[1:6])
target = Vector((x,y,z))
sc = bpy.context.scene
sc.render.engine='CYCLES'
sc.cycles.device='CPU'
sc.cycles.samples=5
sc.cycles.max_bounces=2
sc.cycles.use_denoising=True
sc.world = bpy.data.worlds.new('Neutral fill')
sc.world.color=(.35,.38,.43)
for i,(off,power) in enumerate([((-.65,-.42,.66),17),((.46,-.48,.28),8),((.4,.5,.74),21)]):
    lamp = bpy.data.lights.new(str(i),'AREA')
    lamp.energy = power
    lamp.shape = 'DISK'
    lamp.size = .45
    obj = bpy.data.objects.new(str(i),lamp)
    sc.collection.objects.link(obj)
    obj.location = target+Vector(off)
    obj.rotation_euler=(-Vector(off)).to_track_quat('-Z','Y').to_euler()
cam = bpy.data.objects.new('Detail',bpy.data.cameras.new('Detail'))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.type='ORTHO'
cam.data.ortho_scale = width
a = math.radians(angle)
cam.location = target+Vector((2*math.sin(a),-2*math.cos(a),.24))
cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
sc.render.resolution_x,sc.render.resolution_y=1000,640
sc.render.resolution_percentage=100
sc.render.filepath=str(folder/'material.png')
bpy.ops.render.render(write_still=True)
