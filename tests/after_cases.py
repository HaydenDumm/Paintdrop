"""What follows a change: the signal, the chime and the automatic save. Use the test runner's private profile."""
from importlib import import_module
import os
from pathlib import Path
import time
import wave

import bpy
import numpy as np


def test_after(pkg):
    after = import_module(pkg+'.after')
    bridge = import_module(pkg+'.bridge')
    live = import_module(pkg+'.live')
    ui = import_module(pkg+'.sculpt').ui
    log = import_module(pkg+'.session').session.log
    prefs = bpy.context.preferences.addons[pkg].preferences
    assert prefs.chime and prefs.auto_save and ui.WATCH == after.watch
    home = bridge.INFO_FILE.parent
    folder = home/'after'
    folder.mkdir(parents=True)

    def fired(run):
        """Did the signal come?"""
        after._chime_due = 0.
        run()
        came = after._chime_due>0
        after._chime_due = 0.
        return came

    def script(code):
        return fired(lambda: bridge._run('run_python',dict(code=code,summary='test')))

    def tool(tool_,**data):
        return fired(lambda: bridge._run(tool_,data))

    def refused(tool_,**data):
        def run():
            try:
                bridge._run(tool_,data)
            except Exception:
                return
            raise AssertionError(tool_+' did not fail')
        return fired(run)

    # Never disturb an interactive undo step, even on an aborted script.
    from types import SimpleNamespace as Obj
    from unittest.mock import patch
    session_module = import_module(pkg+'.session')
    addon = import_module(pkg)
    session = session_module.Session()
    win = Obj(modal_operators=[])
    context = Obj(window_manager=Obj(windows=[Obj(modal_operators=[]), win]), mode='OBJECT')
    with patch.object(session_module, 'bpy', Obj(context=context)), patch.object(session_module, 'time') as timer:
        timer.monotonic.return_value = 1.
        assert not session.stroke_pending()
        for op in ('PAINT_OT_weight_paint', 'PAINT_OT_vertex_paint', 'SCULPT_OT_brush_stroke', 'WM_OT_radial_control'):
            win.modal_operators = [Obj(bl_idname=op)]
            with patch.object(addon, 'session', session), patch.object(session, 'pump') as pump:
                assert addon._pump() == .05
                pump.assert_not_called()
        win.modal_operators = []
        timer.monotonic.return_value = 1.1
        assert session.stroke_pending()
        timer.monotonic.return_value = 1.3
        assert not session.stroke_pending()
    with patch.object(bridge, 'bpy') as fake:
        for mode in ('PAINT_WEIGHT', 'PAINT_VERTEX', 'PAINT_TEXTURE', 'SCULPT'):
            fake.context.mode = mode
            bridge._push_undo('run_python')
        fake.ops.ed.undo_push.assert_not_called()
        fake.context.mode = 'OBJECT'
        bridge._push_undo('run_python')
        fake.ops.ed.undo_push.assert_called_once()
    with patch.object(bridge, '_push_undo') as push:
        assert not script('assert False')
        assert not script('print(bpy.context.mode)')
        assert not tool('scene_info')
        push.assert_not_called()
        assert script("bpy.context.scene.collection.objects.link(bpy.data.objects.new('Undo probe', None))")
        push.assert_called_once_with('run_python')
    print('PASS modal paint deferral, idle grace and change-only safe undo')
    measured(pkg)
    cube = bpy.data.objects.new('A cube',bpy.data.meshes.new('A cube'))
    cube.data.from_pydata([(0,0,0),(1,0,0),(1,1,0),(0,1,0)],[],[(0,1,2,3)])
    bpy.context.collection.objects.link(cube)
    bpy.data.images.new('A skin',8,8)
    pending = lambda: setattr(cube.location,'x',cube.location.x+1)

    # Reading, also when the user's own edit is still pending
    for name,data in [('scene_info',{}),('list_assets',{}),('paintdrop_context',{}),
                      ('paintdrop_context',{'compact':True}),('paintdrop',{'action':'inspect','object':cube.name}),
                      ('paintdrop',{'action':'audit','object':cube.name}),
                      ('batch',{'steps':[{'tool':'scene_info','input':{}}]})]:
        pending()
        assert not tool(name,**data),name
    print('PASS reading the scene raises no signal')
    for code in ('print(len(bpy.data.objects))',
                 'print(bpy.data.objects["A cube"].evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh())',
                 'm=bpy.data.meshes.new_from_object(bpy.data.objects["A cube"]); print(len(m.vertices)); bpy.data.meshes.remove(m)',
                 'bpy.data.objects["A cube"].select_set(True); print("selected")',
                 'import numpy as np; a=np.empty(256,"f"); bpy.data.images["A skin"].pixels.foreach_get(a); print(a.sum())',
                 's=bpy.context.scene; c=bpy.data.objects.new("c",bpy.data.cameras.new("c")); s.collection.objects.link(c); s.camera=c\n'
                 's.render.engine="CYCLES"; s.cycles.samples=1; s.render.resolution_x=s.render.resolution_y=16\n'
                 'bpy.ops.render.render(); bpy.data.cameras.remove(c.data)'):
        pending()
        assert not script(code),code
    print('PASS scripts that only print, measure, select or render raise no signal')
    pending()
    assert not refused('make_box',name='x',size=[1,1,1],material='ivory',on_top_of='nope')
    assert not refused('delete',objects=['nope'])
    assert not script('bpy.data.objects["A cube"].location.z = 4; bpy.context.view_layer.update(); nonsense')
    assert not tool('batch',steps=[{'tool':'delete','input':{'objects':['nope']}}])
    print('PASS failed calls raise no signal')
    assert tool('make_box',name='chime box',size=[1,1,1],material='ivory')
    assert tool('transform',objects=['chime box'],move=[1,0,0])
    assert tool('set_material',objects=['chime box'],material='purple')
    assert tool('rename',object='chime box',new_name='chime crate')
    assert tool('batch',steps=[{'tool':'duplicate','input':{'object':'chime crate','count':2,'mode':'linear','offset':[2,0,0]}}])
    assert tool('delete',objects=['chime crate'])
    for code in ('bpy.data.objects["A cube"].data.vertices[0].co.z += .1',
                 'bpy.data.objects["A cube"].hide_viewport = True','bpy.data.objects["A cube"].hide_viewport = False',
                 'bpy.data.materials["test_purple"].node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = .31',
                 'im=bpy.data.images["A skin"]; im.pixels.foreach_set([.5]*256); im.update()',
                 'im=bpy.data.images["A skin"]; im.pixels[0] = .7','bpy.data.images["A skin"].pack()'):
        assert script(code),code
    print('PASS tools and scripts that change the scene raise it (mesh, material, visibility and pixels)')

    bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=12)
    ball = bpy.context.object
    def finished():
        key = live.dispatch(dict(action='polish',object=ball.name))['job']
        for _ in range(600):
            if live.status(key)['state']!='running':
                return key
            time.sleep(.04)
    keys = []
    assert not fired(lambda: keys.append(finished()))
    data = dict(action='apply',job=keys[0])
    assert fired(lambda: bridge._run('paintdrop',data))
    assert not fired(lambda: bridge._run('paintdrop',data)) # (applied already)
    assert not fired(lambda: bridge._run('paintdrop',dict(data,action='status')))
    assert fired(lambda: bpy.ops.paintdrop.job(action='rollback',job=keys[0]))
    assert fired(lambda: live.dispatch(dict(action='preview',object=ball.name)))
    assert not fired(lambda: live.dispatch(dict(action='preview',object=ball.name)))
    live.close()
    print('PASS a job raises it when it is applied or rolled back, also from the panel, and not while it runs')

    # A run of changes: one chime, after the last
    rang = []
    real_play,after.play = after.play,lambda: rang.append(1)
    after.changed(); first = after._chime_due
    time.sleep(.05)
    after.changed()
    assert after._chime_due>first
    after._chime_due = time.monotonic()-1
    after.tick(); after.tick()
    assert not rang and not after._chime_due # (no window: silent)
    prefs.chime = False
    after.changed()
    assert not after._chime_due
    prefs.chime,after.play = True,real_play
    print('PASS a run of changes leaves one chime, silent in background mode')
    print('INFO aud on this computer, at volume 0: %s' % ('plays' if after.play(volume=0.) else 'no sound device'))

    saves = []
    count = lambda *a: saves.append(bpy.data.filepath)
    def settle():
        """The time has come; how many files were saved?"""
        saves.clear()
        if after._save_due:
            after._save_due = time.monotonic()-.01
        after.tick()
        return len(saves)
    said = lambda text: sum(text in line for _,line in log)

    after.changed()
    assert not after._save_due and not said('no file yet')
    after.in_background = True
    after.changed(); after.changed()
    assert not after._save_due and said('no file yet')==1 and not bpy.data.filepath
    print('PASS an unnamed scene is never saved, and the log says so once')

    file,other = folder/'hero.blend',folder/'other.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(other))
    bpy.ops.wm.save_as_mainfile(filepath=str(file),compress=True)
    bpy.app.handlers.save_post.append(count)
    original = file.read_bytes()
    assert settle()==0
    assert tool('make_box',name='first box',size=[1,1,1],material='ivory')
    due = after._save_due
    assert 0<due-time.monotonic()<=after.SAVE_WAIT
    after.tick()
    assert not saves
    time.sleep(.05)
    after.changed()
    assert after._save_due>due
    after._save_since -= 100
    after.changed()
    assert after._save_due<time.monotonic()
    assert settle()==1 and settle()==0
    def holds(path):
        look = folder/'look.blend' # (Blender does not read its own open file)
        look.write_bytes(path.read_bytes())
        with bpy.data.libraries.load(str(look)) as (there,_):
            return list(there.objects)
    assert 'first box' in holds(file)
    assert file.read_bytes()[:4]==original[:4] # (still compressed, as the user had it)
    kept = list((home/'backups').iterdir())
    assert len(kept)==1 and kept[0].read_bytes()==original,kept
    assert tool('make_box',name='second box',size=[1,1,1],material='ivory')
    assert settle()==1 and 'second box' in holds(file)
    assert list((home/'backups').iterdir())==kept and kept[0].read_bytes()==original
    print('PASS saved in place once a run of changes settles, the version from before kept once')

    tool('make_box',name='third box',size=[1,1,1],material='ivory')
    real_busy,after._occupied = after._occupied,lambda: 'a render'
    assert settle()==0 and after._save_due>time.monotonic()
    after._save_since -= 100
    assert settle()==0 and settle()==0 and said('waiting for a render to finish')==1
    after._occupied = real_busy
    assert not real_busy() and settle()==1 and 'third box' in holds(file)
    print('PASS a render or a running tool holds the save back, then it comes')

    after.changed()
    bpy.ops.wm.save_mainfile()
    assert settle()==0
    prefs.auto_save = False
    after.changed()
    assert not after._save_due
    prefs.auto_save = True
    print("PASS the user's own save, or the switch, leaves nothing to do")

    os.chmod(file,0o444)
    try:
        tool('make_box',name='fourth box',size=[1,1,1],material='ivory')
        assert settle()==0 and said('Auto-save failed')==1,list(log)[-3:]
        print('PASS a failed save shows in the log:',log[-1][1].splitlines()[0][:90])
    finally:
        os.chmod(file,0o666)

    before = file.read_bytes(),other.read_bytes()
    after.changed()
    bpy.ops.wm.open_mainfile(filepath=str(other))
    assert not after._save_due and settle()==0
    after.changed()
    after._save_file = str(file) # (even if the load went unnoticed)
    assert settle()==0
    assert not script('bpy.ops.wm.open_mainfile(filepath=%r)' % str(file))
    assert not after._save_due and (file.read_bytes(),other.read_bytes())==before
    print('PASS opening another file drops the save, and neither file is touched')

    after.changed()
    import addon_utils
    addon_utils.disable(pkg)
    assert not after._save_due and not after._chime_due and after._sound is None and ui.WATCH is None
    assert not any(handler in getattr(bpy.app.handlers,name) for name,handler in after.HANDLERS)
    print('PASS disabling the add-on removes its handlers, sound and pending save')


def measured(pkg):
    """The chime itself: short, quiet at both ends, warm."""
    path = Path(import_module(pkg).__file__).with_name('chime.wav')
    with wave.open(str(path)) as file:
        rate = file.getframerate()
        assert file.getsampwidth()==2 and file.getnchannels()==1
        a = np.frombuffer(file.readframes(file.getnframes()),'<i2')/32768
    power = np.abs(np.fft.rfft(a))**2
    hz = np.fft.rfftfreq(len(a),1/rate)
    share = lambda low,high: 100*power[(hz>=low)&(hz<high)].sum()/power.sum()
    envelope = np.array([np.abs(a[i:i+240]).max() for i in range(0,len(a),240)])
    top = envelope.argmax()*.005
    peak = np.abs(a).max()
    step = np.abs(np.diff(a)).max()
    print('INFO chime: %.2f s, peak %.1f dBFS, RMS %.1f dBFS, loudest at %.0f ms, first %.5f, last %.5f, largest step %.3f' % (
        len(a)/rate,20*np.log10(peak),10*np.log10((a*a).mean()),top*1000,a[0],a[-1],step))
    print('INFO chime energy: %.1f%% 400-800 Hz, %.1f%% 800-1200 Hz, %.2f%% above 2 kHz, %.4f%% above 5 kHz, mean offset %.5f' % (
        share(400,800),share(800,1200),share(2000,1e9),share(5000,1e9),a.mean()))
    assert .5<=len(a)/rate<=.9 and .3<peak<=.55
    assert np.abs(a[:8]).max()<.001 and np.abs(a[-480:]).max()<.001 and step<.1
    assert share(400,1200)>90 and share(5000,1e9)<.1 and top>=.01
    print('PASS the chime is short, warm and free of clicks')
