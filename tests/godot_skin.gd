# Optional isolated check. Run Godot 4 headless with --script /absolute/path/godot_skin.gd -- /absolute/path/production.glb
# Expects an automatic single mesh with a shinL bone and packed material maps.
# CPU measurement isolates the shin contribution. It is not a rendered pose.
extends SceneTree

func _init():
    run.call_deferred()

func run():
    var file = GLTFDocument.new()
    var state = GLTFState.new()
    var err=file.append_from_file(OS.get_cmdline_user_args()[0],state)
    if err!=OK:
        printerr('Failed import ',err)
        quit(1)
        return
    var scene=file.generate_scene(state)
    if not scene:
        quit(1)
        return
    root.add_child(scene)
    await process_frame
    var meshes=scene.find_children('*','MeshInstance3D',true,false)
    var skeletons=scene.find_children('*','Skeleton3D',true,false)
    var faces=0
    var base=0
    var maps=0
    var binds=0
    for node in meshes:
        if node.skin!=null and node.skin.get_bind_count()>0: binds+=1
        for i in range(node.mesh.get_surface_count()):
            var arrays=node.mesh.surface_get_arrays(i)
            if arrays[Mesh.ARRAY_INDEX]!=null: faces+=int(arrays[Mesh.ARRAY_INDEX].size()/3.0)
            var mat=node.mesh.surface_get_material(i)
            if mat is BaseMaterial3D:
                if mat.albedo_texture!=null: base+=1
                if mat.normal_texture!=null and mat.roughness_texture!=null: maps+=1
    var moved=0
    var peak=0.0
    var unbound=0
    var joints=0
    var invalid=0
    var bones=0
    if skeletons.size()==1:
        var skeleton=skeletons[0] as Skeleton3D
        bones=skeleton.get_bone_count()
        for idx in range(bones):
            if not skeleton.get_bone_global_rest(idx).is_finite():
                quit(1)
                return
        var knee=skeleton.find_bone("shinL")
        if knee>=0:
            var old=skeleton.get_bone_global_pose(knee)
            skeleton.set_bone_pose_rotation(knee, Quaternion(Vector3.RIGHT,0.65))
            await process_frame
            skeleton.force_update_all_bone_transforms()
            var pose=skeleton.get_bone_global_pose(knee)
            for node in meshes:
                if node.skin==null:continue
                var slots={}
                for bind in range(node.skin.get_bind_count()):
                    if node.skin.get_bind_bone(bind)==knee or node.skin.get_bind_name(bind)=="shinL":
                        slots[bind]=node.skin.get_bind_pose(bind)
                for idx in range(node.mesh.get_surface_count()):
                    var data=node.mesh.surface_get_arrays(idx)
                    var vertices=data[Mesh.ARRAY_VERTEX]
                    var bone_ids=data[Mesh.ARRAY_BONES]
                    var weights=data[Mesh.ARRAY_WEIGHTS]
                    var stride=int(weights.size()/float(vertices.size()))
                    for i in range(vertices.size()):
                        var total=0.0
                        var influences=0
                        var delta=Vector3.ZERO
                        for j in range(stride):
                            var w=weights[i*stride+j]
                            var id=bone_ids[i*stride+j]
                            if w<=0: continue
                            influences+=1
                            total+=w
                            if id in slots:
                                var local=slots[id]*vertices[i]
                                delta+=w*((pose*local)-(old*local))
                        if total<0.0001:unbound+=1
                        if abs(total-1.0)>0.001:invalid+=1
                        joints=max(joints,influences)
                        if delta.length()>0.0001:moved+=1
                        peak=max(peak,delta.length())
            if old.is_equal_approx(skeleton.get_bone_global_pose(knee)):
                printerr("unchanged ",knee)
                quit(1)
                return
        else:
            printerr("missing shin")
            quit(1)
            return
    print(JSON.stringify({'shin_weighted_vertices_moved':moved,'peak_shin_contribution_m':peak,'unweighted':unbound,'unnormalized':invalid,'max_active_influences':joints,'bones':bones,'meshes':meshes.size(),'skeletons':skeletons.size(),'triangles':faces,'base_color_slots':base,'normal_and_roughness_slots':maps,'skinned_meshes':binds,'godot':Engine.get_version_info().string}))
    scene.free()
    quit(0 if bones>=17 and meshes.size()==1 and skeletons.size()==1 and binds==1 and 1000<faces and faces<=150000 and base>0 and maps>0 and moved>50 and invalid==0 and joints<=4 else 1)
