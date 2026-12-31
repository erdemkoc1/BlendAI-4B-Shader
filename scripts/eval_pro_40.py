"""eval_pro_40.py — Comprehensive 40-Test Benchmark for BlendAI-4B-Shader-Pro (`v21`).

Suites:
  - Suite A (24 tests): Held-out Procedural PBR Shader Balls (EN=18, TR=6, Cycles AgX 256px)
  - Suite B (8 tests) : Real Non-Sphere 3D Models & Imported GLBs (Cycles AgX 512px)
      * Verifies multi-mesh selection (RobotExpressive.glb shades >= 12/15 meshes!)
      * Verifies UV-safe Brick on fluted column (no vertical stretch!)
      * Verifies zero deleted scene objects!
  - Suite C (8 tests) : Realistic LookDev Companion Skills
      * 4 In-Place Existing Material Edits (modifies existing nodes without wiping!)
      * 4 Studio Lighting & World Atmosphere Presets (3-point, rim, golden hour, TR studio)

All tests execute headlessly in live Blender 5.3.1!
"""
import concurrent.futures
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback

B_BIN = "/content/blender-5.3.1-linux-x64/blender"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_shader_24 import (  # noqa: E402
    SHADER_PROMPTS,
    detect_loop,
    extract_code,
    _inspect_shader_ball,
    _setup_studio_scene,
)

PRO_SYS = (
    "You are BlendAI-Shader-Pro, a Blender 5.3 Procedural PBR Shader & LookDev specialist. "
    "Output ONLY one clean, multi-line, executable ```python code block with NO extra text. "
    "CRITICAL Blender 5.3 rules: "
    "(1) For ShaderNodeMix with data_type='RGBA', ALWAYS use numeric indices: "
    "inputs[0] (Factor), inputs[6] (Color A), inputs[7] (Color B), outputs[2] (Color Result). "
    "(2) For ShaderNodeMix with data_type='FLOAT', use inputs[0], inputs[2], inputs[3], outputs[0]. "
    "(3) Use 'ShaderNodeMapRange' (NOT ShaderNodeTexMapRange), wave.wave_type='BANDS' with "
    "wave.bands_direction='DIAGONAL', 'Sheen Tint' (NOT 'Sheen Color'), and NEVER link 'Vector' "
    "into AmbientOcclusion or LayerWeight. "
    "(4) When creating/assigning a NEW material, apply it to ALL selected mesh objects "
    "(`targets = [o for o in bpy.context.selected_objects if o.type == 'MESH']`, falling back to "
    "`bpy.context.active_object` or a UV sphere if none exist). NEVER delete existing scene objects. "
    "(5) For 2D pattern nodes (`ShaderNodeTexBrick`, `ShaderNodeTexChecker`), use `tc.outputs['UV']` "
    "(for 3D organic patterns use `tc.outputs['Object']`). "
    "(6) When asked to MODIFY an existing material, edit its existing `Principled BSDF` / node tree "
    "in place without wiping existing texture nodes. Use 4-tuple RGBA colors and NO semicolons."
)

REAL_MESH_CASES = [
    ("m01_suzanne_marble",  "Suzanne (Subsurf) + Carrara Marble",     "Create a procedural Blender 5.3 shader for polished white Carrara marble with dark grey veins and assign it to all selected mesh objects."),
    ("m02_suzanne_patina",  "Suzanne (Subsurf) + Oxidized Copper",    "Create a procedural Blender 5.3 shader for oxidized copper metal with turquoise verdigris patina in crevices and apply to all selected mesh objects."),
    ("m03_fox_glb_leather", "Fox.glb + Worn Leather",                 "Create a procedural Blender 5.3 shader for worn brown distressed leather with fine pebbled bump and apply to all selected mesh objects."),
    ("m04_robot_glb_scifi", "RobotExpressive.glb (15 parts) + SciFi", "Create a procedural Blender 5.3 shader for sci-fi dark titanium hex-panel armor with thin cyan glowing seams and apply it to ALL selected mesh objects."),
    ("m05_bevel_prop_rust", "Beveled Crate + Rusted Green Steel",     "Create a procedural Blender 5.3 shader for rusted green painted industrial steel with chipped edges and apply to all selected mesh objects."),
    ("m06_pillar_brick",    "Fluted Column (UV) + Terracotta Brick",  "Create a procedural Blender 5.3 shader for a terracotta red brick wall with rough light mortar using UV coordinates and apply to all selected mesh objects."),
    ("m07_boulder_lava",    "Displaced Boulder + Basalt Lava Rock",   "Create a procedural Blender 5.3 shader for cracked basalt lava rock with glowing orange magma seams and apply to all selected mesh objects."),
    ("m08_vase_oak",        "Lathe Vase + Weathered Oak Wood",        "Create a procedural Blender 5.3 shader for aged weathered oak wood grain with directional bump and apply to all selected mesh objects."),
]

LOOKDEV_CASES = [
    {
        "id": "l01_make_rougher_metallic",
        "kind": "edit",
        "prompt": "Modify the existing material on the active mesh in place: set Metallic to 0.92 and Roughness to 0.65 without deleting its existing Noise Texture node.",
        "setup": "import bpy\nbpy.ops.mesh.primitive_cube_add()\no=bpy.context.active_object\nm=bpy.data.materials.new('ExistMat'); m.use_nodes=True\nnt=m.node_tree; b=nt.nodes['Principled BSDF']\nn=nt.nodes.new('ShaderNodeTexNoise'); nt.links.new(n.outputs['Color'], b.inputs['Base Color'])\no.data.materials.append(m); o.select_set(True)\n",
        "assert": "m=bpy.context.active_object.data.materials[0]\nnt=m.node_tree; b=nt.nodes['Principled BSDF']\nassert any(x.type=='TEX_NOISE' for x in nt.nodes), 'existing noise deleted'\nassert abs(b.inputs['Metallic'].default_value-0.92)<0.05\nassert abs(b.inputs['Roughness'].default_value-0.65)<0.05\n",
    },
    {
        "id": "l02_add_wet_clearcoat",
        "kind": "edit",
        "prompt": "Update the existing material on the active mesh in place to look wet and glossy by setting Coat Weight to 0.9 and Coat Roughness to 0.05 while keeping its Base Color link intact.",
        "setup": "import bpy\nbpy.ops.mesh.primitive_uv_sphere_add()\no=bpy.context.active_object\nm=bpy.data.materials.new('WetTarget'); m.use_nodes=True\nnt=m.node_tree; b=nt.nodes['Principled BSDF']\nn=nt.nodes.new('ShaderNodeTexNoise'); nt.links.new(n.outputs['Color'], b.inputs['Base Color'])\no.data.materials.append(m); o.select_set(True)\n",
        "assert": "m=bpy.context.active_object.data.materials[0]\nb=m.node_tree.nodes['Principled BSDF']\nassert b.inputs['Base Color'].is_linked, 'Base Color link wiped'\nassert b.inputs['Coat Weight'].default_value>=0.7\nassert b.inputs['Coat Roughness'].default_value<=0.12\n",
    },
    {
        "id": "l03_tr_mat_koyu",
        "kind": "edit",
        "prompt": "Seçili aktif objenin mevcut materyalini silmeden daha mat (Roughness=0.85) hale getir ve mevcut prosedürel düğümlerini koru.",
        "setup": "import bpy\nbpy.ops.mesh.primitive_cube_add()\no=bpy.context.active_object\nm=bpy.data.materials.new('MevcutMat'); m.use_nodes=True\nnt=m.node_tree; b=nt.nodes['Principled BSDF']\nn=nt.nodes.new('ShaderNodeTexVoronoi'); nt.links.new(n.outputs['Color'], b.inputs['Base Color'])\no.data.materials.append(m); o.select_set(True)\n",
        "assert": "m=bpy.context.active_object.data.materials[0]\nnt=m.node_tree; b=nt.nodes['Principled BSDF']\nassert any(x.type=='TEX_VORONOI' for x in nt.nodes), 'voronoi deleted'\nassert b.inputs['Roughness'].default_value>=0.75\n",
    },
    {
        "id": "l04_add_bump_existing",
        "kind": "edit",
        "prompt": "Add fine procedural micro-bump (ShaderNodeTexNoise feeding ShaderNodeBump into Normal) to the existing material on the active mesh without replacing the material.",
        "setup": "import bpy\nbpy.ops.mesh.primitive_cylinder_add()\no=bpy.context.active_object\nm=bpy.data.materials.new('KeepMe'); m.use_nodes=True\nm.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(0.2,0.5,0.7,1.0)\no.data.materials.append(m); o.select_set(True)\n",
        "assert": "m=bpy.context.active_object.data.materials[0]\nassert m.name=='KeepMe', 'replaced material'\nnt=m.node_tree; b=nt.nodes['Principled BSDF']\nassert b.inputs['Normal'].is_linked\nassert any(x.type=='BUMP' for x in nt.nodes) and any(x.type=='TEX_NOISE' for x in nt.nodes)\n",
    },
    {
        "id": "l05_studio_3point",
        "kind": "light",
        "prompt": "Set up a Blender 5.3 LookDev 3-point softbox studio lighting rig (Key, Fill, Rim Area lights) with a dark neutral World background (Strength <= 1.0) without deleting existing mesh objects.",
        "setup": "import bpy\nbpy.ops.mesh.primitive_monkey_add()\n",
        "assert": "assert any(o.type=='MESH' for o in bpy.data.objects), 'deleted mesh'\nlights=[o for o in bpy.data.objects if o.type=='LIGHT' and o.data.type=='AREA']\nassert len(lights)>=3, f'area lights={len(lights)}'\nw=bpy.context.scene.world\nassert w and w.use_nodes\nbg=next((n for n in w.node_tree.nodes if n.type=='BACKGROUND'), None)\nassert bg and bg.inputs['Strength'].default_value<=1.2\n",
    },
    {
        "id": "l06_dramatic_rim",
        "kind": "light",
        "prompt": "Create a dramatic high-contrast rim-light LookDev setup in Blender 5.3 with a strong back Rim light and a dark moody World background without removing existing meshes.",
        "setup": "import bpy\nbpy.ops.mesh.primitive_monkey_add()\n",
        "assert": "assert any(o.type=='MESH' for o in bpy.data.objects), 'deleted mesh'\nlights=[o for o in bpy.data.objects if o.type=='LIGHT']\nassert len(lights)>=2, f'lights={len(lights)}'\nassert any(l.location.y>0.5 or l.data.energy>=150 for l in lights)\n",
    },
    {
        "id": "l07_golden_hour_sky",
        "kind": "light",
        "prompt": "Set up a warm golden-hour LookDev lighting rig in Blender 5.3 with a low warm Sun light and a World Background node tree using Sky Texture without deleting existing meshes.",
        "setup": "import bpy\nbpy.ops.mesh.primitive_cube_add()\n",
        "assert": "assert any(o.type=='MESH' for o in bpy.data.objects), 'deleted mesh'\nsuns=[o for o in bpy.data.objects if o.type=='LIGHT' and o.data.type=='SUN']\nassert len(suns)>=1, 'no sun light'\nw=bpy.context.scene.world\nassert w and w.use_nodes\nassert any(n.type=='TEX_SKY' for n in w.node_tree.nodes), 'no sky texture'\n",
    },
    {
        "id": "l08_tr_studyo_isik",
        "kind": "light",
        "prompt": "Mevcut objeleri silmeden Blender 5.3 için 3 noktalı stüdyo Area ışık düzeneği (Key, Fill, Rim) ve koyu nötr dünya arka planı kur.",
        "setup": "import bpy\nbpy.ops.mesh.primitive_uv_sphere_add()\n",
        "assert": "assert any(o.type=='MESH' for o in bpy.data.objects), 'deleted mesh'\nlights=[o for o in bpy.data.objects if o.type=='LIGHT' and o.data.type=='AREA']\nassert len(lights)>=3, f'area lights={len(lights)}'\n",
    },
]


def _build_real_mesh(cid):
    import bpy
    import bmesh
    import random
    from mathutils import Vector

    def norm(objs, target_size=2.0):
        bpy.context.view_layer.update()
        pts = [o.matrix_world @ Vector(c) for o in objs if o.type == "MESH" for c in o.bound_box]
        mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
        mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
        sc = target_size / max((mx - mn).x, (mx - mn).y, (mx - mn).z, 1e-4)
        roots = [o for o in objs if o.parent is None]
        for r in roots:
            r.scale = (r.scale.x * sc, r.scale.y * sc, r.scale.z * sc)
        bpy.context.view_layer.update()
        pts2 = [o.matrix_world @ Vector(c) for o in objs if o.type == "MESH" for c in o.bound_box]
        mn2 = Vector((min(p.x for p in pts2), min(p.y for p in pts2), min(p.z for p in pts2)))
        mx2 = Vector((max(p.x for p in pts2), max(p.y for p in pts2), max(p.z for p in pts2)))
        shift = Vector((-(mn2.x + mx2.x) * 0.5, -(mn2.y + mx2.y) * 0.5, -mn2.z))
        for r in roots:
            r.location += shift
        bpy.context.view_layer.update()

    if cid in ("m01_suzanne_marble", "m02_suzanne_patina"):
        bpy.ops.mesh.primitive_monkey_add(size=1.8, location=(0, 0, 1.0))
        o = bpy.context.active_object
        o.rotation_euler = (0.0, 0.0, math.radians(-18.0))
        mod = o.modifiers.new("Subsurf", "SUBSURF")
        mod.levels = 2
        mod.render_levels = 2
        bpy.ops.object.shade_smooth()
        norm([o], 2.0)
        return [o], o

    if cid == "m03_fox_glb_leather":
        bpy.ops.import_scene.gltf(filepath="/content/opd_v2/Fox.glb")
        meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        norm(list(bpy.context.scene.objects), 2.2)
        return meshes, meshes[0]

    if cid == "m04_robot_glb_scifi":
        bpy.ops.import_scene.gltf(filepath="/content/opd_v2/RobotExpressive.glb")
        meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        norm(list(bpy.context.scene.objects), 2.2)
        meshes.sort(key=lambda x: len(x.data.polygons), reverse=True)
        return meshes, meshes[0]

    if cid == "m05_bevel_prop_rust":
        bpy.ops.mesh.primitive_cube_add(size=1.4, location=(0, 0, 0.7))
        core = bpy.context.active_object
        bm = bmesh.new()
        bm.from_mesh(core.data)
        bmesh.ops.inset_individual(bm, faces=list(bm.faces), thickness=0.14, depth=-0.09)
        bm.to_mesh(core.data)
        bm.free()
        bev = core.modifiers.new("Bevel", "BEVEL")
        bev.width = 0.035
        bev.segments = 3
        bpy.ops.object.shade_smooth()
        norm([core], 1.8)
        return [core], core

    if cid == "m06_pillar_brick":
        bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=0.42, depth=2.0, location=(0, 0, 1.0))
        col = bpy.context.active_object
        bm = bmesh.new()
        bm.from_mesh(col.data)
        for v in bm.verts:
            if abs(v.co.z) < 0.88:
                ang = math.atan2(v.co.y, v.co.x)
                r = math.hypot(v.co.x, v.co.y)
                flute = 1.0 - 0.07 * max(0.0, math.cos(ang * 12.0))
                v.co.x = math.cos(ang) * r * flute
                v.co.y = math.sin(ang) * r * flute
        bm.to_mesh(col.data)
        bm.free()
        col.data.update()
        # Cylinder already has clean cylindrical UVs from primitive_cylinder_add!
        bpy.ops.object.shade_smooth()
        norm([col], 2.2)
        return [col], col

    if cid == "m07_boulder_lava":
        rng = random.Random(7)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1.0, location=(0, 0, 1.0))
        rock = bpy.context.active_object
        bm = bmesh.new()
        bm.from_mesh(rock.data)
        for v in bm.verts:
            n = 0.16 * math.sin(v.co.x * 3.1 + 0.5) * math.cos(v.co.y * 2.7) + 0.12 * math.sin(v.co.z * 4.3 + v.co.x * 2.2) + rng.uniform(-0.025, 0.025)
            v.co *= (1.0 + n)
        bm.to_mesh(rock.data)
        bm.free()
        rock.data.update()
        bpy.ops.object.shade_smooth()
        norm([rock], 2.0)
        return [rock], rock

    if cid == "m08_vase_oak":
        profile = [
            (0.0, 0.0), (0.34, 0.0), (0.48, 0.32), (0.56, 0.72),
            (0.46, 1.15), (0.28, 1.52), (0.36, 1.82), (0.40, 1.95),
            (0.32, 1.95), (0.26, 1.80), (0.20, 1.50), (0.0, 0.12),
        ]
        segs = 48
        bm = bmesh.new()
        rings = [[bm.verts.new((r * math.cos(2 * math.pi * s / segs), r * math.sin(2 * math.pi * s / segs), z)) for s in range(segs)] for r, z in profile]
        for i in range(len(rings) - 1):
            for s in range(segs):
                s2 = (s + 1) % segs
                bm.faces.new((rings[i][s], rings[i][s2], rings[i + 1][s2], rings[i + 1][s]))
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-4)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        me = bpy.data.meshes.new("LatheVase")
        bm.to_mesh(me)
        bm.free()
        vase = bpy.data.objects.new("LatheVase", me)
        bpy.context.collection.objects.link(vase)
        bpy.context.view_layer.objects.active = vase
        vase.select_set(True)
        bpy.ops.object.shade_smooth()
        norm([vase], 2.1)
        return [vase], vase
    raise ValueError(cid)


def _setup_studio_for_objs(mesh_objs):
    import bpy
    from mathutils import Vector

    sc = bpy.context.scene
    w = bpy.data.worlds.new("StudioWorld")
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.045, 0.05, 0.06, 1.0)
        bg.inputs["Strength"].default_value = 0.85
    pts = [o.matrix_world @ Vector(c) for o in mesh_objs if o.type == "MESH" for c in o.bound_box]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    center = (mn + mx) * 0.5
    size = max((mx - mn).length, 1.0)

    bpy.ops.mesh.primitive_plane_add(size=size * 12.0, location=(0, 0, mn.z))
    fl = bpy.context.active_object
    fm = bpy.data.materials.new("FloorMat")
    fm.use_nodes = True
    fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.08, 0.085, 0.095, 1.0)
    fm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.65
    fl.data.materials.append(fm)

    bpy.ops.object.empty_add(location=center)
    tgt = bpy.context.active_object

    def add_a(nm, off, en, sz, col):
        ld = bpy.data.lights.new(nm, "AREA")
        ld.energy = en * (size / 2.2) ** 2
        ld.size = sz * (size / 2.2)
        ld.color = col
        lo = bpy.data.objects.new(nm, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = center + Vector(off) * (size / 2.2)
        c = lo.constraints.new("TRACK_TO")
        c.target = tgt
        c.track_axis = "TRACK_NEGATIVE_Z"
        c.up_axis = "UP_Y"

    add_a("Key", (2.6, -2.6, 3.0), 260.0, 2.2, (1.0, 0.96, 0.90))
    add_a("Fill", (-3.0, -2.0, 1.5), 115.0, 2.8, (0.80, 0.90, 1.0))
    add_a("Rim", (0.2, 3.0, 2.4), 190.0, 1.8, (1.0, 0.98, 0.95))

    cd = bpy.data.cameras.new("Cam")
    cd.lens = 50.0
    co = bpy.data.objects.new("Cam", cd)
    bpy.context.collection.objects.link(co)
    co.location = center + Vector((size * 0.65, -size * 1.45, size * 0.45))
    cc = co.constraints.new("TRACK_TO")
    cc.target = tgt
    cc.track_axis = "TRACK_NEGATIVE_Z"
    cc.up_axis = "UP_Y"
    sc.camera = co


def _blender_sub_all(inp_json, out_json, balls_dir, real_dir):
    import bpy

    payload = json.load(open(inp_json, "r", encoding="utf-8"))
    os.makedirs(balls_dir, exist_ok=True)
    os.makedirs(real_dir, exist_ok=True)
    out = {"suite_a": [], "suite_b": [], "suite_c": []}

    # Suite A: 24 Shader Balls
    for it in payload["suite_a"]:
        ball = _setup_studio_scene()
        ok = False
        err = ""
        meta = {}
        png = ""
        try:
            exec(compile(it["code"], f"<{it['id']}>", "exec"), {}, {})
            tgt = bpy.context.view_layer.objects.active
            if tgt is None or tgt.type != "MESH" or not tgt.data.materials:
                tgt = ball
            ok, err, meta = _inspect_shader_ball(tgt)
            if ok:
                sc = bpy.context.scene
                sc.render.engine = "CYCLES"
                sc.cycles.device = "CPU"
                sc.cycles.samples = 16
                sc.cycles.use_denoising = True
                sc.render.resolution_x = 256
                sc.render.resolution_y = 256
                sc.view_settings.view_transform = "AgX"
                png = os.path.join(balls_dir, f"{it['id']}.png")
                sc.render.filepath = png
                sc.render.image_settings.file_format = "PNG"
                bpy.ops.render.render(write_still=True)
        except Exception:
            err = traceback.format_exc()[-500:]
        out["suite_a"].append({"id": it["id"], "lang": it["lang"], "ok": ok, "err": err, "meta": meta, "png": png})

    # Suite B: 8 Real Non-Sphere Models
    for it in payload["suite_b"]:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        ok = False
        err = ""
        meta = {}
        png = ""
        try:
            meshes, active = _build_real_mesh(it["id"])
            n_before = len(bpy.data.objects)
            orig_mats = {o.name: (o.data.materials[0].name if o.data.materials and o.data.materials[0] else None) for o in meshes}
            bpy.ops.object.select_all(action="DESELECT")
            for m in meshes:
                m.select_set(True)
            bpy.context.view_layer.objects.active = active
            exec(compile(it["code"], f"<{it['id']}>", "exec"), {}, {})
            n_after = len(bpy.data.objects)
            shaded = [o.name for o in meshes if o.data.materials and o.data.materials[0] and o.data.materials[0].name != orig_mats[o.name]]
            mat = active.data.materials[0] if active.data.materials and active.data.materials[0] else None
            used_uv = False
            if mat and mat.use_nodes:
                for n in mat.node_tree.nodes:
                    if n.type == "TEX_COORD" and n.outputs["UV"].is_linked:
                        used_uv = True
            meta = {
                "total_meshes": len(meshes),
                "shaded_meshes": len(shaded),
                "deleted_objs": max(0, n_before - n_after),
                "nodes": len(mat.node_tree.nodes) if mat and mat.use_nodes else 0,
                "used_uv": used_uv,
            }
            need_min = 12 if it["id"] == "m04_robot_glb_scifi" else 1
            if meta["deleted_objs"] == 0 and meta["shaded_meshes"] >= need_min:
                ok = True
                _setup_studio_for_objs(meshes)
                sc = bpy.context.scene
                sc.render.engine = "CYCLES"
                sc.cycles.device = "CPU"
                sc.cycles.samples = 24
                sc.cycles.use_denoising = True
                sc.render.resolution_x = 512
                sc.render.resolution_y = 512
                sc.view_settings.view_transform = "AgX"
                png = os.path.join(real_dir, f"{it['id']}.png")
                sc.render.filepath = png
                sc.render.image_settings.file_format = "PNG"
                bpy.ops.render.render(write_still=True)
            else:
                err = f"failed multi-mesh/safety check: {meta}"
        except Exception:
            err = traceback.format_exc()[-500:]
        out["suite_b"].append({"id": it["id"], "label": it["label"], "ok": ok, "err": err, "meta": meta, "png": png})

    # Suite C: 8 LookDev (4 Edits + 4 Lighting)
    for it in payload["suite_c"]:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        ok = False
        err = ""
        try:
            ns = {}
            exec(compile(it["setup"], f"<{it['id']}:setup>", "exec"), ns, ns)
            exec(compile(it["code"], f"<{it['id']}:code>", "exec"), ns, ns)
            exec(compile(it["assert"], f"<{it['id']}:assert>", "exec"), ns, ns)
            ok = True
        except Exception:
            err = traceback.format_exc()[-500:]
        out["suite_c"].append({"id": it["id"], "kind": it["kind"], "ok": ok, "err": err})

    json.dump(out, open(out_json, "w", encoding="utf-8"), indent=2)


def _stitch_sheet_a(records, out_png, tag="v23"):
    import textwrap
    from PIL import Image, ImageDraw
    cols, rows, tw, th, hdr, pad, top = 6, 4, 272, 256, 86, 10, 48
    W, H = cols * (tw + pad) + pad, rows * (th + hdr + pad) + pad + top
    canvas = Image.new("RGB", (W, H), (20, 22, 26))
    d = ImageDraw.Draw(canvas)
    p = sum(1 for r in records if r["ok"])
    d.text((16, 14), f"BlendAI-4B-Shader-Pro {tag} — Suite A: 24 Shader Balls ({p}/24 PASS)", fill=(238, 240, 246))
    for i, r in enumerate(records[:24]):
        x0, y0 = pad + (i % cols) * (tw + pad), top + pad + (i // cols) * (th + hdr + pad)
        if r["ok"] and r.get("png") and os.path.exists(r["png"]):
            canvas.paste(Image.open(r["png"]).convert("RGB").resize((tw, th)), (x0, y0))
            col, txt = (90, 210, 125), f"PASS {r.get('meta',{}).get('nodes',0)}n"
        else:
            ft = Image.new("RGB", (tw, th), (65, 24, 24))
            ImageDraw.Draw(ft).text((10, 110), "FAIL: " + str(r.get("err", ""))[:60], fill=(255, 160, 160))
            canvas.paste(ft, (x0, y0))
            col, txt = (225, 85, 85), "FAIL"
        # Top-left badge
        d.rectangle([x0 + 6, y0 + 6, x0 + 160, y0 + 26], fill=(16, 18, 22))
        d.text((x0 + 10, y0 + 10), f"{r['id'][:16]} {txt}", fill=col)
        # Footer with exact prompt
        d.rectangle([x0, y0 + th, x0 + tw, y0 + th + hdr], fill=(30, 33, 40))
        plines = textwrap.wrap(str(r.get("prompt", "")), width=42)[:4]
        for li, pl in enumerate(plines):
            d.text((x0 + 6, y0 + th + 6 + li * 18), pl, fill=(215, 220, 230))
    canvas.save(out_png)


def _stitch_sheet_b(records, out_png, tag="v23"):
    import textwrap
    from PIL import Image, ImageDraw
    cols, rows, tw, th, hdr, pad, top = 4, 2, 512, 512, 100, 14, 68
    W, H = cols * (tw + pad) + pad, rows * (th + hdr + pad) + pad + top
    canvas = Image.new("RGB", (W, H), (18, 20, 24))
    d = ImageDraw.Draw(canvas)
    p = sum(1 for r in records if r["ok"])
    d.text((22, 16), f"BlendAI-4B-Shader-Pro {tag} — Suite B: Real 3D Meshes & GLBs ({p}/8 PASS)", fill=(242, 245, 250))
    d.text((22, 40), "Live-generated scripts (multi-mesh selected_objects + UV-aware 2D Brick), Cycles AgX 512px.", fill=(168, 176, 190))
    for i, r in enumerate(records[:8]):
        x0, y0 = pad + (i % cols) * (tw + pad), top + pad + (i // cols) * (th + hdr + pad)
        m = r.get("meta", {})
        if r["ok"] and r.get("png") and os.path.exists(r["png"]):
            canvas.paste(Image.open(r["png"]).convert("RGB").resize((tw, th)), (x0, y0))
            col = (115, 210, 145)
        else:
            ft = Image.new("RGB", (tw, th), (65, 24, 24))
            ImageDraw.Draw(ft).text((16, 220), "FAIL: " + str(r.get("err", ""))[:80], fill=(255, 160, 160))
            canvas.paste(ft, (x0, y0))
            col = (225, 95, 95)
        d.rectangle([x0 + 8, y0 + 8, x0 + 280, y0 + 32], fill=(16, 18, 22))
        d.text((x0 + 14, y0 + 14), f"shaded {m.get('shaded_meshes',0)}/{m.get('total_meshes',0)}  •  {m.get('nodes',0)}n  •  uv={m.get('used_uv',False)}", fill=col)
        d.rectangle([x0, y0 + th, x0 + tw, y0 + th + hdr], fill=(28, 31, 38))
        d.text((x0 + 12, y0 + th + 8), r["label"], fill=(240, 244, 250))
        plines = textwrap.wrap("Prompt: " + str(r.get("prompt", "")), width=78)[:3]
        for li, pl in enumerate(plines):
            d.text((x0 + 12, y0 + th + 30 + li * 20), pl, fill=(195, 204, 218))
    canvas.save(out_png)


def run_eval_40(model, processor, out_json, b_bin=B_BIN, sheet_a="/content/v21_balls_24_sheet.png", sheet_b="/content/v21_real_meshes_8_sheet.png", batch_size=6, tag="v23"):
    import numpy as np
    import torch
    from PIL import Image

    tok = getattr(processor, "tokenizer", processor)
    orig_pad = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model.eval()
    t0 = time.time()

    all_prompts = (
        [{"s": "a", "id": t["id"], "lang": t["lang"], "prompt": t["prompt"]} for t in SHADER_PROMPTS]
        + [{"s": "b", "id": c[0], "label": c[1], "prompt": c[2]} for c in REAL_MESH_CASES]
        + [{"s": "c", "id": t["id"], "kind": t["kind"], "prompt": t["prompt"], "setup": t["setup"], "assert": t["assert"]} for t in LOOKDEV_CASES]
    )

    rendered = []
    for it in all_prompts:
        msgs = [{"role": "system", "content": [{"type": "text", "text": PRO_SYS}]}, {"role": "user", "content": [{"type": "text", "text": it["prompt"]}]}]
        try:
            p = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:
            p = tok.apply_chat_template([{"role": "system", "content": PRO_SYS}, {"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
        rendered.append(p)

    outs = []
    with torch.inference_mode():
        for i in range(0, len(rendered), batch_size):
            enc = tok(rendered[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=1536).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(**enc, max_new_tokens=1536, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            for j in range(gen.shape[0]):
                outs.append(tok.decode(gen[j, in_len:], skip_special_tokens=True).strip())
            print(f"[EVAL40] generated {min(i+batch_size, len(rendered))}/{len(rendered)} ({time.time()-t0:.1f}s)", flush=True)
    tok.padding_side = orig_pad

    payload = {"suite_a": [], "suite_b": [], "suite_c": []}
    loops = 0
    for it, ans in zip(all_prompts, outs):
        if detect_loop(ans):
            loops += 1
        rec = dict(it)
        rec["code"] = extract_code(ans)
        rec["loop"] = detect_loop(ans)
        if it["s"] == "a":
            payload["suite_a"].append(rec)
        elif it["s"] == "b":
            payload["suite_b"].append(rec)
        else:
            payload["suite_c"].append(rec)

    inp_j = "/tmp/eval40_in.json"
    out_j = "/tmp/eval40_out.json"
    json.dump(payload, open(inp_j, "w", encoding="utf-8"))
    subprocess.check_call([
        b_bin, "-b", "--factory-startup", "--python", __file__,
        "--", "--blender-sub", inp_j, out_j, "/content/v21_balls_renders", "/content/v21_real_renders",
    ])
    res = json.load(open(out_j, "r", encoding="utf-8"))

    # Pixel brightness/contrast checks in outer Python (has PIL + numpy)
    for k in ("suite_a", "suite_b"):
        for r in res[k]:
            png = r.get("png", "")
            if r["ok"] and png and os.path.exists(png):
                arr = np.asarray(Image.open(png).convert("RGB"), dtype=np.float32)
                h, w, _ = arr.shape
                c = arr[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
                cm, cs = float(c.mean()), float(c.std())
                r["meta"]["c_mean"] = round(cm, 2)
                r["meta"]["c_std"] = round(cs, 2)
                if cm <= 14.0 or cs <= 9.0:
                    r["ok"] = False
                    r["err"] = f"blank/black render c_mean={cm:.1f} c_std={cs:.1f}"

    # Attach exact prompt strings so every rendered tile corner/footer displays what was asked
    pa_map = {x["id"]: x["prompt"] for x in payload["suite_a"]}
    pb_map = {x["id"]: x["prompt"] for x in payload["suite_b"]}
    for r in res["suite_a"]:
        r["prompt"] = pa_map.get(r["id"], "")
    for r in res["suite_b"]:
        r["prompt"] = pb_map.get(r["id"], "")

    _stitch_sheet_a(res["suite_a"], sheet_a, tag=tag)
    _stitch_sheet_b(res["suite_b"], sheet_b, tag=tag)

    sa = sum(1 for r in res["suite_a"] if r["ok"])
    sa_en = sum(1 for r in res["suite_a"] if r["ok"] and r["lang"] == "en")
    sa_tr = sum(1 for r in res["suite_a"] if r["ok"] and r["lang"] == "tr")
    sb = sum(1 for r in res["suite_b"] if r["ok"])
    sc = sum(1 for r in res["suite_c"] if r["ok"])
    stats = {
        "total_pass": sa + sb + sc,
        "total": 40,
        "suite_a": sa, "suite_a_en": sa_en, "suite_a_tr": sa_tr,
        "suite_b": sb, "suite_c": sc,
        "loops": loops,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    final = {"stats": stats, "results": res, "generated": payload}
    json.dump(final, open(out_json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"[EVAL40 DONE] total={stats['total_pass']}/40 | A={sa}/24 (EN={sa_en}/18 TR={sa_tr}/6) | B={sb}/8 | C={sc}/8 | loops={loops}", flush=True)
    return final


if __name__ == "__main__":
    if "--blender-sub" in sys.argv:
        i = sys.argv.index("--blender-sub")
        _blender_sub_all(sys.argv[i + 1], sys.argv[i + 2], sys.argv[i + 3], sys.argv[i + 4])
    else:
        print(f"Loaded 40 tests: A={len(SHADER_PROMPTS)}, B={len(REAL_MESH_CASES)}, C={len(LOOKDEV_CASES)}")
