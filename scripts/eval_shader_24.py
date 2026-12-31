"""eval_shader_24.py — Held-out 24-Material Blender 5.3.1 Procedural PBR Shader Benchmark & Contact Sheet.

Checks every generated shader script in live Blender 5.3.1:
  - Executes cleanly on a smooth studio Shader Ball
  - Active mesh has material with use_nodes == True
  - Node graph richness: nodes >= 6, links >= 5
  - At least 1 procedural texture/pattern node
  - Principled BSDF connected to Material Output Surface
  - Multi-channel PBR wiring (>=2 distinct BSDF inputs linked OR 1 linked + non-default PBR channels)
  - Optional Cycles AgX studio render + pixel std check (std > 6.0) + 6x4 contact sheet PNG
"""
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time

B_BIN = "/content/blender-5.3.1-linux-x64/blender"

SHADER_SYS = (
    "You are BlendAI-Shader, a Blender 5.3 Procedural PBR Material specialist. "
    "Output ONLY one clean, multi-line, executable ```python code block with NO extra text. "
    "Create a rich procedural Blender 5.3 material (`bpy.data.materials.new(...)`, `use_nodes=True`) "
    "combining multiple nodes (Texture Coordinate, Mapping, Noise/Voronoi/Wave/Brick/Checker/"
    "Ambient Occlusion/Layer Weight, ColorRamp/Map Range, ShaderNodeMix, Bump, and Principled BSDF). "
    "CRITICAL Blender 5.3 rules: "
    "(1) For ShaderNodeMix with data_type='RGBA', ALWAYS use numeric socket indices: "
    "inputs[0] (Factor), inputs[6] (Color A), inputs[7] (Color B), outputs[2] (Color Result). "
    "(2) For ShaderNodeMix with data_type='FLOAT', use inputs[0], inputs[2], inputs[3], outputs[0]. "
    "(3) Use 'ShaderNodeMapRange' (NOT ShaderNodeTexMapRange), wave.wave_type='BANDS' with "
    "wave.bands_direction='DIAGONAL', 'Sheen Tint' (NOT 'Sheen Color'), valid ShaderNodeTexBrick "
    "sockets ('Scale','Mortar Size','Mortar Smooth','Color1','Color2','Mortar'), and NEVER link "
    "'Vector' into AmbientOcclusion or LayerWeight. "
    "(4) Use 4-tuple RGBA colors, NEVER chain statements with semicolons, use Blender 5.3 Principled BSDF "
    "sockets ('Transmission Weight','Specular IOR Level','Coat Weight','Subsurface Weight',"
    "'Emission Color','Emission Strength'), and assign to `bpy.context.active_object` "
    "(creating a UV sphere if none exists)."
)

PROC_TYPES = {
    "TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_BRICK",
    "TEX_CHECKER", "TEX_GRADIENT", "TEX_MAGIC", "TEX_WHITE_NOISE",
    "AMBIENT_OCCLUSION", "LAYER_WEIGHT", "FRESNEL",
}

SHADER_PROMPTS = [
    {"id": "s01_rusted_green_steel", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for rusted green painted industrial steel with chipped edges and subtle metallic wear."},
    {"id": "s02_wet_asphalt", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for wet rainy asphalt with glossy puddles, rough gravel micro-bump, and dark damp color variation."},
    {"id": "s03_carrara_marble", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for polished white Carrara marble with wavy dark grey mineral veins and subtle clearcoat."},
    {"id": "s04_weathered_oak", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for aged weathered oak wood planks with directional grain bump and warm muted brown variation."},
    {"id": "s05_mossy_granite", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for a moss-covered dark granite boulder blending rough wet rock with patchy green moss."},
    {"id": "s06_terracotta_brick", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for a terracotta red brick wall with recessed rough light grey mortar and brick color jitter."},
    {"id": "s07_carbon_fiber", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for clearcoated diagonal woven carbon fiber with crisp glossy sheen and weave bump."},
    {"id": "s08_frosted_glass", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for frosted hammered privacy glass with rippled refractive distortion and soft roughness variation."},
    {"id": "s09_lava_basalt", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for cracked basalt lava rock with glowing orange magma seams running between dark rough plates."},
    {"id": "s10_iridescent_paint", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for iridescent purple-teal pearlescent car paint with thick glossy clearcoat and viewing-angle shift."},
    {"id": "s11_jade_stone", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for translucent green jade stone with cloudy internal veins and soft waxy subsurface glow."},
    {"id": "s12_worn_leather", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for worn brown distressed leather with fine pebbled cell bump and lighter rubbed highlights."},
    {"id": "s13_oxidized_copper", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for oxidized copper metal with turquoise verdigris patina gathering inside crevices."},
    {"id": "s14_cracked_clay", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for cracked dry desert clay mud with Voronoi fracture grooves and dusty matte roughness."},
    {"id": "s15_brushed_gold", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for brushed satin gold metal with fine horizontal anisotropic-like streak bump and warm sheen."},
    {"id": "s16_glacier_ice", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for blue glacier ice with internal fracture lines, frosted patches, and glassy transmission."},
    {"id": "s17_scifi_titanium", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for sci-fi dark titanium hex-panel armor with thin cyan glowing energy seams."},
    {"id": "s18_beeswax_candle", "lang": "en", "prompt": "Create a procedural Blender 5.3 shader for warm golden beeswax candle material with soft subsurface scattering and smooth waxy bump."},
    {"id": "s19_tr_pasli_kirmizi", "lang": "tr", "prompt": "Blender 5.3 için paslanmış ve kenarları soyulmuş eski kırmızı metal boyası prosedürel PBR materyali oluştur."},
    {"id": "s20_tr_islak_asfalt", "lang": "tr", "prompt": "Blender 5.3 için yağmurdan ıslanmış, yer yer parlak su birikintili pürüzlü asfalt materyali yap."},
    {"id": "s21_tr_altin_mermer", "lang": "tr", "prompt": "Blender 5.3 için ince altın damarlı parlak siyah mermer prosedürel materyali oluştur."},
    {"id": "s22_tr_yosunlu_tas", "lang": "tr", "prompt": "Blender 5.3 için yosun tutmuş ıslak gri taş duvar materyali oluştur; taş pürüzü ve yosun renk geçişi olsun."},
    {"id": "s23_tr_lav_kaya", "lang": "tr", "prompt": "Blender 5.3 için çatlaklarından turuncu lav parlayan koyu volkanik kaya materyali yap."},
    {"id": "s24_tr_fircali_celik", "lang": "tr", "prompt": "Blender 5.3 için ince fırçalanmış mat gümüş paslanmaz çelik prosedürel metal materyali oluştur."},
]


def extract_code(txt: str) -> str:
    s = txt or ""
    # Strip any Qwen3.5 <think>...</think> reasoning block (closed or unclosed)
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    if "</think>" in s:
        s = s.split("</think>", 1)[1]
    if "```python" in s:
        return s.split("```python", 1)[1].split("```", 1)[0].strip()
    if "```" in s:
        parts = s.split("```")
        if len(parts) >= 3:
            return parts[1].strip()
    return s.strip()


def detect_loop(text: str) -> bool:
    if not text:
        return False
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) >= 6:
        run = 1
        for i in range(1, len(lines)):
            if lines[i] == lines[i - 1]:
                run += 1
                if run >= 4:
                    return True
            else:
                run = 1
    if len(text) >= 260:
        for step in (36, 56):
            seen = {}
            for i in range(0, len(text) - step, step):
                chunk = text[i:i + step].strip()
                if len(chunk) < 22:
                    continue
                seen[chunk] = seen.get(chunk, 0) + 1
                if seen[chunk] >= 4:
                    return True
    return False


def _setup_studio_scene():
    import bpy
    import math

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # World ambient (dark neutral studio)
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.045, 0.05, 0.06, 1.0)
        bg.inputs["Strength"].default_value = 0.8

    # Studio backdrop floor
    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "StudioFloor"
    fmat = bpy.data.materials.new("FloorMat")
    fmat.use_nodes = True
    fbsdf = fmat.node_tree.nodes.get("Principled BSDF")
    fbsdf.inputs["Base Color"].default_value = (0.08, 0.085, 0.095, 1.0)
    fbsdf.inputs["Roughness"].default_value = 0.65
    floor.data.materials.append(fmat)

    # 3-point softbox Area lights
    def add_area(name, loc, target, energy, size, color):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        con = lo.constraints.new("TRACK_TO")
        con.target = target
        con.track_axis = "TRACK_NEGATIVE_Z"
        con.up_axis = "UP_Y"

    # Active Shader Ball (created last and selected)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1.0, location=(0.0, 0.0, 1.0))
    ball = bpy.context.active_object
    ball.name = "ShaderBall"
    for p in ball.data.polygons:
        p.use_smooth = True

    add_area("Key", (3.2, -3.0, 4.2), ball, 280.0, 2.4, (1.0, 0.96, 0.90))
    add_area("Fill", (-3.5, -2.5, 2.4), ball, 110.0, 3.0, (0.80, 0.90, 1.0))
    add_area("Rim", (0.2, 3.6, 3.6), ball, 190.0, 2.0, (1.0, 0.98, 0.95))

    # Camera
    cd = bpy.data.cameras.new("Cam")
    cd.lens = 55.0
    co = bpy.data.objects.new("Cam", cd)
    bpy.context.collection.objects.link(co)
    co.location = (0.0, -4.1, 2.05)
    ccon = co.constraints.new("TRACK_TO")
    ccon.target = ball
    ccon.track_axis = "TRACK_NEGATIVE_Z"
    ccon.up_axis = "UP_Y"
    scene.camera = co

    bpy.ops.object.select_all(action="DESELECT")
    ball.select_set(True)
    bpy.context.view_layer.objects.active = ball
    return ball


def _inspect_shader_ball(ball):
    if ball is None or ball.type != "MESH" or not ball.data.materials:
        return False, "no material assigned to ShaderBall", {}
    mat = ball.data.materials[-1]
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return False, "material missing node_tree", {}
    nodes = list(mat.node_tree.nodes)
    links = list(mat.node_tree.links)
    n_types = {n.type for n in nodes}
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    out = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None)
    if bsdf is None or out is None:
        return False, f"missing BSDF or OUTPUT_MATERIAL (types={sorted(n_types)})", {}
    if not out.inputs["Surface"].is_linked:
        return False, "Material Output Surface is not linked", {}
    if len(nodes) < 6 or len(links) < 5:
        return False, f"node graph too thin (nodes={len(nodes)}, links={len(links)})", {}
    proc_found = sorted(n_types & PROC_TYPES)
    if not proc_found:
        return False, f"no procedural texture/pattern node (types={sorted(n_types)})", {}
    linked_bsdf = [inp.name for inp in bsdf.inputs if inp.is_linked]
    if len(linked_bsdf) < 1:
        return False, "Principled BSDF has zero linked inputs", {}
    non_def = 0
    if bsdf.inputs["Metallic"].default_value > 0.1:
        non_def += 1
    if abs(bsdf.inputs["Roughness"].default_value - 0.5) > 0.08:
        non_def += 1
    if bsdf.inputs["Coat Weight"].default_value > 0.05:
        non_def += 1
    if bsdf.inputs["Transmission Weight"].default_value > 0.05:
        non_def += 1
    if bsdf.inputs["Subsurface Weight"].default_value > 0.05:
        non_def += 1
    if bsdf.inputs["Emission Strength"].default_value > 0.1:
        non_def += 1
    if len(linked_bsdf) < 2 and non_def < 1:
        return False, f"too few PBR channels driven (linked={linked_bsdf})", {}
    # Guard against the classic Blender 5.3 ShaderNodeMix RGBA socket-name bug
    # where outputs['Result'] resolves to index 0 (FLOAT) instead of index 2 (RGBA).
    for n in nodes:
        if n.type == "MIX" and getattr(n, "data_type", "") == "RGBA":
            if n.outputs[0].is_linked and not n.outputs[2].is_linked:
                return False, "ShaderNodeMix RGBA bug: linked FLOAT outputs[0] instead of RGBA outputs[2]", {}
            if (n.inputs[2].is_linked or n.inputs[3].is_linked) and not (n.inputs[6].is_linked or n.inputs[7].is_linked):
                return False, "ShaderNodeMix RGBA bug: used FLOAT inputs[2]/[3] instead of RGBA inputs[6]/[7]", {}
    meta = {
        "mat_name": mat.name,
        "nodes": len(nodes),
        "links": len(links),
        "proc_nodes": proc_found,
        "bsdf_linked": linked_bsdf,
    }
    return True, "", meta


def _run_verify_sub(inp_path: str, out_path: str, render_dir: str = "", render_res: int = 256, render_samples: int = 16):
    import bpy
    import traceback

    items = json.load(open(inp_path, "r", encoding="utf-8"))
    results = []
    if render_dir:
        os.makedirs(render_dir, exist_ok=True)
    for it in items:
        tid = it["id"]
        code = it.get("code", "")
        ball = _setup_studio_scene()
        ok = False
        err = ""
        meta = {}
        png_path = ""
        try:
            ns = {}
            exec(compile(code, f"<{tid}>", "exec"), ns, ns)
            # Pick whichever mesh holds the newest material if user script replaced object
            target = bpy.context.view_layer.objects.active
            if target is None or target.type != "MESH" or not target.data.materials:
                target = ball
            ok, err, meta = _inspect_shader_ball(target)
            if ok and render_dir:
                sc = bpy.context.scene
                sc.render.engine = "CYCLES"
                sc.cycles.device = "CPU"
                sc.cycles.samples = int(render_samples)
                sc.cycles.use_denoising = True
                sc.render.resolution_x = int(render_res)
                sc.render.resolution_y = int(render_res)
                sc.render.resolution_percentage = 100
                sc.view_settings.view_transform = "AgX"
                png_path = os.path.join(render_dir, f"{tid}.png")
                sc.render.filepath = png_path
                sc.render.image_settings.file_format = "PNG"
                bpy.ops.render.render(write_still=True)
                # Check non-blank render
                import numpy as np
                from PIL import Image
                arr = np.asarray(Image.open(png_path).convert("RGB"), dtype=np.float32)
                std = float(arr.std())
                h, w, _ = arr.shape
                center = arr[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
                c_mean = float(center.mean())
                c_std = float(center.std())
                meta["render_std"] = round(std, 2)
                meta["center_mean"] = round(c_mean, 2)
                meta["center_std"] = round(c_std, 2)
                if std < 6.0 or c_mean < 14.0 or c_std < 9.0:
                    ok = False
                    err = f"render blank/black/flat (std={std:.2f}, c_mean={c_mean:.2f}, c_std={c_std:.2f})"
        except Exception:
            err = traceback.format_exc()[-550:]
        results.append({"id": tid, "ok": ok, "err": err, "meta": meta, "png": png_path})
    json.dump(results, open(out_path, "w", encoding="utf-8"), indent=2)


def verify_shader_batch(items: list[dict], b_bin: str = B_BIN, prefix: str = "sh", render_dir: str = "", chunk_size: int = 20, max_workers: int = 6, render_res: int = 256, render_samples: int = 16) -> dict[str, dict]:
    if not items:
        return {}
    if render_dir:
        chunk_size = 4 if render_res >= 512 else 6
        max_workers = 4
    chunks = [(i // chunk_size, items[i:i + chunk_size]) for i in range(0, len(items), chunk_size)]
    out_map = {}

    def run_chunk(args):
        cid, ch = args
        inp = f"/tmp/sh_{prefix}_{cid}.json"
        out = f"/tmp/sh_{prefix}_{cid}_o.json"
        if os.path.exists(out):
            os.remove(out)
        json.dump(ch, open(inp, "w", encoding="utf-8"))
        cmd = [b_bin, "-b", "--factory-startup", "--python", __file__, "--", "--verify-sub", inp, out]
        if render_dir:
            cmd.extend(["--render-dir", render_dir, "--render-res", str(render_res), "--render-samples", str(render_samples)])
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=(480 if render_dir and render_res >= 512 else (300 if render_dir else 180)))
            if os.path.exists(out):
                return json.load(open(out, "r", encoding="utf-8"))
        except Exception as e:
            return [{"id": x["id"], "ok": False, "err": f"timeout/crash: {e}", "meta": {}, "png": ""} for x in ch]
        return [{"id": x["id"], "ok": False, "err": "blender produced no output", "meta": {}, "png": ""} for x in ch]

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(run_chunk, chunks):
            for r in res:
                out_map[r["id"]] = r
    return out_map


def render_hero_showcase(records: list[dict], b_bin: str = B_BIN, out_png: str = "/content/hero_showcase_grid.png", max_items: int = 8, render_dir: str = "/content/hero_renders"):
    """Pick up to 8 diverse, visually richest passing shaders, render at 512x512 (32spp), stitch 4x2 HF banner."""
    from PIL import Image, ImageDraw

    passing = [r for r in records if r.get("ok") and r.get("code")]
    if not passing:
        print("[HERO] No passing shaders to showcase.", flush=True)
        return ""

    # Prefer rich distinct materials (skip plain flat emissive blowout if others exist)
    preferred_order = [
        "s03_carrara_marble", "s02_wet_asphalt", "s04_weathered_oak", "s09_lava_basalt",
        "s11_jade_stone", "s15_brushed_gold", "s16_glacier_ice", "s01_rusted_green_steel",
        "s06_terracotta_brick", "s05_mossy_granite", "s13_oxidized_copper", "s07_carbon_fiber",
        "s18_beeswax_candle", "s21_tr_altin_mermer", "s23_tr_lav_kaya", "s10_iridescent_paint",
    ]
    by_id = {r["id"]: r for r in passing}
    chosen = []
    for pid in preferred_order:
        if pid in by_id and len(chosen) < max_items:
            chosen.append(by_id[pid])
    if len(chosen) < max_items:
        rest = [r for r in passing if r["id"] not in {c["id"] for c in chosen}]
        rest.sort(key=lambda x: (int(x.get("meta", {}).get("nodes", 0)), float(x.get("meta", {}).get("render_std", 0.0))), reverse=True)
        for r in rest:
            if len(chosen) >= max_items:
                break
            chosen.append(r)

    items = [{"id": r["id"], "code": r["code"]} for r in chosen]
    hmap = verify_shader_batch(items, b_bin=b_bin, prefix="hero512", render_dir=render_dir, render_res=512, render_samples=32)

    cols, rows = 4, 2
    tw, th = 512, 512
    hdr = 52
    pad = 14
    top_h = 68
    W = cols * (tw + pad) + pad
    H = top_h + rows * (th + hdr + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((22, 18), "BlendAI-4B-Shader — Blender 5.3 Procedural PBR Showcase (512px Cycles AgX, 32 spp)", fill=(242, 245, 250))
    draw.text((22, 42), "All shaders generated from text prompts and rendered directly in Blender 5.3.1 without manual edits.", fill=(168, 176, 190))

    label_map = {
        "s01_rusted_green_steel": "Rusted Green Steel",
        "s02_wet_asphalt": "Wet Rainy Asphalt",
        "s03_carrara_marble": "Carrara Marble",
        "s04_weathered_oak": "Weathered Oak Wood",
        "s05_mossy_granite": "Mossy Granite",
        "s06_terracotta_brick": "Terracotta Brick Wall",
        "s07_carbon_fiber": "Woven Carbon Fiber",
        "s08_frosted_glass": "Frosted Hammered Glass",
        "s09_lava_basalt": "Basalt Lava Rock",
        "s10_iridescent_paint": "Iridescent Car Paint",
        "s11_jade_stone": "Translucent Green Jade",
        "s12_worn_leather": "Distressed Brown Leather",
        "s13_oxidized_copper": "Oxidized Copper Patina",
        "s14_cracked_clay": "Cracked Desert Clay",
        "s15_brushed_gold": "Brushed Satin Gold",
        "s16_glacier_ice": "Blue Glacier Ice",
        "s17_scifi_titanium": "Sci-Fi Titanium Hex",
        "s18_beeswax_candle": "Beeswax Candle (SSS)",
        "s19_tr_pasli_kirmizi": "TR: Pasli Kirmizi Metal",
        "s20_tr_islak_asfalt": "TR: Islak Asfalt",
        "s21_tr_altin_mermer": "TR: Altin Damarli Mermer",
        "s22_tr_yosunlu_tas": "TR: Yosunlu Tas Duvar",
        "s23_tr_lav_kaya": "TR: Lav Volkanik Kaya",
        "s24_tr_fircali_celik": "TR: Fircali Celik",
    }

    for i, r in enumerate(chosen):
        cx, cy = i % cols, i // cols
        x0 = pad + cx * (tw + pad)
        y0 = top_h + pad + cy * (th + hdr + pad)
        hr = hmap.get(r["id"], {})
        png = hr.get("png", "")
        if png and os.path.exists(png):
            im = Image.open(png).convert("RGB").resize((tw, th))
            canvas.paste(im, (x0, y0))
        draw.rectangle([x0, y0 + th, x0 + tw, y0 + th + hdr], fill=(28, 31, 38))
        title = label_map.get(r["id"], r["id"])
        nodes_n = hr.get("meta", {}).get("nodes", r.get("meta", {}).get("nodes", 0))
        draw.text((x0 + 12, y0 + th + 10), title, fill=(235, 238, 245))
        draw.text((x0 + 12, y0 + th + 30), f"{nodes_n} nodes  •  Principled BSDF 5.3", fill=(115, 210, 145))

    canvas.save(out_png)
    print(f"[HERO] saved {out_png} ({W}x{H}) with {len(chosen)} shaders", flush=True)
    return out_png


def build_contact_sheet(records: list[dict], out_png: str):
    from PIL import Image, ImageDraw

    cols, rows = 6, 4
    tw, th = 256, 256
    hdr = 42
    pad = 8
    W = cols * (tw + pad) + pad
    H = rows * (th + hdr + pad) + pad + 44
    canvas = Image.new("RGB", (W, H), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    passed = sum(1 for r in records if r["ok"])
    draw.text((16, 12), f"BlendAI-4B-Shader v17 Self-Test — {passed}/{len(records)} PASS (Blender 5.3.1 Cycles AgX)", fill=(235, 238, 244))

    for i, r in enumerate(records[: cols * rows]):
        cx = i % cols
        cy = i // cols
        x0 = pad + cx * (tw + pad)
        y0 = 44 + pad + cy * (th + hdr + pad)
        png = r.get("png", "")
        if r["ok"] and png and os.path.exists(png):
            im = Image.open(png).convert("RGB").resize((tw, th))
            canvas.paste(im, (x0, y0))
            badge_col = (46, 160, 80)
            st = f"PASS {r.get('meta',{}).get('nodes',0)}n"
        else:
            fail_tile = Image.new("RGB", (tw, th), (65, 24, 24))
            fd = ImageDraw.Draw(fail_tile)
            fd.text((12, 100), "FAIL", fill=(255, 130, 130))
            fd.text((12, 122), str(r.get("err", ""))[:90], fill=(240, 190, 190))
            canvas.paste(fail_tile, (x0, y0))
            badge_col = (200, 60, 60)
            st = "FAIL"
        draw.rectangle([x0, y0 + th, x0 + tw, y0 + th + hdr], fill=(32, 35, 42))
        draw.text((x0 + 6, y0 + th + 4), f"{r['id'][:22]}", fill=(225, 228, 234))
        draw.text((x0 + 6, y0 + th + 22), st, fill=badge_col)

    canvas.save(out_png)
    print(f"[SHEET] saved {out_png} ({W}x{H})", flush=True)


def run_eval_with_model(model, processor, out_json: str, b_bin: str = B_BIN, tag: str = "model", batch_size: int = 6, render_dir: str = "", sheet_png: str = "") -> dict:
    import torch

    tok = getattr(processor, "tokenizer", processor)
    orig_pad = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model.eval()

    t0 = time.time()
    prompts = []
    for t in SHADER_PROMPTS:
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": SHADER_SYS}]},
            {"role": "user", "content": [{"type": "text", "text": t["prompt"]}]},
        ]
        try:
            p = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            try:
                p = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                p = tok.apply_chat_template(
                    [{"role": "system", "content": SHADER_SYS}, {"role": "user", "content": t["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
        except Exception:
            try:
                p = tok.apply_chat_template(
                    [{"role": "system", "content": SHADER_SYS}, {"role": "user", "content": t["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                p = tok.apply_chat_template(
                    [{"role": "system", "content": SHADER_SYS}, {"role": "user", "content": t["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
        prompts.append(p)

    outputs = []
    with torch.inference_mode():
        for i in range(0, len(prompts), batch_size):
            batch_p = prompts[i:i + batch_size]
            enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=1536,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for j in range(gen.shape[0]):
                outputs.append(tok.decode(gen[j, in_len:], skip_special_tokens=True).strip())
            print(f"[SHADER EVAL {tag}] generated {min(i + batch_size, len(prompts))}/{len(prompts)} ({time.time()-t0:.1f}s)", flush=True)

    tok.padding_side = orig_pad

    items = [{"id": t["id"], "code": extract_code(ans)} for t, ans in zip(SHADER_PROMPTS, outputs)]
    ver_map = verify_shader_batch(items, b_bin=b_bin, prefix=f"ev_{tag}", render_dir=render_dir)

    records = []
    en_pass = en_tot = tr_pass = tr_tot = loops = 0
    node_counts = []
    for t, ans in zip(SHADER_PROMPTS, outputs):
        loop = detect_loop(ans)
        if loop:
            loops += 1
        vr = ver_map.get(t["id"], {"ok": False, "err": "missing", "meta": {}, "png": ""})
        ok = bool(vr.get("ok")) and not loop
        if t["lang"] == "en":
            en_tot += 1
            en_pass += int(ok)
        else:
            tr_tot += 1
            tr_pass += int(ok)
        if ok:
            node_counts.append(int(vr.get("meta", {}).get("nodes", 0)))
        records.append({
            "id": t["id"],
            "lang": t["lang"],
            "prompt": t["prompt"],
            "ok": ok,
            "loop": loop,
            "err": vr.get("err", ""),
            "meta": vr.get("meta", {}),
            "png": vr.get("png", ""),
            "code": extract_code(ans),
        })

    if sheet_png and render_dir:
        build_contact_sheet(records, sheet_png)

    stats = {
        "total_pass": en_pass + tr_pass,
        "total": len(SHADER_PROMPTS),
        "en_pass": en_pass,
        "en_total": en_tot,
        "tr_pass": tr_pass,
        "tr_total": tr_tot,
        "loops": loops,
        "avg_nodes_pass": round(sum(node_counts) / max(1, len(node_counts)), 1),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    payload = {"tag": tag, "stats": stats, "results": records}
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(
        f"[SHADER EVAL {tag} DONE] pass={stats['total_pass']}/{stats['total']} "
        f"(EN={en_pass}/{en_tot}, TR={tr_pass}/{tr_tot}) avg_nodes={stats['avg_nodes_pass']} "
        f"loops={loops} elapsed={stats['elapsed_sec']}s",
        flush=True,
    )
    return payload


if __name__ == "__main__":
    if "--verify-sub" in sys.argv:
        idx = sys.argv.index("--verify-sub")
        inp = sys.argv[idx + 1]
        out = sys.argv[idx + 2]
        rdir = ""
        rres = 256
        rsamp = 16
        if "--render-dir" in sys.argv:
            rdir = sys.argv[sys.argv.index("--render-dir") + 1]
        if "--render-res" in sys.argv:
            rres = int(sys.argv[sys.argv.index("--render-res") + 1])
        if "--render-samples" in sys.argv:
            rsamp = int(sys.argv[sys.argv.index("--render-samples") + 1])
        _run_verify_sub(inp, out, rdir, rres, rsamp)
    else:
        print(f"Loaded {len(SHADER_PROMPTS)} held-out shader prompts.")
