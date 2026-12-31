"""train_v19_master_shader.py — Clean Index-Safe Blender 5.3 Procedural PBR Shader Specialist.

Fixes the exact Blender 5.3 root cause found in v17/v18:
  - ShaderNodeMix(data_type='RGBA') MUST use numeric indices:
      inputs[0] (Factor), inputs[6] (Color A), inputs[7] (Color B), outputs[2] (Color Result).
  - ShaderNodeMix(data_type='FLOAT') uses numeric indices:
      inputs[0] (Factor), inputs[2] (A), inputs[3] (B), outputs[0] (Result).
  - Starts CLEAN from unsloth/Qwen3.5-4B + merged master_v13_unified (zero v17/v18 socket poison).
  - Covers 17 distinct high-contrast procedural PBR material families (~680 shaders, ~60% EN / ~40% TR),
    ALL live-verified in Blender 5.3.1 (including the new RGBA socket-index guard!).
  - Evaluates all 24 held-out prompts WITH Cycles AgX renders & sphere-center brightness/std guards.
  - Auto-renders 512x512 4x2 HF Hero Showcase Banner & merges 16-bit if pass >= 20/24 and loops == 0.
"""
import collections
import json
import os
import random
import sys
import threading
import time

sys.path.insert(0, "/content/opd_v2")
from eval_shader_24 import (  # noqa: E402
    SHADER_PROMPTS,
    SHADER_SYS,
    render_hero_showcase,
    run_eval_with_model,
    verify_shader_batch,
)
from rft_v10_onpolicy import (  # noqa: E402
    drive_client,
    drive_dl,
    drive_folder,
    drive_ul,
    ensure_blender,
)
from train_v11_3dcode import norm_hash  # noqa: E402

HB_STOP = threading.Event()
HB_STATE = {"phase": "init", "t0": time.time()}


def _hb_loop():
    while not HB_STOP.wait(30.0):
        print(f"[HB] phase={HB_STATE['phase']} elapsed={time.time()-HB_STATE['t0']:.0f}s", flush=True)


def _wrap_py(code: str) -> str:
    return f"```python\n{code.strip()}\n```"


def _assign_tail() -> str:
    return """obj = bpy.context.active_object
if obj is None or obj.type != 'MESH':
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.0)
    obj = bpy.context.active_object
if len(obj.data.materials) == 0:
    obj.data.materials.append(mat)
else:
    obj.data.materials[0] = mat"""


def _rgba(rgb):
    return (round(rgb[0], 3), round(rgb[1], 3), round(rgb[2], 3), 1.0)


def gen_v19_dataset(rng: random.Random) -> list[dict]:
    """~680 strictly index-safe, high-contrast procedural PBR shaders across 17 families."""
    items = []

    def add(cat, p_en, p_tr, code, i):
        # ~60% EN / ~40% TR
        use_tr = (i % 5 in (2, 4))
        items.append({"cat": cat, "prompt": p_tr if use_tr else p_en, "code": code})

    # 1. Rusted chipped painted metal (40)
    p_cols = [
        ("olive green", "zeytin yeşili", (0.12, 0.28, 0.12)),
        ("crimson red", "koyu kırmızı", (0.62, 0.08, 0.06)),
        ("navy blue", "lacivert", (0.08, 0.16, 0.38)),
        ("hazard yellow", "sarı ikaz", (0.76, 0.56, 0.08)),
        ("slate grey", "endüstriyel gri", (0.28, 0.31, 0.34)),
    ]
    for i in range(40):
        en_c, tr_c, rgb = p_cols[i % len(p_cols)]
        sc = round(rng.uniform(4.0, 10.0), 2)
        rust = _rgba((rng.uniform(0.28, 0.42), rng.uniform(0.09, 0.14), rng.uniform(0.03, 0.05)))
        code = f"""import bpy

mat = bpy.data.materials.new(name='RustedPaint_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
noise = nodes.new('ShaderNodeTexNoise')
noise.inputs['Scale'].default_value = {sc}
noise.inputs['Detail'].default_value = 11.0
noise.inputs['Roughness'].default_value = 0.72

fine = nodes.new('ShaderNodeTexNoise')
fine.inputs['Scale'].default_value = 38.0
fine.inputs['Detail'].default_value = 8.0

ramp = nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].position = 0.42
ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
ramp.color_ramp.elements[1].position = 0.54
ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

mix_col = nodes.new('ShaderNodeMix')
mix_col.data_type = 'RGBA'
mix_col.inputs[6].default_value = {rust}
mix_col.inputs[7].default_value = {_rgba(rgb)}

mix_r = nodes.new('ShaderNodeMix')
mix_r.data_type = 'FLOAT'
mix_r.inputs[2].default_value = 0.88
mix_r.inputs[3].default_value = 0.28

mix_m = nodes.new('ShaderNodeMix')
mix_m.data_type = 'FLOAT'
mix_m.inputs[2].default_value = 0.18
mix_m.inputs[3].default_value = 0.82

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.46
bump.inputs['Distance'].default_value = 0.02

links.new(tc.outputs['Object'], noise.inputs['Vector'])
links.new(tc.outputs['Object'], fine.inputs['Vector'])
links.new(noise.outputs['Fac'], ramp.inputs['Fac'])
links.new(ramp.outputs['Color'], mix_col.inputs[0])
links.new(ramp.outputs['Color'], mix_r.inputs[0])
links.new(ramp.outputs['Color'], mix_m.inputs[0])
links.new(mix_col.outputs[2], bsdf.inputs['Base Color'])
links.new(mix_r.outputs[0], bsdf.inputs['Roughness'])
links.new(mix_m.outputs[0], bsdf.inputs['Metallic'])
links.new(fine.outputs['Fac'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Coat Weight'].default_value = 0.15
{_assign_tail()}"""
        add(
            "chipped_metal",
            f"Create a procedural Blender 5.3 shader for chipped {en_c} painted industrial steel with rough rust patches (v{i+1}).",
            f"Blender 5.3 için pas lekesi ve soyulma dokulu eski {tr_c} boyalı çelik materyali oluştur (v{i+1}).",
            code, i,
        )

    # 2. Wet rainy asphalt (40)
    for i in range(40):
        p_sc = round(rng.uniform(2.4, 5.5), 2)
        g_sc = round(rng.uniform(32.0, 72.0), 1)
        code = f"""import bpy

mat = bpy.data.materials.new(name='WetAsphalt_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
puddle = nodes.new('ShaderNodeTexNoise')
puddle.inputs['Scale'].default_value = {p_sc}
puddle.inputs['Detail'].default_value = 6.0

gravel = nodes.new('ShaderNodeTexNoise')
gravel.inputs['Scale'].default_value = {g_sc}
gravel.inputs['Detail'].default_value = 12.0
gravel.inputs['Roughness'].default_value = 0.78

p_ramp = nodes.new('ShaderNodeValToRGB')
p_ramp.color_ramp.elements[0].position = 0.43
p_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
p_ramp.color_ramp.elements[1].position = 0.53
p_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

mix_c = nodes.new('ShaderNodeMix')
mix_c.data_type = 'RGBA'
mix_c.inputs[6].default_value = (0.035, 0.038, 0.045, 1.0)
mix_c.inputs[7].default_value = (0.12, 0.122, 0.128, 1.0)

mix_r = nodes.new('ShaderNodeMix')
mix_r.data_type = 'FLOAT'
mix_r.inputs[2].default_value = 0.04
mix_r.inputs[3].default_value = 0.80

bump_amt = nodes.new('ShaderNodeMix')
bump_amt.data_type = 'FLOAT'
bump_amt.inputs[2].default_value = 0.03
bump_amt.inputs[3].default_value = 0.40

bump = nodes.new('ShaderNodeBump')
bump.inputs['Distance'].default_value = 0.015

links.new(tc.outputs['Object'], puddle.inputs['Vector'])
links.new(tc.outputs['Object'], gravel.inputs['Vector'])
links.new(puddle.outputs['Fac'], p_ramp.inputs['Fac'])
links.new(p_ramp.outputs['Color'], mix_c.inputs[0])
links.new(p_ramp.outputs['Color'], mix_r.inputs[0])
links.new(p_ramp.outputs['Color'], bump_amt.inputs[0])
links.new(mix_c.outputs[2], bsdf.inputs['Base Color'])
links.new(mix_r.outputs[0], bsdf.inputs['Roughness'])
links.new(bump_amt.outputs[0], bump.inputs['Strength'])
links.new(gravel.outputs['Fac'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Coat Weight'].default_value = 0.45
{_assign_tail()}"""
        add(
            "wet_asphalt",
            f"Create a procedural Blender 5.3 damp dark tarmac shader with mirror-glossy puddles and rough aggregate bump (v{i+1}).",
            f"Blender 5.3 için parlak su birikintili ve pütürlü çakıl dokulu ıslak asfalt materyali oluştur (v{i+1}).",
            code, i,
        )

    # 3. Veined marble (40)
    m_pals = [
        ("white Carrara", "beyaz Carrara", (0.86, 0.85, 0.83), (0.20, 0.22, 0.25)),
        ("black gold", "siyah altın damarlı", (0.04, 0.04, 0.05), (0.94, 0.72, 0.22)),
        ("emerald", "zümrüt yeşili", (0.08, 0.24, 0.17), (0.76, 0.88, 0.80)),
        ("cream travertine", "krem", (0.84, 0.78, 0.68), (0.38, 0.30, 0.22)),
    ]
    for i in range(40):
        en_m, tr_m, base_rgb, vein_rgb = m_pals[i % len(m_pals)]
        w_sc = round(rng.uniform(2.2, 5.2), 2)
        dist = round(rng.uniform(6.0, 12.0), 1)
        code = f"""import bpy

mat = bpy.data.materials.new(name='VeinedMarble_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
mp = nodes.new('ShaderNodeMapping')
mp.inputs['Rotation'].default_value = (0.35, 0.45, 0.2)

wave = nodes.new('ShaderNodeTexWave')
wave.wave_type = 'BANDS'
wave.bands_direction = 'DIAGONAL'
wave.wave_profile = 'SIN'
wave.inputs['Scale'].default_value = {w_sc}
wave.inputs['Distortion'].default_value = {dist}
wave.inputs['Detail'].default_value = 9.0

ramp = nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].position = 0.0
ramp.color_ramp.elements[0].color = {_rgba(vein_rgb)}
ramp.color_ramp.elements[1].position = 0.20
ramp.color_ramp.elements[1].color = {_rgba(base_rgb)}

map_r = nodes.new('ShaderNodeMapRange')
map_r.inputs['To Min'].default_value = 0.06
map_r.inputs['To Max'].default_value = 0.15

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.05
bump.inputs['Distance'].default_value = 0.005

links.new(tc.outputs['Object'], mp.inputs['Vector'])
links.new(mp.outputs['Vector'], wave.inputs['Vector'])
links.new(wave.outputs['Fac'], ramp.inputs['Fac'])
links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])
links.new(wave.outputs['Fac'], map_r.inputs['Value'])
links.new(map_r.outputs['Result'], bsdf.inputs['Roughness'])
links.new(wave.outputs['Fac'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Coat Weight'].default_value = 0.85
bsdf.inputs['Coat Roughness'].default_value = 0.04
bsdf.inputs['IOR'].default_value = 1.52
{_assign_tail()}"""
        add(
            "marble",
            f"Build a Blender 5.3 polished {en_m} marble shader with flowing diagonal mineral veins and clearcoat (v{i+1}).",
            f"Blender 5.3 için kıvrımlı damarlı ve vernikli parlak {tr_m} mermer materyali oluştur (v{i+1}).",
            code, i,
        )

    # 4. Directional wood grain (40)
    woods = [
        ("oak", "meşe", (0.28, 0.16, 0.07), (0.56, 0.36, 0.18)),
        ("walnut", "ceviz", (0.16, 0.08, 0.04), (0.36, 0.20, 0.10)),
        ("pine", "çam", (0.52, 0.36, 0.18), (0.72, 0.54, 0.30)),
        ("mahogany", "maun", (0.26, 0.07, 0.04), (0.48, 0.16, 0.09)),
    ]
    for i in range(40):
        en_w, tr_w, c1, c2 = woods[i % len(woods)]
        sc_y = round(rng.uniform(8.0, 15.0), 1)
        code = f"""import bpy

mat = bpy.data.materials.new(name='WoodPlank_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
mp = nodes.new('ShaderNodeMapping')
mp.inputs['Scale'].default_value = (1.5, {sc_y}, 1.5)

wave = nodes.new('ShaderNodeTexWave')
wave.wave_type = 'RINGS'
wave.inputs['Scale'].default_value = 3.0
wave.inputs['Distortion'].default_value = 6.5
wave.inputs['Detail'].default_value = 7.0

ramp = nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].position = 0.18
ramp.color_ramp.elements[0].color = {_rgba(c1)}
ramp.color_ramp.elements[1].position = 0.84
ramp.color_ramp.elements[1].color = {_rgba(c2)}

noise = nodes.new('ShaderNodeTexNoise')
noise.inputs['Scale'].default_value = 30.0
noise.inputs['Detail'].default_value = 6.0

map_r = nodes.new('ShaderNodeMapRange')
map_r.inputs['To Min'].default_value = 0.34
map_r.inputs['To Max'].default_value = 0.68

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.24
bump.inputs['Distance'].default_value = 0.008

links.new(tc.outputs['Object'], mp.inputs['Vector'])
links.new(mp.outputs['Vector'], wave.inputs['Vector'])
links.new(mp.outputs['Vector'], noise.inputs['Vector'])
links.new(wave.outputs['Fac'], ramp.inputs['Fac'])
links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])
links.new(noise.outputs['Fac'], map_r.inputs['Value'])
links.new(map_r.outputs['Result'], bsdf.inputs['Roughness'])
links.new(wave.outputs['Fac'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Coat Weight'].default_value = 0.12
{_assign_tail()}"""
        add(
            "wood",
            f"Create a procedural Blender 5.3 aged {en_w} wood grain shader with directional wave rings and subtle bump (v{i+1}).",
            f"Blender 5.3 için doğal damar kabartmalı ve sıcak tonlu {tr_w} ahşap materyali oluştur (v{i+1}).",
            code, i,
        )

    # 5. Moss-covered stone (40)
    for i in range(40):
        rk = rng.uniform(0.16, 0.28)
        mg = rng.uniform(0.28, 0.44)
        code = f"""import bpy

mat = bpy.data.materials.new(name='MossGranite_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
geo = nodes.new('ShaderNodeNewGeometry')
sep = nodes.new('ShaderNodeSeparateXYZ')

rock_n = nodes.new('ShaderNodeTexNoise')
rock_n.inputs['Scale'].default_value = 14.0
rock_n.inputs['Detail'].default_value = 11.0
rock_n.inputs['Roughness'].default_value = 0.72

moss_n = nodes.new('ShaderNodeTexNoise')
moss_n.inputs['Scale'].default_value = {round(rng.uniform(3.5, 8.5), 2)}
moss_n.inputs['Detail'].default_value = 6.0

mix_m = nodes.new('ShaderNodeMix')
mix_m.data_type = 'FLOAT'
mix_m.inputs[0].default_value = 0.55

ramp = nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].position = 0.42
ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
ramp.color_ramp.elements[1].position = 0.62
ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

mix_c = nodes.new('ShaderNodeMix')
mix_c.data_type = 'RGBA'
mix_c.inputs[6].default_value = {_rgba((rk, rk*1.02, rk*1.05))}
mix_c.inputs[7].default_value = {_rgba((mg*0.32, mg, mg*0.22))}

mix_r = nodes.new('ShaderNodeMix')
mix_r.data_type = 'FLOAT'
mix_r.inputs[2].default_value = 0.62
mix_r.inputs[3].default_value = 0.92

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.48
bump.inputs['Distance'].default_value = 0.02

links.new(tc.outputs['Object'], rock_n.inputs['Vector'])
links.new(tc.outputs['Object'], moss_n.inputs['Vector'])
links.new(geo.outputs['Normal'], sep.inputs['Vector'])
links.new(sep.outputs['Z'], mix_m.inputs[2])
links.new(moss_n.outputs['Fac'], mix_m.inputs[3])
links.new(mix_m.outputs[0], ramp.inputs['Fac'])
links.new(ramp.outputs['Color'], mix_c.inputs[0])
links.new(ramp.outputs['Color'], mix_r.inputs[0])
links.new(mix_c.outputs[2], bsdf.inputs['Base Color'])
links.new(mix_r.outputs[0], bsdf.inputs['Roughness'])
links.new(rock_n.outputs['Fac'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
{_assign_tail()}"""
        add(
            "moss_stone",
            f"Create a procedural Blender 5.3 dark stone shader with green moss patches growing on upper surfaces (v{i+1}).",
            f"Blender 5.3 için üst yüzeylerinde yeşil yosun biriken ıslak gri taş duvar materyali oluştur (v{i+1}).",
            code, i,
        )

    # 6. Terracotta / masonry brick (40)
    bpals = [
        ("terracotta red", "kırmızı pişmiş toprak", (0.56, 0.19, 0.11), (0.36, 0.12, 0.07), (0.70, 0.68, 0.62)),
        ("sandstone", "kumtaşı", (0.64, 0.52, 0.36), (0.48, 0.38, 0.25), (0.76, 0.72, 0.64)),
        ("dark slate", "koyu arduvaz", (0.16, 0.17, 0.20), (0.10, 0.11, 0.14), (0.44, 0.44, 0.42)),
    ]
    for i in range(40):
        en_b, tr_b, c1, c2, mort = bpals[i % len(bpals)]
        sc = round(rng.uniform(3.2, 6.2), 2)
        code = f"""import bpy

mat = bpy.data.materials.new(name='BrickWall_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
brick = nodes.new('ShaderNodeTexBrick')
brick.inputs['Scale'].default_value = {sc}
brick.inputs['Mortar Size'].default_value = 0.025
brick.inputs['Mortar Smooth'].default_value = 0.15
brick.inputs['Color1'].default_value = {_rgba(c1)}
brick.inputs['Color2'].default_value = {_rgba(c2)}
brick.inputs['Mortar'].default_value = {_rgba(mort)}

noise = nodes.new('ShaderNodeTexNoise')
noise.inputs['Scale'].default_value = 26.0
noise.inputs['Detail'].default_value = 8.0

mix_h = nodes.new('ShaderNodeMix')
mix_h.data_type = 'FLOAT'
mix_h.inputs[0].default_value = 0.25

map_r = nodes.new('ShaderNodeMapRange')
map_r.inputs['To Min'].default_value = 0.68
map_r.inputs['To Max'].default_value = 0.94

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.58
bump.inputs['Distance'].default_value = 0.02

links.new(tc.outputs['Object'], brick.inputs['Vector'])
links.new(tc.outputs['Object'], noise.inputs['Vector'])
links.new(brick.outputs['Color'], bsdf.inputs['Base Color'])
links.new(brick.outputs['Fac'], mix_h.inputs[2])
links.new(noise.outputs['Fac'], mix_h.inputs[3])
links.new(mix_h.outputs[0], map_r.inputs['Value'])
links.new(map_r.outputs['Result'], bsdf.inputs['Roughness'])
links.new(mix_h.outputs[0], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
{_assign_tail()}"""
        add(
            "brick",
            f"Generate a Blender 5.3 procedural {en_b} brick wall shader with recessed rough mortar and gritty bump (v{i+1}).",
            f"Blender 5.3 için derz boşluklu ve pürüzlü {tr_b} tuğla duvar materyali oluştur (v{i+1}).",
            code, i,
        )

    # 7. Diagonal woven carbon fiber (40)
    for i in range(40):
        sc = round(rng.uniform(28.0, 56.0), 1)
        code = f"""import bpy

mat = bpy.data.materials.new(name='CarbonFiber_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
mp = nodes.new('ShaderNodeMapping')
mp.inputs['Rotation'].default_value = (0.0, 0.0, 0.785)

chk = nodes.new('ShaderNodeTexChecker')
chk.inputs['Scale'].default_value = {sc}
chk.inputs['Color1'].default_value = (0.04, 0.045, 0.05, 1.0)
chk.inputs['Color2'].default_value = (0.14, 0.15, 0.165, 1.0)

map_r = nodes.new('ShaderNodeMapRange')
map_r.inputs['To Min'].default_value = 0.22
map_r.inputs['To Max'].default_value = 0.42

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.30
bump.inputs['Distance'].default_value = 0.004

links.new(tc.outputs['Object'], mp.inputs['Vector'])
links.new(mp.outputs['Vector'], chk.inputs['Vector'])
links.new(chk.outputs['Color'], bsdf.inputs['Base Color'])
links.new(chk.outputs['Fac'], map_r.inputs['Value'])
links.new(map_r.outputs['Result'], bsdf.inputs['Roughness'])
links.new(chk.outputs['Fac'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Metallic'].default_value = 0.65
bsdf.inputs['Coat Weight'].default_value = 1.0
bsdf.inputs['Coat Roughness'].default_value = 0.04
{_assign_tail()}"""
        add(
            "carbon_fiber",
            f"Create a Blender 5.3 clearcoated diagonal woven carbon fiber shader with crisp checkerboard weave bump (v{i+1}).",
            f"Blender 5.3 için parlak vernikli çapraz dokuma karbon fiber prosedürel materyali oluştur (v{i+1}).",
            code, i,
        )

    # 8. Frosted hammered glass (40)
    gl_cols = [
        ("frosted clear", "buzlu şeffaf", (0.88, 0.94, 0.98)),
        ("seafoam", "deniz yeşili", (0.68, 0.90, 0.86)),
        ("smoked amber", "füme kehribar", (0.90, 0.74, 0.48)),
    ]
    for i in range(40):
        en_g, tr_g, rgb = gl_cols[i % len(gl_cols)]
        sc = round(rng.uniform(10.0, 26.0), 1)
        code = f"""import bpy

mat = bpy.data.materials.new(name='FrostedGlass_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
noise = nodes.new('ShaderNodeTexNoise')
noise.inputs['Scale'].default_value = {sc}
noise.inputs['Detail'].default_value = 6.0

map_r = nodes.new('ShaderNodeMapRange')
map_r.inputs['To Min'].default_value = 0.14
map_r.inputs['To Max'].default_value = 0.34

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.18
bump.inputs['Distance'].default_value = 0.01

links.new(tc.outputs['Object'], noise.inputs['Vector'])
links.new(noise.outputs['Fac'], map_r.inputs['Value'])
links.new(map_r.outputs['Result'], bsdf.inputs['Roughness'])
links.new(noise.outputs['Fac'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Base Color'].default_value = {_rgba(rgb)}
bsdf.inputs['Transmission Weight'].default_value = 0.95
bsdf.inputs['IOR'].default_value = 1.51
bsdf.inputs['Coat Weight'].default_value = 0.20
{_assign_tail()}"""
        add(
            "glass",
            f"Create a Blender 5.3 {en_g} hammered privacy glass shader with soft roughness variation and ripple bump (v{i+1}).",
            f"Blender 5.3 için dalgalı yüzeyli ve ışık kırılmalı {tr_g} buzlu cam materyali oluştur (v{i+1}).",
            code, i,
        )

    # 9. Cracked basalt lava rock (40)
    for i in range(40):
        v_sc = round(rng.uniform(4.0, 8.5), 2)
        em_rgb = _rgba(rng.choice([(1.0, 0.26, 0.02), (1.0, 0.38, 0.04), (1.0, 0.18, 0.01)]))
        code = f"""import bpy

mat = bpy.data.materials.new(name='LavaBasalt_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
vor = nodes.new('ShaderNodeTexVoronoi')
vor.feature = 'DISTANCE_TO_EDGE'
vor.inputs['Scale'].default_value = {v_sc}

noise = nodes.new('ShaderNodeTexNoise')
noise.inputs['Scale'].default_value = 18.0
noise.inputs['Detail'].default_value = 9.0

ramp = nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].position = 0.0
ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
ramp.color_ramp.elements[1].position = 0.07
ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)

mix_em = nodes.new('ShaderNodeMix')
mix_em.data_type = 'RGBA'
mix_em.inputs[6].default_value = (0.0, 0.0, 0.0, 1.0)
mix_em.inputs[7].default_value = {em_rgb}

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.65
bump.inputs['Distance'].default_value = 0.025

links.new(tc.outputs['Object'], vor.inputs['Vector'])
links.new(tc.outputs['Object'], noise.inputs['Vector'])
links.new(vor.outputs['Distance'], ramp.inputs['Fac'])
links.new(ramp.outputs['Color'], mix_em.inputs[0])
links.new(mix_em.outputs[2], bsdf.inputs['Emission Color'])
links.new(noise.outputs['Fac'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Base Color'].default_value = (0.06, 0.055, 0.055, 1.0)
bsdf.inputs['Roughness'].default_value = 0.88
bsdf.inputs['Emission Strength'].default_value = 16.0
{_assign_tail()}"""
        add(
            "lava_rock",
            f"Create a Blender 5.3 cracked basalt lava rock shader with bright orange magma glowing strictly in thin cracks (v{i+1}).",
            f"Blender 5.3 için ince çatlaklarından turuncu lav parlayan koyu volkanik kaya materyali oluştur (v{i+1}).",
            code, i,
        )

    # 10. Iridescent pearlescent car paint (40)
    cpals = [
        ("purple to teal", "mordan turkuaza", (0.28, 0.06, 0.48), (0.04, 0.64, 0.62)),
        ("cobalt to cyan", "kobalt mavisinden camgöbeğine", (0.05, 0.10, 0.44), (0.06, 0.68, 0.76)),
        ("crimson to gold", "kırmızıdan altına", (0.48, 0.04, 0.07), (0.86, 0.56, 0.12)),
    ]
    for i in range(40):
        en_p, tr_p, c1, c2 = cpals[i % len(cpals)]
        code = f"""import bpy

mat = bpy.data.materials.new(name='PearlCarPaint_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
lw = nodes.new('ShaderNodeLayerWeight')
lw.inputs['Blend'].default_value = 0.42

mix_c = nodes.new('ShaderNodeMix')
mix_c.data_type = 'RGBA'
mix_c.inputs[6].default_value = {_rgba(c1)}
mix_c.inputs[7].default_value = {_rgba(c2)}

flake = nodes.new('ShaderNodeTexVoronoi')
flake.inputs['Scale'].default_value = 180.0

map_r = nodes.new('ShaderNodeMapRange')
map_r.inputs['To Min'].default_value = 0.14
map_r.inputs['To Max'].default_value = 0.28

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.04
bump.inputs['Distance'].default_value = 0.002

links.new(tc.outputs['Object'], flake.inputs['Vector'])
links.new(lw.outputs['Facing'], mix_c.inputs[0])
links.new(mix_c.outputs[2], bsdf.inputs['Base Color'])
links.new(flake.outputs['Distance'], map_r.inputs['Value'])
links.new(map_r.outputs['Result'], bsdf.inputs['Roughness'])
links.new(flake.outputs['Distance'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Metallic'].default_value = 0.88
bsdf.inputs['Coat Weight'].default_value = 1.0
bsdf.inputs['Coat Roughness'].default_value = 0.03
{_assign_tail()}"""
        add(
            "car_paint",
            f"Design a Blender 5.3 iridescent {en_p} pearlescent car paint shader with metallic flake and mirror clearcoat (v{i+1}).",
            f"Blender 5.3 için açıya göre {tr_p} dönen sedefli parlak araç boyası materyali oluştur (v{i+1}).",
            code, i,
        )

    # 11. Translucent jade & beeswax SSS (40)
    sss_pals = [
        ("green jade", "yeşil yeşim taşı", (0.14, 0.42, 0.22), (0.34, 0.68, 0.42)),
        ("golden beeswax", "altın bal mumu", (0.82, 0.56, 0.16), (0.96, 0.78, 0.36)),
        ("milky alabaster", "sütlü mermer/mum", (0.76, 0.74, 0.72), (0.94, 0.92, 0.88)),
    ]
    for i in range(40):
        en_s, tr_s, c1, c2 = sss_pals[i % len(sss_pals)]
        code = f"""import bpy

mat = bpy.data.materials.new(name='SubsurfaceMat_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
noise = nodes.new('ShaderNodeTexNoise')
noise.inputs['Scale'].default_value = {round(rng.uniform(4.5, 10.5), 2)}
noise.inputs['Detail'].default_value = 7.0

ramp = nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].color = {_rgba(c1)}
ramp.color_ramp.elements[1].color = {_rgba(c2)}

map_r = nodes.new('ShaderNodeMapRange')
map_r.inputs['To Min'].default_value = 0.20
map_r.inputs['To Max'].default_value = 0.42

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.08
bump.inputs['Distance'].default_value = 0.004

links.new(tc.outputs['Object'], noise.inputs['Vector'])
links.new(noise.outputs['Fac'], ramp.inputs['Fac'])
links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])
links.new(noise.outputs['Fac'], map_r.inputs['Value'])
links.new(map_r.outputs['Result'], bsdf.inputs['Roughness'])
links.new(noise.outputs['Fac'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Subsurface Weight'].default_value = 0.78
bsdf.inputs['Subsurface Scale'].default_value = 0.08
bsdf.inputs['IOR'].default_value = 1.46
{_assign_tail()}"""
        add(
            "subsurface",
            f"Create a Blender 5.3 translucent {en_s} shader with soft subsurface scattering and cloudy internal variation (v{i+1}).",
            f"Blender 5.3 için ışık geçiren (subsurface) ve yumuşak damarlı {tr_s} materyali oluştur (v{i+1}).",
            code, i,
        )

    # 12. Distressed pebbled leather (40)
    for i in range(40):
        v_sc = round(rng.uniform(14.0, 28.0), 1)
        code = f"""import bpy

mat = bpy.data.materials.new(name='WornLeather_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
vor = nodes.new('ShaderNodeTexVoronoi')
vor.feature = 'F1'
vor.inputs['Scale'].default_value = {v_sc}

noise = nodes.new('ShaderNodeTexNoise')
noise.inputs['Scale'].default_value = 6.0
noise.inputs['Detail'].default_value = 7.0

mix_c = nodes.new('ShaderNodeMix')
mix_c.data_type = 'RGBA'
mix_c.inputs[6].default_value = (0.14, 0.07, 0.035, 1.0)
mix_c.inputs[7].default_value = (0.38, 0.21, 0.11, 1.0)

map_r = nodes.new('ShaderNodeMapRange')
map_r.inputs['To Min'].default_value = 0.38
map_r.inputs['To Max'].default_value = 0.74

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.36
bump.inputs['Distance'].default_value = 0.008

links.new(tc.outputs['Object'], vor.inputs['Vector'])
links.new(tc.outputs['Object'], noise.inputs['Vector'])
links.new(noise.outputs['Fac'], mix_c.inputs[0])
links.new(mix_c.outputs[2], bsdf.inputs['Base Color'])
links.new(vor.outputs['Distance'], map_r.inputs['Value'])
links.new(map_r.outputs['Result'], bsdf.inputs['Roughness'])
links.new(vor.outputs['Distance'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Sheen Weight'].default_value = 0.22
bsdf.inputs['Sheen Tint'].default_value = (0.65, 0.45, 0.28, 1.0)
{_assign_tail()}"""
        add(
            "leather",
            f"Create a Blender 5.3 worn brown distressed leather shader with fine pebbled grain bump and warm sheen (v{i+1}).",
            f"Blender 5.3 için ince gözenek kabartmalı yıpranmış kahverengi deri materyali oluştur (v{i+1}).",
            code, i,
        )

    # 13. Oxidized copper with turquoise patina (40)
    for i in range(40):
        sc = round(rng.uniform(4.5, 10.0), 2)
        code = f"""import bpy

mat = bpy.data.materials.new(name='OxidizedCopper_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
ao = nodes.new('ShaderNodeAmbientOcclusion')
ao.samples = 8
ao.inputs['Distance'].default_value = 0.4

noise = nodes.new('ShaderNodeTexNoise')
noise.inputs['Scale'].default_value = {sc}
noise.inputs['Detail'].default_value = 9.0

mix_m = nodes.new('ShaderNodeMix')
mix_m.data_type = 'FLOAT'
mix_m.inputs[0].default_value = 0.55

ramp = nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].position = 0.42
ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
ramp.color_ramp.elements[1].position = 0.58
ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

mix_c = nodes.new('ShaderNodeMix')
mix_c.data_type = 'RGBA'
mix_c.inputs[6].default_value = (0.12, 0.66, 0.56, 1.0)
mix_c.inputs[7].default_value = (0.88, 0.46, 0.28, 1.0)

mix_met = nodes.new('ShaderNodeMix')
mix_met.data_type = 'FLOAT'
mix_met.inputs[2].default_value = 0.10
mix_met.inputs[3].default_value = 0.98

mix_r = nodes.new('ShaderNodeMix')
mix_r.data_type = 'FLOAT'
mix_r.inputs[2].default_value = 0.84
mix_r.inputs[3].default_value = 0.26

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.30
bump.inputs['Distance'].default_value = 0.012

links.new(tc.outputs['Object'], noise.inputs['Vector'])
links.new(ao.outputs['AO'], mix_m.inputs[2])
links.new(noise.outputs['Fac'], mix_m.inputs[3])
links.new(mix_m.outputs[0], ramp.inputs['Fac'])
links.new(ramp.outputs['Color'], mix_c.inputs[0])
links.new(ramp.outputs['Color'], mix_met.inputs[0])
links.new(ramp.outputs['Color'], mix_r.inputs[0])
links.new(mix_c.outputs[2], bsdf.inputs['Base Color'])
links.new(mix_met.outputs[0], bsdf.inputs['Metallic'])
links.new(mix_r.outputs[0], bsdf.inputs['Roughness'])
links.new(noise.outputs['Fac'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
{_assign_tail()}"""
        add(
            "patina",
            f"Create a Blender 5.3 oxidized copper shader with matte turquoise patina gathering inside AO crevices (v{i+1}).",
            f"Blender 5.3 için girintilerinde mat turkuaz oksitlenme biriken bakır materyali oluştur (v{i+1}).",
            code, i,
        )

    # 14. Cracked dry desert clay mud (40)
    for i in range(40):
        v_sc = round(rng.uniform(5.0, 11.5), 2)
        code = f"""import bpy

mat = bpy.data.materials.new(name='CrackedClay_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
vor = nodes.new('ShaderNodeTexVoronoi')
vor.feature = 'DISTANCE_TO_EDGE'
vor.inputs['Scale'].default_value = {v_sc}

ramp = nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].position = 0.0
ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
ramp.color_ramp.elements[1].position = 0.10
ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

mix_c = nodes.new('ShaderNodeMix')
mix_c.data_type = 'RGBA'
mix_c.inputs[6].default_value = (0.14, 0.09, 0.055, 1.0)
mix_c.inputs[7].default_value = (0.62, 0.46, 0.30, 1.0)

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.85
bump.inputs['Distance'].default_value = 0.035

links.new(tc.outputs['Object'], vor.inputs['Vector'])
links.new(vor.outputs['Distance'], ramp.inputs['Fac'])
links.new(ramp.outputs['Color'], mix_c.inputs[0])
links.new(mix_c.outputs[2], bsdf.inputs['Base Color'])
links.new(ramp.outputs['Color'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Roughness'].default_value = 0.88
{_assign_tail()}"""
        add(
            "cracked_clay",
            f"Create a Blender 5.3 cracked dry desert clay shader with deep Voronoi fracture grooves and dusty matte look (v{i+1}).",
            f"Blender 5.3 için derin Voronoi çatlaklı kuru çöl kili/toprağı materyali oluştur (v{i+1}).",
            code, i,
        )

    # 15. Brushed satin gold / stainless steel (40)
    mpals = [
        ("satin gold", "saten altın", (0.98, 0.78, 0.28)),
        ("stainless silver", "paslanmaz gümüş çelik", (0.82, 0.84, 0.87)),
        ("warm bronze", "bronz", (0.76, 0.50, 0.24)),
    ]
    for i in range(40):
        en_m, tr_m, rgb = mpals[i % len(mpals)]
        code = f"""import bpy

mat = bpy.data.materials.new(name='BrushedMetal_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
mp = nodes.new('ShaderNodeMapping')
mp.inputs['Scale'].default_value = (3.0, {round(rng.uniform(60.0, 110.0), 1)}, 3.0)

noise = nodes.new('ShaderNodeTexNoise')
noise.inputs['Scale'].default_value = 9.0
noise.inputs['Detail'].default_value = 10.0

map_r = nodes.new('ShaderNodeMapRange')
map_r.inputs['To Min'].default_value = 0.16
map_r.inputs['To Max'].default_value = 0.36

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.08
bump.inputs['Distance'].default_value = 0.003

links.new(tc.outputs['Object'], mp.inputs['Vector'])
links.new(mp.outputs['Vector'], noise.inputs['Vector'])
links.new(noise.outputs['Fac'], map_r.inputs['Value'])
links.new(map_r.outputs['Result'], bsdf.inputs['Roughness'])
links.new(noise.outputs['Fac'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Base Color'].default_value = {_rgba(rgb)}
bsdf.inputs['Metallic'].default_value = 1.0
bsdf.inputs['Specular IOR Level'].default_value = 0.62
{_assign_tail()}"""
        add(
            "brushed_metal",
            f"Create a Blender 5.3 brushed {en_m} metal shader with fine stretched horizontal streaks (v{i+1}).",
            f"Blender 5.3 için ince fırça çizgili mat {tr_m} metal materyali oluştur (v{i+1}).",
            code, i,
        )

    # 16. Blue glacier ice (40)
    for i in range(40):
        code = f"""import bpy

mat = bpy.data.materials.new(name='GlacierIce_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
vor = nodes.new('ShaderNodeTexVoronoi')
vor.feature = 'DISTANCE_TO_EDGE'
vor.inputs['Scale'].default_value = {round(rng.uniform(4.0, 9.0), 2)}

noise = nodes.new('ShaderNodeTexNoise')
noise.inputs['Scale'].default_value = 14.0
noise.inputs['Detail'].default_value = 7.0

map_r = nodes.new('ShaderNodeMapRange')
map_r.inputs['To Min'].default_value = 0.04
map_r.inputs['To Max'].default_value = 0.28

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.22
bump.inputs['Distance'].default_value = 0.015

links.new(tc.outputs['Object'], vor.inputs['Vector'])
links.new(tc.outputs['Object'], noise.inputs['Vector'])
links.new(noise.outputs['Fac'], map_r.inputs['Value'])
links.new(map_r.outputs['Result'], bsdf.inputs['Roughness'])
links.new(vor.outputs['Distance'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Base Color'].default_value = (0.58, 0.80, 0.96, 1.0)
bsdf.inputs['Transmission Weight'].default_value = 0.92
bsdf.inputs['IOR'].default_value = 1.31
bsdf.inputs['Coat Weight'].default_value = 0.30
{_assign_tail()}"""
        add(
            "glacier_ice",
            f"Create a Blender 5.3 blue glacier ice shader with internal Voronoi fractures and frosted roughness (v{i+1}).",
            f"Blender 5.3 için iç çatlaklı ve yarı saydam mavi buzul buzu materyali oluştur (v{i+1}).",
            code, i,
        )

    # 17. Sci-fi dark titanium armor with thin glowing cyan seams (40)
    for i in range(40):
        v_sc = round(rng.uniform(4.5, 8.5), 2)
        em_col = _rgba(rng.choice([(0.06, 0.92, 1.0), (0.14, 1.0, 0.68), (0.28, 0.62, 1.0)]))
        code = f"""import bpy

mat = bpy.data.materials.new(name='SciFiArmor_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
vor = nodes.new('ShaderNodeTexVoronoi')
vor.feature = 'DISTANCE_TO_EDGE'
vor.inputs['Scale'].default_value = {v_sc}

seam_ramp = nodes.new('ShaderNodeValToRGB')
seam_ramp.color_ramp.elements[0].position = 0.0
seam_ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
seam_ramp.color_ramp.elements[1].position = 0.05
seam_ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)

em_mix = nodes.new('ShaderNodeMix')
em_mix.data_type = 'RGBA'
em_mix.inputs[6].default_value = (0.0, 0.0, 0.0, 1.0)
em_mix.inputs[7].default_value = {em_col}

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.45
bump.inputs['Distance'].default_value = 0.015

links.new(tc.outputs['Object'], vor.inputs['Vector'])
links.new(vor.outputs['Distance'], seam_ramp.inputs['Fac'])
links.new(seam_ramp.outputs['Color'], em_mix.inputs[0])
links.new(em_mix.outputs[2], bsdf.inputs['Emission Color'])
links.new(vor.outputs['Distance'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Base Color'].default_value = (0.08, 0.09, 0.11, 1.0)
bsdf.inputs['Metallic'].default_value = 0.92
bsdf.inputs['Roughness'].default_value = 0.30
bsdf.inputs['Emission Strength'].default_value = 12.0
{_assign_tail()}"""
        add(
            "scifi_armor",
            f"Create a Blender 5.3 sci-fi dark titanium panel shader with thin glowing energy seams only on panel edges (v{i+1}).",
            f"Blender 5.3 için sadece ince kenar çizgilerinde ışık yanan koyu titanyum bilim kurgu zırh materyali oluştur (v{i+1}).",
            code, i,
        )

    return items


def main():
    t0 = time.time()
    rng = random.Random(19)
    threading.Thread(target=_hb_loop, daemon=True).start()

    HB_STATE["phase"] = "ensure_blender"
    b_bin = ensure_blender()

    HB_STATE["phase"] = "build_verify_data"
    seen = set()
    if os.path.exists("/content/opd_v2/seen_hashes.txt"):
        seen = {l.strip() for l in open("/content/opd_v2/seen_hashes.txt") if l.strip()}
    eval_hashes = {norm_hash(t["prompt"]) for t in SHADER_PROMPTS}

    raw = [r for r in gen_v19_dataset(rng) if norm_hash(r["prompt"]) not in seen and norm_hash(r["prompt"]) not in eval_hashes]
    print(f"[V19 DATA] generated {len(raw)} index-safe shaders -> live verifying in Blender 5.3.1...", flush=True)

    ver_items = [{"id": f"v19_{i}", "code": r["code"]} for i, r in enumerate(raw)]
    vmap = verify_shader_batch(ver_items, b_bin=b_bin, prefix="v19tr", chunk_size=24, max_workers=6)

    kept = []
    fails = collections.Counter()
    sample_errs = []
    for i, r in enumerate(raw):
        vr = vmap.get(f"v19_{i}", {"ok": False, "err": "missing"})
        if vr.get("ok"):
            kept.append({"cat": r["cat"], "prompt": r["prompt"], "answer": _wrap_py(r["code"])})
        else:
            fails[r["cat"]] += 1
            if len(sample_errs) < 5:
                sample_errs.append((r["cat"], vr.get("err", "")[:220]))

    rej = 1.0 - (len(kept) / max(1, len(raw)))
    print(f"[V19 DATA] verified {len(kept)}/{len(raw)} shaders (reject={rej*100:.1f}%) fails={dict(fails)}", flush=True)
    for se in sample_errs:
        print(f"  [SAMPLE FAIL] {se}", flush=True)
    if rej > 0.05:
        raise RuntimeError(f"v19 dataset verification rejected >5%: {rej*100:.1f}%")

    rng.shuffle(kept)
    with open("/content/v19_train_stats.json", "w") as f:
        json.dump({"total": len(kept), "reject_rate": rej, "cats": dict(collections.Counter(r["cat"] for r in kept))}, f, indent=2)

    # Drive setup & download master_v13_unified
    HB_STATE["phase"] = "drive_dl"
    svc = drive_client()
    sft_root = drive_folder(svc, "blendai-v1-sft")
    rel_root = drive_folder(svc, "blendai-shader-v1", create=True)
    cid = svc.files().list(
        q=f"name='master_v13_unified' and '{sft_root}' in parents and trashed=false",
        fields="files(id)",
    ).execute()["files"][0]["id"]
    ad_v13 = "/content/ad_v13_base"
    os.makedirs(ad_v13, exist_ok=True)
    for fn in ("adapter_model.safetensors", "adapter_config.json"):
        fid = svc.files().list(
            q=f"name='{fn}' and '{cid}' in parents and trashed=false",
            fields="files(id)",
        ).execute()["files"][0]["id"]
        drive_dl(svc, fid, os.path.join(ad_v13, fn))

    # Load model & merge v13 cleanly
    HB_STATE["phase"] = "load_model"
    import torch
    import unsloth  # noqa: F401
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator

    has_bf16 = torch.cuda.is_bf16_supported()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[V19 GPU] {torch.cuda.get_device_name(0)} | VRAM={vram_gb:.1f}GB | bf16={has_bf16}", flush=True)

    max_seq = 1536
    model, processor = FastVisionModel.from_pretrained(
        "unsloth/Qwen3.5-4B",
        max_seq_length=max_seq,
        load_in_4bit=False,
        dtype=(torch.bfloat16 if has_bf16 else None),
        use_gradient_checkpointing="unsloth",
    )
    model = PeftModel.from_pretrained(model, ad_v13).merge_and_unload()

    # Fresh LoRA r=64, alpha=128
    HB_STATE["phase"] = "train"
    lora_cfg = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    tok = getattr(processor, "tokenizer", processor)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "right"
    FastVisionModel.for_training(model)

    ds = Dataset.from_list([
        {
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": SHADER_SYS}]},
                {"role": "user", "content": [{"type": "text", "text": r["prompt"]}]},
                {"role": "assistant", "content": [{"type": "text", "text": r["answer"]}]},
            ]
        }
        for r in kept
    ])
    bs = 4 if vram_gb >= 36 else (2 if vram_gb >= 20 else 1)
    grad_acc = max(1, 16 // bs)

    collator = UnslothVisionDataCollator(
        model, processor, max_seq_length=max_seq, completion_only_loss=True, train_on_responses_only=False,
    )
    out_ckpt = "/content/v19_shader_lora"
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=out_ckpt,
            per_device_train_batch_size=bs,
            gradient_accumulation_steps=grad_acc,
            num_train_epochs=2,
            learning_rate=3e-5,
            lr_scheduler_type="cosine",
            warmup_ratio=0.08,
            weight_decay=0.01,
            logging_steps=10,
            save_strategy="no",
            bf16=has_bf16,
            fp16=not has_bf16,
            optim="adamw_8bit",
            max_length=max_seq,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False,
            report_to="none",
            seed=19,
        ),
        train_dataset=ds,
        data_collator=collator,
        processing_class=tok,
    )
    tr_out = trainer.train()
    print(f"[V19 TRAIN DONE] loss={tr_out.training_loss:.4f} steps={tr_out.global_step}", flush=True)

    os.makedirs(out_ckpt, exist_ok=True)
    model.save_pretrained(out_ckpt)
    processor.save_pretrained(out_ckpt)

    # Full 24-material self-test WITH Cycles AgX renders + sphere-center guards!
    HB_STATE["phase"] = "eval_render"
    FastVisionModel.for_inference(model)
    v19_json = "/content/eval24_v19_shader.json"
    v19_sheet = "/content/v19_contact_sheet.png"
    res19 = run_eval_with_model(
        model, processor, v19_json, b_bin=b_bin, tag="v19_shader",
        batch_size=(6 if vram_gb >= 20 else 3),
        render_dir="/content/v19_renders",
        sheet_png=v19_sheet,
    )
    drive_ul(svc, rel_root, v19_json, "eval24_v19_shader.json")
    drive_ul(svc, rel_root, "/content/v19_train_stats.json", "v19_train_stats.json")
    if os.path.exists(v19_sheet):
        drive_ul(svc, rel_root, v19_sheet, "v19_contact_sheet.png")

    # Upload LoRA
    HB_STATE["phase"] = "upload_lora"
    lora_drv = drive_folder(svc, "v19_shader_lora", rel_root, create=True)
    for fn in os.listdir(out_ckpt):
        fp = os.path.join(out_ckpt, fn)
        if os.path.isfile(fp):
            drive_ul(svc, lora_drv, fp, fn)

    st = res19["stats"]
    print(f"[V19 RESULT] pass={st['total_pass']}/24 (EN={st['en_pass']}/18, TR={st['tr_pass']}/6) loops={st['loops']}", flush=True)

    # If >=20/24 and loops==0, render 512px 4x2 HF Hero Showcase Banner + merge 16-bit!
    if st["total_pass"] >= 20 and st["loops"] == 0:
        HB_STATE["phase"] = "hero_showcase"
        hero_png = "/content/v19_hero_showcase_8.png"
        render_hero_showcase(res19["results"], b_bin=b_bin, out_png=hero_png, max_items=8, render_dir="/content/v19_hero_renders")
        if os.path.exists(hero_png):
            drive_ul(svc, rel_root, hero_png, "v19_hero_showcase_8.png")

        HB_STATE["phase"] = "merge_upload"
        try:
            merged_dir = "/content/BlendAI-4B-Shader-merged"
            os.makedirs(merged_dir, exist_ok=True)
            model.save_pretrained_merged(merged_dir, processor, save_method="merged_16bit")
            merged_drv = drive_folder(svc, "BlendAI-4B-Shader-merged", rel_root, create=True)
            for fn in sorted(os.listdir(merged_dir)):
                fp = os.path.join(merged_dir, fn)
                if os.path.isfile(fp):
                    print(f"[UL] {fn} ({os.path.getsize(fp)/1e6:.1f} MB)...", flush=True)
                    drive_ul(svc, merged_drv, fp, fn)
            print("[V19] Merged 16-bit model uploaded to Drive blendai-shader-v1/BlendAI-4B-Shader-merged/", flush=True)
        except Exception as e:
            print(f"[MERGE WARN] {e}", flush=True)

    HB_STOP.set()
    print(f"[V19 ALL DONE] elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
