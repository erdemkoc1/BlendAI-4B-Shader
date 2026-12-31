"""train_v20_polish_20plus.py — Surgical 1-epoch polish on top of v19_shader_lora to hit >=20/24 (loops=0).

Targets the exact 5 tiny API slips seen in v19 (17/24 -> goal >=20/24):
  1. ShaderNodeTexWave: wave.inputs['Distortion'].default_value (never wave.distortion)
  2. Never link 'Vector' into AmbientOcclusion or LayerWeight
  3. ShaderNodeTexBrick: outputs['Color'] / outputs['Fac'] (never outputs['Normal'])
  4. ShaderNodeMix(data_type='RGBA'): inputs[0], inputs[6], inputs[7], outputs[2]
  5. Never invent ShaderNodeNewProperty — use ShaderNodeNewGeometry + Noise + Voronoi + AO

Trains 1 clean epoch (LoRA r=32, alpha=64, lr=1.5e-5) on ~200 strictly unseen, live-Blender-5.3.1-verified
shaders (re-balanced across marble, oak, mossy granite, brick, car paint, rusted metal, and anchor families).
When pass >= 20/24 and loops == 0: renders 512x512 4x2 HF Hero Showcase Banner + merges 16-bit to Drive!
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


def gen_v20_dataset(rng: random.Random) -> list[dict]:
    items = []

    def add(cat, p_en, p_tr, code, i):
        items.append({"cat": cat, "prompt": p_tr if (i % 2 == 1) else p_en, "code": code})

    # 1. Marble (fixes wave.inputs['Distortion']) (30)
    for i in range(30):
        base_c, vein_c = rng.choice([
            ((0.88, 0.87, 0.85), (0.18, 0.20, 0.24)),
            ((0.04, 0.04, 0.05), (0.94, 0.72, 0.22)),
            ((0.10, 0.24, 0.18), (0.80, 0.90, 0.82)),
        ])
        w_sc = round(rng.uniform(2.4, 5.4), 2)
        dist = round(rng.uniform(5.5, 11.5), 1)
        code = f"""import bpy

mat = bpy.data.materials.new(name='PolishMarble_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
wave = nodes.new('ShaderNodeTexWave')
wave.wave_type = 'BANDS'
wave.bands_direction = 'DIAGONAL'
wave.wave_profile = 'SIN'
wave.inputs['Scale'].default_value = {w_sc}
wave.inputs['Distortion'].default_value = {dist}
wave.inputs['Detail'].default_value = 9.0

ramp = nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].position = 0.0
ramp.color_ramp.elements[0].color = {_rgba(vein_c)}
ramp.color_ramp.elements[1].position = 0.22
ramp.color_ramp.elements[1].color = {_rgba(base_c)}

map_r = nodes.new('ShaderNodeMapRange')
map_r.inputs['To Min'].default_value = 0.06
map_r.inputs['To Max'].default_value = 0.14

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.05
bump.inputs['Distance'].default_value = 0.005

links.new(tc.outputs['Object'], wave.inputs['Vector'])
links.new(wave.outputs['Fac'], ramp.inputs['Fac'])
links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])
links.new(wave.outputs['Fac'], map_r.inputs['Value'])
links.new(map_r.outputs['Result'], bsdf.inputs['Roughness'])
links.new(wave.outputs['Fac'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Coat Weight'].default_value = 0.85
bsdf.inputs['IOR'].default_value = 1.52
{_assign_tail()}"""
        add(
            "marble_v20",
            f"Create a Blender 5.3 polished veined marble shader with smooth diagonal mineral waves (p20_{i+1}).",
            f"Blender 5.3 için diyagonal damarlı parlak cilalı mermer prosedürel materyali oluştur (p20_{i+1}).",
            code, i,
        )

    # 2. Wood planks/grain (no Vector into AO/LW) (30)
    for i in range(30):
        c1, c2 = rng.choice([
            ((0.28, 0.16, 0.07), (0.56, 0.36, 0.18)),
            ((0.18, 0.09, 0.04), (0.40, 0.22, 0.11)),
        ])
        code = f"""import bpy

mat = bpy.data.materials.new(name='PolishOak_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
mp = nodes.new('ShaderNodeMapping')
mp.inputs['Scale'].default_value = (1.6, {round(rng.uniform(8.0, 14.0), 1)}, 1.6)

wave = nodes.new('ShaderNodeTexWave')
wave.wave_type = 'RINGS'
wave.inputs['Scale'].default_value = 3.2
wave.inputs['Distortion'].default_value = 6.0
wave.inputs['Detail'].default_value = 7.0

noise = nodes.new('ShaderNodeTexNoise')
noise.inputs['Scale'].default_value = 28.0
noise.inputs['Detail'].default_value = 6.0

ramp = nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].position = 0.18
ramp.color_ramp.elements[0].color = {_rgba(c1)}
ramp.color_ramp.elements[1].position = 0.82
ramp.color_ramp.elements[1].color = {_rgba(c2)}

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.26
bump.inputs['Distance'].default_value = 0.008

links.new(tc.outputs['Object'], mp.inputs['Vector'])
links.new(mp.outputs['Vector'], wave.inputs['Vector'])
links.new(mp.outputs['Vector'], noise.inputs['Vector'])
links.new(wave.outputs['Fac'], ramp.inputs['Fac'])
links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])
links.new(wave.outputs['Fac'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Roughness'].default_value = 0.52
bsdf.inputs['Coat Weight'].default_value = 0.10
{_assign_tail()}"""
        add(
            "wood_v20",
            f"Create a Blender 5.3 weathered wood plank shader with stretched ring grain and subtle bump (p20_{i+1}).",
            f"Blender 5.3 için doğal damar dokulu eskitilmiş ahşap materyali oluştur (p20_{i+1}).",
            code, i,
        )

    # 3. Mossy granite / wet stone (index-safe Mix RGBA inputs[6]/[7] & outputs[2]) (30)
    for i in range(30):
        rk = round(rng.uniform(0.15, 0.26), 2)
        mg = round(rng.uniform(0.28, 0.44), 2)
        code = f"""import bpy

mat = bpy.data.materials.new(name='PolishMossStone_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
geo = nodes.new('ShaderNodeNewGeometry')
sep = nodes.new('ShaderNodeSeparateXYZ')

rock_n = nodes.new('ShaderNodeTexNoise')
rock_n.inputs['Scale'].default_value = 15.0
rock_n.inputs['Detail'].default_value = 11.0

moss_n = nodes.new('ShaderNodeTexNoise')
moss_n.inputs['Scale'].default_value = {round(rng.uniform(4.0, 8.5), 2)}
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
mix_c.inputs[6].default_value = {_rgba((rk, rk, rk*1.04))}
mix_c.inputs[7].default_value = {_rgba((mg*0.32, mg, mg*0.20))}

mix_r = nodes.new('ShaderNodeMix')
mix_r.data_type = 'FLOAT'
mix_r.inputs[2].default_value = 0.58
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
            "moss_v20",
            f"Create a Blender 5.3 dark granite boulder shader with patchy green moss on upward faces (p20_{i+1}).",
            f"Blender 5.3 için üst yüzeyleri yeşil yosun tutmuş ıslak taş duvar materyali oluştur (p20_{i+1}).",
            code, i,
        )

    # 4. Terracotta brick (uses valid outputs['Color'] and outputs['Fac']) (30)
    for i in range(30):
        sc = round(rng.uniform(3.4, 6.0), 2)
        code = f"""import bpy

mat = bpy.data.materials.new(name='PolishBrick_{i+1}')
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
brick.inputs['Color1'].default_value = (0.58, 0.20, 0.11, 1.0)
brick.inputs['Color2'].default_value = (0.38, 0.13, 0.07, 1.0)
brick.inputs['Mortar'].default_value = (0.72, 0.70, 0.65, 1.0)

noise = nodes.new('ShaderNodeTexNoise')
noise.inputs['Scale'].default_value = 28.0
noise.inputs['Detail'].default_value = 8.0

mix_h = nodes.new('ShaderNodeMix')
mix_h.data_type = 'FLOAT'
mix_h.inputs[0].default_value = 0.28

map_r = nodes.new('ShaderNodeMapRange')
map_r.inputs['To Min'].default_value = 0.70
map_r.inputs['To Max'].default_value = 0.94

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.56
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
            "brick_v20",
            f"Create a Blender 5.3 terracotta red brick wall shader with rough light mortar and bump (p20_{i+1}).",
            f"Blender 5.3 için açık gri derzli kırmızı tuğla duvar prosedürel materyali oluştur (p20_{i+1}).",
            code, i,
        )

    # 5. Iridescent car paint (no Vector into LayerWeight!) (30)
    for i in range(30):
        c1, c2 = rng.choice([
            ((0.30, 0.06, 0.50), (0.04, 0.66, 0.64)),
            ((0.05, 0.12, 0.48), (0.06, 0.70, 0.78)),
            ((0.52, 0.04, 0.08), (0.88, 0.58, 0.12)),
        ])
        code = f"""import bpy

mat = bpy.data.materials.new(name='PolishPearlPaint_{i+1}')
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

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.04
bump.inputs['Distance'].default_value = 0.002

links.new(tc.outputs['Object'], flake.inputs['Vector'])
links.new(lw.outputs['Facing'], mix_c.inputs[0])
links.new(mix_c.outputs[2], bsdf.inputs['Base Color'])
links.new(flake.outputs['Distance'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Metallic'].default_value = 0.88
bsdf.inputs['Roughness'].default_value = 0.20
bsdf.inputs['Coat Weight'].default_value = 1.0
bsdf.inputs['Coat Roughness'].default_value = 0.03
{_assign_tail()}"""
        add(
            "carpaint_v20",
            f"Create a Blender 5.3 iridescent pearlescent car paint shader with viewing-angle color shift and clearcoat (p20_{i+1}).",
            f"Blender 5.3 için açıya göre renk değiştiren sedefli parlak araç boyası materyali oluştur (p20_{i+1}).",
            code, i,
        )

    # 6. Rusted red/green painted metal (no ShaderNodeNewProperty!) (30)
    for i in range(30):
        pc = rng.choice([(0.62, 0.08, 0.06), (0.12, 0.28, 0.12)])
        code = f"""import bpy

mat = bpy.data.materials.new(name='PolishRustedMetal_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
noise = nodes.new('ShaderNodeTexNoise')
noise.inputs['Scale'].default_value = {round(rng.uniform(4.5, 9.5), 2)}
noise.inputs['Detail'].default_value = 11.0
noise.inputs['Roughness'].default_value = 0.74

fine = nodes.new('ShaderNodeTexNoise')
fine.inputs['Scale'].default_value = 40.0
fine.inputs['Detail'].default_value = 8.0

ramp = nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].position = 0.42
ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
ramp.color_ramp.elements[1].position = 0.54
ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

mix_c = nodes.new('ShaderNodeMix')
mix_c.data_type = 'RGBA'
mix_c.inputs[6].default_value = (0.34, 0.10, 0.03, 1.0)
mix_c.inputs[7].default_value = {_rgba(pc)}

mix_r = nodes.new('ShaderNodeMix')
mix_r.data_type = 'FLOAT'
mix_r.inputs[2].default_value = 0.88
mix_r.inputs[3].default_value = 0.28

mix_m = nodes.new('ShaderNodeMix')
mix_m.data_type = 'FLOAT'
mix_m.inputs[2].default_value = 0.18
mix_m.inputs[3].default_value = 0.84

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.46
bump.inputs['Distance'].default_value = 0.02

links.new(tc.outputs['Object'], noise.inputs['Vector'])
links.new(tc.outputs['Object'], fine.inputs['Vector'])
links.new(noise.outputs['Fac'], ramp.inputs['Fac'])
links.new(ramp.outputs['Color'], mix_c.inputs[0])
links.new(ramp.outputs['Color'], mix_r.inputs[0])
links.new(ramp.outputs['Color'], mix_m.inputs[0])
links.new(mix_c.outputs[2], bsdf.inputs['Base Color'])
links.new(mix_r.outputs[0], bsdf.inputs['Roughness'])
links.new(mix_m.outputs[0], bsdf.inputs['Metallic'])
links.new(fine.outputs['Fac'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
{_assign_tail()}"""
        add(
            "rust_v20",
            f"Create a Blender 5.3 chipped painted steel shader with matte orange-brown rust patches (p20_{i+1}).",
            f"Blender 5.3 için paslanmış ve kenarları soyulmuş eski boyalı metal materyali oluştur (p20_{i+1}).",
            code, i,
        )

    # 7. Anchor set (lava, gold, ice, clay, patina — keeps all v19 winners sharp!) (30)
    for i in range(30):
        kind = i % 3
        if kind == 0:
            code = f"""import bpy

mat = bpy.data.materials.new(name='AnchorLava_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
vor = nodes.new('ShaderNodeTexVoronoi')
vor.feature = 'DISTANCE_TO_EDGE'
vor.inputs['Scale'].default_value = {round(rng.uniform(4.5, 8.0), 2)}

ramp = nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].position = 0.0
ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
ramp.color_ramp.elements[1].position = 0.07
ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)

mix_em = nodes.new('ShaderNodeMix')
mix_em.data_type = 'RGBA'
mix_em.inputs[6].default_value = (0.0, 0.0, 0.0, 1.0)
mix_em.inputs[7].default_value = (1.0, 0.28, 0.02, 1.0)

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.65
bump.inputs['Distance'].default_value = 0.025

links.new(tc.outputs['Object'], vor.inputs['Vector'])
links.new(vor.outputs['Distance'], ramp.inputs['Fac'])
links.new(ramp.outputs['Color'], mix_em.inputs[0])
links.new(mix_em.outputs[2], bsdf.inputs['Emission Color'])
links.new(vor.outputs['Distance'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Base Color'].default_value = (0.05, 0.05, 0.055, 1.0)
bsdf.inputs['Roughness'].default_value = 0.88
bsdf.inputs['Emission Strength'].default_value = 16.0
{_assign_tail()}"""
            add("anchor_lava", f"Create dark cracked basalt with glowing orange magma fissures (a20_{i+1}).", f"Çatlaklarından turuncu lav parlayan koyu volkanik kaya materyali (a20_{i+1}).", code, i)
        elif kind == 1:
            code = f"""import bpy

mat = bpy.data.materials.new(name='AnchorGold_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
mp = nodes.new('ShaderNodeMapping')
mp.inputs['Scale'].default_value = (3.0, 85.0, 3.0)
noise = nodes.new('ShaderNodeTexNoise')
noise.inputs['Scale'].default_value = 9.0
noise.inputs['Detail'].default_value = 10.0

map_r = nodes.new('ShaderNodeMapRange')
map_r.inputs['To Min'].default_value = 0.16
map_r.inputs['To Max'].default_value = 0.34

bump = nodes.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.08
bump.inputs['Distance'].default_value = 0.003

links.new(tc.outputs['Object'], mp.inputs['Vector'])
links.new(mp.outputs['Vector'], noise.inputs['Vector'])
links.new(noise.outputs['Fac'], map_r.inputs['Value'])
links.new(map_r.outputs['Result'], bsdf.inputs['Roughness'])
links.new(noise.outputs['Fac'], bump.inputs['Height'])
links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Base Color'].default_value = (0.98, 0.78, 0.28, 1.0)
bsdf.inputs['Metallic'].default_value = 1.0
{_assign_tail()}"""
            add("anchor_gold", f"Create brushed satin gold metal with directional streaks (a20_{i+1}).", f"Fırçalanmış saten altın metal materyali (a20_{i+1}).", code, i)
        else:
            code = f"""import bpy

mat = bpy.data.materials.new(name='AnchorClay_{i+1}')
mat.use_nodes = True
nt = mat.node_tree
nodes = nt.nodes
links = nt.links
bsdf = nodes.get('Principled BSDF')

tc = nodes.new('ShaderNodeTexCoord')
vor = nodes.new('ShaderNodeTexVoronoi')
vor.feature = 'DISTANCE_TO_EDGE'
vor.inputs['Scale'].default_value = {round(rng.uniform(5.5, 10.0), 2)}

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
            add("anchor_clay", f"Create cracked dry desert clay mud with Voronoi grooves (a20_{i+1}).", f"Çatlak kuru çöl kili materyali (a20_{i+1}).", code, i)

    return items


def _dl_folder(svc, parent_id, name, dst_dir):
    cid = svc.files().list(
        q=f"name='{name}' and '{parent_id}' in parents and trashed=false",
        fields="files(id)",
    ).execute()["files"][0]["id"]
    os.makedirs(dst_dir, exist_ok=True)
    for fn in ("adapter_model.safetensors", "adapter_config.json"):
        fid = svc.files().list(
            q=f"name='{fn}' and '{cid}' in parents and trashed=false",
            fields="files(id)",
        ).execute()["files"][0]["id"]
        drive_dl(svc, fid, os.path.join(dst_dir, fn))


def main():
    t0 = time.time()
    rng = random.Random(20)
    threading.Thread(target=_hb_loop, daemon=True).start()

    HB_STATE["phase"] = "ensure_blender"
    b_bin = ensure_blender()

    HB_STATE["phase"] = "verify_data"
    seen = set()
    if os.path.exists("/content/opd_v2/seen_hashes.txt"):
        seen = {l.strip() for l in open("/content/opd_v2/seen_hashes.txt") if l.strip()}
    eval_hashes = {norm_hash(t["prompt"]) for t in SHADER_PROMPTS}
    raw = [r for r in gen_v20_dataset(rng) if norm_hash(r["prompt"]) not in seen and norm_hash(r["prompt"]) not in eval_hashes]
    vmap = verify_shader_batch([{"id": f"v20_{i}", "code": r["code"]} for i, r in enumerate(raw)], b_bin=b_bin, prefix="v20tr", chunk_size=24, max_workers=6)
    kept = [{"cat": r["cat"], "prompt": r["prompt"], "answer": _wrap_py(r["code"])} for i, r in enumerate(raw) if vmap.get(f"v20_{i}", {}).get("ok")]
    print(f"[V20 DATA] verified {len(kept)}/{len(raw)} targeted polish shaders", flush=True)
    if len(kept) < int(0.9 * len(raw)):
        raise RuntimeError(f"v20 template verification too low: {len(kept)}/{len(raw)}")
    rng.shuffle(kept)

    HB_STATE["phase"] = "drive_dl"
    svc = drive_client()
    sft_root = drive_folder(svc, "blendai-v1-sft")
    rel_root = drive_folder(svc, "blendai-shader-v1", create=True)
    _dl_folder(svc, sft_root, "master_v13_unified", "/content/ad_v13")
    _dl_folder(svc, rel_root, "v19_shader_lora", "/content/ad_v19")

    HB_STATE["phase"] = "load_train"
    import torch
    import unsloth  # noqa: F401
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator

    has_bf16 = torch.cuda.is_bf16_supported()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    max_seq = 1536
    model, processor = FastVisionModel.from_pretrained(
        "unsloth/Qwen3.5-4B",
        max_seq_length=max_seq,
        load_in_4bit=False,
        dtype=(torch.bfloat16 if has_bf16 else None),
        use_gradient_checkpointing="unsloth",
    )
    model = PeftModel.from_pretrained(model, "/content/ad_v13").merge_and_unload()
    model = PeftModel.from_pretrained(model, "/content/ad_v19").merge_and_unload()

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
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
    out_ckpt = "/content/v20_shader_lora"
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=out_ckpt,
            per_device_train_batch_size=bs,
            gradient_accumulation_steps=grad_acc,
            num_train_epochs=1,
            learning_rate=1.5e-5,
            lr_scheduler_type="cosine",
            warmup_ratio=0.1,
            weight_decay=0.01,
            logging_steps=5,
            save_strategy="no",
            bf16=has_bf16,
            fp16=not has_bf16,
            optim="adamw_8bit",
            max_length=max_seq,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False,
            report_to="none",
            seed=20,
        ),
        train_dataset=ds,
        data_collator=collator,
        processing_class=tok,
    )
    tr_out = trainer.train()
    print(f"[V20 TRAIN DONE] loss={tr_out.training_loss:.4f} steps={tr_out.global_step}", flush=True)
    os.makedirs(out_ckpt, exist_ok=True)
    model.save_pretrained(out_ckpt)
    processor.save_pretrained(out_ckpt)

    HB_STATE["phase"] = "eval_render"
    FastVisionModel.for_inference(model)
    v20_json = "/content/eval24_v20_shader.json"
    v20_sheet = "/content/v20_contact_sheet.png"
    res20 = run_eval_with_model(
        model, processor, v20_json, b_bin=b_bin, tag="v20_shader",
        batch_size=(6 if vram_gb >= 20 else 3),
        render_dir="/content/v20_renders",
        sheet_png=v20_sheet,
    )
    drive_ul(svc, rel_root, v20_json, "eval24_v20_shader.json")
    if os.path.exists(v20_sheet):
        drive_ul(svc, rel_root, v20_sheet, "v20_contact_sheet.png")

    lora_drv = drive_folder(svc, "v20_shader_lora", rel_root, create=True)
    for fn in os.listdir(out_ckpt):
        fp = os.path.join(out_ckpt, fn)
        if os.path.isfile(fp):
            drive_ul(svc, lora_drv, fp, fn)

    st = res20["stats"]
    print(f"[V20 RESULT] pass={st['total_pass']}/24 (EN={st['en_pass']}/18, TR={st['tr_pass']}/6) loops={st['loops']}", flush=True)

    if st["total_pass"] >= 20 and st["loops"] == 0:
        HB_STATE["phase"] = "hero_showcase"
        hero_png = "/content/v20_hero_showcase_8.png"
        render_hero_showcase(res20["results"], b_bin=b_bin, out_png=hero_png, max_items=8, render_dir="/content/v20_hero_renders")
        if os.path.exists(hero_png):
            drive_ul(svc, rel_root, hero_png, "v20_hero_showcase_8.png")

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
        except Exception as e:
            print(f"[MERGE WARN] {e}", flush=True)

    HB_STOP.set()
    print(f"[V20 ALL DONE] elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
