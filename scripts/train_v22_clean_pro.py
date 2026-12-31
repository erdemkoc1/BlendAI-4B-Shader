"""train_v22_clean_pro.py — BlendAI-4B-Shader-Pro (SINGLE clean LoRA directly on pure unsloth/Qwen3.5-4B).

Fixes v21 collapse (1/40) caused by 4-deep LoRA stacking in fp16 + system prompt switch:
  - Starts PURE from `unsloth/Qwen3.5-4B` (NO v13, NO v19, NO v20 merge chain!).
  - ONE single fresh LoRA r=64, alpha=128 trained 2 clean epochs with `PRO_SYS` from step 0.
  - Unified ~760-row live-Blender-5.3.1-verified dataset (0% overlap with seen_hashes & eval_pro_40):
      * 560+ Procedural PBR Shaders across ALL 17 families (upgraded to multi-mesh `selected_objects`
        + UV-aware Brick/Checker + index-safe ShaderNodeMix RGBA inputs[6]/[7] outputs[2])
      * 96 In-Place Existing Material Edits (metallic/roughness, clearcoat, matte/dark, Noise+Bump)
      * 96 Studio LookDev Lighting & World Atmosphere Presets (3-point, dramatic rim, golden hour sky)
  - Full 40-test eval (`eval_pro_40.py`): 24 Shader Balls + 8 Real Non-Sphere/GLB Meshes + 8 LookDev.
  - Uploads standalone single LoRA + (if gates pass) merged 16-bit model to Drive `blendai-release-pro/`.
"""
import collections
import json
import os
import random
import subprocess
import sys
import threading
import time

sys.path.insert(0, "/content/opd_v2")
from eval_pro_40 import (  # noqa: E402
    LOOKDEV_CASES,
    PRO_SYS,
    REAL_MESH_CASES,
    run_eval_40,
)
from eval_shader_24 import SHADER_PROMPTS  # noqa: E402
from rft_v10_onpolicy import (  # noqa: E402
    drive_client,
    drive_folder,
    drive_ul,
    ensure_blender,
)
from train_v11_3dcode import norm_hash  # noqa: E402
from train_v19_master_shader import gen_v19_dataset  # noqa: E402

HB_STOP = threading.Event()
HB_STATE = {"phase": "init", "t0": time.time()}


def _hb_loop():
    while not HB_STOP.wait(30.0):
        print(f"[HB] phase={HB_STATE['phase']} elapsed={time.time()-HB_STATE['t0']:.0f}s", flush=True)


def _wrap_py(code: str) -> str:
    return f"```python\n{code.strip()}\n```"


def _assign_multi_block() -> str:
    return """targets = [o for o in bpy.context.selected_objects if o.type == 'MESH']
if not targets and bpy.context.active_object and bpy.context.active_object.type == 'MESH':
    targets = [bpy.context.active_object]
if not targets:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.0)
    targets = [bpy.context.active_object]
for obj in targets:
    if len(obj.data.materials) == 0:
        obj.data.materials.append(mat)
    else:
        obj.data.materials[0] = mat"""


def _upgrade_shader_code(code: str, cat: str) -> str:
    old_tail = """obj = bpy.context.active_object
if obj is None or obj.type != 'MESH':
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.0)
    obj = bpy.context.active_object
if len(obj.data.materials) == 0:
    obj.data.materials.append(mat)
else:
    obj.data.materials[0] = mat"""
    if old_tail in code:
        code = code.replace(old_tail, _assign_multi_block())
    # Make 2D pattern nodes (Brick, Checker) use UV coordinates so they never stretch on cylinders/columns!
    if cat in ("brick", "carbon_fiber") or "ShaderNodeTexBrick" in code or "ShaderNodeTexChecker" in code:
        code = code.replace("tc.outputs['Object'], brick.inputs['Vector']", "tc.outputs['UV'], brick.inputs['Vector']")
        code = code.replace("tc.outputs['Object'], mp.inputs['Vector']", "tc.outputs['UV'], mp.inputs['Vector']")
    return code


def gen_v22_edits_and_lights(rng: random.Random) -> list[dict]:
    items = []

    def add(cat, p_en, p_tr, code, setup, assert_code, i):
        items.append({
            "cat": cat,
            "prompt": p_tr if (i % 3 == 2) else p_en,
            "code": code,
            "setup": setup,
            "assert": assert_code,
        })

    edit_setup = "import bpy\nbpy.ops.mesh.primitive_cube_add()\no=bpy.context.active_object\nm=bpy.data.materials.new('ExistingMat'); m.use_nodes=True\nnt=m.node_tree; b=nt.nodes['Principled BSDF']\nn=nt.nodes.new('ShaderNodeTexNoise'); nt.links.new(n.outputs['Color'], b.inputs['Base Color'])\no.data.materials.append(m); o.select_set(True)\n"
    for i in range(32):
        met = round(rng.uniform(0.75, 1.0), 2)
        rgh = round(rng.uniform(0.18, 0.88), 2)
        code = f"""import bpy

obj = bpy.context.active_object
if obj and obj.type == 'MESH' and obj.data.materials and obj.data.materials[0]:
    mat = obj.data.materials[0]
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    if bsdf:
        bsdf.inputs['Metallic'].default_value = {met}
        bsdf.inputs['Roughness'].default_value = {rgh}"""
        add(
            "edit_mr",
            f"Modify the existing material on the active mesh in place: set Metallic={met} and Roughness={rgh} without deleting its existing nodes (v22e_{i+1}).",
            f"Seçili aktif objenin mevcut materyalini silmeden Metallic={met} ve Roughness={rgh} olarak güncelle (v22e_{i+1}).",
            code, edit_setup, "assert any(n.type=='TEX_NOISE' for n in bpy.context.active_object.data.materials[0].node_tree.nodes)\n", i,
        )
    for i in range(32):
        cw = round(rng.uniform(0.75, 1.0), 2)
        cr = round(rng.uniform(0.02, 0.08), 2)
        code = f"""import bpy

obj = bpy.context.active_object
if obj and obj.type == 'MESH' and obj.data.materials and obj.data.materials[0]:
    mat = obj.data.materials[0]
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    if bsdf:
        bsdf.inputs['Coat Weight'].default_value = {cw}
        bsdf.inputs['Coat Roughness'].default_value = {cr}"""
        add(
            "edit_coat",
            f"Update the active mesh's existing material in place with glossy clearcoat (Coat Weight={cw}, Coat Roughness={cr}) keeping Base Color link intact (v22e_{i+1}).",
            f"Mevcut materyalin bağlantılarını koruyarak parlak vernik ekle (Coat Weight={cw}, Coat Roughness={cr}) (v22e_{i+1}).",
            code, edit_setup, "assert bpy.context.active_object.data.materials[0].node_tree.nodes['Principled BSDF'].inputs['Base Color'].is_linked\n", i,
        )
    for i in range(32):
        sc = round(rng.uniform(16.0, 48.0), 1)
        st = round(rng.uniform(0.14, 0.45), 2)
        code = f"""import bpy

obj = bpy.context.active_object
if obj and obj.type == 'MESH' and obj.data.materials and obj.data.materials[0]:
    mat = obj.data.materials[0]
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get('Principled BSDF')
    if bsdf:
        tc = nt.nodes.new('ShaderNodeTexCoord')
        ns = nt.nodes.new('ShaderNodeTexNoise')
        ns.inputs['Scale'].default_value = {sc}
        ns.inputs['Detail'].default_value = 8.0
        bp = nt.nodes.new('ShaderNodeBump')
        bp.inputs['Strength'].default_value = {st}
        bp.inputs['Distance'].default_value = 0.01
        nt.links.new(tc.outputs['Object'], ns.inputs['Vector'])
        nt.links.new(ns.outputs['Fac'], bp.inputs['Height'])
        nt.links.new(bp.outputs['Normal'], bsdf.inputs['Normal'])"""
        add(
            "edit_bump",
            f"Add procedural Noise + Bump (scale={sc}, strength={st}) to the existing material's Normal socket without replacing the material (v22e_{i+1}).",
            f"Mevcut materyali değiştirmeden Normal girişine gürültü bump (scale={sc}, strength={st}) ekle (v22e_{i+1}).",
            code, edit_setup, "assert bpy.context.active_object.data.materials[0].node_tree.nodes['Principled BSDF'].inputs['Normal'].is_linked\n", i,
        )

    l_setup = "import bpy\nbpy.ops.mesh.primitive_monkey_add()\n"
    for i in range(32):
        ek = rng.choice([220.0, 280.0, 340.0])
        code = f"""import bpy

scene = bpy.context.scene
world = scene.world or bpy.data.worlds.new('LookDevWorld')
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get('Background')
if bg:
    bg.inputs['Color'].default_value = (0.045, 0.05, 0.06, 1.0)
    bg.inputs['Strength'].default_value = 0.7

for name, loc, energy, size, col in [
    ('Key', (3.0, -3.0, 4.0), {ek}, 2.4, (1.0, 0.96, 0.90)),
    ('Fill', (-3.5, -2.2, 2.2), {round(ek*0.42, 1)}, 3.0, (0.80, 0.90, 1.0)),
    ('Rim', (0.0, 3.6, 3.4), {round(ek*0.72, 1)}, 2.0, (1.0, 0.98, 0.95)),
]:
    ld = bpy.data.lights.new(name, 'AREA')
    ld.energy = energy
    ld.size = size
    ld.color = col
    lo = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(lo)
    lo.location = loc"""
        add(
            "light_studio",
            f"Set up a 3-point Area softbox studio lighting rig (Key={ek}, Fill, Rim) with dark neutral World background in Blender 5.3 without deleting meshes (v22l_{i+1}).",
            f"Mevcut objeleri silmeden Blender 5.3 için 3 noktalı stüdyo Area ışık düzeneği (Key, Fill, Rim) ve koyu arka plan kur (v22l_{i+1}).",
            code, l_setup, "assert len([o for o in bpy.data.objects if o.type=='LIGHT' and o.data.type=='AREA'])>=3\n", i,
        )
    for i in range(32):
        code = f"""import bpy

scene = bpy.context.scene
world = scene.world or bpy.data.worlds.new('MoodyWorld')
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get('Background')
if bg:
    bg.inputs['Color'].default_value = (0.02, 0.025, 0.035, 1.0)
    bg.inputs['Strength'].default_value = 0.3

for name, loc, energy, size in [
    ('RimBack', (0.4, 3.5, 2.8), {rng.choice([320.0, 420.0, 500.0])}, 1.6),
    ('SoftFill', (-3.2, -2.5, 1.8), 65.0, 3.2),
]:
    ld = bpy.data.lights.new(name, 'AREA')
    ld.energy = energy
    ld.size = size
    lo = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(lo)
    lo.location = loc"""
        add(
            "light_rim",
            f"Create a dramatic high-contrast rim-light LookDev setup with dark moody World in Blender 5.3 without removing existing meshes (v22l_{i+1}).",
            f"Mevcut objeleri silmeden Blender 5.3 için güçlü rim ışıklı koyu dramatik stüdyo aydınlatması kur (v22l_{i+1}).",
            code, l_setup, "assert len([o for o in bpy.data.objects if o.type=='LIGHT'])>=2\n", i,
        )
    for i in range(32):
        elev = round(rng.uniform(0.12, 0.32), 2)
        code = f"""import bpy
import math

scene = bpy.context.scene
world = scene.world or bpy.data.worlds.new('GoldenWorld')
scene.world = world
world.use_nodes = True
nt = world.node_tree
nodes = nt.nodes
links = nt.links
sky = nodes.new('ShaderNodeTexSky')
sky.sky_type = 'PREETHAM'
sky.sun_elevation = {elev}
bg = nodes.get('Background') or nodes.new('ShaderNodeBackground')
out = nodes.get('World Output') or nodes.new('ShaderNodeOutputWorld')
links.new(sky.outputs['Color'], bg.inputs['Color'])
bg.inputs['Strength'].default_value = 0.8
links.new(bg.outputs['Background'], out.inputs['Surface'])

ld = bpy.data.lights.new('GoldenSun', 'SUN')
ld.energy = 3.5
ld.color = (1.0, 0.78, 0.52)
lo = bpy.data.objects.new('GoldenSun', ld)
bpy.context.collection.objects.link(lo)
lo.rotation_euler = (math.radians(72.0), 0.0, math.radians(35.0))"""
        add(
            "light_sky",
            f"Set up a warm golden-hour LookDev lighting rig with a low Sun light and World Sky Texture in Blender 5.3 without deleting meshes (v22l_{i+1}).",
            f"Mevcut objeleri silmeden Blender 5.3 için sıcak gün batımı Sun ışığı ve Sky Texture dünyası kur (v22l_{i+1}).",
            code, l_setup, "assert any(o.type=='LIGHT' and o.data.type=='SUN' for o in bpy.data.objects)\nassert any(n.type=='TEX_SKY' for n in bpy.context.scene.world.node_tree.nodes)\n", i,
        )

    return items


def _verify_sub(inp_j, out_j):
    import bpy
    import traceback
    items = json.load(open(inp_j))
    res = []
    for it in items:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        ok = False
        err = ""
        try:
            ns = {}
            exec(compile(it["setup"], "<setup>", "exec"), ns, ns)
            exec(compile(it["code"], "<code>", "exec"), ns, ns)
            if it.get("assert"):
                exec(compile(it["assert"], "<assert>", "exec"), ns, ns)
            # Check Blender 5.3 ShaderNodeMix RGBA socket-index guard on any created materials
            for mat in bpy.data.materials:
                if mat.use_nodes and mat.node_tree:
                    for n in mat.node_tree.nodes:
                        if n.type == "MIX" and getattr(n, "data_type", "") == "RGBA":
                            if n.outputs[0].is_linked and not n.outputs[2].is_linked:
                                raise RuntimeError("ShaderNodeMix RGBA output bug")
            ok = True
        except Exception:
            err = traceback.format_exc()[-300:]
        res.append({"id": it["id"], "ok": ok, "err": err})
    json.dump(res, open(out_j, "w"))


def main():
    t0 = time.time()
    rng = random.Random(22)
    threading.Thread(target=_hb_loop, daemon=True).start()

    HB_STATE["phase"] = "ensure_blender"
    b_bin = ensure_blender()

    HB_STATE["phase"] = "build_verify_data"
    seen = set()
    if os.path.exists("/content/opd_v2/seen_hashes.txt"):
        seen = {l.strip() for l in open("/content/opd_v2/seen_hashes.txt") if l.strip()}
    eval_h = {norm_hash(t["prompt"]) for t in SHADER_PROMPTS} | {norm_hash(c[2]) for c in REAL_MESH_CASES} | {norm_hash(t["prompt"]) for t in LOOKDEV_CASES}

    # Subsample 34/family (~578 shaders) from v19 upgraded to multi-mesh + UV-safe Brick/Checker!
    sh_setup = "import bpy\nbpy.ops.mesh.primitive_cube_add(location=(0,0,0)); o1=bpy.context.active_object\nbpy.ops.mesh.primitive_cylinder_add(location=(2,0,0)); o2=bpy.context.active_object\no1.select_set(True); o2.select_set(True); bpy.context.view_layer.objects.active=o1\n"
    sh_assert = "for o in bpy.context.selected_objects:\n    if o.type=='MESH': assert len(o.data.materials)>0 and o.data.materials[0].use_nodes\n"
    v19_all = gen_v19_dataset(random.Random(22))
    by_cat = collections.defaultdict(list)
    for r in v19_all:
        by_cat[r["cat"]].append(r)
    shaders = []
    for cat, lst in sorted(by_cat.items()):
        rng.shuffle(lst)
        for r in lst[:34]:
            shaders.append({
                "cat": cat,
                "prompt": r["prompt"].replace("Create a procedural", "Create a multi-mesh procedural") if "brick" not in cat else r["prompt"],
                "code": _upgrade_shader_code(r["code"], cat),
                "setup": sh_setup,
                "assert": sh_assert,
            })

    raw = shaders + gen_v22_edits_and_lights(rng)
    raw = [r for r in raw if norm_hash(r["prompt"]) not in seen and norm_hash(r["prompt"]) not in eval_h]
    print(f"[V22 DATA] verifying {len(raw)} unified examples in live Blender 5.3.1...", flush=True)

    ver_in = [{"id": f"z_{i}", "setup": r["setup"], "code": r["code"], "assert": r["assert"]} for i, r in enumerate(raw)]
    json.dump(ver_in, open("/tmp/v22_ver_in.json", "w"))
    subprocess.check_call([b_bin, "-b", "--factory-startup", "--python", __file__, "--", "--verify-sub", "/tmp/v22_ver_in.json", "/tmp/v22_ver_out.json"])
    vmap = {r["id"]: r for r in json.load(open("/tmp/v22_ver_out.json"))}
    kept = [{"cat": r["cat"], "prompt": r["prompt"], "answer": _wrap_py(r["code"])} for i, r in enumerate(raw) if vmap.get(f"z_{i}", {}).get("ok")]
    rej = 1.0 - len(kept) / max(1, len(raw))
    print(f"[V22 DATA] verified {len(kept)}/{len(raw)} (reject={rej*100:.1f}%)", flush=True)
    if rej > 0.05:
        fails = [r for r in vmap.values() if not r["ok"]][:5]
        raise RuntimeError(f"v22 verify reject >5%: {fails}")
    rng.shuffle(kept)

    # PURE unsloth/Qwen3.5-4B — ZERO LoRA stacking drift!
    HB_STATE["phase"] = "load_train"
    import torch
    import unsloth  # noqa: F401
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator

    has_bf16 = torch.cuda.is_bf16_supported()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[V22 GPU] {torch.cuda.get_device_name(0)} | VRAM={vram_gb:.1f}GB | bf16={has_bf16}", flush=True)

    max_seq = 1536
    model, processor = FastVisionModel.from_pretrained(
        "unsloth/Qwen3.5-4B", max_seq_length=max_seq, load_in_4bit=False,
        dtype=(torch.bfloat16 if has_bf16 else None), use_gradient_checkpointing="unsloth",
    )
    model = get_peft_model(model, LoraConfig(
        r=64, lora_alpha=128,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    tok = getattr(processor, "tokenizer", processor)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "right"
    FastVisionModel.for_training(model)

    ds = Dataset.from_list([
        {"messages": [
            {"role": "system", "content": [{"type": "text", "text": PRO_SYS}]},
            {"role": "user", "content": [{"type": "text", "text": r["prompt"]}]},
            {"role": "assistant", "content": [{"type": "text", "text": r["answer"]}]},
        ]}
        for r in kept
    ])
    bs = 4 if vram_gb >= 36 else (2 if vram_gb >= 20 else 1)
    grad_acc = max(1, 16 // bs)
    out_ckpt = "/content/v22_clean_pro_lora"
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
            seed=22,
        ),
        train_dataset=ds,
        data_collator=UnslothVisionDataCollator(model, processor, max_seq_length=max_seq, completion_only_loss=True, train_on_responses_only=False),
        processing_class=tok,
    )
    tr_out = trainer.train()
    print(f"[V22 TRAIN DONE] loss={tr_out.training_loss:.4f} steps={tr_out.global_step}", flush=True)
    os.makedirs(out_ckpt, exist_ok=True)
    model.save_pretrained(out_ckpt)
    processor.save_pretrained(out_ckpt)

    # Full 40-test benchmark!
    HB_STATE["phase"] = "eval_40"
    FastVisionModel.for_inference(model)
    out_j = "/content/eval40_v22_pro.json"
    sa_png = "/content/v22_balls_24_sheet.png"
    sb_png = "/content/v22_real_meshes_8_sheet.png"
    res40 = run_eval_40(model, processor, out_j, b_bin=b_bin, sheet_a=sa_png, sheet_b=sb_png, batch_size=(6 if vram_gb >= 20 else 3))

    svc = drive_client()
    pro_root = drive_folder(svc, "blendai-release-pro", create=True)
    drive_ul(svc, pro_root, out_j, "eval40_v22_pro.json")
    for p in (sa_png, sb_png):
        if os.path.exists(p):
            drive_ul(svc, pro_root, p, os.path.basename(p))

    lora_drv = drive_folder(svc, "v22_clean_pro_lora", pro_root, create=True)
    for fn in os.listdir(out_ckpt):
        fp = os.path.join(out_ckpt, fn)
        if os.path.isfile(fp):
            drive_ul(svc, lora_drv, fp, fn)

    st = res40["stats"]
    if st["suite_a"] >= 20 and st["suite_b"] >= 7 and st["suite_c"] >= 7 and st["loops"] == 0:
        HB_STATE["phase"] = "merge_16bit"
        try:
            merged_dir = "/content/BlendAI-4B-Shader-Pro-merged"
            os.makedirs(merged_dir, exist_ok=True)
            model.save_pretrained_merged(merged_dir, processor, save_method="merged_16bit")
            m_drv = drive_folder(svc, "BlendAI-4B-Shader-Pro-merged", pro_root, create=True)
            for fn in sorted(os.listdir(merged_dir)):
                fp = os.path.join(merged_dir, fn)
                if os.path.isfile(fp):
                    print(f"[UL] {fn} ({os.path.getsize(fp)/1e6:.1f} MB)...", flush=True)
                    drive_ul(svc, m_drv, fp, fn)
            print("[V22] Standalone 16-bit model uploaded to Drive blendai-release-pro/BlendAI-4B-Shader-Pro-merged/", flush=True)
        except Exception as e:
            print(f"[MERGE WARN] {e}", flush=True)

    HB_STOP.set()
    print(f"[V22 ALL DONE] stats={st} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    if "--verify-sub" in sys.argv:
        i = sys.argv.index("--verify-sub")
        _verify_sub(sys.argv[i + 1], sys.argv[i + 2])
    else:
        main()
