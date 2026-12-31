# BlendAI-4B-Shader

**BlendAI-4B-Shader** turns **English and Turkish** text prompts into executable **Blender 5.3.1 procedural PBR shader scripts**, **in-place material edits**, and **studio LookDev lighting setups** — built on `unsloth/Qwen3.5-4B` and paired with a 1-file **Blender 5.3 N-Panel Add-on** (`blendai_shader_addon.py`).

![BlendAI-4B-Shader Prompt to Result Showcase](assets/hf_banner_prompt_result.png)

## Live Blender 5.3.1 Benchmark

Every script is executed headlessly inside **Blender 5.3.1** on real scenes and verified against node-graph richness, Blender 5.3 `ShaderNodeMix` RGBA socket hygiene, multi-mesh preservation, and Cycles AgX pixel sanity checks (`loops = 0`).

![BlendAI-4B-Shader Benchmark](assets/hf_benchmark_chart.png)

| Checkpoint | Architecture | Suite A (24 Shader Balls) | Suite B (8 Real / GLB Meshes) | Suite C (8 LookDev) | Loops |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `master_v13_unified` | baseline | `0 / 24 (0.0%)` | — | — | `1` |
| **`v20_shader_lora`** | **Flagship shader specialist** | **`23 / 24 (95.8%)`** (`EN 17/18 · TR 6/6`) | **`8 / 8 (100%)`** | — | **`0`** |
| **`v22_clean_pro_lora`** | Single standalone LoRA on pure `Qwen3.5-4B` | `15 / 24 (62.5%)` (`EN 10/18 · TR 5/6`) | `6 / 8 (75.0%)` | **`7 / 8 (87.5%)`** | **`0`** |
| `v23_debugged_lora` | `v22` + targeted API debug | `16 / 24 (66.7%)` (`EN 13/18 · TR 3/6`) | `6 / 8 (75.0%)` | `5 / 8 (62.5%)` | `0` |

## Real 3D Models & Imported GLBs

All generated 3D shaders use `Object` coordinates (working cleanly even on un-unwrapped meshes) while 2D masonry/brick shaders use UV coordinates to avoid vertical stretching on columns.

![Real 3D Models & Imported GLBs](assets/hf_real_meshes_prompt_result.png)

## Blender 5.3 Add-on (`blendai_shader_addon.py`)

1. Download [`blendai_shader_addon.py`](blendai_shader_addon.py).
2. Open Blender 5.3 → **Edit → Preferences → Add-ons → Install...** and select `blendai_shader_addon.py`.
3. Enable **BlendAI Shader & LookDev Copilot**.
4. Open the 3D Viewport sidebar (`N` → **BlendAI** tab), enter your OpenAI-compatible endpoint (`Ollama` / `vLLM` / `LM Studio`), select any mesh(es), type an English or Turkish prompt, and click **Generate & Apply**.

Every generated script is automatically saved to Blender's Text Editor as `BlendAI_LastShader.py`.

## Model Weights (Hugging Face)

> Hugging Face model repository link will be added right after upload.

## Quick Usage (Transformers + PEFT)

```python
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import PeftModel

BASE = "unsloth/Qwen3.5-4B"
LORA = "<your-hf-user>/BlendAI-4B-Shader"  # single standalone LoRA (v22)

processor = AutoProcessor.from_pretrained(BASE)
model = AutoModelForImageTextToText.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, LORA).eval()

SYS = (
    "You are BlendAI-Shader-Pro, a Blender 5.3 Procedural PBR Shader & LookDev specialist. "
    "Output ONLY one clean, multi-line, executable ```python code block with NO extra text. "
    "For ShaderNodeMix with data_type='RGBA', ALWAYS use inputs[0], inputs[6], inputs[7], outputs[2]. "
    "For ShaderNodeMix with data_type='FLOAT', use inputs[0], inputs[2], inputs[3], outputs[0]."
)

messages = [
    {"role": "system", "content": [{"type": "text", "text": SYS}]},
    {"role": "user", "content": [{"type": "text", "text": "Create a procedural Blender 5.3 shader for polished white Carrara marble with wavy dark grey veins."}]},
]
prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = processor.tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=1536, do_sample=False)
print(processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Key Engineering Notes
- **Always run with `enable_thinking=False` and `max_new_tokens=1536` (`do_sample=False`)** to prevent Qwen3.5 `<think>` leaks and repetition loops (`loops = 0`).
- **Blender 5.3 `ShaderNodeMix(data_type='RGBA')`:** Named sockets (`inputs['A']`/`outputs['Result']`) resolve to FLOAT sockets (`0.0` black/grayscale). All BlendAI checkpoints use numeric RGBA indices: `inputs[0]` (Factor), `inputs[6]` (Color A), `inputs[7]` (Color B), `outputs[2]` (Color Result).

## License
Apache 2.0 (inherits base model terms from `unsloth/Qwen3.5-4B`).
