# BlendAI-4B-Shader

Generates executable **Blender 5.3.1 procedural PBR shader scripts** (`bpy.data.materials` + `Principled BSDF`) from English or Turkish text prompts, paired with a 1-file Blender 5.3 N-Panel add-on.

![BlendAI-4B-Shader Prompt to Result Showcase](assets/hf_banner_prompt_result.png)

## Downloads

| Artifact | Format | Precision | Notes |
| :--- | :--- | :---: | :--- |
| [**Hugging Face Repo**](https://huggingface.co/erdemkoc1/BlendAI-4B-Shader) | Model + LoRA + GGUF | `16-bit`, `Q4_K_M`, `Q2_K` | `erdemkoc1/BlendAI-4B-Shader` |
| [`blendai_shader_addon.py`](blendai_shader_addon.py) | Blender Add-on | — | N-Panel UI for Ollama / vLLM / LM Studio |

## Benchmark

All scores below were measured on **16-bit (`fp16`) weights** in live headless **Blender 5.3.1** (greedy decoding, `enable_thinking=False`, `max_new_tokens=1536`). `Q4_K_M` and `Q2_K` are quantized GGUF exports for local inference and were not benchmarked separately.

![BlendAI-4B-Shader Benchmark](assets/hf_benchmark_chart.png)

| Checkpoint | Precision Tested | Suite A (24 Materials) | Suite B (8 Real / GLB Meshes) | Suite C (8 LookDev) | Loops |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v20_shader_lora`** | `fp16` | **`23 / 24 (95.8%)`** (`EN 17/18 · TR 6/6`) | **`8 / 8 (100%)`** | — | `0` |
| `v22_clean_pro_lora` | `fp16` | `15 / 24 (62.5%)` (`EN 10/18 · TR 5/6`) | `6 / 8 (75.0%)` | **`7 / 8 (87.5%)`** | `0` |
| `v23_debugged_lora` | `fp16` | `16 / 24 (66.7%)` (`EN 13/18 · TR 3/6`) | `6 / 8 (75.0%)` | `5 / 8 (62.5%)` | `0` |

![Real 3D Models & Imported GLBs](assets/hf_real_meshes_prompt_result.png)

## Quick Start

**Ollama (`Q4_K_M` / `Q2_K`):**
```bash
ollama create blendai-shader -f Modelfile
ollama run blendai-shader
```

**Blender 5.3 Add-on:**
1. **Edit → Preferences → Add-ons → Install...** → select `blendai_shader_addon.py`.
2. Open the viewport sidebar (`N` → **BlendAI**), set your OpenAI-compatible URL (default `http://localhost:11434/v1`), select a mesh, enter a prompt, and click **Generate & Apply**.

**Inference settings:**
- Use `enable_thinking=False`, `temperature=0.0`, `max_new_tokens=1536`.
- For Blender 5.3 `ShaderNodeMix` (`data_type='RGBA'`), use numeric indices `inputs[0]`, `inputs[6]`, `inputs[7]`, `outputs[2]`.
