bl_info = {
    "name": "BlendAI Shader & LookDev Copilot",
    "author": "BlendAI",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar (N) > BlendAI",
    "description": "Generate & apply Blender 5.3 procedural PBR shaders, in-place material edits, and studio LookDev lighting from English or Turkish prompts.",
    "category": "Material",
}

import json
import re
import urllib.request
import bpy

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


def _extract_code(txt: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", txt or "", flags=re.S)
    if "</think>" in s:
        s = s.split("</think>", 1)[1]
    if "```python" in s:
        return s.split("```python", 1)[1].split("```", 1)[0].strip()
    if "```" in s:
        parts = s.split("```")
        if len(parts) >= 3:
            return parts[1].strip()
    return s.strip()


def _query_openai_compat(api_url: str, model_name: str, api_key: str, prompt: str) -> str:
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": PRO_SYS},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 1536,
    }
    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    req = urllib.request.Request(
        api_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


class BLENDAI_Props(bpy.types.PropertyGroup):
    api_url: bpy.props.StringProperty(
        name="API URL",
        default="http://localhost:11434/v1",
        description="OpenAI-compatible endpoint (Ollama, vLLM, LM Studio, or llama.cpp server)",
    )
    model_name: bpy.props.StringProperty(
        name="Model",
        default="blendai-shader-pro",
        description="Model ID served by your endpoint",
    )
    api_key: bpy.props.StringProperty(
        name="API Key",
        subtype="PASSWORD",
        default="",
        description="Optional bearer token (leave empty for local Ollama/LM Studio)",
    )
    prompt: bpy.props.StringProperty(
        name="Prompt",
        default="Create a procedural weathered copper shader with turquoise patina in crevices",
        description="English or Turkish material / edit / studio lighting instruction",
    )
    last_status: bpy.props.StringProperty(name="Status", default="Ready")


class BLENDAI_OT_GenerateShader(bpy.types.Operator):
    bl_idname = "blendai.generate_shader"
    bl_label = "Generate & Apply"
    bl_description = "Generate Blender 5.3 shader/LookDev code and execute on selected objects"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.blendai_props
        try:
            raw = _query_openai_compat(props.api_url, props.model_name, props.api_key, props.prompt)
            code = _extract_code(raw)
            if not code:
                props.last_status = "Empty response from model"
                self.report({"ERROR"}, props.last_status)
                return {"CANCELLED"}
            # Save generated script in Blender Text Editor for inspection/tweaking
            txt = bpy.data.texts.get("BlendAI_LastShader.py") or bpy.data.texts.new("BlendAI_LastShader.py")
            txt.clear()
            txt.write(code)
            exec(compile(code, "<BlendAI_LastShader>", "exec"), {}, {})
            props.last_status = f"Applied OK ({len(code.splitlines())} lines)"
            self.report({"INFO"}, props.last_status)
            return {"FINISHED"}
        except Exception as e:
            props.last_status = f"Error: {str(e)[:80]}"
            self.report({"ERROR"}, props.last_status)
            return {"CANCELLED"}


class BLENDAI_PT_Panel(bpy.types.Panel):
    bl_label = "BlendAI Shader Pro"
    bl_idname = "BLENDAI_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "BlendAI"

    def draw(self, context):
        layout = self.layout
        props = context.scene.blendai_props
        layout.prop(props, "api_url")
        layout.prop(props, "model_name")
        layout.prop(props, "api_key")
        layout.separator()
        layout.prop(props, "prompt", text="")
        layout.operator("blendai.generate_shader", icon="SHADING_RENDERED")
        layout.label(text=props.last_status, icon="INFO")


_CLASSES = (BLENDAI_Props, BLENDAI_OT_GenerateShader, BLENDAI_PT_Panel)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.blendai_props = bpy.props.PointerProperty(type=BLENDAI_Props)


def unregister():
    del bpy.types.Scene.blendai_props
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
