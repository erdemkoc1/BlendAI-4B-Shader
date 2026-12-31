"""make_hf_showcase.py — Generate HF-frontpage-grade Prompt->Result cards & Benchmark Chart.

Uses NotoSans / NotoSansMono TrueType fonts with full Turkish UTF-8 glyph support.
Outputs 3 high-resolution PNGs to /home/user/Projects/blendai/release_shader_v1/
and copies them to the conversation artifact directory.
"""
import os
import shutil
import textwrap
from PIL import Image, ImageDraw, ImageFont

REL = "/home/user/Projects/blendai/release_shader_v1"
ART = "/home/user/.gemini/antigravity/brain/b1ae29bb-56f6-4170-9d46-dd6273d726c8"

F_REG = "/usr/share/fonts/noto/NotoSans-Regular.ttf"
F_MED = "/usr/share/fonts/noto/NotoSans-Medium.ttf"
F_BLD = "/usr/share/fonts/noto/NotoSans-Bold.ttf"
F_BLK = "/usr/share/fonts/noto/NotoSans-Black.ttf"
F_MONO = "/usr/share/fonts/noto/NotoSansMono-Medium.ttf"

# Dark Studio Editorial Palette
BG = (13, 16, 23)
CARD = (22, 27, 38)
PROMPT_BG = (15, 19, 28)
BORDER = (39, 48, 66)
TEXT_HI = (241, 245, 249)
TEXT_MD = (196, 205, 219)
TEXT_LO = (130, 144, 166)
EMERALD = (16, 185, 129)
EMERALD_BG = (16, 52, 42)
SKY = (56, 189, 248)
SKY_BG = (16, 46, 68)
AMBER = (245, 158, 11)
PURPLE = (167, 139, 250)


def fnt(path, size):
    return ImageFont.truetype(path, size)


def crop_grid(sheet_path, col, row, cols=6, rows=4, tw=256, th=256, hdr=42, pad=8, top=44):
    im = Image.open(os.path.join(REL, sheet_path)).convert("RGB")
    x0 = pad + col * (tw + pad)
    y0 = top + pad + row * (th + hdr + pad)
    return im.crop((x0, y0, x0 + tw, y0 + th))


def draw_pill(draw, x, y, text, fg, bg, font, px=14, py=7):
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    w, h = tw + px * 2, th + py * 2 + 2
    draw.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=bg, outline=fg, width=1)
    draw.text((x + px, y + py - bb[1]), text, font=font, fill=fg)
    return w, h


def rounded_paste_cover(canvas, img, box, radius=12, trim_top_px=0):
    """Preserve aspect ratio (zero stretching!) by sampling studio side background to fill w x h."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if trim_top_px > 0:
        # Remove the old tiny v23 top-left overlay cleanly by replacing top strip with matched backdrop color
        bg_row = img.crop((img.width - 40, trim_top_px + 2, img.width - 2, trim_top_px + 10)).resize((img.width, trim_top_px + 6))
        img = img.copy()
        img.paste(bg_row, (0, 0))
    # Fit height cleanly, pad left/right with seamless edge-stretched studio gradient (zero sphere distortion!)
    scale = h / float(img.height)
    nw = int(round(img.width * scale))
    fg = img.resize((nw, h), Image.Resampling.LANCZOS)
    bg_strip_l = fg.crop((0, 0, 12, h)).resize((max(1, (w - nw) // 2 + 2), h), Image.Resampling.BILINEAR)
    bg_strip_r = fg.crop((nw - 12, 0, nw, h)).resize((max(1, w - nw - (w - nw) // 2 + 2), h), Image.Resampling.BILINEAR)
    comp = Image.new("RGB", (w, h), (35, 38, 44))
    if nw < w:
        px = (w - nw) // 2
        comp.paste(bg_strip_l, (0, 0))
        comp.paste(bg_strip_r, (px + nw - 1, 0))
        comp.paste(fg, (px, 0))
    else:
        cx = (nw - w) // 2
        comp = fg.crop((cx, 0, cx + w, h))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w, h], radius=radius, fill=255)
    canvas.paste(comp, (x0, y0), mask)


def build_prompt_result_sheet(out_name, title, subtitle, pills, cards):
    W, H = 1680, 1180
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    # Header bar
    draw.text((48, 34), title, font=fnt(F_BLK, 36), fill=TEXT_HI)
    draw.text((48, 82), subtitle, font=fnt(F_REG, 19), fill=TEXT_LO)

    # Right-aligned metric pills
    px = W - 48
    p_font = fnt(F_BLD, 15)
    for label, fg, bg in reversed(pills):
        bb = draw.textbbox((0, 0), label, font=p_font)
        pw = (bb[2] - bb[0]) + 28
        px -= pw
        draw_pill(draw, px, 48, label, fg, bg, p_font, px=14, py=8)
        px -= 12

    # Divider
    draw.line([(48, 126), (W - 48, 126)], fill=BORDER, width=2)

    # 3x2 Card Grid
    cols, rows = 3, 2
    gap = 26
    cw = (W - 96 - gap * (cols - 1)) // cols
    ch = (H - 160 - gap * (rows - 1)) // rows
    top_y = 148

    f_title = fnt(F_BLD, 20)
    f_badge = fnt(F_BLD, 12)
    f_lbl = fnt(F_BLD, 11)
    f_prompt = fnt(F_MONO, 13)
    f_meta = fnt(F_MED, 13)

    for idx, c in enumerate(cards):
        cx, cy = idx % cols, idx // cols
        x0 = 48 + cx * (cw + gap)
        y0 = top_y + cy * (ch + gap)
        x1, y1 = x0 + cw, y0 + ch

        # Card surface
        draw.rounded_rectangle([x0, y0, x1, y1], radius=18, fill=CARD, outline=BORDER, width=2)

        # Render image area (aspect-ratio preserved — zero sphere/mesh distortion!)
        pad = 16
        img_h = 316
        rounded_paste_cover(canvas, c["img"], (x0 + pad, y0 + pad, x1 - pad, y0 + pad + img_h), radius=12, trim_top_px=c.get("trim_top", 0))

        # Top-left model badge on image
        draw.rounded_rectangle([x0 + pad + 10, y0 + pad + 10, x0 + pad + 148, y0 + pad + 36], radius=13, fill=(13, 16, 23))
        draw.text((x0 + pad + 20, y0 + pad + 15), c["badge"], font=f_badge, fill=EMERALD)

        # Title + meta row
        ty = y0 + pad + img_h + 14
        draw.text((x0 + pad, ty), c["title"], font=f_title, fill=TEXT_HI)
        bb = draw.textbbox((0, 0), c["meta"], font=f_meta)
        draw.text((x1 - pad - (bb[2] - bb[0]), ty + 5), c["meta"], font=f_meta, fill=SKY)

        # Prompt box (Prompt -> Result format)
        pby = ty + 36
        pbh = y1 - pad - pby
        draw.rounded_rectangle([x0 + pad, pby, x1 - pad, pby + pbh], radius=10, fill=PROMPT_BG, outline=(32, 40, 56), width=1)
        draw.text((x0 + pad + 12, pby + 8), c["prompt_label"], font=f_lbl, fill=TEXT_LO)
        wrapped = textwrap.wrap(c["prompt"], width=58)[:3]
        for li, line in enumerate(wrapped):
            draw.text((x0 + pad + 12, pby + 27 + li * 19), line, font=f_prompt, fill=TEXT_MD)

    out_path = os.path.join(REL, out_name)
    canvas.save(out_path, optimize=True)
    shutil.copy2(out_path, os.path.join(ART, out_name))
    print(f"[SAVED] {out_path} ({W}x{H})")


def build_benchmark_chart():
    W, H = 1480, 560
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    draw.text((48, 34), "BlendAI-4B-Shader — Held-Out Blender 5.3.1 Live Benchmark", font=fnt(F_BLK, 32), fill=TEXT_HI)
    draw.text((48, 78), "Every script executed headlessly in Blender 5.3.1 with node-graph, RGBA socket, and Cycles AgX pixel checks.", font=fnt(F_REG, 17), fill=TEXT_LO)
    draw.line([(48, 118), (W - 48, 118)], fill=BORDER, width=2)

    # Left Card: Progression on 24-Material Suite
    lx0, ly0, lx1, ly1 = 48, 144, 784, 514
    draw.rounded_rectangle([lx0, ly0, lx1, ly1], radius=18, fill=CARD, outline=BORDER, width=2)
    draw.text((lx0 + 28, ly0 + 24), "Suite A Progression (24 Held-Out Materials)", font=fnt(F_BLD, 21), fill=TEXT_HI)

    bars_left = [
        ("Baseline (master_v13_unified)", 0.0, "0 / 24 (0.0%)", (100, 116, 139)),
        ("v17_shader_lora (default)", 45.8, "11 / 24 (45.8%)", AMBER),
        ("v17_shader_lora (enable_thinking=False)", 70.8, "17 / 24 (70.8%)", SKY),
        ("BlendAI-4B-Shader v20 (Final)", 95.8, "23 / 24 (95.8%)", EMERALD),
    ]
    bx0 = lx0 + 28
    bw = (lx1 - lx0) - 56
    for i, (lbl, pct, val, col) in enumerate(bars_left):
        y = ly0 + 82 + i * 70
        draw.text((bx0, y), lbl, font=fnt(F_MED, 16), fill=TEXT_MD)
        vbb = draw.textbbox((0, 0), val, font=fnt(F_BLD, 16))
        draw.text((lx1 - 28 - (vbb[2] - vbb[0]), y), val, font=fnt(F_BLD, 16), fill=col)
        # Track
        ty = y + 28
        draw.rounded_rectangle([bx0, ty, bx0 + bw, ty + 20], radius=10, fill=(30, 37, 52))
        if pct > 0:
            fw = max(20, int(bw * pct / 100.0))
            draw.rounded_rectangle([bx0, ty, bx0 + fw, ty + 20], radius=10, fill=col)

    # Right Card: Capability Breakdown
    rx0, ry0, rx1, ry1 = 812, 144, W - 48, 514
    draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=18, fill=CARD, outline=BORDER, width=2)
    draw.text((rx0 + 28, ry0 + 24), "Capability Breakdown (Zero Loops)", font=fnt(F_BLD, 21), fill=TEXT_HI)

    bars_right = [
        ("English Procedural Shaders (v20)", 94.4, "17 / 18 (94.4%)", EMERALD),
        ("Turkish Procedural Shaders (v20)", 100.0, "6 / 6 (100%)", EMERALD),
        ("Real 3D Meshes & GLBs (v20)", 100.0, "8 / 8 (100%)", SKY),
        ("In-Place Material Edits (v22 Pro)", 100.0, "4 / 4 (100%)", PURPLE),
        ("Studio LookDev Lighting (v22 Pro)", 75.0, "3 / 4 (75.0%)", SKY),
    ]
    rbx0 = rx0 + 28
    rbw = (rx1 - rx0) - 56
    for i, (lbl, pct, val, col) in enumerate(bars_right):
        y = ry0 + 76 + i * 58
        draw.text((rbx0, y), lbl, font=fnt(F_MED, 15), fill=TEXT_MD)
        vbb = draw.textbbox((0, 0), val, font=fnt(F_BLD, 15))
        draw.text((rx1 - 28 - (vbb[2] - vbb[0]), y), val, font=fnt(F_BLD, 15), fill=col)
        ty = y + 25
        draw.rounded_rectangle([rbx0, ty, rbx0 + rbw, ty + 16], radius=8, fill=(30, 37, 52))
        fw = max(16, int(rbw * pct / 100.0))
        draw.rounded_rectangle([rbx0, ty, rbx0 + fw, ty + 16], radius=8, fill=col)

    out_path = os.path.join(REL, "hf_benchmark_chart.png")
    canvas.save(out_path, optimize=True)
    shutil.copy2(out_path, os.path.join(ART, "hf_benchmark_chart.png"))
    print(f"[SAVED] {out_path} ({W}x{H})")


def main():
    # 1. Hero Prompt -> Result Shader Showcase (6 cards, ALL crisp UTF-8)
    hero_cards = [
        {
            "img": crop_grid("v20_contact_sheet.png", 2, 0),
            "badge": "PASS  •  v20",
            "title": "Carrara Marble",
            "meta": "7 nodes • Cycles AgX",
            "prompt_label": "PROMPT (EN)",
            "prompt": "Create a procedural Blender 5.3 shader for polished white Carrara marble with wavy dark grey mineral veins and subtle clearcoat.",
        },
        {
            "img": crop_grid("v20_contact_sheet.png", 2, 1),
            "badge": "PASS  •  v20",
            "title": "Basalt Lava Rock",
            "meta": "8 nodes • Cycles AgX",
            "prompt_label": "PROMPT (EN)",
            "prompt": "Create a procedural Blender 5.3 shader for cracked basalt lava rock with glowing orange magma seams running between dark rough plates.",
        },
        {
            "img": crop_grid("v23_balls_24_sheet.png", 3, 1, tw=272, th=256, hdr=86, pad=10, top=48),
            "trim_top": 24,
            "badge": "PASS  •  v23",
            "title": "Iridescent Car Paint",
            "meta": "7 nodes • Cycles AgX",
            "prompt_label": "PROMPT (EN)",
            "prompt": "Create a procedural Blender 5.3 shader for iridescent purple-teal pearlescent car paint with thick glossy clearcoat and viewing-angle shift.",
        },
        {
            "img": crop_grid("v20_contact_sheet.png", 4, 2),
            "badge": "PASS  •  v20",
            "title": "Sci-Fi Titanium Seams",
            "meta": "6 nodes • Cycles AgX",
            "prompt_label": "PROMPT (EN)",
            "prompt": "Create a procedural Blender 5.3 shader for sci-fi dark titanium hex-panel armor with thin cyan glowing energy seams.",
        },
        {
            "img": crop_grid("v20_contact_sheet.png", 3, 0),
            "badge": "PASS  •  v20",
            "title": "Weathered Oak Wood",
            "meta": "7 nodes • Cycles AgX",
            "prompt_label": "PROMPT (EN)",
            "prompt": "Create a procedural Blender 5.3 shader for aged weathered oak wood planks with directional grain bump and warm muted brown variation.",
        },
        {
            "img": crop_grid("v20_contact_sheet.png", 5, 3),
            "badge": "PASS  •  v20 (TR)",
            "title": "Fırçalanmış Paslanmaz Çelik",
            "meta": "7 nodes • Cycles AgX",
            "prompt_label": "PROMPT (TR)",
            "prompt": "Blender 5.3 için ince fırçalanmış mat gümüş paslanmaz çelik prosedürel metal materyali oluştur.",
        },
    ]
    build_prompt_result_sheet(
        "hf_banner_prompt_result.png",
        "BlendAI-4B-Shader",
        "Blender 5.3 Procedural PBR Material Specialist  •  Prompt -> Live Cycles AgX Result (EN + TR)",
        [
            ("23 / 24 PASS · 95.8%", EMERALD, EMERALD_BG),
            ("TR 6 / 6 · 100%", EMERALD, EMERALD_BG),
            ("REAL MESHES · 8 / 8", SKY, SKY_BG),
            ("LOOPS · 0", SKY, SKY_BG),
        ],
        hero_cards,
    )

    # 2. Real Non-Sphere 3D Models & Imported GLBs (Prompt -> Result)
    real_cards = [
        {
            "img": crop_grid("exp_real_meshes_sheet.png", 1, 0, cols=4, rows=2, tw=512, th=512, hdr=56, pad=14, top=68),
            "badge": "PASS  •  v20",
            "title": "Suzanne + Oxidized Copper",
            "meta": "Subsurf • 7 nodes",
            "prompt_label": "PROMPT (EN)",
            "prompt": "Create a procedural Blender 5.3 shader for oxidized copper metal with turquoise verdigris patina gathering inside crevices.",
        },
        {
            "img": crop_grid("v23_real_meshes_8_sheet.png", 1, 1, cols=4, rows=2, tw=512, th=512, hdr=100, pad=14, top=68),
            "trim_top": 40,
            "badge": "PASS  •  v23 (UV)",
            "title": "Fluted Column + Brick",
            "meta": "uv=True • 7 nodes",
            "prompt_label": "PROMPT (EN)",
            "prompt": "Create a procedural Blender 5.3 shader for a terracotta red brick wall with rough light mortar using UV coordinates and apply to all selected mesh objects.",
        },
        {
            "img": crop_grid("exp_real_meshes_sheet.png", 3, 1, cols=4, rows=2, tw=512, th=512, hdr=56, pad=14, top=68),
            "badge": "PASS  •  v20",
            "title": "Lathe Vase + Weathered Oak",
            "meta": "3D Object • 7 nodes",
            "prompt_label": "PROMPT (EN)",
            "prompt": "Create a procedural Blender 5.3 shader for aged weathered oak wood planks with directional grain bump and warm muted brown variation.",
        },
        {
            "img": crop_grid("exp_real_meshes_sheet.png", 2, 1, cols=4, rows=2, tw=512, th=512, hdr=56, pad=14, top=68),
            "badge": "PASS  •  v20",
            "title": "Boulder + Basalt Lava Rock",
            "meta": "Displaced • 8 nodes",
            "prompt_label": "PROMPT (EN)",
            "prompt": "Create a procedural Blender 5.3 shader for cracked basalt lava rock with glowing orange magma seams running between dark rough plates.",
        },
        {
            "img": crop_grid("v23_real_meshes_8_sheet.png", 0, 1, cols=4, rows=2, tw=512, th=512, hdr=100, pad=14, top=68),
            "trim_top": 40,
            "badge": "PASS  •  v23",
            "title": "Beveled Crate + Rusted Steel",
            "meta": "Hard-Surface • 8 nodes",
            "prompt_label": "PROMPT (EN)",
            "prompt": "Create a procedural Blender 5.3 shader for rusted green painted industrial steel with chipped edges and apply to all selected mesh objects.",
        },
        {
            "img": crop_grid("exp_real_meshes_sheet.png", 2, 0, cols=4, rows=2, tw=512, th=512, hdr=56, pad=14, top=68),
            "badge": "PASS  •  v20 (GLB)",
            "title": "Fox.glb + Worn Leather",
            "meta": "Imported GLB • 7 nodes",
            "prompt_label": "PROMPT (EN)",
            "prompt": "Create a procedural Blender 5.3 shader for worn brown distressed leather with fine pebbled cell bump and lighter rubbed highlights.",
        },
    ]
    build_prompt_result_sheet(
        "hf_real_meshes_prompt_result.png",
        "Real 3D Models & Imported GLBs",
        "Unedited generated shaders applied directly to non-sphere meshes — zero scene deletions, zero manual edits.",
        [
            ("ZERO DELETED OBJECTS", EMERALD, EMERALD_BG),
            ("UV-SAFE 2D BRICKS", SKY, SKY_BG),
        ],
        real_cards,
    )

    # 3. Sleek Visual Benchmark Chart
    build_benchmark_chart()


if __name__ == "__main__":
    main()
