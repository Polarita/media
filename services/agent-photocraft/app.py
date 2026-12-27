"""KinoLab Studio 2027 — agent-photocraft (ArtCraft PhotoCraft v0.24.6 headless poster/fanart MCP agent)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from studio_core.mcp_server import MCPRegistry
from studio_core.schemas import validate_project_id
from studio_core.stdio_mcp import StdioMCPClient

ALLOWED_ROOTS = [Path("/studio/projects").resolve()]
PROJECTS_DIR = Path("/studio/projects")
CLI_BIN = "/usr/local/bin/photocraft-cli"

for env_k in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
    Path(os.environ.get(env_k, f"/tmp/{env_k.lower()}")).mkdir(parents=True, exist_ok=True)

_engine = StdioMCPClient(
    [
        CLI_BIN, "mcp", "--headless",
        "--automation-read-root", "/studio/projects",
        "--automation-write-root", "/studio/projects",
    ],
    client_name="kinolab-photocraft",
)
app = FastAPI(title="KinoLab Studio — agent-photocraft (PhotoCraft v0.24.6)")
mcp = MCPRegistry(server_name="kinolab-photocraft", version="0.24.6")

STYLE_THEMES = {
    "retro8mm": {
        "accent": "#e8a84a",
        "title_color": "#f8ebd2",
        "sub_color": "#e2c896",
        "font": "DejaVu Serif",
        "bc": {"brightness": 6, "contrast": 14},
        "vib": {"vibrance": 18, "saturation": 6, "temperature": 14, "tint": 0},
    },
    "classic": {
        "accent": "#d4af37",
        "title_color": "#f7f5ee",
        "sub_color": "#d4ccb4",
        "font": "Liberation Serif",
        "bc": {"brightness": 2, "contrast": 18},
        "vib": {"vibrance": 10, "saturation": -8, "temperature": 4, "tint": 0},
    },
    "modern": {
        "accent": "#38bdf8",
        "title_color": "#f8fafc",
        "sub_color": "#cbd5e1",
        "font": "DejaVu Sans",
        "bc": {"brightness": 4, "contrast": 16},
        "vib": {"vibrance": 22, "saturation": 4, "temperature": -4, "tint": 0},
    },
}


def _safe_path(raw: str) -> Path:
    rp = Path(raw).resolve()
    for r in ALLOWED_ROOTS:
        if rp == r or r in rp.parents:
            return rp
    raise ValueError(f"Cesta neni povolena: {raw}")


def _extract_mcp_payload(res: dict[str, Any]) -> Any:
    for item in (res.get("content") or []):
        if isinstance(item, dict) and item.get("type") == "text":
            txt = item.get("text", "")
            try:
                return json.loads(txt)
            except Exception:
                return txt
    return res


def _pick_best_keyframe(project_id: str) -> Optional[Path]:
    pdir = PROJECTS_DIR / project_id
    sf = pdir / "scenes.json"
    if not sf.is_file():
        return None
    data = json.loads(sf.read_text(encoding="utf-8"))
    best_path: Optional[Path] = None
    best_score = -1e9
    for sc in (data.get("scenes") or []):
        rel = sc.get("keyframe_relpath")
        if not rel:
            continue
        fp = pdir / rel
        if not fp.is_file():
            continue
        bri = float(sc.get("brightness", 0.0))
        chroma = float(sc.get("mean_chroma", 0.0))
        sharp = float(sc.get("sharpness", 0.0))
        faces = int(sc.get("faces_count", 0) or 0)
        is_bw = bool(sc.get("is_bw", False))
        # Prefer colorful, well-exposed, sharp frames with people
        bri_pen = abs(bri - 95.0) * 0.15
        score = (0.0 if is_bw else 40.0) + faces * 22.0 + min(30.0, chroma) * 1.1 + min(35.0, sharp * 0.25) - bri_pen
        if score > best_score:
            best_score = score
            best_path = fp
    return best_path


def _crop_black_borders(img: Image.Image) -> Image.Image:
    # Remove subtle pillarbox/letterbox margins common in archival 4:3 inside 16:9
    gray = img.convert("L")
    w, h = gray.size
    px = gray.load()
    left = 0
    for x in range(w // 4):
        if sum(px[x, y] for y in range(0, h, 8)) / max(1, (h // 8)) > 16:
            left = x
            break
    right = w
    for x in range(w - 1, w - w // 4, -1):
        if sum(px[x, y] for y in range(0, h, 8)) / max(1, (h // 8)) > 16:
            right = x + 1
            break
    top = 0
    for y in range(h // 6):
        if sum(px[x, y] for x in range(0, w, 8)) / max(1, (w // 8)) > 16:
            top = y
            break
    bottom = h
    for y in range(h - 1, h - h // 6, -1):
        if sum(px[x, y] for x in range(0, w, 8)) / max(1, (w // 8)) > 16:
            bottom = y + 1
            break
    if (right - left) > w * 0.55 and (bottom - top) > h * 0.65:
        return img.crop((left, top, right, bottom))
    return img


def _make_poster_canvas(src: Path, out_png: Path, accent_hex: str) -> None:
    W, H = 1000, 1500
    img = Image.open(src).convert("RGB")
    img = _crop_black_borders(img)
    # Soft upscaled fill background + sharp framed hero image
    bg = ImageOps.fit(img, (W, H), method=Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(radius=18))
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top and bottom dramatic gradient scrims for crisp readable movie typography
    for y in range(H):
        if y < 380:
            a = int(195 * (1.0 - y / 380.0) ** 1.4)
            draw.line([(0, y), (W, y)], fill=(10, 8, 6, a))
        elif y > 820:
            t = (y - 820) / (H - 820)
            a = int(235 * (t ** 1.25))
            draw.line([(0, y), (W, y)], fill=(10, 8, 6, a))
        else:
            draw.line([(0, y), (W, y)], fill=(10, 8, 6, 48))

    # Apply gradient scrims to background FIRST so hero photo stays completely clean with zero bands
    comp = Image.alpha_composite(bg.convert("RGBA"), overlay)
    hero = ImageOps.fit(img, (W - 88, 720), method=Image.Resampling.LANCZOS, centering=(0.5, 0.35))
    comp.paste(hero, (44, 300))
    ar, ag, ab = int(accent_hex[1:3], 16), int(accent_hex[3:5], 16), int(accent_hex[5:7], 16)
    d_fin = ImageDraw.Draw(comp)
    d_fin.rectangle([44, 300, W - 44, 1020], outline=(ar, ag, ab, 170), width=3)
    d_fin.rectangle([24, 24, W - 24, H - 24], outline=(ar, ag, ab, 120), width=2)
    # Thin decorative divider under title
    d_fin.rectangle([W // 2 - 110, 1265, W // 2 + 110, 1269], fill=(ar, ag, ab, 230))
    comp.convert("RGB").save(out_png, "PNG")


def _make_fanart_canvas(src: Path, out_png: Path, accent_hex: str) -> None:
    W, H = 1920, 1080
    img = Image.open(src).convert("RGB")
    img = _crop_black_borders(img)
    bg = ImageOps.fit(img, (W, H), method=Image.Resampling.LANCZOS, centering=(0.5, 0.38))
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    # Soft bottom & edge cinematic vignette
    for y in range(H):
        if y > H * 0.55:
            t = (y - H * 0.55) / (H * 0.45)
            draw.line([(0, y), (W, y)], fill=(8, 7, 5, int(195 * (t ** 1.3))))
        elif y < H * 0.16:
            t = 1.0 - y / (H * 0.16)
            draw.line([(0, y), (W, y)], fill=(8, 7, 5, int(110 * (t ** 1.4))))
    ar, ag, ab = int(accent_hex[1:3], 16), int(accent_hex[3:5], 16), int(accent_hex[5:7], 16)
    comp = Image.alpha_composite(bg.convert("RGBA"), overlay)
    d = ImageDraw.Draw(comp)
    d.rectangle([38, 38, W - 38, H - 38], outline=(ar, ag, ab, 70), width=2)
    comp.convert("RGB").save(out_png, "PNG")


@mcp.register(
    name="list_engine_tools",
    description="Vraci seznam nativnich MCP nastroju PhotoCraft enginu.",
    input_schema={"type": "object", "properties": {}},
)
def tool_list_engine_tools() -> dict[str, Any]:
    tools = _engine.list_tools(timeout_s=20.0)
    return {"count": len(tools), "tools": [t["name"] for t in tools]}


@mcp.register(
    name="call_photocraft",
    description="Zavola nativni MCP nastroj PhotoCraftu v piskovisti /studio/projects.",
    input_schema={
        "type": "object",
        "properties": {"tool_name": {"type": "string"}, "arguments": {"type": "object"}},
        "required": ["tool_name"],
    },
)
def tool_call_photocraft(tool_name: str, arguments: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    raw = _engine.call_tool(tool_name, dict(arguments or {}), timeout_s=180.0)
    return {"tool": tool_name, "result": _extract_mcp_payload(raw), "is_error": bool(raw.get("isError"))}


@mcp.register(
    name="generate_film_artwork",
    description="Vygeneruje Jellyfin poster.jpg (1000x1500), fanart.jpg (1920x1080) a nativni editovatelny PhotoCraft projekt (.pcraft) z nejlepsiho klicoveho snimku.",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "title": {"type": "string"},
            "subtitle": {"type": "string", "default": ""},
            "year": {"type": "string", "default": ""},
            "style": {"type": "string", "default": "retro8mm"},
            "keyframe_path": {"type": "string"},
            "out_dir": {"type": "string"},
        },
        "required": ["project_id", "title"],
    },
)
def tool_generate_film_artwork(
    project_id: str,
    title: str,
    subtitle: str = "",
    year: str = "",
    style: str = "retro8mm",
    keyframe_path: Optional[str] = None,
    out_dir: Optional[str] = None,
) -> dict[str, Any]:
    pid = validate_project_id(project_id)
    theme = STYLE_THEMES.get(style, STYLE_THEMES["retro8mm"])
    kf = _safe_path(keyframe_path) if keyframe_path else _pick_best_keyframe(pid)
    if not kf or not kf.is_file():
        raise FileNotFoundError(f"Nebyl nalezen vhodny klicovy snimek pro {pid}.")

    target_dir = _safe_path(out_dir) if out_dir else (PROJECTS_DIR / pid / "artwork")
    target_dir.mkdir(parents=True, exist_ok=True)
    poster_jpg = target_dir / "poster.jpg"
    fanart_jpg = target_dir / "fanart.jpg"
    poster_pcraft = target_dir / "poster.pcraft"

    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        p_base = Path(td) / "poster_base.png"
        f_base = Path(td) / "fanart_base.png"
        _make_poster_canvas(kf, p_base, theme["accent"])
        _make_fanart_canvas(kf, f_base, theme["accent"])

        # Build layered PhotoCraft document with native grading + real editable type layers
        title_size = 76 if len(title) <= 18 else (60 if len(title) <= 26 else 48)
        poster_cmds = [
            ("image.adjustments.brightnessContrast", theme["bc"]),
            ("image.adjustments.vibrance", theme["vib"]),
        ]
        if year:
            poster_cmds.append(("type.create", {
                "x": 500, "y": 170, "text": str(year), "name": "Year",
                "align": "center", "font": theme["font"], "size": 52, "color": theme["accent"],
            }))
        poster_cmds.append(("type.create", {
            "x": 500, "y": 1190, "text": title, "name": "Title",
            "align": "center", "font": theme["font"], "size": title_size, "color": theme["title_color"],
        }))
        if subtitle:
            poster_cmds.append(("type.create", {
                "x": 500, "y": 1335, "text": subtitle, "name": "Subtitle",
                "align": "center", "font": theme["font"], "size": 28, "color": theme["sub_color"],
            }))

        # Save layered .pcraft
        pc_args = [CLI_BIN, "run", "--no-gpu", str(p_base)]
        for cid, params in poster_cmds:
            pc_args += ["--cmd", cid, "--params", json.dumps(params, ensure_ascii=False)]
        pc_args += ["--out", str(poster_pcraft)]
        r1 = subprocess.run(pc_args, text=True, capture_output=True, timeout=120)
        if r1.returncode != 0 or not poster_pcraft.is_file():
            raise RuntimeError(f"photocraft-cli poster.pcraft selhalo: {r1.stderr.strip()[:600]} {r1.stdout.strip()[:400]}")

        # Export flat poster.jpg from .pcraft (preserves exact WYSIWYG typography + grading)
        r2 = subprocess.run(
            [CLI_BIN, "convert", "--no-gpu", str(poster_pcraft), str(poster_jpg), "--quality", "92"],
            text=True, capture_output=True, timeout=120,
        )
        if r2.returncode != 0 or not poster_jpg.is_file():
            raise RuntimeError(f"photocraft-cli poster.jpg selhalo: {r2.stderr.strip()[:600]}")

        # Grade & export fanart.jpg with subtle title watermark
        fa_args = [
            CLI_BIN, "run", "--no-gpu", str(f_base),
            "--cmd", "image.adjustments.brightnessContrast", "--params", json.dumps(theme["bc"]),
            "--cmd", "image.adjustments.vibrance", "--params", json.dumps(theme["vib"]),
            "--cmd", "type.create", "--params", json.dumps({
                "x": 110, "y": 955, "text": title, "name": "FanartTitle",
                "align": "left", "font": theme["font"], "size": 68, "color": theme["title_color"],
            }, ensure_ascii=False),
            "--out", str(fanart_jpg), "--quality", "92",
        ]
        r3 = subprocess.run(fa_args, text=True, capture_output=True, timeout=120)
        if r3.returncode != 0 or not fanart_jpg.is_file():
            raise RuntimeError(f"photocraft-cli fanart.jpg selhalo: {r3.stderr.strip()[:600]} {r3.stdout.strip()[:400]}")

    return {
        "project_id": pid,
        "source_keyframe": str(kf),
        "poster_jpg": str(poster_jpg),
        "poster_size_bytes": poster_jpg.stat().st_size,
        "fanart_jpg": str(fanart_jpg),
        "fanart_size_bytes": fanart_jpg.stat().st_size,
        "photocraft_project": str(poster_pcraft),
        "pcraft_size_bytes": poster_pcraft.stat().st_size,
    }


app.include_router(mcp.router())


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "kinolab-photocraft", "engine": "photocraft-cli v0.24.6", "tools": list(mcp.tools.keys())}
