"""KinoLab Studio 2027 — Automatic Scene Describer (offline OpenCV CV + optional VLM hook)."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

_FRONTAL_CASCADE: Optional[cv2.CascadeClassifier] = None
_PROFILE_CASCADE: Optional[cv2.CascadeClassifier] = None


def _get_cascades() -> tuple[Optional[cv2.CascadeClassifier], Optional[cv2.CascadeClassifier]]:
    global _FRONTAL_CASCADE, _PROFILE_CASCADE
    if _FRONTAL_CASCADE is None:
        p1 = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if p1.is_file():
            c = cv2.CascadeClassifier(str(p1))
            if not c.empty():
                _FRONTAL_CASCADE = c
    if _PROFILE_CASCADE is None:
        p2 = Path(cv2.data.haarcascades) / "haarcascade_profileface.xml"
        if p2.is_file():
            c = cv2.CascadeClassifier(str(p2))
            if not c.empty():
                _PROFILE_CASCADE = c
    return _FRONTAL_CASCADE, _PROFILE_CASCADE


def _count_faces(gray: np.ndarray) -> int:
    fc, pc = _get_cascades()
    boxes: list[tuple[int, int, int, int]] = []
    eq = cv2.equalizeHist(gray)
    if fc is not None:
        det = fc.detectMultiScale(eq, scaleFactor=1.12, minNeighbors=5, minSize=(28, 28))
        for (x, y, w, h) in (det if len(det) else []):
            boxes.append((int(x), int(y), int(w), int(h)))
    if pc is not None:
        det_p = pc.detectMultiScale(eq, scaleFactor=1.12, minNeighbors=5, minSize=(28, 28))
        for (x, y, w, h) in (det_p if len(det_p) else []):
            cx, cy = x + w * 0.5, y + h * 0.5
            dup = any(
                abs(cx - (bx + bw * 0.5)) < max(w, bw) * 0.65
                and abs(cy - (by + bh * 0.5)) < max(h, bh) * 0.65
                for bx, by, bw, bh in boxes
            )
            if not dup:
                boxes.append((int(x), int(y), int(w), int(h)))
    return len(boxes)


def _compute_motion(bgr_prev: Optional[np.ndarray], bgr_next: Optional[np.ndarray]) -> float:
    if bgr_prev is None or bgr_next is None:
        return 0.0
    g1 = cv2.cvtColor(cv2.resize(bgr_prev, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(cv2.resize(bgr_next, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    mad = float(np.mean(np.abs(g2 - g1)))
    return round(max(0.0, min(1.0, mad / 38.0)), 3)


def _compute_warmth(bgr: np.ndarray, is_bw: bool) -> float:
    if is_bw:
        return 0.0
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    b_shift = float(np.mean(lab[:, :, 2]) - 128.0)
    a_shift = float(np.mean(lab[:, :, 1]) - 128.0)
    # Positive = warm golden/orange analog tone, negative = cool daylight/blue
    return round(max(-40.0, min(40.0, b_shift + 0.35 * a_shift)), 2)


def _detect_underwater(bgr: np.ndarray, is_bw: bool) -> tuple[bool, float]:
    """Detect underwater blue/cyan color cast from red-channel attenuation."""
    if is_bw:
        return False, 0.0
    b_mean = float(np.mean(bgr[:, :, 0]))
    g_mean = float(np.mean(bgr[:, :, 1]))
    r_mean = float(np.mean(bgr[:, :, 2]))
    b_over_r = b_mean / max(1.0, r_mean)
    g_over_r = g_mean / max(1.0, r_mean)
    if b_over_r >= 1.55 and g_over_r >= 1.25 and b_mean >= 85.0:
        strength = round(min(0.92, max(0.30, (b_over_r - 1.35) / 1.9)), 2)
        return True, strength
    return False, 0.0


def _detect_outdoor_sky(bgr: np.ndarray, is_bw: bool) -> bool:
    if is_bw:
        return False
    h = bgr.shape[0]
    top = bgr[: max(1, h // 3), :, :]
    hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV).astype(np.float32)
    val_mean = float(np.mean(hsv[:, :, 2]))
    lab_top = cv2.cvtColor(top, cv2.COLOR_BGR2LAB).astype(np.float32)
    b_mean = float(np.mean(lab_top[:, :, 2]) - 128.0)
    return val_mean >= 138.0 and b_mean <= 2.5


def _try_vlm_caption(bgr: np.ndarray, vlm_url: str, vlm_model: str, vlm_key: str) -> Optional[str]:
    if not vlm_url:
        return None
    try:
        import json
        import urllib.request

        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return None
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        prompt = (
            "Popiš jednou stručnou českou větou (max 18 slov) co je na tomto filmovém záběru "
            "(prostředí, osoby, předměty, nálada, světlo) pro výběr filmové hudby."
        )
        base_url = vlm_url.rstrip("/")
        provider = os.environ.get("VLM_PROVIDER", "auto").strip().lower()
        use_ollama = provider == "ollama" or (provider == "auto" and ("11434" in base_url or base_url.endswith("/api/chat")))

        if use_ollama:
            endpoint = base_url if base_url.endswith("/api/chat") else f"{base_url}/api/chat"
            payload = {
                "model": vlm_model or "qwen2.5vl:3b",
                "messages": [{"role": "user", "content": prompt, "images": [b64]}],
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": 80},
            }
            headers = {"Content-Type": "application/json"}
        else:
            endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
            payload = {
                "model": vlm_model or "gpt-4o-mini",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    }
                ],
                "max_tokens": 80,
                "temperature": 0.2,
            }
            headers = {"Content-Type": "application/json"}
            if vlm_key:
                headers["Authorization"] = f"Bearer {vlm_key}"

        req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if use_ollama:
                txt = str((data.get("message") or {}).get("content") or "").strip()
            else:
                txt = str((data.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
            return txt if txt else None
    except Exception:
        return None


def describe_scene(
    bgr_mid: np.ndarray,
    bgr_prev: Optional[np.ndarray] = None,
    bgr_next: Optional[np.ndarray] = None,
    is_bw: bool = False,
    brightness: float = 60.0,
    chroma: float = 0.0,
    sharpness: float = 100.0,
    vlm_url: str = "",
    vlm_model: str = "",
    vlm_key_file: str = "",
) -> dict[str, Any]:
    """Produces Czech visual caption + structured tags + face count + warmth + motion score."""
    gray = cv2.cvtColor(bgr_mid, cv2.COLOR_BGR2GRAY)
    contrast = float(np.std(gray))
    faces = _count_faces(gray)
    warmth = _compute_warmth(bgr_mid, is_bw)
    motion = _compute_motion(bgr_prev, bgr_next)
    is_underwater, underwater_strength = _detect_underwater(bgr_mid, is_bw)

    tags: list[str] = ["bw" if is_bw else "color"]
    parts: list[str] = []

    if is_underwater:
        tags.append("underwater")
        parts.append("Podvodní záběr s modrozeleným závojem")
    elif is_bw:
        if brightness < 42:
            tags.append("dark_interior")
            parts.append("Temný černobílý archivní záběr")
        elif brightness > 135:
            tags.append("bright_scene")
            parts.append("Světlý černobílý záběr")
        else:
            parts.append("Černobílý archivní záběr")
    else:
        if warmth >= 8.0:
            tags.append("warm_analog")
            parts.append("Teplý barevný analogový záběr")
        elif warmth <= -4.0:
            tags.append("cool_daylight")
            parts.append("Chladnější barevný záběr")
        else:
            parts.append("Barevný záběr")
        if brightness < 52:
            tags.append("dark_interior")
            parts.append("v přítmí")
        elif brightness > 135:
            tags.append("bright_scene")
            parts.append("za jasného světla")
        elif chroma >= 16.0:
            tags.append("vibrant_interior")
            parts.append("v živém interiéru")

    if faces >= 2:
        tags.extend(["people", "group"])
        parts.append(f"se skupinou osob ({faces} tváře)")
    elif faces == 1:
        tags.append("people")
        parts.append("s osobou v popředí")

    if motion >= 0.35:
        tags.append("dynamic")
        parts.append("s živým pohybem")
    elif motion >= 0.14:
        tags.append("moderate_motion")
        parts.append("s mírným pohybem")
    else:
        tags.append("calm")
        parts.append("s klidnou kamerou")

    if (not is_underwater) and _detect_outdoor_sky(bgr_mid, is_bw):
        tags.append("outdoor_sky")
        parts.insert(0, "Venkovní")
    if brightness < 36:
        tags.append("night_lowkey")
    elif not is_bw and warmth >= 10.0 and brightness >= 65:
        tags.append("golden_warm")
    if sharpness < 65:
        tags.append("soft_archival")
    if contrast > 55:
        tags.append("high_contrast")

    caption = " ".join(parts).strip() + "."

    # Optional VLM override when configured
    vurl = (vlm_url or os.environ.get("VLM_API_URL", "")).strip()
    if vurl:
        vkey = ""
        vkf = (vlm_key_file or os.environ.get("VLM_API_KEY_FILE", "")).strip()
        if vkf and Path(vkf).is_file():
            vkey = Path(vkf).read_text(encoding="utf-8").strip()
        vcap = _try_vlm_caption(bgr_mid, vurl, vlm_model or os.environ.get("VLM_MODEL", ""), vkey)
        if vcap:
            caption = vcap
            tags.append("vlm_caption")

    return {
        "visual_caption": caption,
        "visual_tags": sorted(set(tags)),
        "faces_count": faces,
        "warmth": warmth,
        "motion_score": motion,
        "is_underwater": is_underwater,
        "underwater_strength": underwater_strength,
    }
