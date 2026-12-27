import gc
import json
import os
import re
import subprocess
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import onnxruntime as ort

MODELS_DIR = Path(os.environ.get("KINOLAB_MODELS_DIR", "/models/models"))
OV_CACHE_DIR = Path(os.environ.get("KINOLAB_OV_CACHE", "/models/ov-cache"))
MUSIC_DIR = Path(os.environ.get("KINOLAB_MUSIC_DIR", "/models/music"))
OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILES = {
    "drunet": "drunet_color.onnx",
    "nafnet": "NAFNet-SIDD-width64_v1.onnx",
    "scunet_gan": "SCUNet-GAN.onnx",
    "scunet_psnr": "SCUNet-PSNR.onnx",
    "ddcolor": "ddcolor-tiny-512-mixed.onnx",
    "ddcolor_large": "ddcolor-paper-512-mixed.onnx",
    "realesrgan_x2": "real_esrgan_x2.onnx",
    "span_x2": "span-x2.onnx",
}


@dataclass
class RenderParams:
    crop_auto: bool = True
    crop_x: int = 0
    crop_y: int = 0
    crop_w: int = 0
    crop_h: int = 0
    dust_strength: int = 40          # 0..100
    stabilize_strength: int = 50     # 0..100
    deflicker: bool = True
    auto_wb: bool = False
    auto_colorize_bw: bool = False
    colorize_model: str = "ddcolor_large"  # ddcolor_large | ddcolor_tiny
    shadow_lift: float = 0.06        # 0.0..0.35
    gamma: float = 1.08              # 0.7..1.6
    contrast: float = 1.06           # 0.8..1.4
    warm_fix: float = 0.08           # -0.25..0.25 (positive cools yellow cast)
    saturation: float = 1.15         # 0.0..1.8
    denoise_engine: str = "drunet"   # drunet | nlmeans | nafnet | scunet_gan | scunet_psnr | none
    denoise_sigma: float = 35.0      # 5..65 (for drunet / nlmeans)
    work_width: int = 768            # processing width (multiple of 32), 0 = full cropped width
    colorize_strength: float = 0.0   # 0.0..1.0 (DDColor AI)
    upscale_engine: str = "none"     # none | span_x2 | realesrgan_x2
    sharpen: float = 0.25            # 0.0..1.0
    grain_strength: float = 5.0      # 0..25 (subtle film grain after denoise)
    framing: str = "blur_16_9"       # blur_16_9 | crop_4_3 | keep
    output_res: str = "1080p"        # 720p | 1080p | 4k | orig
    audio_mode: str = "original"     # original | normalize | music_cc | mute
    mode: str = "sample30"           # sample30 | full
    sample_start: float = 230.0      # seconds
    suffix: str = "-kinolab"


class ModelManager:
    """Thread-safe lazy cache for ONNX Runtime sessions on Intel OpenVINO GPU."""

    def __init__(self, max_sessions: int = 3) -> None:
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, tuple[ort.InferenceSession, str]] = OrderedDict()
        self._max_sessions = max_sessions

    def available_models(self) -> dict[str, bool]:
        return {k: (MODELS_DIR / fname).exists() for k, fname in MODEL_FILES.items()}

    def get(self, key: str) -> tuple[ort.InferenceSession, str]:
        with self._lock:
            if key in self._sessions:
                self._sessions.move_to_end(key)
                return self._sessions[key]
            path = MODELS_DIR / MODEL_FILES[key]
            if not path.exists():
                raise FileNotFoundError(f"Model {key} nenalezen: {path}")
            while len(self._sessions) >= self._max_sessions:
                self._sessions.popitem(last=False)
                gc.collect()
            so = ort.SessionOptions()
            so.enable_cpu_mem_arena = False
            so.enable_mem_pattern = False
            so.intra_op_num_threads = 2
            so.inter_op_num_threads = 1
            if key == "scunet_gan" or key == "scunet_psnr":
                candidates = [
                    ("CUDA", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
                    ("OV_CPU", [("OpenVINOExecutionProvider", {"device_type": "CPU"})]),
                ]
            else:
                candidates = [
                    ("OV_GPU_FP16", [("OpenVINOExecutionProvider", {"device_type": "GPU", "precision": "FP16", "cache_dir": str(OV_CACHE_DIR)}), "CPUExecutionProvider"]),
                    ("OV_GPU", [("OpenVINOExecutionProvider", {"device_type": "GPU", "cache_dir": str(OV_CACHE_DIR)}), "CPUExecutionProvider"]),
                    ("OV_CPU", [("OpenVINOExecutionProvider", {"device_type": "CPU"})]),
                ]
            last_err = None
            for label, provs in candidates:
                try:
                    sess = ort.InferenceSession(str(path), sess_options=so, providers=provs)
                    self._sessions[key] = (sess, label)
                    return sess, label
                except Exception as e:
                    last_err = e
            raise RuntimeError(f"Nelze nacist model {key}: {last_err}")

    def unload_all(self) -> None:
        with self._lock:
            self._sessions.clear()
        gc.collect()


MODELS = ModelManager()


def probe_video(path: str) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    vstream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    astream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    fps_str = vstream.get("avg_frame_rate", "25/1")
    try:
        num, den = fps_str.split("/")
        fps = float(num) / float(den) if float(den) else 25.0
    except Exception:
        fps = 25.0
    dur = float(data.get("format", {}).get("duration", 0.0) or 0.0)
    size = int(data.get("format", {}).get("size", 0) or 0)
    return {
        "path": path,
        "duration": dur,
        "size": size,
        "width": int(vstream.get("width", 0) or 0),
        "height": int(vstream.get("height", 0) or 0),
        "fps": round(fps, 3),
        "video_codec": vstream.get("codec_name", ""),
        "has_audio": astream is not None,
        "audio_codec": astream.get("codec_name", "") if astream else None,
        "audio_channels": int(astream.get("channels", 0) or 0) if astream else 0,
    }


def detect_crop(path: str, timestamp_s: float = 60.0) -> tuple[int, int, int, int]:
    info = probe_video(path)
    ts = min(max(0.0, timestamp_s), max(0.0, info["duration"] - 5.0))
    cmd = [
        "ffmpeg", "-hide_banner", "-ss", f"{ts:.2f}", "-t", "6", "-i", path,
        "-vf", "cropdetect=24:16:0", "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    matches = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", res.stderr)
    if not matches:
        return 0, 0, info["width"], info["height"]
    counts: dict[tuple[int, int, int, int], int] = {}
    for w, h, x, y in matches:
        k = (int(x), int(y), int(w), int(h))
        counts[k] = counts.get(k, 0) + 1
    best = max(counts.items(), key=lambda kv: kv[1])[0]
    x, y, w, h = best
    # Ignore tiny/broken crop
    if w < info["width"] * 0.4 or h < info["height"] * 0.4:
        return 0, 0, info["width"], info["height"]
    return x, y, w, h


def _pad_reflect(arr: np.ndarray, mult: int) -> tuple[np.ndarray, int, int]:
    h, w, _ = arr.shape
    hp = (mult - h % mult) % mult
    wp = (mult - w % mult) % mult
    if hp or wp:
        return np.pad(arr, ((0, hp), (0, wp), (0, 0)), mode="reflect"), h, w
    return arr, h, w


def remove_dust_3frame(prev_rgb: np.ndarray, curr_rgb: np.ndarray, next_rgb: np.ndarray, strength: int) -> np.ndarray:
    """Motion-gated temporal speck/hair remover for 8mm film."""
    if strength <= 0:
        return curr_rgb
    s = strength / 100.0
    p = prev_rgb.astype(np.float32)
    c = curr_rgb.astype(np.float32)
    n = next_rgb.astype(np.float32)
    # Temporal median of neighbors' average and current
    med = np.median(np.stack([p, c, n], axis=0), axis=0)
    # Motion gate: only replace where prev & next agree closely (static background/subject)
    pn_diff = np.mean(np.abs(p - n), axis=2)
    curr_dev = np.mean(np.abs(c - med), axis=2)
    # Thresholds scale with strength
    motion_thr = 22.0 + 18.0 * s
    speck_thr = 26.0 - 14.0 * s
    # Specks are sharp small outliers relative to local neighborhood too
    gray = cv2.cvtColor(curr_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    local_med = cv2.medianBlur(curr_rgb, 5)
    local_dev = np.mean(np.abs(c - local_med.astype(np.float32)), axis=2)
    mask = (pn_diff < motion_thr) & (curr_dev > speck_thr) & (local_dev > speck_thr * 0.65)
    mask_f = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0)[:, :, None]
    out = c * (1.0 - mask_f) + med * mask_f
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_color_recovery(rgb: np.ndarray, p: RenderParams) -> np.ndarray:
    x = rgb.astype(np.float32) / 255.0
    # Shadow lift & contrast S-curve
    if p.shadow_lift > 0.0:
        x = np.clip(x + p.shadow_lift * (1.0 - x) ** 2.2, 0.0, 1.0)
    if abs(p.gamma - 1.0) > 0.005:
        x = np.power(np.clip(x, 1e-6, 1.0), 1.0 / p.gamma)
    if abs(p.contrast - 1.0) > 0.005:
        x = np.clip((x - 0.5) * p.contrast + 0.5, 0.0, 1.0)
    # Remove yellow-brown faded dye cast (warm_fix > 0 boosts blue, trims red slightly)
    if abs(p.warm_fix) > 0.002:
        r_gain = 1.0 - p.warm_fix * 0.55
        g_gain = 1.0 + p.warm_fix * 0.05
        b_gain = 1.0 + p.warm_fix * 1.15
        x[:, :, 0] *= r_gain
        x[:, :, 1] *= g_gain
        x[:, :, 2] *= b_gain
        x = np.clip(x, 0.0, 1.0)
    # Saturation in HSV
    if abs(p.saturation - 1.0) > 0.01:
        hsv = cv2.cvtColor((x * 255.0).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * p.saturation, 0.0, 255.0)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return (x * 255.0).round().astype(np.uint8)


def apply_ai_denoise(rgb: np.ndarray, engine: str, sigma: float) -> np.ndarray:
    if engine == "none":
        return rgb
    if engine == "nlmeans":
        h = max(3.0, sigma * 0.32)
        return cv2.fastNlMeansDenoisingColored(rgb, None, h, h * 0.85, 7, 15)
    arr0 = rgb.astype(np.float32) / 255.0
    if engine == "drunet":
        sess, _ = MODELS.get("drunet")
        arr, h0, w0 = _pad_reflect(arr0, 8)
        H, W, _ = arr.shape
        rgb_t = np.transpose(arr, (2, 0, 1))[None, ...]
        nmap = np.full((1, 1, H, W), np.clip(sigma, 1.0, 80.0) / 255.0, dtype=np.float32)
        inp = np.concatenate([rgb_t, nmap], axis=1)
        out = sess.run([sess.get_outputs()[0].name], {sess.get_inputs()[0].name: inp})[0]
        y = np.clip(out[0, :, :h0, :w0], 0.0, 1.0)
        return (np.transpose(y, (1, 2, 0)) * 255.0).round().astype(np.uint8)
    if engine == "nafnet":
        sess, _ = MODELS.get("nafnet")
        arr, h0, w0 = _pad_reflect(arr0, 32)
        inp = np.transpose(arr, (2, 0, 1))[None, ...]
        out = sess.run([sess.get_outputs()[0].name], {sess.get_inputs()[0].name: inp})[0]
        y = np.clip(out[0, :, :h0, :w0], 0.0, 1.0)
        return (np.transpose(y, (1, 2, 0)) * 255.0).round().astype(np.uint8)
    if engine in ("scunet_gan", "scunet_psnr"):
        sess, _ = MODELS.get(engine)
        arr, h0, w0 = _pad_reflect(arr0, 64)
        inp = np.transpose(arr, (2, 0, 1))[None, ...]
        out = sess.run([sess.get_outputs()[0].name], {sess.get_inputs()[0].name: inp})[0]
        y = np.clip(out[0, :, :h0, :w0], 0.0, 1.0)
        return (np.transpose(y, (1, 2, 0)) * 255.0).round().astype(np.uint8)
    return rgb


def _resolve_work_dims(cw: int, ch: int, req_w: int) -> tuple[int, int]:
    if req_w <= 0:
        ww = min(1536, max(256, int(round(cw / 32.0)) * 32))
    else:
        ww = min(1536, max(256, int(round(req_w / 32.0)) * 32))
    wh = max(160, int(round(ch * (ww / cw) / 32.0)) * 32)
    return ww, wh


def measure_lab_chroma(rgb: np.ndarray) -> float:
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    return float(np.mean(np.hypot(lab[:, :, 1], lab[:, :, 2])))


def apply_auto_wb(rgb: np.ndarray, chroma: float, wb_state: Optional[dict] = None, strength: float = 0.78) -> np.ndarray:
    """Robust percentile exposure stretch + gentle Grey-World WB (color frames only) with optional EMA."""
    x = rgb.astype(np.float32) / 255.0
    luma = 0.299 * x[:, :, 0] + 0.587 * x[:, :, 1] + 0.114 * x[:, :, 2]
    lo = float(np.clip(np.percentile(luma, 2.0), 0.0, 0.22))
    hi = float(np.percentile(luma, 98.5))
    if hi < 0.09:
        lo = 0.0
        scale = 1.0
    else:
        scale = min(4.2, 0.86 / max(hi - lo, 0.08))
    if chroma >= 6.0 and hi >= 0.09:
        ch_means = np.mean(x, axis=(0, 1))
        avg = float(np.mean(ch_means))
        raw_gain = np.clip(avg / (ch_means + 1e-4), 0.78, 1.28)
        ch_gain = 1.0 + (raw_gain - 1.0) * 0.65
    else:
        ch_gain = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    if wb_state is not None:
        if "lo" not in wb_state:
            wb_state["lo"] = lo
            wb_state["scale"] = scale
            wb_state["ch_gain"] = ch_gain.copy()
        else:
            alpha = 0.08
            wb_state["lo"] = wb_state["lo"] * (1.0 - alpha) + lo * alpha
            wb_state["scale"] = wb_state["scale"] * (1.0 - alpha) + scale * alpha
            wb_state["ch_gain"] = wb_state["ch_gain"] * (1.0 - alpha) + ch_gain * alpha
        lo = wb_state["lo"]
        scale = wb_state["scale"]
        ch_gain = wb_state["ch_gain"]
    y = np.clip((x - lo) * scale * ch_gain[None, None, :] + 0.02, 0.0, 1.0)
    out = x * (1.0 - strength) + y * strength
    return (np.clip(out, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def effective_colorize_strength(p: RenderParams, chroma: float, ab_state: Optional[dict] = None) -> float:
    if not p.auto_colorize_bw:
        return float(p.colorize_strength)
    c = chroma
    if ab_state is not None:
        if ab_state.get("chroma_ema") is None:
            ab_state["chroma_ema"] = c
        else:
            alpha = 0.20
            ab_state["chroma_ema"] = ab_state["chroma_ema"] * (1.0 - alpha) + c * alpha
        c = float(ab_state["chroma_ema"])
    bw_weight = float(np.clip((11.0 - c) / (11.0 - 5.5), 0.0, 1.0))
    target = float(p.colorize_strength) if p.colorize_strength > 0.05 else 0.85
    return float(target * bw_weight)


def apply_ddcolor(rgb: np.ndarray, strength: float, ab_state: Optional[dict] = None, model_name: str = "ddcolor_large") -> np.ndarray:
    """AI colorization (DDColor-Large or Tiny) with proper float32 Lab scaling + optional temporal EMA."""
    if strength <= 0.005:
        return rgb
    key = "ddcolor_large" if model_name == "ddcolor_large" else "ddcolor"
    if not (MODELS_DIR / MODEL_FILES[key]).exists():
        key = "ddcolor"
    sess, _ = MODELS.get(key)
    h0, w0, _ = rgb.shape
    rgb_f = rgb.astype(np.float32) / 255.0
    lab_orig = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2LAB)  # L in [0, 100], a/b in [-127, 127]
    small = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    gray_rgb = np.stack([gray, gray, gray], axis=-1).astype(np.float32) / 255.0
    inp = np.transpose(gray_rgb, (2, 0, 1))[None, ...]
    out_ab = sess.run([sess.get_outputs()[0].name], {sess.get_inputs()[0].name: inp})[0][0]
    ab = np.clip(np.transpose(out_ab, (1, 2, 0)).astype(np.float32), -127.0, 127.0)
    if ab_state is not None:
        if "ema" not in ab_state or ab_state["ema"] is None:
            ab_state["ema"] = ab
        else:
            alpha = 0.25
            ab_state["ema"] = ab_state["ema"] * (1.0 - alpha) + ab * alpha
        ab = ab_state["ema"]
    ab_up = cv2.resize(ab, (w0, h0), interpolation=cv2.INTER_CUBIC)
    lab_new = lab_orig.copy()
    lab_new[:, :, 1:3] = lab_orig[:, :, 1:3] * (1.0 - strength) + ab_up * strength
    rgb_out = cv2.cvtColor(lab_new, cv2.COLOR_LAB2RGB)
    return (np.clip(rgb_out, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def _tile_weight_2d(size: int, overlap: int) -> np.ndarray:
    w = np.ones(size, dtype=np.float32)
    if overlap > 0:
        ramp = np.linspace(0.05, 1.0, overlap, dtype=np.float32)
        w[:overlap] = ramp
        w[-overlap:] = ramp[::-1]
    return np.outer(w, w)[:, :, None]


def apply_ai_upscale(rgb: np.ndarray, engine: str, tile: int = 256, overlap: int = 24) -> np.ndarray:
    """Fixed-tile 2x AI super-resolution (SPAN 2x or Real-ESRGAN 2x) with seamless feather blending."""
    if engine not in ("span_x2", "realesrgan_x2"):
        return rgb
    sess, _ = MODELS.get(engine)
    inp_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    scale = 2
    h, w, _ = rgb.shape
    out_h, out_w = h * scale, w * scale
    acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
    wsum = np.zeros((out_h, out_w, 1), dtype=np.float32)
    stride = tile - overlap
    w_tile = _tile_weight_2d(tile * scale, overlap * scale)

    ys = list(range(0, max(1, h - tile + 1), stride))
    if not ys or ys[-1] + tile < h:
        ys.append(max(0, h - tile))
    xs = list(range(0, max(1, w - tile + 1), stride))
    if not xs or xs[-1] + tile < w:
        xs.append(max(0, w - tile))

    for y0 in ys:
        for x0 in xs:
            patch = rgb[y0:min(h, y0 + tile), x0:min(w, x0 + tile)]
            ph, pw, _ = patch.shape
            pad_b = tile - ph
            pad_r = tile - pw
            if pad_b or pad_r:
                patch_in = np.pad(patch, ((0, pad_b), (0, pad_r), (0, 0)), mode="reflect")
            else:
                patch_in = patch
            arr = patch_in.astype(np.float32) / 255.0
            inp = np.transpose(arr, (2, 0, 1))[None, ...]
            out = sess.run([out_name], {inp_name: inp})[0][0]
            out_rgb = np.clip(np.transpose(out, (1, 2, 0)), 0.0, 1.0)
            oh, ow = ph * scale, pw * scale
            oy0, ox0 = y0 * scale, x0 * scale
            wt = w_tile[:oh, :ow]
            acc[oy0:oy0 + oh, ox0:ox0 + ow] += out_rgb[:oh, :ow] * wt
            wsum[oy0:oy0 + oh, ox0:ox0 + ow] += wt

    merged = acc / np.maximum(wsum, 1e-6)
    return (np.clip(merged, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def apply_sharpen_and_grain(rgb: np.ndarray, sharpen: float, grain: float, rng: np.random.Generator) -> np.ndarray:
    out = rgb
    if sharpen > 0.01:
        blur = cv2.GaussianBlur(out, (0, 0), 1.1)
        out = cv2.addWeighted(out, 1.0 + sharpen * 1.1, blur, -sharpen * 1.1, 0)
    if grain > 0.1:
        # Luma-only subtle film grain (fast, natural, breaks up smooth AI skin)
        h, w, _ = out.shape
        noise = rng.normal(0.0, grain * 0.65, size=(h, w, 1)).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return out


def compute_output_dims(w: int, h: int, framing: str, output_res: str) -> tuple[int, int]:
    if output_res == "720p":
        target_h = 720
    elif output_res == "4k":
        target_h = 2160
    elif output_res == "orig":
        target_h = h if h % 2 == 0 else h - 1
    else:
        target_h = 1080
    if framing == "blur_16_9":
        target_w = int(round(target_h * 16.0 / 9.0 / 2.0)) * 2
        return target_w, target_h
    target_w = int(round(w * (target_h / h) / 2.0)) * 2
    return target_w, target_h


def apply_framing(rgb: np.ndarray, framing: str, out_w: int, out_h: int) -> np.ndarray:
    h, w, _ = rgb.shape
    if framing == "blur_16_9":
        # Center foreground fitting height
        fg_w = int(round(w * (out_h / h) / 2.0)) * 2
        if fg_w > out_w:
            fg_w = out_w
            fg_h = int(round(h * (out_w / w) / 2.0)) * 2
        else:
            fg_h = out_h
        fg = cv2.resize(rgb, (fg_w, fg_h), interpolation=cv2.INTER_LANCZOS4)
        # Background zoomed to fill 16:9, blurred and slightly darkened
        scale_bg = max(out_w / w, out_h / h)
        bg_w = max(out_w, int(round(w * scale_bg)))
        bg_h = max(out_h, int(round(h * scale_bg)))
        # Blur at low resolution first -> 10x faster and ultra smooth!
        small_bg = cv2.resize(rgb, (240, 135), interpolation=cv2.INTER_AREA)
        small_bg = cv2.GaussianBlur(small_bg, (31, 31), 10)
        bg = cv2.resize(small_bg, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        bg = (bg.astype(np.float32) * 0.62).astype(np.uint8)
        ox = (out_w - fg_w) // 2
        oy = (out_h - fg_h) // 2
        bg[oy:oy + fg_h, ox:ox + fg_w] = fg
        return bg
    return cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)


def _read_frames_at(path: str, timestamp_s: float, count: int, crop: tuple[int, int, int, int], work_w: int) -> tuple[list[np.ndarray], int, int]:
    cx, cy, cw, ch = crop
    work_w, work_h = _resolve_work_dims(cw, ch, work_w)
    vf = f"crop={cw}:{ch}:{cx}:{cy},scale={work_w}:{work_h}:flags=area"
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{max(0.0, timestamp_s):.3f}", "-i", path,
        "-frames:v", str(count), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    frame_bytes = work_w * work_h * 3
    n = len(res.stdout) // frame_bytes
    frames = [
        np.frombuffer(res.stdout, dtype=np.uint8, offset=i * frame_bytes, count=frame_bytes).reshape((work_h, work_w, 3)).copy()
        for i in range(n)
    ]
    return frames, work_w, work_h


def render_preview(path: str, timestamp_s: float, p: RenderParams) -> dict:
    info = probe_video(path)
    ts = min(max(0.0, timestamp_s), max(0.0, info["duration"] - 0.5))
    if p.crop_auto:
        crop = detect_crop(path, ts)
    elif p.crop_w > 0 and p.crop_h > 0:
        crop = (p.crop_x, p.crop_y, p.crop_w, p.crop_h)
    else:
        crop = (0, 0, info["width"], info["height"])

    t0 = time.time()
    frames, ww, wh = _read_frames_at(path, max(0.0, ts - 0.08), 3, crop, p.work_width)
    if not frames:
        raise RuntimeError("Nelze nacist snimek z videa.")
    curr = frames[1] if len(frames) >= 3 else frames[0]
    before = curr.copy()

    after = curr
    if p.dust_strength > 0 and len(frames) >= 3:
        after = remove_dust_3frame(frames[0], after, frames[2], p.dust_strength)
    src_chroma = measure_lab_chroma(after)
    if p.auto_wb:
        after = apply_auto_wb(after, src_chroma, None)
    after = apply_color_recovery(after, p)
    after = apply_ai_denoise(after, p.denoise_engine, p.denoise_sigma)
    eff_col = effective_colorize_strength(p, src_chroma, None)
    after = apply_ddcolor(after, eff_col, None, p.colorize_model)
    if p.upscale_engine in ("span_x2", "realesrgan_x2"):
        after = apply_ai_upscale(after, p.upscale_engine)
    rng = np.random.default_rng(42)
    after = apply_sharpen_and_grain(after, p.sharpen, p.grain_strength, rng)
    elapsed = time.time() - t0
    return {
        "before": before,
        "after": after,
        "crop": crop,
        "work_size": [ww, wh],
        "elapsed_s": round(elapsed, 2),
        "timestamp_s": round(ts, 2),
        "detected_chroma": round(src_chroma, 2),
        "effective_colorize": round(eff_col, 2),
    }


def _build_music_audio(target_duration: float, out_m4a: Path) -> bool:
    tracks = sorted(MUSIC_DIR.glob("*.mp3"))
    if not tracks:
        return False
    # Repeat tracks if needed to cover target_duration
    inputs = []
    chosen = []
    total_est = 0.0
    idx = 0
    while total_est < target_duration + 10.0 and idx < 20:
        t = tracks[idx % len(tracks)]
        chosen.append(t)
        info = probe_video(str(t))
        total_est += max(30.0, info["duration"] - 4.0)
        idx += 1
    for t in chosen:
        inputs += ["-i", str(t)]
    if len(chosen) == 1:
        fc = f"[0:a]atrim=0:{target_duration:.2f},asetpts=PTS-STARTPTS,afade=t=in:st=0:d=2,afade=t=out:st={max(0.0, target_duration-4.0):.2f}:d=4,loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
    else:
        parts = []
        last = "[0:a]"
        for i in range(1, len(chosen)):
            nxt = f"[a{i}]"
            parts.append(f"{last}[{i}:a]acrossfade=d=4:c1=tri:c2=tri{nxt}")
            last = nxt
        fade_out_st = max(0.0, target_duration - 4.0)
        parts.append(f"{last}atrim=0:{target_duration:.2f},asetpts=PTS-STARTPTS,afade=t=in:st=0:d=2,afade=t=out:st={fade_out_st:.2f}:d=4,loudnorm=I=-16:TP=-1.5:LRA=11[aout]")
        fc = ";".join(parts)
    cmd = ["ffmpeg", "-y", "-v", "warning", *inputs, "-filter_complex", fc, "-map", "[aout]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(out_m4a)]
    subprocess.run(cmd, check=True)
    return True


def run_render_job(
    job_id: str,
    input_path: str,
    output_path: str,
    p: RenderParams,
    on_progress: Callable[[dict], None],
    cancel_event: threading.Event,
) -> None:
    info = probe_video(input_path)
    fps = info["fps"] if info["fps"] > 1 else 25.0
    if p.mode == "sample30":
        start_s = min(max(0.0, p.sample_start), max(0.0, info["duration"] - 5.0))
        dur_s = min(30.0, max(1.0, info["duration"] - start_s))
    else:
        start_s = 0.0
        dur_s = info["duration"]
    est_frames = max(1, int(round(dur_s * fps)))

    if p.crop_auto:
        crop = detect_crop(input_path, start_s + min(10.0, dur_s / 2.0))
    elif p.crop_w > 0 and p.crop_h > 0:
        crop = (p.crop_x, p.crop_y, p.crop_w, p.crop_h)
    else:
        crop = (0, 0, info["width"], info["height"])
    cx, cy, cw, ch = crop
    work_w, work_h = _resolve_work_dims(cw, ch, p.work_width)
    out_w, out_h = compute_output_dims(cw, ch, p.framing, p.output_res)

    on_progress({"status": "running", "stage": "Priprava audia", "progress": 0, "total_frames": est_frames})

    tmp_audio = Path(f"/tmp/kinolab_{job_id}_audio.m4a")
    tmp_out = Path(output_path + ".kinolab_tmp.mp4")
    has_ext_audio = False
    try:
        if p.audio_mode == "music_cc":
            has_ext_audio = _build_music_audio(dur_s, tmp_audio)

        dec_cmd = [
            "ffmpeg", "-v", "error",
            *(["-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}"] if p.mode == "sample30" else []),
            "-i", input_path,
            "-vf", f"crop={cw}:{ch}:{cx}:{cy},scale={work_w}:{work_h}:flags=area",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        enc_inputs = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", f"{fps:.6f}", "-i", "-"]
        audio_args: list[str] = []
        if has_ext_audio:
            enc_inputs += ["-i", str(tmp_audio)]
            audio_args = ["-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
        elif p.audio_mode == "mute" or not info["has_audio"]:
            audio_args = ["-map", "0:v:0", "-an"]
        elif p.audio_mode == "normalize":
            enc_inputs += [*(["-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}"] if p.mode == "sample30" else []), "-i", input_path]
            audio_args = ["-map", "0:v:0", "-map", "1:a:0", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
        else:
            enc_inputs += [*(["-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}"] if p.mode == "sample30" else []), "-i", input_path]
            audio_args = ["-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]

        x264_tune = ["-tune", "grain"] if p.grain_strength >= 8 else []
        enc_cmd = [
            "ffmpeg", "-y", "-v", "warning",
            *enc_inputs,
            *audio_args,
            "-c:v", "libx264", "-preset", "fast", "-crf", "17", *x264_tune,
            "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "41",
            "-movflags", "+faststart", "-shortest",
            "-metadata", f"comment=KinoLab Open-Source Remaster ({p.denoise_engine}, DDColor={p.colorize_strength})",
            str(tmp_out),
        ]

        dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert dec.stdout is not None and enc.stdin is not None

        frame_bytes = work_w * work_h * 3
        buf: deque[np.ndarray] = deque(maxlen=3)
        prev_gray: Optional[np.ndarray] = None
        acc_dx, acc_dy = 0.0, 0.0
        ema_dx, ema_dy = 0.0, 0.0
        luma_ema: Optional[float] = None
        wb_state: dict = {}
        ab_state: dict = {"ema": None, "chroma_ema": None}
        rng = np.random.default_rng(12345)
        t_start = time.time()
        done_frames = 0

        def read_next() -> Optional[np.ndarray]:
            raw = dec.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                return None
            return np.frombuffer(raw, dtype=np.uint8).reshape((work_h, work_w, 3)).copy()

        def preprocess_one(prev_f: np.ndarray, curr_f: np.ndarray, next_f: np.ndarray) -> tuple[np.ndarray, float]:
            nonlocal prev_gray, acc_dx, acc_dy, ema_dx, ema_dy, luma_ema
            x = curr_f
            # 1) Dust & dirt removal (3-frame motion-gated)
            if p.dust_strength > 0:
                x = remove_dust_3frame(prev_f, x, next_f, p.dust_strength)
            # 2) Gate-weave / jitter stabilization (translation only, no zoom loss)
            if p.stabilize_strength > 0:
                gray = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32)
                if prev_gray is not None:
                    (dx, dy), resp = cv2.phaseCorrelate(prev_gray, gray)
                    if resp > 0.12 and abs(dx) < 20 and abs(dy) < 20:
                        acc_dx += dx
                        acc_dy += dy
                    alpha = 0.06 + (1.0 - p.stabilize_strength / 100.0) * 0.25
                    ema_dx = ema_dx * (1.0 - alpha) + acc_dx * alpha
                    ema_dy = ema_dy * (1.0 - alpha) + acc_dy * alpha
                    corr_x = float(np.clip(ema_dx - acc_dx, -24.0, 24.0))
                    corr_y = float(np.clip(ema_dy - acc_dy, -24.0, 24.0))
                    # Decay drift back to center gently
                    acc_dx *= 0.98
                    acc_dy *= 0.98
                    ema_dx *= 0.98
                    ema_dy *= 0.98
                    M = np.float32([[1, 0, corr_x], [0, 1, corr_y]])
                    x = cv2.warpAffine(x, M, (work_w, work_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                prev_gray = gray
            # 3) Deflicker (EMA rolling luminance balance)
            if p.deflicker:
                cur_l = float(np.mean(x))
                if cur_l > 5.0:
                    if luma_ema is None:
                        luma_ema = cur_l
                    else:
                        luma_ema = luma_ema * 0.90 + cur_l * 0.10
                    gain = float(np.clip(luma_ema / cur_l, 0.88, 1.14))
                    x = np.clip(x.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
            # 4) Auto-WB / exposure + Color recovery
            src_chroma = measure_lab_chroma(x)
            if p.auto_wb:
                x = apply_auto_wb(x, src_chroma, wb_state)
            x = apply_color_recovery(x, p)
            return x, src_chroma

        def process_one(prev_f: np.ndarray, curr_f: np.ndarray, next_f: np.ndarray) -> np.ndarray:
            x, src_chroma = preprocess_one(prev_f, curr_f, next_f)
            # 5) AI Denoise
            x = apply_ai_denoise(x, p.denoise_engine, p.denoise_sigma)
            # 6) AI Colorization (DDColor-Large/Tiny + optional auto B&W detection + temporal EMA)
            eff_col = effective_colorize_strength(p, src_chroma, ab_state)
            if eff_col > 0.005:
                x = apply_ddcolor(x, eff_col, ab_state, p.colorize_model)
            # 7) Optional 2x AI Upscale (SPAN / Real-ESRGAN)
            if p.upscale_engine in ("span_x2", "realesrgan_x2"):
                x = apply_ai_upscale(x, p.upscale_engine)
            # 8) Sharpen + subtle film grain + framing
            x = apply_sharpen_and_grain(x, p.sharpen, p.grain_strength, rng)
            x = apply_framing(x, p.framing, out_w, out_h)
            return x

        use_ai_denoise = p.denoise_engine in ("drunet", "nafnet", "scunet_gan", "scunet_psnr")
        use_ai_colorize = bool(p.auto_colorize_bw) or (p.colorize_strength > 0.005)
        use_ai_upscale = p.upscale_engine in ("span_x2", "realesrgan_x2")
        ai_stage_count = int(use_ai_denoise) + int(use_ai_colorize) + int(use_ai_upscale)

        def report_progress(stage: str, cur_done: int) -> None:
            elapsed = max(0.01, time.time() - t_start)
            cur_fps = cur_done / elapsed if cur_done > 0 else 0.0
            eta_s = max(0.0, (est_frames - cur_done) / cur_fps) if cur_fps > 0 else 0.0
            on_progress({
                "status": "running",
                "stage": stage,
                "done_frames": cur_done,
                "total_frames": est_frames,
                "progress": min(99, int(round(cur_done * 100.0 / est_frames))),
                "fps": round(cur_fps, 2),
                "eta_s": int(round(eta_s)),
            })

        on_progress({"status": "running", "stage": "Zpracovani snimku", "progress": 0, "total_frames": est_frames})

        # Prime buffer
        f0 = read_next()
        if f0 is None:
            raise RuntimeError("Z videa nebyly nacteny zadne snimky.")
        f1_raw = read_next()
        f1 = f0 if f1_raw is None else f1_raw
        buf.extend([f0, f0, f1])

        if ai_stage_count <= 1:
            while not cancel_event.is_set():
                out_f = process_one(buf[0], buf[1], buf[2])
                enc.stdin.write(out_f.tobytes())
                done_frames += 1
                if done_frames == 1 or done_frames % 10 == 0:
                    report_progress("Zpracovani snimku", done_frames)
                nxt = read_next()
                if nxt is None:
                    break
                buf.append(nxt)

            # Flush final frame
            if not cancel_event.is_set() and len(buf) == 3:
                out_f = process_one(buf[0], buf[1], buf[2])
                enc.stdin.write(out_f.tobytes())
                done_frames += 1
        else:
            # Staged macro-batching: keep only 1 AI model resident in RAM/VRAM per stage
            max_batch = max(16, min(100, (160 * 1024 * 1024) // max(1, frame_bytes)))
            eof_reached = False
            flushed_final = False
            while not cancel_event.is_set() and not flushed_final:
                # Stage 0: CPU pre-filters (exact order preserves EMA state)
                batch_frames: list[np.ndarray] = []
                batch_chromas: list[float] = []
                while len(batch_frames) < max_batch and not cancel_event.is_set():
                    if not eof_reached:
                        x, src_chroma = preprocess_one(buf[0], buf[1], buf[2])
                        batch_frames.append(x)
                        batch_chromas.append(src_chroma)
                        nxt = read_next()
                        if nxt is None:
                            eof_reached = True
                        else:
                            buf.append(nxt)
                    else:
                        if len(buf) == 3:
                            x, src_chroma = preprocess_one(buf[0], buf[1], buf[2])
                            batch_frames.append(x)
                            batch_chromas.append(src_chroma)
                        flushed_final = True
                        break
                if cancel_event.is_set() or not batch_frames:
                    break
                n_batch = len(batch_frames)
                # Stage 1: AI Denoise
                if use_ai_denoise and not cancel_event.is_set():
                    MODELS.unload_all()
                    for i in range(n_batch):
                        if cancel_event.is_set():
                            break
                        batch_frames[i] = apply_ai_denoise(batch_frames[i], p.denoise_engine, p.denoise_sigma)
                        if i == 0 or (i + 1) % 5 == 0 or i + 1 == n_batch:
                            report_progress(f"Faze 1/3 Denoise ({i + 1}/{n_batch})", done_frames)
                    MODELS.unload_all()
                # Stage 2: AI Colorization (DDColor + temporal EMA)
                if use_ai_colorize and not cancel_event.is_set():
                    eff_cols = [effective_colorize_strength(p, ch, ab_state) for ch in batch_chromas]
                    if any(ec > 0.005 for ec in eff_cols):
                        MODELS.unload_all()
                        for i in range(n_batch):
                            if cancel_event.is_set():
                                break
                            if eff_cols[i] > 0.005:
                                batch_frames[i] = apply_ddcolor(batch_frames[i], eff_cols[i], ab_state, p.colorize_model)
                            if i == 0 or (i + 1) % 5 == 0 or i + 1 == n_batch:
                                report_progress(f"Faze 2/3 Barvy ({i + 1}/{n_batch})", done_frames)
                        MODELS.unload_all()
                # Stage 3: AI Upscale + sharpen/grain/framing streamed straight to FFmpeg stdin
                if not cancel_event.is_set():
                    if use_ai_upscale:
                        MODELS.unload_all()
                    for i in range(n_batch):
                        if cancel_event.is_set():
                            break
                        x = batch_frames[i]
                        if use_ai_upscale:
                            x = apply_ai_upscale(x, p.upscale_engine)
                        x = apply_sharpen_and_grain(x, p.sharpen, p.grain_strength, rng)
                        x = apply_framing(x, p.framing, out_w, out_h)
                        enc.stdin.write(x.tobytes())
                        done_frames += 1
                        if done_frames == 1 or done_frames % 5 == 0 or i + 1 == n_batch:
                            report_progress(f"Faze 3/3 Upscale+Encode ({i + 1}/{n_batch})", done_frames)
                    batch_frames.clear()
                    batch_chromas.clear()
                    MODELS.unload_all()

        enc.stdin.close()
        dec.wait(timeout=30)
        enc_rc = enc.wait(timeout=120)
        if cancel_event.is_set():
            tmp_out.unlink(missing_ok=True)
            on_progress({"status": "cancelled", "stage": "Zruseno", "done_frames": done_frames})
            return
        if enc_rc != 0:
            err = (enc.stderr.read() or b"").decode("utf-8", errors="replace")[-800:]
            raise RuntimeError(f"FFmpeg encode selhal ({enc_rc}): {err}")
        os.replace(str(tmp_out), output_path)
        sz = os.path.getsize(output_path)
        on_progress({
            "status": "done",
            "stage": "Hotovo",
            "progress": 100,
            "done_frames": done_frames,
            "total_frames": done_frames,
            "output_path": output_path,
            "output_size": sz,
            "elapsed_s": int(round(time.time() - t_start)),
        })
    finally:
        tmp_audio.unlink(missing_ok=True)
        if cancel_event.is_set() and tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
