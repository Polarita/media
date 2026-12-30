"""Automated unit tests for distribution-based B&W detection and video treatment classification."""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages" / "studio_core") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages" / "studio_core"))
if str(ROOT / "services" / "studio-director") not in sys.path:
    sys.path.insert(0, str(ROOT / "services" / "studio-director"))

from studio_core.schemas import SceneInfo, VideoAnalysis
from director_agent import classify_video_treatment, generate_director_script


def _load_editor_module():
    # Stub heavy optional runtime modules only when running outside agent-editor container
    for mod_name in ("scenedetect", "scene_describer"):
        if mod_name not in sys.modules:
            try:
                __import__(mod_name)
            except Exception:
                stub = types.ModuleType(mod_name)
                if mod_name == "scenedetect":
                    stub.ContentDetector = object
                    stub.SceneManager = object
                    stub.open_video = lambda *a, **k: None
                elif mod_name == "scene_describer":
                    stub.describe_scene = lambda *a, **k: {}
                sys.modules[mod_name] = stub
    spec = importlib.util.spec_from_file_location("agent_editor_app", ROOT / "services" / "agent-editor" / "app.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestBWDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            import cv2  # noqa: F401
            import numpy  # noqa: F401
        except Exception:
            cls.skip_cv = True
            return
        cls.skip_cv = False
        cls.editor = _load_editor_module()

    def test_true_bw_and_sepia_archival(self) -> None:
        if self.skip_cv:
            self.skipTest("cv2/numpy not available")
        import numpy as np
        # Pure monochrome archival frame with slight film grain
        rng = np.random.default_rng(42)
        base = np.full((180, 320, 1), 65, dtype=np.uint8)
        noise = rng.integers(-6, 7, size=(180, 320, 1), dtype=np.int16)
        gray = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        frame = np.repeat(gray, 3, axis=2)
        m = self.editor._measure_metrics(frame)
        self.assertTrue(m["is_bw"], m)
        self.assertLess(m["p95_chroma"], 10.0)
        self.assertLess(m["color_pixel_ratio"], 0.025)

    def test_neutral_wedding_scene_with_colorful_subjects_is_color(self) -> None:
        if self.skip_cv:
            self.skipTest("cv2/numpy not available")
        import numpy as np
        # Mostly white dress + dark suit background (90% neutral), colorful bouquet/skin region (10% BGR)
        frame = np.full((200, 320, 3), 235, dtype=np.uint8)
        frame[:, :140] = (28, 28, 30)  # dark suit
        # 10% vivid color region (flowers/skin tones) -> low mean_chroma, high p95_chroma & color_pixel_ratio
        frame[60:120, 140:250] = (80, 130, 220)  # warm peach/orange in BGR
        m = self.editor._measure_metrics(frame)
        self.assertFalse(m["is_bw"], m)
        self.assertGreater(m["p95_chroma"], 10.0)
        self.assertGreater(m["color_pixel_ratio"], 0.025)

    def test_multiframe_scene_one_dark_two_color(self) -> None:
        if self.skip_cv:
            self.skipTest("cv2/numpy not available")
        import numpy as np
        bw_frame = np.full((120, 160, 3), 30, dtype=np.uint8)
        color_frame = np.full((120, 160, 3), 120, dtype=np.uint8)
        color_frame[20:100, 40:120] = (50, 160, 210)
        m = self.editor._measure_scene_metrics([bw_frame, color_frame, color_frame])
        self.assertFalse(m["is_bw"], m)


class TestDirectorClassification(unittest.TestCase):
    def test_1991_mejdan_archival_restore(self) -> None:
        scenes = [
            SceneInfo(index=i, start_s=i * 20.0, end_s=(i + 1) * 20.0, duration_s=20.0, is_bw=(i < 10), sharpness=170.0)
            for i in range(14)
        ]
        # 10 BW of 14 scenes -> ~71% BW, year 1991
        analysis = VideoAnalysis(input_path="/media/Videa-nestrihana/1991-Mejdan/1991-Mejdan.mp4", duration_s=429.0, width=1920, height=1080, fps=25.0, codec_name="h264", field_order="progressive", scenes=scenes)
        script = generate_director_script(analysis, style="retro8mm", source_name="1991-Mejdan")
        self.assertEqual(script.treatment_mode, "archival_restore")
        self.assertTrue(script.needs_ai_remaster)
        self.assertEqual(script.style, "retro8mm")
        self.assertTrue(any("Černobíl" in ch.title for ch in script.chapters))
        self.assertIn("Restaurováno", script.intro.subtitle)

    def test_2007_sd_zabijacka_archival_restore(self) -> None:
        scenes = [SceneInfo(index=0, start_s=0.0, end_s=120.0, duration_s=120.0, is_bw=False, sharpness=85.0)]
        analysis = VideoAnalysis(input_path="/studio/projects/zab/assembled.mp4", duration_s=120.0, width=720, height=576, fps=25.0, codec_name="h264", field_order="progressive", scenes=scenes)
        cls = classify_video_treatment(analysis, year_int=2007)
        self.assertEqual(cls["treatment_mode"], "archival_restore")
        self.assertTrue(cls["needs_ai_remaster"])

    def test_2026_wedding_modern_digital_and_short_bw_art_clip(self) -> None:
        # Case A: 0% BW
        scenes_a = [SceneInfo(index=i, start_s=i * 80.0, end_s=(i + 1) * 80.0, duration_s=80.0, is_bw=False, sharpness=900.0) for i in range(16)]
        analysis_a = VideoAnalysis(input_path="/studio/projects/svatba/assembled.mp4", duration_s=1280.0, width=1920, height=1080, fps=29.97, codec_name="h264", field_order="progressive", scenes=scenes_a)
        sc_a = generate_director_script(analysis_a, style="retro8mm", source_name="2026-05-svatba-Sedlak")
        self.assertEqual(sc_a.treatment_mode, "digital_modern")
        self.assertFalse(sc_a.needs_ai_remaster)
        self.assertEqual(sc_a.style, "modern")
        self.assertEqual(sc_a.music_mood, "warm cinematic modern")
        self.assertNotIn("Restaurováno", sc_a.intro.subtitle)
        self.assertFalse(any("Černobíl" in ch.title for ch in sc_a.chapters))

        # Case B: One 10s artistic B&W shot inside 21-min modern 1080p wedding
        scenes_b = list(scenes_a)
        scenes_b.append(SceneInfo(index=16, start_s=1280.0, end_s=1290.0, duration_s=10.0, is_bw=True, sharpness=850.0))
        analysis_b = VideoAnalysis(input_path="/studio/projects/svatba/assembled.mp4", duration_s=1290.0, width=1920, height=1080, fps=29.97, codec_name="h264", field_order="progressive", scenes=scenes_b)
        sc_b = generate_director_script(analysis_b, style="retro8mm", source_name="2026-05-svatba-Sedlak")
        self.assertEqual(sc_b.treatment_mode, "digital_modern")
        self.assertFalse(sc_b.needs_ai_remaster)
        self.assertFalse(any("Černobíl" in ch.title for ch in sc_b.chapters))

    def test_2026_greece_underwater_grade(self) -> None:
        scenes = [
            SceneInfo(index=0, start_s=0.0, end_s=60.0, duration_s=60.0, is_bw=False, sharpness=700.0, is_underwater=False),
            SceneInfo(index=1, start_s=60.0, end_s=180.0, duration_s=120.0, is_bw=False, sharpness=500.0, is_underwater=True, underwater_strength=0.75),
        ]
        analysis = VideoAnalysis(input_path="/studio/projects/recko/assembled.mp4", duration_s=180.0, width=1920, height=1080, fps=30.0, codec_name="hevc", field_order="progressive", scenes=scenes)
        script = generate_director_script(analysis, style="retro8mm", source_name="2026-07-dovolena-Recko-potapeni")
        self.assertEqual(script.treatment_mode, "underwater_grade")
        self.assertFalse(script.needs_ai_remaster)
        self.assertTrue(script.underwater_correction)
        self.assertEqual(script.style, "modern")


if __name__ == "__main__":
    unittest.main()
