import json
import math
import os
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

from pipeline import _build_music_audio, detect_crop, probe_video, run_render_job

REGISTRY_PATH = Path("/notes/checkpoints.json")
MAX_REGISTRY_ITEMS = 50
MIN_CHUNK_FRAMES = 25
MAX_CHUNK_FRAMES = 500
DEFAULT_CHUNK_FRAMES = 100
REMOTE_POLL_INTERVAL_S = 8.0
REMOTE_MISS_LIMIT = 5


def _atomic_write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def _verify_video_frames(path: Path) -> int:
    if not path.is_file() or path.stat().st_size < 1024:
        return 0
    try:
        res = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=nb_frames",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        raw = (res.stdout or "").strip()
        if raw.isdigit() and int(raw) > 0:
            return int(raw)
        # Fallback: count packets quickly if nb_frames header absent
        res2 = subprocess.run(
            [
                "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                "-show_entries", "stream=nb_read_frames",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        raw2 = (res2.stdout or "").strip()
        return int(raw2) if raw2.isdigit() else 0
    except Exception:
        return 0


def _extract_chunk(
    input_path: str,
    start_s: float,
    num_frames: int,
    fps: float,
    crop: tuple[int, int, int, int],
    dst_path: Path,
) -> int:
    cx, cy, cw, ch = crop
    pre_ss = max(0.0, start_s - 2.0)
    offset = max(0.0, start_s - pre_ss)
    tmp_path = dst_path.with_suffix(".extract_tmp.mp4")
    tmp_path.unlink(missing_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{pre_ss:.6f}",
        "-i", input_path,
        "-ss", f"{offset:.6f}",
        "-frames:v", str(num_frames),
        "-vf", f"crop={cw}:{ch}:{cx}:{cy}",
        "-fps_mode", "cfr",
        "-r", f"{fps:.6f}",
        "-an",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-g", "1",
        "-pix_fmt", "yuv420p",
        str(tmp_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg extract selhal ({res.returncode}): {(res.stderr or '')[-500:]}")
    if not tmp_path.is_file() or tmp_path.stat().st_size < 1024:
        tmp_path.unlink(missing_ok=True)
        return 0
    nb = _verify_video_frames(tmp_path)
    if nb <= 0:
        tmp_path.unlink(missing_ok=True)
        return 0
    os.replace(str(tmp_path), str(dst_path))
    return nb


def _clamp_chunk_frames(val: int) -> int:
    try:
        n = int(val)
    except Exception:
        n = DEFAULT_CHUNK_FRAMES
    return max(MIN_CHUNK_FRAMES, min(MAX_CHUNK_FRAMES, n))


class CheckpointOrchestrator:
    def __init__(
        self,
        jobs: dict[str, dict],
        cancel_events: dict[str, threading.Event],
        job_lock: threading.Lock,
        render_sem: threading.Semaphore,
        get_worker_health: Callable[..., dict],
        worker_req: Callable[..., tuple[str, dict]],
        to_params: Callable[[dict], object],
        refresh_jellyfin: Callable[[], None],
        upload_chunk_job: Optional[Callable[..., dict]] = None,
        download_job_output: Optional[Callable[..., int]] = None,
        delete_job_files: Optional[Callable[..., None]] = None,
        flush_worker_vram: Optional[Callable[..., dict]] = None,
    ):
        self.jobs = jobs
        self.cancel_events = cancel_events
        self.job_lock = job_lock
        self.render_sem = render_sem
        self.get_worker_health = get_worker_health
        self.worker_req = worker_req
        self.to_params = to_params
        self.refresh_jellyfin = refresh_jellyfin
        self.upload_chunk_job = upload_chunk_job
        self.download_job_output = download_job_output
        self.delete_job_files = delete_job_files
        self.flush_worker_vram = flush_worker_vram
        self._reg_lock = threading.Lock()
        self._active_threads: dict[str, threading.Thread] = {}
        self._remote_ids: dict[str, Optional[str]] = {}
        self._remote_urls: dict[str, Optional[str]] = {}

    # --- Registry helpers ---

    def _load_registry(self) -> list[dict]:
        with self._reg_lock:
            if not REGISTRY_PATH.is_file():
                return []
            try:
                data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
                return data if isinstance(data, list) else []
            except Exception:
                return []

    def _save_registry_entry(self, job_id: str, manifest_path: str, status: str, created_at: float) -> None:
        with self._reg_lock:
            items: list[dict] = []
            if REGISTRY_PATH.is_file():
                try:
                    raw = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
                    if isinstance(raw, list):
                        items = raw
                except Exception:
                    items = []
            items = [it for it in items if it.get("job_id") != job_id]
            items.insert(0, {
                "job_id": job_id,
                "manifest_path": manifest_path,
                "status": status,
                "created_at": created_at,
                "updated_at": time.time(),
            })
            items = items[:MAX_REGISTRY_ITEMS]
            _atomic_write_json(REGISTRY_PATH, items)

    def remove_from_registry(self, job_id: str) -> None:
        with self._reg_lock:
            if not REGISTRY_PATH.is_file():
                return
            try:
                raw = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
                items = [it for it in raw if it.get("job_id") != job_id] if isinstance(raw, list) else []
                _atomic_write_json(REGISTRY_PATH, items)
            except Exception:
                pass

    # --- Job dict helper ---

    def _manifest_to_job_view(self, m: dict, overrides: Optional[dict] = None) -> dict:
        chunks = m.get("chunks", [])
        done_chunks = sum(1 for c in chunks if c.get("status") == "done")
        done_frames = sum(int(c.get("actual_frames", 0)) for c in chunks if c.get("status") == "done")
        total_frames = max(1, int(m.get("total_frames", 1)))
        status = m.get("status", "queued")
        mpath = Path(m.get("manifest_path", ""))
        j = {
            "id": m["id"],
            "backend": m.get("active_backend") or m.get("requested_backend", "auto"),
            "requested_backend": m.get("requested_backend", "auto"),
            "active_backend": m.get("active_backend") or m.get("requested_backend", "auto"),
            "checkpoint": True,
            "chunk_frames": int(m.get("chunk_frames", DEFAULT_CHUNK_FRAMES)),
            "done_chunks": done_chunks,
            "total_chunks": len(chunks),
            "failovers": int(m.get("failovers", 0)),
            "backends_used": list(m.get("backends_used", [])),
            "can_resume": status in ("cancelled", "error") and mpath.is_file(),
            "input_path": m["input_path"],
            "input_name": Path(m["input_path"]).name,
            "output_path": m["output_path"],
            "mode": m.get("mode", "full"),
            "denoise_engine": (m.get("params") or {}).get("denoise_engine", "drunet"),
            "colorize_strength": float((m.get("params") or {}).get("colorize_strength", 0.0)),
            "status": status,
            "stage": m.get("stage", "Ve fronte"),
            "progress": 100 if status == "done" else min(99, int(round(done_frames * 100.0 / total_frames))),
            "done_frames": done_frames,
            "total_frames": int(m.get("total_frames", 0)),
            "fps": float(m.get("fps_live", 0.0)),
            "eta_s": int(m.get("eta_s", 0)),
            "error": m.get("error"),
            "created_at": float(m.get("created_at", time.time())),
        }
        if m.get("output_size") is not None:
            j["output_size"] = m["output_size"]
        if m.get("elapsed_s") is not None:
            j["elapsed_s"] = m["elapsed_s"]
        if overrides:
            j.update(overrides)
        return j

    def _update_job(self, job_id: str, upd: dict) -> None:
        with self.job_lock:
            if job_id in self.jobs:
                self.jobs[job_id].update(upd)

    def _save_manifest(self, m: dict) -> None:
        mpath = Path(m["manifest_path"])
        _atomic_write_json(mpath, m)
        self._save_registry_entry(m["id"], str(mpath), m.get("status", "queued"), float(m.get("created_at", time.time())))

    # --- Public lifecycle ---

    def create_job(
        self,
        input_path: str,
        output_path: str,
        params_dict: dict,
        requested_backend: str = "auto",
        chunk_frames: int = DEFAULT_CHUNK_FRAMES,
        sample_duration: Optional[float] = None,
    ) -> dict:
        req_b = (requested_backend or "auto").strip().lower()
        if req_b not in ("auto", "local", "wendyho-pc"):
            req_b = "auto"
        chunk_n = _clamp_chunk_frames(chunk_frames)

        p = self.to_params(params_dict)
        info = probe_video(input_path)
        fps = info["fps"] if info["fps"] > 1 else 25.0
        if p.mode == "sample30":
            req_dur = float(sample_duration) if sample_duration and sample_duration > 0 else 30.0
            start_s = min(max(0.0, p.sample_start), max(0.0, info["duration"] - 1.0))
            dur_s = min(req_dur, max(1.0, info["duration"] - start_s))
        else:
            start_s = 0.0
            dur_s = info["duration"]

        total_frames = max(1, int(round(dur_s * fps)))
        if p.crop_auto:
            crop = list(detect_crop(input_path, start_s + min(10.0, dur_s / 2.0)))
        elif p.crop_w > 0 and p.crop_h > 0:
            crop = [int(p.crop_x), int(p.crop_y), int(p.crop_w), int(p.crop_h)]
        else:
            crop = [0, 0, int(info["width"]), int(info["height"])]

        job_id = "c_" + uuid.uuid4().hex[:8]
        out_p = Path(output_path)
        ckpt_dir = out_p.parent / f"_kinolab_ckpt_{job_id}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        # Hide checkpoint directory from Jellyfin scanning
        (ckpt_dir / ".ignore").write_text("", encoding="utf-8")

        chunks = []
        num_chunks = int(math.ceil(total_frames / float(chunk_n)))
        for idx in range(num_chunks):
            sf = idx * chunk_n
            cf = min(chunk_n, total_frames - sf)
            chunks.append({
                "index": idx,
                "start_frame": sf,
                "num_frames": cf,
                "start_s": round(start_s + sf / fps, 6),
                "status": "pending",
                "backend": None,
                "actual_frames": 0,
                "out_file": f"out_{idx:04d}.mp4",
                "elapsed_s": 0.0,
            })

        manifest_path = ckpt_dir / "manifest.json"
        m = {
            "version": 1,
            "id": job_id,
            "input_path": input_path,
            "output_path": output_path,
            "ckpt_dir": str(ckpt_dir),
            "manifest_path": str(manifest_path),
            "requested_backend": req_b,
            "active_backend": req_b,
            "mode": p.mode,
            "start_s": round(start_s, 6),
            "dur_s": round(dur_s, 6),
            "fps": fps,
            "has_audio": bool(info.get("has_audio")),
            "crop": crop,
            "chunk_frames": chunk_n,
            "total_frames": total_frames,
            "params": dict(params_dict),
            "status": "queued",
            "stage": "Ve fronte",
            "failovers": 0,
            "backends_used": [],
            "error": None,
            "created_at": time.time(),
            "elapsed_total_s": 0.0,
            "chunks": chunks,
        }
        self._save_manifest(m)
        job_view = self._manifest_to_job_view(m)
        ev = threading.Event()
        with self.job_lock:
            self.jobs[job_id] = job_view
            self.cancel_events[job_id] = ev
        self._start_thread(job_id, m, ev)
        return dict(job_view)

    def _start_thread(self, job_id: str, m: dict, ev: threading.Event) -> None:
        t = threading.Thread(target=self._run_orchestrated, args=(job_id, m, ev), daemon=True)
        self._active_threads[job_id] = t
        t.start()

    def cancel_job(self, job_id: str) -> bool:
        with self.job_lock:
            ev = self.cancel_events.get(job_id)
            if job_id not in self.jobs:
                return False
        if ev:
            ev.set()
        rid = self._remote_ids.get(job_id)
        rurl = self._remote_urls.get(job_id)
        if rid and rurl:
            for candidate in (rid, rid[2:] if rid.startswith("w_") else rid):
                try:
                    self.worker_req("POST", f"/api/jobs/{candidate}/cancel", {}, timeout=5.0, base_url=rurl)
                    break
                except Exception:
                    pass
        self._update_job(job_id, {"stage": "Rusim ulohu…"})
        return True

    def resume_job(self, job_id: str) -> dict:
        with self.job_lock:
            cur = self.jobs.get(job_id)
        manifest_path: Optional[Path] = None
        for it in self._load_registry():
            if it.get("job_id") == job_id:
                mp = Path(str(it.get("manifest_path") or ""))
                if mp.is_file():
                    manifest_path = mp
                break
        if manifest_path is None:
            if cur and cur.get("output_path"):
                cand = Path(cur["output_path"]).parent / f"_kinolab_ckpt_{job_id}" / "manifest.json"
                if cand.is_file():
                    manifest_path = cand
        if manifest_path is None:
            raise FileNotFoundError("Checkpoint manifest nenalezen.")
        if cur and cur.get("status") in ("running", "queued"):
            return dict(cur)

        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        m["status"] = "queued"
        m["stage"] = "Obnovuji z checkpointu…"
        m["error"] = None
        self._save_manifest(m)
        ev = threading.Event()
        job_view = self._manifest_to_job_view(m)
        with self.job_lock:
            self.jobs[job_id] = job_view
            self.cancel_events[job_id] = ev
        self._start_thread(job_id, m, ev)
        return dict(job_view)

    def restore_on_startup(self) -> None:
        for it in self._load_registry():
            jid = it.get("job_id")
            mp = Path(str(it.get("manifest_path") or ""))
            if not jid or not mp.is_file():
                continue
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                continue
            status = m.get("status")
            with self.job_lock:
                if jid in self.jobs:
                    continue
                ev = threading.Event()
                self.jobs[jid] = self._manifest_to_job_view(m)
                self.cancel_events[jid] = ev
            if status in ("running", "queued"):
                m["status"] = "queued"
                m["stage"] = "Automaticke obnoveni po restartu…"
                self._save_manifest(m)
                self._start_thread(jid, m, ev)

    # --- Execution helpers ---

    def _choose_chunk_backend(self, requested_backend: str) -> tuple[str, Optional[str]]:
        if requested_backend == "local":
            return ("local", None)
        wh = self.get_worker_health(force=True)
        if requested_backend == "wendyho-pc":
            if wh.get("online") and wh.get("url"):
                return ("wendyho-pc", wh["url"])
            return ("offline", None)
        # auto: use wendyho-pc only when online AND completely idle
        if wh.get("online") and wh.get("url") and int(wh.get("active_jobs", 0)) == 0:
            return ("wendyho-pc", wh["url"])
        return ("local", None)

    def _chunk_render_params(self, base_params: dict) -> dict:
        cp = dict(base_params)
        cp["mode"] = "full"
        cp["audio_mode"] = "mute"
        cp["crop_auto"] = False
        cp["crop_x"] = 0
        cp["crop_y"] = 0
        cp["crop_w"] = 0
        cp["crop_h"] = 0
        cp["suffix"] = "-done"
        return cp

    def _cleanup_chunk_temps(self, ckpt_dir: Path, idx: int) -> None:
        for pat in (
            f"src_{idx:04d}-done.mp4",
            f"src_{idx:04d}-done.mp4.kinolab_tmp.mp4",
            f"out_{idx:04d}.mp4.kinolab_tmp.mp4",
        ):
            try:
                (ckpt_dir / pat).unlink(missing_ok=True)
            except Exception:
                pass

    def _run_chunk_remote(
        self,
        job_id: str,
        worker_url: str,
        src_path: Path,
        out_path: Path,
        chunk_params: dict,
        idx: int,
        total_chunks: int,
        done_frames_before: int,
        total_frames: int,
        t_session_start: float,
        frames_done_session_ref: list[int],
        cancel_event: threading.Event,
    ) -> tuple[bool, int]:
        """Returns (success, actual_frames)."""
        ckpt_dir = src_path.parent
        remote_tmp_out = ckpt_dir / f"src_{idx:04d}-done.mp4"
        self._cleanup_chunk_temps(ckpt_dir, idx)
        wh = self.get_worker_health(force=False)
        use_http = bool(
            self.upload_chunk_job
            and self.download_job_output
            and wh.get("supports_http_chunks")
        )
        rid = ""
        try:
            if use_http:
                rdata = self.upload_chunk_job(
                    src_path,
                    chunk_params,
                    base_url=worker_url,
                    timeout=180.0,
                )
            else:
                _, rdata = self.worker_req(
                    "POST",
                    "/api/jobs",
                    {"path": str(src_path), "params": chunk_params},
                    timeout=30.0,
                    base_url=worker_url,
                )
            rjob = rdata.get("job") or rdata
            rid = str(rjob.get("id") or "")
            if not rid:
                return (False, 0)
            self._remote_ids[job_id] = rid
            self._remote_urls[job_id] = worker_url
        except Exception:
            return (False, 0)

        misses = 0
        try:
            while True:
                if cancel_event.is_set():
                    for cand in (rid, rid[2:] if rid.startswith("w_") else rid):
                        try:
                            self.worker_req("POST", f"/api/jobs/{cand}/cancel", {}, timeout=5.0, base_url=worker_url)
                            break
                        except Exception:
                            pass
                    return (False, 0)
                time.sleep(REMOTE_POLL_INTERVAL_S)
                try:
                    _, jdata = self.worker_req("GET", "/api/jobs", timeout=12.0, base_url=worker_url)
                    jobs_list = jdata.get("jobs", [])
                    cur = next(
                        (j for j in jobs_list if str(j.get("id", "")) in (rid, rid[2:] if rid.startswith("w_") else f"w_{rid}")),
                        None,
                    )
                    if cur is None:
                        misses += 1
                        if misses >= REMOTE_MISS_LIMIT:
                            for cand in (rid, rid[2:] if rid.startswith("w_") else rid):
                                try:
                                    self.worker_req("POST", f"/api/jobs/{cand}/cancel", {}, timeout=5.0, base_url=worker_url)
                                    break
                                except Exception:
                                    pass
                            return (False, 0)
                        continue
                    misses = 0
                    st = cur.get("status")
                    cf_done = int(cur.get("done_frames", 0))
                    overall_done = min(total_frames, done_frames_before + cf_done)
                    elapsed_s = max(0.01, time.time() - t_session_start)
                    sess_frames = frames_done_session_ref[0] + cf_done
                    cur_fps = float(cur.get("fps") or 0.0)
                    if cur_fps <= 0 and sess_frames > 0:
                        cur_fps = sess_frames / elapsed_s
                    eta_s = int(round(max(0, total_frames - overall_done) / cur_fps)) if cur_fps > 0 else 0
                    self._update_job(job_id, {
                        "backend": "wendyho-pc",
                        "active_backend": "wendyho-pc",
                        "stage": f"Blok {idx + 1}/{total_chunks} (Wendyho-PC)",
                        "done_frames": overall_done,
                        "progress": min(99, int(round(overall_done * 100.0 / max(1, total_frames)))),
                        "fps": round(cur_fps, 2),
                        "eta_s": eta_s,
                    })
                    if st == "done":
                        if use_http:
                            dl_tmp = ckpt_dir / f"out_{idx:04d}.http.mp4"
                            dl_tmp.unlink(missing_ok=True)
                            try:
                                self.download_job_output(rid, dl_tmp, base_url=worker_url, timeout=180.0)
                            except Exception:
                                dl_tmp.unlink(missing_ok=True)
                                self._cleanup_chunk_temps(ckpt_dir, idx)
                                return (False, 0)
                            nb = _verify_video_frames(dl_tmp)
                            if nb <= 0:
                                dl_tmp.unlink(missing_ok=True)
                                self._cleanup_chunk_temps(ckpt_dir, idx)
                                return (False, 0)
                            os.replace(str(dl_tmp), str(out_path))
                            self._cleanup_chunk_temps(ckpt_dir, idx)
                            return (True, nb)
                        cand_path = Path(str(cur.get("output_path") or remote_tmp_out))
                        # Map back if worker returned a Windows SMB path
                        if not cand_path.is_file():
                            cand_path = remote_tmp_out
                        for _ in range(6):
                            if cand_path.is_file() and cand_path.stat().st_size > 1024:
                                break
                            time.sleep(0.5)
                        nb = _verify_video_frames(cand_path)
                        if nb <= 0:
                            self._cleanup_chunk_temps(ckpt_dir, idx)
                            return (False, 0)
                        os.replace(str(cand_path), str(out_path))
                        self._cleanup_chunk_temps(ckpt_dir, idx)
                        return (True, nb)
                    if st in ("error", "cancelled"):
                        self._cleanup_chunk_temps(ckpt_dir, idx)
                        return (False, 0)
                except Exception:
                    misses += 1
                    if misses >= REMOTE_MISS_LIMIT:
                        for cand in (rid, rid[2:] if rid.startswith("w_") else rid):
                            try:
                                self.worker_req("POST", f"/api/jobs/{cand}/cancel", {}, timeout=5.0, base_url=worker_url)
                                break
                            except Exception:
                                pass
                        self._cleanup_chunk_temps(ckpt_dir, idx)
                        return (False, 0)
        finally:
            if use_http and rid and self.delete_job_files:
                self.delete_job_files(rid, base_url=worker_url, timeout=10.0)
            self._remote_ids[job_id] = None
            self._remote_urls[job_id] = None

    def _run_chunk_local(
        self,
        job_id: str,
        src_path: Path,
        out_path: Path,
        chunk_params: dict,
        idx: int,
        total_chunks: int,
        done_frames_before: int,
        total_frames: int,
        t_session_start: float,
        frames_done_session_ref: list[int],
        cancel_event: threading.Event,
    ) -> tuple[bool, int]:
        p = self.to_params(chunk_params)
        self._cleanup_chunk_temps(src_path.parent, idx)
        local_holder = {"status": "running", "error": None}

        def cb(upd: dict):
            st = upd.get("status")
            if st:
                local_holder["status"] = st
            if upd.get("error"):
                local_holder["error"] = upd["error"]
            cf_done = int(upd.get("done_frames", 0))
            overall_done = min(total_frames, done_frames_before + cf_done)
            elapsed_s = max(0.01, time.time() - t_session_start)
            sess_frames = frames_done_session_ref[0] + cf_done
            cur_fps = float(upd.get("fps") or 0.0)
            if cur_fps <= 0 and sess_frames > 0:
                cur_fps = sess_frames / elapsed_s
            eta_s = int(round(max(0, total_frames - overall_done) / cur_fps)) if cur_fps > 0 else 0
            self._update_job(job_id, {
                "backend": "fulnek",
                "active_backend": "fulnek",
                "stage": f"Blok {idx + 1}/{total_chunks} (fulnek)",
                "done_frames": overall_done,
                "progress": min(99, int(round(overall_done * 100.0 / max(1, total_frames)))),
                "fps": round(cur_fps, 2),
                "eta_s": eta_s,
            })

        with self.render_sem:
            if cancel_event.is_set():
                return (False, 0)
            run_render_job(f"{job_id}_c{idx}", str(src_path), str(out_path), p, cb, cancel_event)

        if cancel_event.is_set() or local_holder["status"] != "done":
            self._cleanup_chunk_temps(src_path.parent, idx)
            return (False, 0)
        nb = _verify_video_frames(out_path)
        if nb <= 0:
            self._cleanup_chunk_temps(src_path.parent, idx)
            return (False, 0)
        return (True, nb)

    def _assemble_final(self, m: dict, ckpt_dir: Path, total_actual_frames: int) -> int:
        out_path = Path(m["output_path"])
        tmp_out = Path(str(out_path) + ".kinolab_tmp.mp4")
        tmp_audio = ckpt_dir / "final_audio.m4a"
        concat_txt = ckpt_dir / "concat.txt"
        done_chunks = [c for c in m["chunks"] if c.get("status") == "done"]
        if not done_chunks:
            raise RuntimeError("Neni zadny dokonceny blok ke spojeni.")

        lines = []
        for c in done_chunks:
            fn = str(c["out_file"]).replace("'", "'\\''")
            lines.append(f"file '{fn}'")
        concat_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

        fps = float(m.get("fps") or 25.0)
        start_s = float(m.get("start_s") or 0.0)
        actual_dur_s = max(0.5, total_actual_frames / fps)
        p = self.to_params(m.get("params") or {})
        has_audio_src = bool(m.get("has_audio"))

        enc_inputs = ["-f", "concat", "-safe", "0", "-i", str(concat_txt)]
        audio_args: list[str]
        if p.audio_mode == "music_cc":
            has_ext = _build_music_audio(actual_dur_s, tmp_audio)
            if has_ext:
                enc_inputs += ["-i", str(tmp_audio)]
                audio_args = ["-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
            else:
                audio_args = ["-map", "0:v:0", "-an"]
        elif p.audio_mode == "mute" or not has_audio_src:
            audio_args = ["-map", "0:v:0", "-an"]
        elif p.audio_mode == "normalize":
            enc_inputs += ["-ss", f"{start_s:.6f}", "-t", f"{actual_dur_s:.6f}", "-i", m["input_path"]]
            audio_args = [
                "-map", "0:v:0", "-map", "1:a:0",
                "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            ]
        else:
            enc_inputs += ["-ss", f"{start_s:.6f}", "-t", f"{actual_dur_s:.6f}", "-i", m["input_path"]]
            audio_args = ["-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]

        backends_used = set(m.get("backends_used") or [])
        if len(backends_used) <= 1:
            video_args = ["-c:v", "copy"]
        else:
            video_args = [
                "-c:v", "libx264", "-preset", "fast", "-crf", "17",
                "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "41",
            ]

        cmd = [
            "ffmpeg", "-y", "-v", "warning",
            *enc_inputs,
            *audio_args,
            *video_args,
            "-movflags", "+faststart",
            "-shortest",
            "-metadata", f"comment=KinoLab Checkpoint Remaster ({p.denoise_engine}, backends={','.join(sorted(backends_used))})",
            str(tmp_out),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            tmp_out.unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg concat selhal ({res.returncode}): {(res.stderr or '')[-800:]}")
        os.replace(str(tmp_out), str(out_path))
        _ = probe_video(str(out_path))
        tmp_audio.unlink(missing_ok=True)
        return os.path.getsize(str(out_path))

    def _run_orchestrated(self, job_id: str, m: dict, cancel_event: threading.Event) -> None:
        ckpt_dir = Path(m["ckpt_dir"])
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / ".ignore").write_text("", encoding="utf-8")

        chunks = m["chunks"]
        total_chunks = len(chunks)
        total_frames = int(m["total_frames"])
        crop = tuple(int(v) for v in m["crop"])
        fps = float(m["fps"])
        req_b = m.get("requested_backend", "auto")
        chunk_params = self._chunk_render_params(m.get("params") or {})
        t_session_start = time.time()
        frames_done_session_ref = [0]

        m["status"] = "running"
        m["error"] = None
        self._save_manifest(m)
        self._update_job(job_id, self._manifest_to_job_view(m))

        try:
            for c in chunks:
                if cancel_event.is_set():
                    break
                idx = int(c["index"])
                out_chunk_path = ckpt_dir / c["out_file"]

                # Re-validate already completed chunks on resume
                if c.get("status") == "done":
                    existing_nb = _verify_video_frames(out_chunk_path)
                    if existing_nb > 0:
                        c["actual_frames"] = existing_nb
                        continue
                    c["status"] = "pending"
                    c["actual_frames"] = 0

                done_chunks = sum(1 for x in chunks if x.get("status") == "done")
                done_frames_before = sum(int(x.get("actual_frames", 0)) for x in chunks if x.get("status") == "done")

                # Extract clean source chunk if missing
                src_chunk_path = ckpt_dir / f"src_{idx:04d}.mp4"
                if _verify_video_frames(src_chunk_path) <= 0:
                    self._update_job(job_id, {
                        "stage": f"Priprava bloku {idx + 1}/{total_chunks}",
                        "done_chunks": done_chunks,
                        "done_frames": done_frames_before,
                    })
                    ext_nb = _extract_chunk(m["input_path"], float(c["start_s"]), int(c["num_frames"]), fps, crop, src_chunk_path)
                    if ext_nb <= 0:
                        # End of source video
                        c["status"] = "eof"
                        c["actual_frames"] = 0
                        src_chunk_path.unlink(missing_ok=True)
                        self._save_manifest(m)
                        continue

                if cancel_event.is_set():
                    break

                # Select backend for this chunk (failback to wendyho-pc happens automatically here!)
                chosen_b, worker_url = self._choose_chunk_backend(req_b)
                if chosen_b == "offline":
                    raise RuntimeError("Wendyho-PC worker je offline a byl vyzadovan rezim Jen Wendyho-PC.")

                t_chunk = time.time()
                ok = False
                nb_out = 0
                used_b = chosen_b

                if chosen_b == "wendyho-pc" and worker_url:
                    m["active_backend"] = "wendyho-pc"
                    self._update_job(job_id, {
                        "backend": "wendyho-pc",
                        "active_backend": "wendyho-pc",
                        "stage": f"Blok {idx + 1}/{total_chunks} (Wendyho-PC)",
                        "done_chunks": done_chunks,
                    })
                    ok, nb_out = self._run_chunk_remote(
                        job_id, worker_url, src_chunk_path, out_chunk_path, chunk_params,
                        idx, total_chunks, done_frames_before, total_frames,
                        t_session_start, frames_done_session_ref, cancel_event,
                    )
                    if not ok and not cancel_event.is_set():
                        if req_b == "auto":
                            m["failovers"] = int(m.get("failovers", 0)) + 1
                            m["active_backend"] = "fulnek"
                            self._save_manifest(m)
                            self._update_job(job_id, {
                                "failovers": m["failovers"],
                                "backend": "fulnek",
                                "active_backend": "fulnek",
                                "stage": f"Failover → Blok {idx + 1}/{total_chunks} (fulnek)",
                            })
                            used_b = "fulnek"
                            ok, nb_out = self._run_chunk_local(
                                job_id, src_chunk_path, out_chunk_path, chunk_params,
                                idx, total_chunks, done_frames_before, total_frames,
                                t_session_start, frames_done_session_ref, cancel_event,
                            )
                        else:
                            raise RuntimeError(f"Vzdaleny render bloku {idx + 1} na wendyho-pc selhal.")
                else:
                    used_b = "fulnek"
                    m["active_backend"] = "fulnek"
                    self._update_job(job_id, {
                        "backend": "fulnek",
                        "active_backend": "fulnek",
                        "stage": f"Blok {idx + 1}/{total_chunks} (fulnek)",
                        "done_chunks": done_chunks,
                    })
                    ok, nb_out = self._run_chunk_local(
                        job_id, src_chunk_path, out_chunk_path, chunk_params,
                        idx, total_chunks, done_frames_before, total_frames,
                        t_session_start, frames_done_session_ref, cancel_event,
                    )

                if cancel_event.is_set():
                    break
                if not ok or nb_out <= 0:
                    raise RuntimeError(f"Render bloku {idx + 1}/{total_chunks} selhal.")

                # Chunk done: delete source chunk, record checkpoint atomically!
                src_chunk_path.unlink(missing_ok=True)
                c["status"] = "done"
                c["backend"] = used_b
                c["actual_frames"] = nb_out
                c["elapsed_s"] = round(time.time() - t_chunk, 2)
                if used_b not in m["backends_used"]:
                    m["backends_used"].append(used_b)
                m["elapsed_total_s"] = round(float(m.get("elapsed_total_s", 0.0)) + c["elapsed_s"], 2)
                frames_done_session_ref[0] += nb_out
                done_chunks_now = sum(1 for x in chunks if x.get("status") == "done")
                done_frames_now = sum(int(x.get("actual_frames", 0)) for x in chunks if x.get("status") == "done")
                elapsed_s = max(0.01, time.time() - t_session_start)
                cur_fps = frames_done_session_ref[0] / elapsed_s
                m["fps_live"] = round(cur_fps, 2)
                m["eta_s"] = int(round(max(0, total_frames - done_frames_now) / cur_fps)) if cur_fps > 0 else 0
                self._save_manifest(m)
                self._update_job(job_id, self._manifest_to_job_view(m))

            if cancel_event.is_set():
                m["status"] = "cancelled"
                m["stage"] = f"Zruseno (ulozeno {sum(1 for x in chunks if x.get('status') == 'done')}/{total_chunks} bloku)"
                self._save_manifest(m)
                self._update_job(job_id, self._manifest_to_job_view(m))
                return

            # Assemble final video + continuous audio
            total_actual_frames = sum(int(x.get("actual_frames", 0)) for x in chunks if x.get("status") == "done")
            m["stage"] = "Spojovani bloku a zvuku"
            self._save_manifest(m)
            self._update_job(job_id, self._manifest_to_job_view(m))

            out_size = self._assemble_final(m, ckpt_dir, total_actual_frames)
            m["status"] = "done"
            m["stage"] = "Hotovo"
            m["output_size"] = out_size
            m["elapsed_s"] = int(round(float(m.get("elapsed_total_s", 0.0)) or (time.time() - t_session_start)))
            m["total_frames"] = total_actual_frames
            m["eta_s"] = 0
            self._save_manifest(m)
            self._update_job(job_id, self._manifest_to_job_view(m, {"can_resume": False, "progress": 100, "done_frames": total_actual_frames}))

            # Remove checkpoint directory after successful final assembly
            shutil.rmtree(str(ckpt_dir), ignore_errors=True)
            self.refresh_jellyfin()
        except Exception as e:
            m["status"] = "error"
            m["stage"] = "Chyba (lze pokracovat)"
            m["error"] = str(e)
            self._save_manifest(m)
            self._update_job(job_id, self._manifest_to_job_view(m))
        finally:
            if self.flush_worker_vram is not None:
                try:
                    self.flush_worker_vram()
                except Exception:
                    pass
