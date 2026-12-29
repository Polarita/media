"""KinoLab Studio 2027 — Persistent Nightly Batch Queue Manager."""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional


class StudioQueueManager:
    """Thread-safe persistent queue persisted at /studio/projects/_queue.json."""

    def __init__(
        self,
        store_path: Path,
        runner: Callable[[dict[str, Any], Callable[[str, float], None], Callable[[], bool]], None],
    ) -> None:
        self.store_path = store_path
        self.runner = runner
        self._lock = threading.Lock()
        self._items: list[dict[str, Any]] = []
        self._cancel_flags: set[str] = set()
        self._wake = threading.Event()
        self._load()
        self._worker = threading.Thread(target=self._loop, daemon=True, name="studio-queue-worker")
        self._worker.start()

    def _load(self) -> None:
        if not self.store_path.is_file():
            self._items = []
            return
        try:
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
            self._items = list(data.get("items") or [])
            # Reset interrupted running tasks on container restart so user can see/re-run cleanly
            for it in self._items:
                if it.get("status") == "running":
                    it["status"] = "failed"
                    it["stage"] = "Přerušeno restartem"
                    it["error"] = "Director byl restartován během běhu úlohy."
            self._save_unlocked()
        except Exception:
            self._items = []

    def _save_unlocked(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.store_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"items": self._items}, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.store_path)

    def list_items(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(it) for it in self._items]

    def enqueue(self, project_id: str, mode: str = "prepare_proxy", style: str = "retro8mm") -> dict[str, Any]:
        if mode not in ("prepare_proxy", "full_autopilot"):
            raise ValueError(f"Nepodporovany rezim fronty: {mode}")
        item = {
            "id": f"q_{uuid.uuid4().hex[:8]}",
            "project_id": project_id,
            "mode": mode,
            "style": style if style in ("retro8mm", "classic", "modern") else "retro8mm",
            "status": "queued",
            "stage": "Ve frontě",
            "progress_pct": 0.0,
            "created_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "error": None,
        }
        with self._lock:
            self._items.insert(0, item)
            self._save_unlocked()
        self._wake.set()
        return dict(item)

    def cancel(self, item_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            for it in self._items:
                if it["id"] == item_id:
                    self._cancel_flags.add(item_id)
                    if it["status"] == "queued":
                        it["status"] = "cancelled"
                        it["stage"] = "Zrušeno"
                        it["finished_at"] = time.time()
                    elif it["status"] == "running":
                        it["stage"] = "Ruším úlohu…"
                    self._save_unlocked()
                    return dict(it)
        return None

    def retry(self, item_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            for idx, it in enumerate(self._items):
                if it["id"] == item_id:
                    if it.get("status") not in ("failed", "cancelled"):
                        raise ValueError(f"Opakovat lze jen chybnou nebo zrusenou ulohu (aktualni stav: {it.get('status')}).")
                    self._cancel_flags.discard(item_id)
                    it["status"] = "queued"
                    it["stage"] = "Ve frontě (opakování)"
                    it["progress_pct"] = 0.0
                    it["error"] = None
                    it["started_at"] = None
                    it["finished_at"] = None
                    # Move to index 0 (tail of FIFO queue) so it never jumps ahead of earlier queued items
                    self._items.pop(idx)
                    self._items.insert(0, it)
                    self._save_unlocked()
                    self._wake.set()
                    return dict(it)
        return None

    def clear_done(self) -> int:
        with self._lock:
            before = len(self._items)
            self._items = [it for it in self._items if it["status"] in ("queued", "running")]
            self._save_unlocked()
            return before - len(self._items)

    def _is_cancelled(self, item_id: str) -> bool:
        with self._lock:
            return item_id in self._cancel_flags

    def _update(self, item_id: str, stage: str, progress_pct: float) -> None:
        with self._lock:
            for it in self._items:
                if it["id"] == item_id:
                    it["stage"] = stage
                    it["progress_pct"] = round(max(0.0, min(100.0, progress_pct)), 1)
                    self._save_unlocked()
                    return

    def _next_queued(self) -> Optional[dict[str, Any]]:
        with self._lock:
            # FIFO from tail (items are inserted at index 0 for newest-first display)
            for it in reversed(self._items):
                if it["status"] == "queued":
                    it["status"] = "running"
                    it["started_at"] = time.time()
                    it["stage"] = "Spouštím…"
                    it["progress_pct"] = 2.0
                    self._save_unlocked()
                    return dict(it)
        return None

    def _loop(self) -> None:
        while True:
            item = self._next_queued()
            if item is None:
                self._wake.wait(timeout=5.0)
                self._wake.clear()
                continue
            iid = item["id"]
            try:
                self.runner(
                    item,
                    lambda st, pct, _id=iid: self._update(_id, st, pct),
                    lambda _id=iid: self._is_cancelled(_id),
                )
                with self._lock:
                    for it in self._items:
                        if it["id"] == iid:
                            if iid in self._cancel_flags:
                                it["status"] = "cancelled"
                                it["stage"] = "Zrušeno"
                            else:
                                it["status"] = "done"
                                it["stage"] = "Hotovo"
                                it["progress_pct"] = 100.0
                            it["finished_at"] = time.time()
                            self._save_unlocked()
                            break
            except Exception as exc:
                with self._lock:
                    for it in self._items:
                        if it["id"] == iid:
                            if iid in self._cancel_flags:
                                it["status"] = "cancelled"
                                it["stage"] = "Zrušeno"
                            else:
                                it["status"] = "failed"
                                it["stage"] = "Chyba"
                                it["error"] = str(exc)[:400]
                            it["finished_at"] = time.time()
                            self._save_unlocked()
                            break
            finally:
                with self._lock:
                    self._cancel_flags.discard(iid)
