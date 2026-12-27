#!/usr/bin/env python3
"""KinoLab Studio 2027 — Signed ArtCraft Podman Updater (modeled on storytold/craft-launcher).

Fetches https://getartcraft.com/launcher-catalog.toml and launcher-catalog.toml.sig,
verifies the Ed25519 signature against the pinned public key from storytold/craft-launcher,
checks SHA-256 digests of Linux x86_64 release tarballs, updates installed CLI binaries,
rebuilds the corresponding Podman images, and restarts their systemd Quadlet services.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.request
from pathlib import Path
from typing import Any

CATALOG_URL = "https://getartcraft.com/launcher-catalog.toml"
CATALOG_SIG_URL = "https://getartcraft.com/launcher-catalog.toml.sig"

STUDIO_ROOT = Path("/srv/kinolab-studio")
PUBKEY_PATH = STUDIO_ROOT / "scripts" / "launcher-catalog-public-key.pem"
ARTCRAFT_CACHE = STUDIO_ROOT / "models-cache" / "artcraft"
BIN_DIR = ARTCRAFT_CACHE / "bin"
STATE_PATH = ARTCRAFT_CACHE / "installed.json"

MANAGED_APPS = ["filmcraft", "effectcraft", "soundcraft", "photocraft"]


def _http_get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "KinoLab-ArtCraft-Updater/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _verify_ed25519(data: bytes, sig_b64: bytes) -> None:
    sig_raw = base64.b64decode(sig_b64.strip(), validate=True)
    if len(sig_raw) != 64:
        raise RuntimeError(f"Neplatna delka Ed25519 podpisu: {len(sig_raw)} B (ocekavano 64 B)")
    with tempfile.TemporaryDirectory(prefix="artcraft_verify_") as td:
        data_p = Path(td) / "catalog.toml"
        sig_p = Path(td) / "catalog.sig"
        data_p.write_bytes(data)
        sig_p.write_bytes(sig_raw)
        res = subprocess.run(
            [
                "openssl", "pkeyutl", "-verify",
                "-pubin", "-inkey", str(PUBKEY_PATH),
                "-rawin", "-in", str(data_p),
                "-sigfile", str(sig_p),
            ],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Ed25519 ověření podpisu SELHLO: {res.stderr.strip() or res.stdout.strip()}")


def _load_catalog() -> dict[str, Any]:
    raw_toml = _http_get(CATALOG_URL)
    raw_sig = _http_get(CATALOG_SIG_URL)
    _verify_ed25519(raw_toml, raw_sig)
    return tomllib.loads(raw_toml.decode("utf-8"))


def _iter_apps(catalog: dict[str, Any]) -> list[dict[str, Any]]:
    apps: list[dict[str, Any]] = []
    for key in ("apps", "official_apps", "community_apps"):
        val = catalog.get(key)
        if isinstance(val, list):
            for entry in val:
                if isinstance(entry, dict):
                    apps.append(entry)
    return apps


def _find_linux_asset(app_entry: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    rel = ((app_entry.get("releases") or {}).get("stable")) or {}
    version = str(rel.get("version") or str(rel.get("tag") or "").lstrip("v"))
    for a in (rel.get("assets") or []):
        name = str(a.get("name") or "")
        if name.endswith("-linux-x86_64.tar.gz"):
            return version, a
    return version, None


def _load_state() -> dict[str, str]:
    if STATE_PATH.is_file():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {}


def _save_state(state: dict[str, str]) -> None:
    ARTCRAFT_CACHE.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _apply_update(app_id: str, version: str, asset: dict[str, Any], state: dict[str, str]) -> None:
    name = str(asset["name"])
    url = str(asset["download_url"])
    expected_sha = str(asset["sha256"]).lower()
    if not url.startswith("https://github.com/storytold/"):
        raise RuntimeError(f"Nepovoleny zdroj stazeni pro {app_id}: {url}")

    ARTCRAFT_CACHE.mkdir(parents=True, exist_ok=True)
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    tar_path = ARTCRAFT_CACHE / name
    print(f"[{app_id}] Stahuji {name} ({version}) ...")
    tar_path.write_bytes(_http_get(url, timeout=180))
    actual_sha = _sha256_file(tar_path)
    if actual_sha != expected_sha:
        tar_path.unlink(missing_ok=True)
        raise RuntimeError(f"[{app_id}] SHA-256 NESOUHLASI! expected={expected_sha} actual={actual_sha}")
    print(f"[{app_id}] SHA-256 OK ({actual_sha[:16]}...)")

    cli_name = f"{app_id}-cli"
    with tarfile.open(tar_path, "r:gz") as tf:
        member = next((m for m in tf.getmembers() if m.name.endswith(f"/bin/{cli_name}")), None)
        if member is None:
            raise RuntimeError(f"[{app_id}] Archiv neobsahuje bin/{cli_name}")
        tmp_cli = BIN_DIR / f"{cli_name}.new"
        src_f = tf.extractfile(member)
        if src_f is None:
            raise RuntimeError(f"[{app_id}] Nelze precist {member.name}")
        with src_f, tmp_cli.open("wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f)
        tmp_cli.chmod(0o755)
        tmp_cli.replace(BIN_DIR / cli_name)

    state[app_id] = version
    _save_state(state)

    print(f"[{app_id}] Prestavuji Podman image localhost/kinolab-{app_id}:2027 ...")
    subprocess.run(
        [
            "podman", "build", "--network=host",
            "-f", str(STUDIO_ROOT / f"services/agent-{app_id}/Containerfile"),
            "-t", f"localhost/kinolab-{app_id}:2027",
            str(STUDIO_ROOT),
        ],
        check=True,
    )
    print(f"[{app_id}] Restartuji kinolab-{app_id}.service ...")
    subprocess.run(["systemctl", "restart", f"kinolab-{app_id}.service"], check=True)
    print(f"[{app_id}] HOTOVO -> v{version}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Signed ArtCraft Podman updater")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Overi podpis a vypise stav spravovanych ArtCraft agentu")
    mode.add_argument("--list-all", action="store_true", help="Vypise vsechny aplikace v podepsanem katalogu")
    mode.add_argument("--apply", nargs="*", metavar="APP", help="Aktualizuje zastarale (nebo zadane) ArtCraft agenty")
    args = parser.parse_args()

    catalog = _load_catalog()
    print(f"Ed25519 podpis katalogu: VALID (generated_at={catalog.get('generated_at')})")
    all_apps = _iter_apps(catalog)
    by_id = {str(a.get("id") or "").lower(): a for a in all_apps}

    if args.list_all:
        print(f"Celkem aplikaci v katalogu: {len(all_apps)}")
        for a in all_apps:
            ver, asset = _find_linux_asset(a)
            mark = "linux-x86_64" if asset else "bez-tarballu"
            print(f"  - {str(a.get('id')):18s} | {ver or '-':10s} | {mark:12s} | {a.get('name', '')}")
        return 0

    state = _load_state()
    targets = args.apply if (args.apply is not None and len(args.apply) > 0) else MANAGED_APPS
    updates: list[tuple[str, str, dict[str, Any]]] = []

    print(f"{'APP':14s} {'INSTALLED':10s} {'CATALOG':10s} {'STATUS':18s}")
    print("-" * 56)
    for app_id in targets:
        aid = app_id.lower()
        entry = by_id.get(aid)
        if not entry:
            print(f"{aid:14s} {state.get(aid, '?'):10s} {'N/A':10s} NOT_IN_CATALOG")
            continue
        latest_ver, asset = _find_linux_asset(entry)
        cur_ver = state.get(aid, "none")
        if not asset:
            status = "NO_LINUX_TAR"
        elif cur_ver == latest_ver:
            status = "UP_TO_DATE"
        else:
            status = "UPDATE_AVAILABLE"
            updates.append((aid, latest_ver, asset))
        print(f"{aid:14s} {cur_ver:10s} {latest_ver:10s} {status}")

    if args.check:
        return 0

    if not updates:
        print("Vsechny spravovane ArtCraft agenty jsou aktualni.")
        return 0

    for aid, latest_ver, asset in updates:
        _apply_update(aid, latest_ver, asset, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
