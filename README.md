# KinoLab Studio 2027 (Fáze 1)

Modulární multi-agentní AI filmové studio nasazené čistě přes **Podman 4.9.3 + systemd Quadlet** (bez Dockeru), s komunikací přes **MCP JSON-RPC 2.0** a verzovanou časovou osou **OpenTimelineIO (`.otio`)**.

## Web UI
- **`http://10.0.1.58:6900`** (služba `kinolab-director.service`)

## Služby na izolované síti `kinolab-studio.network` (`10.89.10.0/24`)
| Služba | IP | Role | MCP nástroje |
|---|---|---|---|
| `kinolab-editor` | `10.89.10.11` | PySceneDetect + OpenCV analýza scén | `detect_crop`, `analyze_video` |
| `kinolab-titles` | `10.89.10.12` | **Remotion 4** + Headless Chromium (CZ fonty) | `list_templates`, `render_still`, `render_clip` |
| `kinolab-restorer` | `10.89.10.13` | Fázový AI remaster + checkpointy + `wendyho-pc` broker | `worker_status`, `start_restore`, `job_status`, `resume_job`, `cancel_job` |
| `kinolab-master` | `10.89.10.14` | OpenTimelineIO → FFmpeg (480p Proxy / 1080p Master + EBU R128 + QC + Jellyfin `.nfo`) | `compile_proxy`, `compile_master`, `qc_verify`, `publish_jellyfin` |
| `kinolab-director` | `10.89.10.15` (`:6900`) | AI Režisér, Orchestrátor & Web Studio UI | REST API + `/api/agents` |

## Správa
```bash
sudo podman ps
sudo systemctl status kinolab-director kinolab-editor kinolab-titles kinolab-restorer kinolab-master
```

## Hardening & Tajemství
- Všechny kontejnery běží pod `User=1000:1000`, `ReadOnly=true`, `NoNewPrivileges=true`, `DropCapability=ALL`.
- Tajemství leží výhradně v `/srv/kinolab-studio/secrets/` (`0700 ubuntu:ubuntu`, ignorováno Gitem) a jsou připojována `:ro` jen tam, kde jsou potřeba (`worker-token` → `restorer`, `jellyfin-api-key` → `master`).

## Rollback
```bash
sudo systemctl disable --now kinolab-director kinolab-editor kinolab-titles kinolab-restorer kinolab-master kinolab-studio-network
sudo rm -f /etc/containers/systemd/kinolab-*.container /etc/containers/systemd/kinolab-studio.network
sudo systemctl daemon-reload
```
