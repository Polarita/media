# Legacy Docker Compose Backup (`/srv/media`)

Tento adresář obsahuje čistou zálohu produkční konfigurace `/srv/media/docker-compose.yml` (Immich, Jellyfin, aria2/AriaNg, legacy KinoLab).

- **Žádná tajemství:** soubor `.env` (DB hesla, tokeny) je záměrně vyloučen a zůstává pouze lokálně na `media-fulnek`.
- Nové služby studia (**KinoLab Studio 2027**) běží čistě na **Podman + systemd Quadlet** v `../quadlet/`.
