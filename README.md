# Multi-GPU Whisper Server

Self-hosted speech-to-text with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) that spreads requests across all NVIDIA GPUs in a machine, with token auth and a live per-GPU dashboard.

It runs in production as the transcription backend of [sprechamigo.com](https://sprechamigo.com), an AI simulator for German oral exams. There it runs on a Threadripper with 3 GPUs (2× RTX A2000 + RTX 3070); the web app falls back to a cloud API if this server is unreachable.

![Dashboard](docs/dashboard.png)

*Dashboard with three GPUs (sample data).*

## Features

- **One model per GPU, least-busy routing.** Each request goes to the GPU with the fewest jobs in flight. Every GPU has its own lock, so they work in parallel.
- **Automatic precision fallback.** Loads `float16`; if a card can't, it retries with `int8_float16`.
- **Any audio format.** Input is decoded with ffmpeg to 16 kHz mono (webm, mp4/m4a from Safari, wav, ogg…).
- **Word-level confidence.** Returns the transcript plus the words Whisper was unsure about (probability < 0.5). The UI can highlight them.
- **Secure by default.**
  - Constant-time token check (`hmac.compare_digest`) and an upload size limit.
  - Binds to `127.0.0.1` and has no OpenAPI docs.
  - The dashboard and `/health` are private by default: reachable only from the machine itself, or with an optional `STATUS_TOKEN`. Requests that come through a tunnel or proxy are not treated as local.
  - Audio files are deleted right after transcription.
- **Live dashboard.** Status, load, memory, temperature, power and seconds per file for each GPU. It can also show several machines on one page.

## Architecture

```
web app ──HTTPS──▶ Cloudflare Tunnel ──▶ server.py (127.0.0.1:8765)
   │                                        ├─ GPU 0  faster-whisper
   │                                        ├─ GPU 1  faster-whisper
   │                                        └─ GPU 2  faster-whisper
   └── on error / timeout ──▶ cloud STT fallback
```

The server never opens a port to the internet. Exposure goes through an outbound tunnel (Cloudflare Tunnel or similar). Ideally route only `/transcribe` through the tunnel; if you also want to reach the dashboard remotely, set `STATUS_TOKEN` and open `https://your-host/?token=...`. To add more machines, run the same server elsewhere and add it as a tunnel replica: load balancing and failover then happen without changing the client.

## Performance

In production, an 8.5 s German clip takes about 3.3 s on an RTX A2000 with the `medium` model in float16. The full request, including network and tunnel, takes about 3.9 s.

## Quick start

Requirements: NVIDIA GPU + driver, Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux: source .venv/bin/activate
pip install -r requirements.txt

cp server.env.example server.env      # then set API_TOKEN (and LANGUAGE, etc.)
python server.py
```

Open http://127.0.0.1:8765 for the dashboard. The model downloads on first start.

## API

```bash
curl -X POST http://127.0.0.1:8765/transcribe \
  -H "X-Token: $API_TOKEN" \
  -F "audio=@answer.webm"
```

```json
{ "text": "Ich finde, wir können die Feier am Freitag machen.", "uncertain_words": ["Feier"] }
```

`GET /health` returns JSON metrics for monitoring. Alert on it from your app, so an outage doesn't go unnoticed while traffic silently falls back to the cloud. From outside the machine, send the status token:

```bash
curl -H "X-Status-Token: $STATUS_TOKEN" https://your-host/health
```

`/health` sends `Access-Control-Allow-Origin: *`, so one dashboard can show several machines (`EXTRA_HEALTH_URLS`); access is still controlled by the token.

## Configuration

All settings are in `server.env`; see [`server.env.example`](server.env.example).

| Variable | Description |
|---|---|
| `API_TOKEN` | Shared secret for `X-Token` (required, ≥ 24 chars) |
| `WHISPER_MODEL` | `tiny` … `large-v3` (default `medium`) |
| `LANGUAGE` | Fixed language code, or empty for auto-detect |
| `INITIAL_PROMPT` | Optional style prompt (e.g. keep learners' mistakes verbatim) |
| `GPUS` | Comma-separated GPU indexes, empty = all |
| `STATUS_TOKEN` | Optional token for the dashboard and `/health` (≥ 24 chars). Empty = local access only |
| `EXTRA_HEALTH_URLS` | Other machines' `/health` URLs to show on the dashboard (add `?token=...` if they use one) |

## Running as a service (Windows)

Run it with a scheduled task at startup, as SYSTEM, wrapped in a small loop that restarts `server.py` if it exits. On Linux, use a systemd unit with `Restart=always`.

## License

MIT
