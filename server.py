"""Multi-GPU Whisper server.

Self-hosted speech-to-text with faster-whisper. Loads one model per NVIDIA GPU,
sends each request to the least busy GPU and exposes a live dashboard.

Endpoints
  GET  /            live dashboard (one card per GPU)
  GET  /health      JSON metrics (jobs, failures, utilisation, memory, temperature, power)
  POST /transcribe  multipart field "audio"; header "X-Token" must match API_TOKEN
                    -> {"text": "...", "uncertain_words": [...]}
"""
import os, sys, glob, site, re, time, asyncio, threading, subprocess, tempfile, hmac, socket

BASE = os.path.dirname(os.path.abspath(__file__))

# Make pip-installed CUDA DLLs (cublas, cudnn) visible on Windows
for sp in site.getsitepackages() + [os.path.join(sys.prefix, "Lib", "site-packages")]:
    for d in glob.glob(os.path.join(sp, "nvidia", "*", "bin")):
        try:
            os.add_dll_directory(d)
        except Exception:
            pass
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")

# ---------- configuration (server.env) ----------
CFG = {}
env_path = os.path.join(BASE, "server.env")
if not os.path.exists(env_path):
    sys.exit("Missing server.env - copy server.env.example and set API_TOKEN")
for line in open(env_path, encoding="utf-8"):
    if "=" in line and not line.strip().startswith("#"):
        k, v = line.strip().split("=", 1)
        CFG[k.strip()] = v.strip()

API_TOKEN = CFG.get("API_TOKEN", "")
MODEL = CFG.get("WHISPER_MODEL", "medium")
LANGUAGE = CFG.get("LANGUAGE") or None            # e.g. "de"; empty = auto-detect
INITIAL_PROMPT = CFG.get("INITIAL_PROMPT") or None
PORT = int(CFG.get("PORT", "8765"))
HOST = CFG.get("HOST", "127.0.0.1")
MAX_BYTES = int(CFG.get("MAX_UPLOAD_MB", "8")) * 1024 * 1024
MACHINE = CFG.get("MACHINE_NAME") or socket.gethostname()
EXTRA_HEALTH_URLS = [u.strip() for u in CFG.get("EXTRA_HEALTH_URLS", "").split(",") if u.strip()]
STATUS_TOKEN = CFG.get("STATUS_TOKEN", "")          # optional; protects / and /health when reached through a tunnel

if len(API_TOKEN) < 24:
    sys.exit("API_TOKEN in server.env must be at least 24 characters")
if STATUS_TOKEN and len(STATUS_TOKEN) < 24:
    sys.exit("STATUS_TOKEN in server.env must be at least 24 characters (or leave it empty)")

import numpy as np, imageio_ffmpeg
from faster_whisper import WhisperModel
from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import JSONResponse, HTMLResponse
import uvicorn

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


# ---------- GPUs ----------
def list_gpus():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], text=True)
        return [(int(x.split(",")[0]), x.split(",")[1].strip()) for x in out.strip().splitlines()]
    except Exception:
        return []


wanted = [g.strip() for g in CFG.get("GPUS", "").split(",") if g.strip()]
GPUS = [g for g in list_gpus() if not wanted or str(g[0]) in wanted]

WORKERS = []
for idx, name in GPUS:
    for compute_type in ("float16", "int8_float16"):   # fall back if fp16 does not fit
        try:
            m = WhisperModel(MODEL, device="cuda", device_index=idx, compute_type=compute_type,
                             download_root=os.path.join(BASE, "models"))
            WORKERS.append({"model": m, "gpu": idx, "name": name, "lock": threading.Lock(),
                            "busy": 0, "done": 0, "failed": 0, "audio_s": 0.0, "proc_s": 0.0,
                            "last": None, "precision": compute_type})
            log(f"GPU {idx} {name}: {MODEL} {compute_type}")
            break
        except Exception as e:
            log(f"GPU {idx} {name} with {compute_type} failed: {e}")
if not WORKERS:
    sys.exit("No GPU available for Whisper")


def decode(path):
    """Any audio format -> 16 kHz mono float32 via ffmpeg."""
    raw = subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-i", path,
                          "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True, timeout=60).stdout
    return np.frombuffer(raw, dtype=np.float32)


def transcribe(worker, audio):
    with worker["lock"]:
        segments, _ = worker["model"].transcribe(
            audio, language=LANGUAGE, vad_filter=True, word_timestamps=True, beam_size=5,
            temperature=0, condition_on_previous_text=False, initial_prompt=INITIAL_PROMPT)
        words = [w for s in segments for w in (s.words or [])]
    text = "".join(w.word for w in words).strip()
    uncertain = sorted({re.sub(r"[^\w-]", "", w.word) for w in words if w.probability < 0.5} - {""})
    return text, uncertain


def gpu_metrics():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,"
             "temperature.gpu,power.draw", "--format=csv,noheader,nounits"], text=True, timeout=5)
        num = lambda x: float(x) if x.replace(".", "", 1).isdigit() else None
        r = {}
        for line in out.strip().splitlines():
            v = [x.strip() for x in line.split(",")]
            r[int(v[0])] = {"util": num(v[1]), "mem": num(v[2]), "mem_total": num(v[3]),
                            "temp": num(v[4]), "watts": num(v[5])}
        return r
    except Exception:
        return {}


# ---------- API ----------
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
STARTED = time.time()
LOOPBACK = {"127.0.0.1", "::1", "localhost"}
PROXY_HEADERS = ("cf-connecting-ip", "x-forwarded-for", "x-real-ip", "forwarded")


def status_allowed(request: Request) -> bool:
    """The dashboard and /health are private by default.

    Allowed if the request carries STATUS_TOKEN (header X-Status-Token or ?token=),
    or if it comes straight from this machine. A request that arrived through a
    tunnel or reverse proxy also connects from 127.0.0.1, so it only counts as
    local when no proxy header is present.
    """
    given = request.headers.get("x-status-token") or request.query_params.get("token") or ""
    if STATUS_TOKEN and hmac.compare_digest(given.encode(), STATUS_TOKEN.encode()):
        return True
    direct = not any(h in request.headers for h in PROXY_HEADERS)
    return direct and (request.client is not None and request.client.host in LOOPBACK)


@app.get("/health")
def health(request: Request):
    if not status_allowed(request):
        return JSONResponse({"error": "not found"}, 404)
    m = gpu_metrics()
    return JSONResponse({
        "ok": True, "machine": MACHINE, "model": MODEL, "up_since": STARTED, "now": time.time(),
        "gpus": [{"gpu": w["gpu"], "name": w["name"], "busy": w["busy"], "done": w["done"],
                  "failed": w["failed"], "audio_s": round(w["audio_s"], 1),
                  "avg_proc_s": round(w["proc_s"] / w["done"], 2) if w["done"] else None,
                  "last": w["last"], "precision": w["precision"], **m.get(w["gpu"], {})}
                 for w in WORKERS]},
        # lets a dashboard on another machine read this endpoint (see EXTRA_HEALTH_URLS)
        headers={"Cache-Control": "no-store", "Access-Control-Allow-Origin": "*"})


@app.post("/transcribe")
async def transcribe_endpoint(request: Request, audio: UploadFile = File(...)):
    if not hmac.compare_digest(request.headers.get("x-token", "").encode(), API_TOKEN.encode()):
        return JSONResponse({"error": "unauthorized"}, 403)
    data = await audio.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        return JSONResponse({"error": "file too large"}, 413)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".audio") as f:
        f.write(data)
        path = f.name
    worker = min(WORKERS, key=lambda w: w["busy"])          # least busy GPU
    worker["busy"] += 1
    t0 = time.time()
    try:
        pcm = await asyncio.to_thread(decode, path)
        if len(pcm) < 1600:                                  # < 0.1 s of audio
            return {"text": "", "uncertain_words": []}
        text, uncertain = await asyncio.to_thread(transcribe, worker, pcm)
        worker["done"] += 1
        worker["audio_s"] += len(pcm) / 16000
        worker["proc_s"] += time.time() - t0
        worker["last"] = time.time()
        log(f"GPU {worker['gpu']}: {len(pcm)/16000:.1f}s audio in {time.time()-t0:.1f}s")
        return {"text": text, "uncertain_words": uncertain}
    except Exception as e:
        worker["failed"] += 1
        log("error:", repr(e))
        return JSONResponse({"error": "transcription failed"}, 503)
    finally:
        worker["busy"] -= 1
        try:
            os.unlink(path)                                  # audio is never kept
        except Exception:
            pass


# ---------- dashboard ----------
DASHBOARD = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Whisper GPUs</title>
<style>:root{--bg:#0d151b;--card:#14212a;--line:#22333e;--txt:#eef2f3;--mut:#8ea2aa;--amb:#f0b354;--ok:#5fd39a;--bad:#ff7a66}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font-family:system-ui,sans-serif;padding:28px 16px}
.wrap{max-width:1240px;margin:0 auto}h1{font-size:clamp(28px,5vw,42px);margin:0 0 4px}h1 em{font-style:normal;color:var(--amb)}
.sub{color:var(--mut);font-size:14px}.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:22px 0}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px}.kpi span{color:var(--mut);font-size:13px}
.kpi b{display:block;font-family:ui-monospace,monospace;font-size:26px;margin-top:4px}
.pc{margin-bottom:26px}.pc h3{margin:0 0 12px;font-size:22px}.pc h3 small{font-weight:400;font-size:14px;color:var(--mut)}.pc.off .gpu{opacity:.45}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:14px}
.gpu{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:18px}.gpu.busy{border-color:var(--amb)}
.top{display:flex;justify-content:space-between;gap:10px}.gpu h2{margin:0;font-size:20px}.idx{color:var(--mut);font-size:13px;font-family:ui-monospace,monospace}
.st{align-self:flex-start;flex-shrink:0;font-size:13px;font-weight:600;padding:4px 10px;border-radius:99px;background:rgba(95,211,154,.12);color:var(--ok);white-space:nowrap}
.busy .st{background:rgba(240,179,84,.15);color:var(--amb)}.off .st{background:rgba(255,122,102,.12);color:var(--bad)}
.big{display:flex;align-items:baseline;gap:8px;margin:14px 0 4px}.big b{font-size:48px;line-height:1}.big span{color:var(--mut)}
.bar{font-size:13px;color:var(--mut);margin-top:10px}.bar .l{display:flex;justify-content:space-between;margin-bottom:4px}.bar .l b{color:var(--txt)}
.track{height:8px;background:#0d151b;border-radius:99px;overflow:hidden}.fill{height:100%;background:var(--amb);transition:width .6s}
.meta{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:14px}.meta div{background:#0f1a21;border-radius:10px;padding:8px;text-align:center}
.meta b{display:block;font-family:ui-monospace,monospace}.meta span{font-size:11px;color:var(--mut)}</style></head>
<body><div class="wrap"><h1>Whisper <em>GPUs</em></h1><div class="sub">Live status · refreshes every 3 s</div>
<div class="kpis"><div class="kpi"><span>Machines online</span><b id="k0">-</b></div><div class="kpi"><span>GPUs in service</span><b id="k1">-</b></div>
<div class="kpi"><span>Files transcribed</span><b id="k2">-</b></div><div class="kpi"><span>Audio minutes</span><b id="k3">-</b></div>
<div class="kpi"><span>Avg time per file</span><b id="k4">-</b></div></div><div id="pcs"></div></div>
<script>
const EXTRA=__EXTRA__;const M={};const f=(x,d=0)=>x==null?'-':Number(x).toFixed(d);
const ago=s=>{s=Math.max(0,Math.round(s));return s<60?s+' s':s<3600?Math.round(s/60)+' min':s<86400?(s/3600).toFixed(1)+' h':(s/86400).toFixed(1)+' d'};
const bar=(n,v,max,u,d=0)=>`<div class="bar"><div class="l"><span>${n}</span><b>${f(v,d)}${u}${max?' / '+f(max,d)+u:''}</b></div><div class="track"><div class="fill" style="width:${max&&v!=null?Math.min(100,v/max*100):0}%"></div></div></div>`;
const TOKEN=new URLSearchParams(location.search).get('token');
const withToken=u=>TOKEN&&!/[?&]token=/.test(u)&&!/^https?:/.test(u)?u+(u.includes('?')?'&':'?')+'token='+encodeURIComponent(TOKEN):u;
async function get(u){try{const r=await fetch(withToken(u),{cache:'no-store'});const d=await r.json();if(d&&d.machine)M[d.machine]={d,seen:Date.now()}}catch(e){}}
function card(x,now,off){return `<div class="gpu ${x.busy&&!off?'busy':''}"><div class="top"><div><div class="idx">GPU ${x.gpu} · ${x.precision}</div><h2>${x.name.replace('NVIDIA ','').replace('GeForce ','')}</h2></div><div class="st">${off?'Offline':x.busy?'Transcribing…':'Idle'}</div></div>
<div class="big"><b>${x.done}</b><span>files${x.failed?' · '+x.failed+' failed':''}</span></div>
${bar('GPU load',x.util,100,'%')}${bar('Memory',x.mem!=null?x.mem/1024:null,x.mem_total!=null?x.mem_total/1024:null,' GB',1)}
<div class="meta"><div><b>${f(x.temp)}°</b><span>temp</span></div><div><b>${f(x.watts)} W</b><span>power</span></div><div><b>${x.avg_proc_s!=null?f(x.avg_proc_s,1)+' s':'-'}</b><span>per file</span></div></div>
<div class="sub" style="margin-top:10px">Last file: ${x.last?ago(now-x.last)+' ago':'none yet'}</div></div>`}
function draw(){const t=Date.now();let on=0,g=0,n=0,a=0,p=0;const keys=Object.keys(M).sort();
pcs.innerHTML=keys.map(k=>{const {d,seen}=M[k];const off=t-seen>30000;if(!off){on++;g+=d.gpus.length}
d.gpus.forEach(x=>{n+=x.done;a+=x.audio_s||0;if(x.avg_proc_s)p+=x.avg_proc_s*x.done});const now=d.now+(t-seen)/1000;
return `<section class="pc ${off?'off':''}"><h3>${k} <small>${d.gpus.length} GPU · ${d.model} · ${off?'no response for '+ago((t-seen)/1000):'up '+ago(now-d.up_since)}</small></h3><div class="grid">${d.gpus.map(x=>card(x,now,off)).join('')}</div></section>`}).join('');
k0.textContent=on+' / '+keys.length;k1.textContent=g;k2.textContent=n;k3.textContent=(a/60).toFixed(1);k4.textContent=n?(p/n).toFixed(1)+' s':'-'}
async function tick(){await Promise.all(['health',...EXTRA].map(get));draw()}tick();setInterval(tick,3000);
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    if not status_allowed(request):
        return HTMLResponse("Not found", 404)
    import json
    return DASHBOARD.replace("__EXTRA__", json.dumps(EXTRA_HEALTH_URLS))


if __name__ == "__main__":
    log(f"Ready on http://{HOST}:{PORT} with {len(WORKERS)} GPU(s)")
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
