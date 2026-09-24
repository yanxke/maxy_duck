#!/usr/bin/env python3
"""Microduck 训练监视器：解析 rsl_rl 训练日志，给网页提供 JSON。

    python3 ~/duck/monitor/server.py [--log ~/duck/train_walk1.log] [--port 8765]

只用标准库。浏览器打开 http://localhost:8765
"""
import argparse, glob, json, os, re, shlex, subprocess, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
ANSI = re.compile(r"\x1b\[[0-9;]*m")
KV = re.compile(r"^\s*([A-Za-z_][\w/ .-]*?):\s+(-?[\d.]+(?:e[-+]?\d+)?)\s*$")
ITER = re.compile(r"Learning iteration (\d+)/(\d+)")
HMS = re.compile(r"(\d+):(\d+):(\d+)")


class LogTail:
    """Incrementally parse completed iteration blocks from the training log."""

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.buf = ""
        self.rows = []          # one dict per completed iteration
        self.max_iter = None
        self.error = None
        self.lock = threading.Lock()

    def poll(self):
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return
        if size < self.offset:  # log was truncated / restarted
            self.offset, self.buf, self.rows = 0, "", []
        if size == self.offset:
            return
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            chunk = f.read(size - self.offset)
        self.offset = size
        text = ANSI.sub("", chunk.decode("utf-8", "replace"))
        if "Traceback" in text:
            i = text.index("Traceback")
            self.error = text[i:i + 1500]
        self.buf += text
        parts = self.buf.split("Learning iteration ")
        # The last part may be incomplete; keep it unless it already has its ETA line.
        complete, self.buf = parts[:-1], "Learning iteration " + parts[-1] if len(parts) > 1 else parts[-1]
        if len(parts) > 1 and re.search(r"ETA:[^\n]*\n", parts[-1]):
            complete, self.buf = parts, ""
        new = []
        for p in complete:
            m = re.match(r"(\d+)/(\d+)", p)
            if not m:
                continue
            row = {"it": int(m.group(1))}
            self.max_iter = int(m.group(2))
            for line in p.splitlines()[1:]:
                kv = KV.match(line)
                if kv:
                    row[kv.group(1).strip()] = float(kv.group(2))
                elif "Time elapsed:" in line or "ETA:" in line:
                    hm = HMS.search(line)
                    if hm:
                        s = int(hm.group(1)) * 3600 + int(hm.group(2)) * 60 + int(hm.group(3))
                        row["elapsed_s" if "elapsed" in line else "eta_s"] = s
                elif "Iteration time:" in line:
                    row["iter_time"] = float(re.findall(r"[\d.]+", line)[0])
            new.append(row)
        with self.lock:
            self.rows.extend(new)


def gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        u, mu, mt, t, p = [x.strip() for x in out.strip().split(",")]
        return {"util": float(u), "mem_used": float(mu), "mem_total": float(mt), "temp": float(t), "power": float(p)}
    except Exception:
        return None


def training_alive():
    r = subprocess.run(["pgrep", "-f", "bin/train Mjlab"], capture_output=True)
    return r.returncode == 0


def checkpoints(run_glob):
    runs = sorted(glob.glob(run_glob), key=os.path.getmtime)
    if not runs:
        return None, []
    run = runs[-1]
    cks = []
    for f in glob.glob(os.path.join(run, "model_*.pt")):
        n = int(re.search(r"model_(\d+)\.pt$", f).group(1))
        cks.append({"it": n, "mtime": os.path.getmtime(f)})
    return run, sorted(cks, key=lambda c: c["it"])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if u.path == "/api/data":
            since = int(parse_qs(u.query).get("since", ["-1"])[0])
            TAIL.poll()
            with TAIL.lock:
                rows = [r for r in TAIL.rows if r["it"] > since]
                last = TAIL.rows[-1] if TAIL.rows else None
            run, cks = checkpoints(ARGS.runs)
            return self._send(200, json.dumps({
                "rows": rows, "latest": last, "max_iter": TAIL.max_iter,
                "alive": training_alive(), "error": TAIL.error, "gpu": gpu(),
                "run": os.path.basename(run) if run else None, "checkpoints": cks,
                "server_time": time.time(),
            }))
        return self._send(404, '{"error":"not found"}')

    def do_POST(self):
        u = urlparse(self.path)
        if u.path == "/api/try":
            q = parse_qs(u.query)
            n = q.get("it", [""])[0]
            if n and not n.isdigit():
                return self._send(400, '{"error":"bad iteration"}')
            if not ARGS.try_bat:
                return self._send(500, json.dumps({"ok": False, "error": "start the monitor with monitor.bat (or --try-bat) to enable this"}))
            # Open a Windows console running the native-Windows launcher (export in WSL,
            # simulate on Windows), so the keyboard controls work in that console.
            cmd = [ARGS.try_bat] + ([n] if n else [])
            try:
                subprocess.Popen(["cmd.exe", "/c", "start", "", *cmd], cwd="/mnt/c",
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return self._send(200, json.dumps({"ok": True, "cmd": cmd}))
            except Exception as e:
                return self._send(500, json.dumps({"ok": False, "error": str(e)}))
        return self._send(404, '{"error":"not found"}')


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    run = os.environ.get("RUN_NAME", "walk1")
    ap.add_argument("--log", default=os.path.expanduser(f"~/duck/train_{run}.log"))
    ap.add_argument("--runs", default=os.path.expanduser(f"~/duck/microduck_rl/logs/rsl_rl/velocity/*_{run}"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--try-bat", default=os.environ.get("DUCK_TRY_BAT"),
                    help="Windows path of try-my-duck.bat, opened by the page's try buttons (monitor.bat passes it)")
    ARGS = ap.parse_args()
    TAIL = LogTail(ARGS.log)
    TAIL.poll()
    print(f"监视器已启动: http://localhost:{ARGS.port}  ({len(TAIL.rows)} 轮已解析)", flush=True)
    ThreadingHTTPServer(("0.0.0.0", ARGS.port), Handler).serve_forever()
