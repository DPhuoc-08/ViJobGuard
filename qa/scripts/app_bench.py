"""Đo độ trễ và RAM của app (#219, A4).

    python -m qa.scripts.app_bench                       # URL công khai (base_url của qa/app_cases.yaml)
    python -m qa.scripts.app_bench --url URL --n 30
    python -m qa.scripts.app_bench --local               # tự chạy uvicorn ở máy, đo thêm RAM của tiến trình
    python -m qa.scripts.app_bench --out reports/final/figures/A4_app_bench.md

Cách đo:
- Lần gọi đầu là GET /health, tính riêng ("first call"): nếu app đang ngủ (Render free ngủ sau 15 phút)
  thì đây là thời gian thức dậy. Script không tự làm app ngủ; muốn đo lần thức dậy thì để app rảnh
  hơn 15 phút rồi mới chạy.
- Mỗi loại văn bản gọi POST /predict n lần, tuần tự (không gọi song song). Lấy p50 và p95 theo hạng
  gần nhất (nearest-rank) trên n lần đo; thời gian tính ở phía máy gọi, gồm cả mạng.
- --local: chạy `python -m uvicorn app.main:app` bằng chính Python này, đo thời gian khởi động tới khi
  /health trả 200, RSS lúc rảnh sau khởi động và RSS lớn nhất trong lúc đo (lấy mẫu mỗi 50 ms,
  cộng cả tiến trình con). Cần psutil và mô hình ở models/ (python -m app.export_model).
- Luồng ảnh chưa đo: app chưa có endpoint ảnh (A2 #217, A6 #221).

Văn bản gửi đi do nhóm tự viết, không lấy từ ViReCAX. Script không in nội dung phản hồi.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import platform
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

from qa.scripts.common import REPO

APP_CASES = REPO / "qa/app_cases.yaml"
BASE = ("Tuyển nhân viên bán hàng tại cửa hàng ở Quận 3. Lương 8-10 triệu/tháng, làm giờ hành chính, "
        "có BHXH và nghỉ Chủ nhật. Yêu cầu giao tiếp tốt, ưu tiên có kinh nghiệm. Nộp hồ sơ trực tiếp tại cửa hàng. ")
TEXTS = {                                   # tên → (văn bản, mô tả)
    "short": (BASE, "1 paragraph"),
    "medium": (BASE * 10, "10 paragraphs"),
    "long": (BASE * 100, "100 paragraphs"),
}


def nearest_rank(xs: list[float], p: float) -> float:
    """Phân vị theo hạng gần nhất: phần tử thứ ceil(p * n) của dãy đã sắp xếp (p trong (0, 1])."""
    if not xs:
        raise ValueError("no samples")
    s = sorted(xs)
    return s[max(1, math.ceil(p * len(s))) - 1]


def call(method: str, url: str, payload: dict | None = None, timeout: float = 180) -> tuple[int, float, bytes]:
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=body, method=method,
                                 headers={"Content-Type": "application/json"} if body else {})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return r.status, time.perf_counter() - t0, raw
    except urllib.error.HTTPError as e:
        return e.code, time.perf_counter() - t0, e.read()


class RssSampler(threading.Thread):
    """Lấy mẫu RSS (tiến trình + con) mỗi `every` giây, giữ giá trị lớn nhất."""

    def __init__(self, pid: int, every: float = 0.05):
        super().__init__(daemon=True)
        import psutil
        self.proc, self.every, self.peak, self._halt = psutil.Process(pid), every, 0, threading.Event()

    def rss(self) -> int:
        import psutil
        total = 0
        for p in [self.proc, *self.proc.children(recursive=True)]:
            try:
                total += p.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return total

    def run(self):
        while not self._halt.is_set():
            self.peak = max(self.peak, self.rss())
            time.sleep(self.every)

    def stop(self):
        self._halt.set()
        self.join()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_local(timeout: float = 300) -> tuple[subprocess.Popen, str, float]:
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port),
                             "--log-level", "warning"], cwd=REPO)
    url, t0 = f"http://127.0.0.1:{port}", time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"uvicorn exited with code {proc.returncode}")
        try:
            if call("GET", url + "/health", timeout=2)[0] == 200:
                return proc, url, time.perf_counter() - t0
        except OSError:
            pass
        time.sleep(0.1)
    proc.kill()
    raise TimeoutError(f"app did not answer /health within {timeout}s")


def bench(url: str, n: int) -> dict:
    status, first, raw = call("GET", url + "/health")
    if status != 200:
        raise RuntimeError(f"/health returned {status}")
    health = json.loads(raw)
    rows = []
    for name, (text, desc) in TEXTS.items():
        call("POST", url + "/predict", {"text": text})          # khởi động riêng loại này, không tính
        secs, bad = [], 0
        for _ in range(n):
            st, s, _raw = call("POST", url + "/predict", {"text": text})
            if st != 200:
                bad += 1
            secs.append(s)
        rows.append({"kind": name, "desc": desc, "chars": len(text), "n": n, "errors": bad,
                     "p50_ms": 1000 * nearest_rank(secs, 0.50), "p95_ms": 1000 * nearest_rank(secs, 0.95),
                     "max_ms": 1000 * max(secs)})
    return {"health": health, "first_call_s": first, "rows": rows}


def to_markdown(r: dict) -> str:
    lines = [f"# A4: app latency and memory ({r['when']})", "",
             f"- Target: {r['target']} (`{r['url']}`)",
             f"- Model: `{r['health'].get('model_id')}`, sha256 `{r['health'].get('model_sha256')}`",
             f"- Client: {r['client']}",
             f"- First call (GET /health): {r['first_call_s']:.2f} s"
             + (" (after the app slept: wake-up time)" if r["first_call_s"] > 5 else ""),
             f"- Each text: 1 warm-up call, then n sequential POST /predict calls; p50/p95 by nearest rank, "
             "measured at the client (network included).", "",
             "| Text | Characters | n | Errors | p50 (ms) | p95 (ms) | Max (ms) |",
             "|---|---|---|---|---|---|---|"]
    for row in r["rows"]:
        lines.append(f"| {row['kind']} ({row['desc']}) | {row['chars']} | {row['n']} | {row['errors']} | "
                     f"{row['p50_ms']:.0f} | {row['p95_ms']:.0f} | {row['max_ms']:.0f} |")
    if r.get("memory"):
        m = r["memory"]
        lines += ["", "| Memory (local process + children) | MiB |", "|---|---|",
                  f"| Startup time to first /health 200 | {m['startup_s']:.1f} s |",
                  f"| RSS idle after startup | {m['rss_idle_mib']:.0f} |",
                  f"| Peak RSS during the benchmark | {m['rss_peak_mib']:.0f} |"]
    lines += ["", "Image flow: not measured (the app has no image endpoint yet, A2 #217 / A6 #221).", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", help="app base URL (default: base_url in qa/app_cases.yaml)")
    ap.add_argument("--local", action="store_true", help="start the app locally and measure its RSS")
    ap.add_argument("--n", type=int, default=30, help="calls per text kind (default 30)")
    ap.add_argument("--out", type=Path, help="write the markdown table here")
    a = ap.parse_args(argv)
    if a.n < 1:
        ap.error("--n must be >= 1")
    proc = sampler = None
    memory = None
    if a.local:
        proc, url, startup = start_local()
        sampler = RssSampler(proc.pid)
        idle = sampler.rss()
        sampler.start()
        target = "local uvicorn"
    else:
        url = a.url or (yaml.safe_load(APP_CASES.read_text(encoding="utf-8")) or {}).get("base_url")
        if not url:
            ap.error("no URL: pass --url or set base_url in qa/app_cases.yaml")
        target = "public URL"
    url = url.rstrip("/")
    try:
        out = bench(url, a.n)
    finally:
        if sampler:
            sampler.stop()
        if proc:
            proc.terminate()
            proc.wait(timeout=30)
    if sampler:
        memory = {"startup_s": startup, "rss_idle_mib": idle / 2**20, "rss_peak_mib": sampler.peak / 2**20}
    report = {**out, "url": url, "target": target, "memory": memory,
              "when": dt.datetime.now().astimezone().isoformat(timespec="minutes"),
              "client": f"{platform.system()} {platform.release()}, Python {platform.python_version()}"}
    md = to_markdown(report)
    print(md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md, encoding="utf-8")
        print(f"wrote {a.out}")
    return 0 if all(r["errors"] == 0 for r in out["rows"]) else 1


if __name__ == "__main__":
    sys.exit(main())
