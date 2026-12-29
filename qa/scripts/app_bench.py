"""Đo độ trễ và RAM của app (#219, A4).

    python -m qa.scripts.app_bench                       # URL công khai (base_url của qa/app_cases.yaml)
    python -m qa.scripts.app_bench --url URL --n 30 --ocr-n 5 --ocr-timeout 180
    python -m qa.scripts.app_bench --local               # tự chạy uvicorn ở máy, đo thêm RAM của tiến trình
    python -m qa.scripts.app_bench --out reports/final/figures/A4_app_bench.md

Cách đo:
- Lần gọi đầu là GET /health, tính riêng ("first call"): nếu app đang ngủ thì đây là thời gian thức dậy.
  Tiếp theo gọi GET /health lần hai để ghi riêng độ trễ khi app đã thức.
- Mỗi loại văn bản gọi POST /predict: 1 lần làm ấm, rồi n lần tuần tự trên kết nối HTTP/1.1 keep-alive
  (nếu kết nối bị ngắt sẽ tự mở lại một lần và đếm vào cột Reconnects). Lấy p50 và p95 theo hạng gần nhất
  (nearest-rank); thời gian tính ở phía máy gọi, gồm cả mạng.
- Luồng ảnh (khi --ocr-n > 0): gửi 1 lần POST /ocr đầu tiên (byte thô, application/octet-stream) và ghi
  riêng thời gian lần đọc ảnh đầu tiên sau khi thức (lần này có thể gồm bước nạp mô hình OCR lười), sau đó
  đo ocr_n lần tuần tự cho mỗi ảnh mẫu với timeout riêng (--ocr-timeout).
- --local: chạy `python -m uvicorn app.main:app` bằng chính Python này, đo thời gian khởi động tới khi
  /health trả 200, RSS lúc rảnh sau khởi động và RSS lớn nhất trong lúc đo (lấy mẫu mỗi 50 ms, cộng cả
  tiến trình con). Cần psutil và mô hình ở models/ (python -m app.export_model).

Văn bản và ảnh gửi đi do nhóm tự viết/sinh, không lấy từ ViReCAX. Script không in nội dung phản hồi.
"""
from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import math
import platform
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

from qa.scripts.app_inputs import make_file, sample_text_png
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


_CONNS: dict[tuple[str, str, int | None], http.client.HTTPConnection] = {}
_RECONNECTS = 0


def _get_conn(scheme: str, host: str, port: int | None, timeout: float) -> http.client.HTTPConnection:
    key = (scheme, host, port)
    conn = _CONNS.get(key)
    if conn is None:
        cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        conn = cls(host, port, timeout=timeout)
        _CONNS[key] = conn
    else:
        conn.timeout = timeout
        if conn.sock is not None:
            conn.sock.settimeout(timeout)
    return conn


def call(method: str, url: str, payload: dict | None = None, timeout: float = 180, *,
         body: bytes | None = None, content_type: str | None = None) -> tuple[int, float, bytes]:
    global _RECONNECTS
    if payload is not None and body is not None:
        raise ValueError("pass either payload or body, not both")
    headers = {"Connection": "keep-alive"}
    if payload is not None:
        body = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    elif body is not None:
        headers["Content-Type"] = content_type or "application/octet-stream"
    u = urllib.parse.urlsplit(url)
    path = u.path + (f"?{u.query}" if u.query else "")
    key = (u.scheme, u.hostname or "", u.port)
    for attempt in range(2):
        conn = _get_conn(u.scheme, u.hostname or "", u.port, timeout)
        t0 = time.perf_counter()
        try:
            conn.request(method, path, body=body, headers=headers)
            r = conn.getresponse()
            raw = r.read()
            return r.status, time.perf_counter() - t0, raw
        except (http.client.RemoteDisconnected, http.client.CannotSendRequest, ConnectionResetError, BrokenPipeError):
            conn.close()
            _CONNS.pop(key, None)
            if attempt == 1:
                raise
            _RECONNECTS += 1
        except Exception:
            conn.close()
            _CONNS.pop(key, None)
            raise
    raise RuntimeError("unreachable")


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


def default_ocr_images(custom_image: Path | None = None) -> list[tuple[str, str, bytes]]:
    """Danh sách (kind, mô tả, byte ảnh) để đo /ocr."""
    if custom_image is not None:
        return [(custom_image.stem, f"custom image ({custom_image.name})", custom_image.read_bytes())]
    images = [("blank_png", "800x600 white PNG (detection only)", make_file("blank_png")[1])]
    txt_png = sample_text_png()
    if txt_png is not None:
        images.append(("text_png", "900x260 synthetic 3-line Vietnamese PNG", txt_png))
    return images


def bench(url: str, n: int, *, ocr_n: int = 0, ocr_timeout: float = 180.0,
          ocr_images: list[tuple[str, str, bytes]] | None = None) -> dict:
    reconn_start = _RECONNECTS
    status, first, raw = call("GET", url + "/health")
    if status != 200:
        raise RuntimeError(f"/health returned {status}")
    health = json.loads(raw)
    st2, warm_health, _ = call("GET", url + "/health")
    if st2 != 200:
        raise RuntimeError(f"second /health returned {st2}")
    rows = []
    for name, (text, desc) in TEXTS.items():
        call("POST", url + "/predict", {"text": text})          # khởi động riêng loại này, không tính
        secs, bad, reconn0 = [], 0, _RECONNECTS
        for _ in range(n):
            st, s, _raw = call("POST", url + "/predict", {"text": text})
            if st != 200:
                bad += 1
            secs.append(s)
        rows.append({"kind": name, "desc": desc, "chars": len(text), "n": n, "errors": bad,
                     "reconnects": _RECONNECTS - reconn0,
                     "p50_ms": 1000 * nearest_rank(secs, 0.50), "p95_ms": 1000 * nearest_rank(secs, 0.95),
                     "max_ms": 1000 * max(secs)})
    ocr_first_s, ocr_first_status, ocr_rows = None, None, []
    if ocr_n > 0:
        imgs = ocr_images if ocr_images is not None else default_ocr_images()
        if imgs:
            # Lần đọc ảnh đầu tiên sau khi thức ghi riêng (có thể bao gồm nạp mô hình OCR).
            ocr_first_status, ocr_first_s, _ = call("POST", url + "/ocr", body=imgs[0][2], timeout=ocr_timeout)
            for kind, desc, data in imgs:
                secs, bad, reconn0 = [], 0, _RECONNECTS
                for _ in range(ocr_n):
                    st, s, _raw = call("POST", url + "/ocr", body=data, timeout=ocr_timeout)
                    if st != 200:
                        bad += 1
                    secs.append(s)
                ocr_rows.append({"kind": kind, "desc": desc, "bytes": len(data), "n": ocr_n, "errors": bad,
                                 "reconnects": _RECONNECTS - reconn0,
                                 "p50_ms": 1000 * nearest_rank(secs, 0.50),
                                 "p95_ms": 1000 * nearest_rank(secs, 0.95),
                                 "max_ms": 1000 * max(secs)})
    return {"health": health, "first_call_s": first, "warm_health_s": warm_health,
            "reconnects": _RECONNECTS - reconn_start,
            "rows": rows, "ocr_first_s": ocr_first_s, "ocr_first_status": ocr_first_status,
            "ocr_rows": ocr_rows}


def to_markdown(r: dict) -> str:
    lines = [f"# A4: app latency and memory ({r['when']})", "",
             f"- Target: {r['target']} (`{r['url']}`)",
             f"- Model: `{r['health'].get('model_id')}`, sha256 `{r['health'].get('model_sha256')}`",
             f"- Client: {r['client']}",
             f"- First call (GET /health): {r['first_call_s']:.2f} s"
             + (" (after the app slept: wake-up time)" if r["first_call_s"] > 5 else "")]
    if r.get("warm_health_s") is not None:
        lines.append(f"- Second call (GET /health, warm): {r['warm_health_s']:.2f} s")
    lines += [f"- Reconnects (HTTP/1.1 keep-alive retries across entire run): {r.get('reconnects', 0)}",
              "- Each text: 1 warm-up call, then n sequential POST /predict calls; p50/p95 by nearest rank, "
              "measured at the client (network included).", "",
              "| Text | Characters | n | Errors | Reconnects | p50 (ms) | p95 (ms) | Max (ms) |",
              "|---|---|---|---|---|---|---|---|"]
    for row in r["rows"]:
        lines.append(f"| {row['kind']} ({row['desc']}) | {row['chars']} | {row['n']} | {row['errors']} | "
                     f"{row.get('reconnects', 0)} | {row['p50_ms']:.0f} | {row['p95_ms']:.0f} | {row['max_ms']:.0f} |")
    if r.get("ocr_rows"):
        lines += ["", "## Image flow (POST /ocr, raw bytes)"]
        if r.get("ocr_first_s") is not None:
            st_note = f", status {r['ocr_first_status']}" if r.get("ocr_first_status") is not None else ""
            lines.append(f"- First /ocr call (separate from runs below, includes lazy OCR model load if cold): "
                         f"{r['ocr_first_s']:.2f} s{st_note}")
        lines += ["",
                  "| Image | Size (KB) | n | Errors | Reconnects | p50 (ms) | p95 (ms) | Max (ms) |",
                  "|---|---|---|---|---|---|---|---|"]
        for row in r["ocr_rows"]:
            lines.append(f"| {row['kind']} ({row['desc']}) | {row['bytes'] / 1024:.1f} | {row['n']} | "
                         f"{row['errors']} | {row.get('reconnects', 0)} | {row['p50_ms']:.0f} | "
                         f"{row['p95_ms']:.0f} | {row['max_ms']:.0f} |")
    else:
        lines += ["", "Image flow: skipped (`--ocr-n 0`)."]
    if r.get("memory"):
        m = r["memory"]
        lines += ["", "| Memory (local process + children) | MiB |", "|---|---|",
                  f"| Startup time to first /health 200 | {m['startup_s']:.1f} s |",
                  f"| RSS idle after startup | {m['rss_idle_mib']:.0f} |",
                  f"| Peak RSS during the benchmark | {m['rss_peak_mib']:.0f} |"]
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", help="app base URL (default: base_url in qa/app_cases.yaml)")
    ap.add_argument("--local", action="store_true", help="start the app locally and measure its RSS")
    ap.add_argument("--n", type=int, default=30, help="calls per text kind (default 30)")
    ap.add_argument("--ocr-n", type=int, default=None,
                    help="calls per image kind on POST /ocr (default 5 for public URL, 0 for --local)")
    ap.add_argument("--ocr-timeout", type=float, default=180.0,
                    help="timeout in seconds per POST /ocr call (default 180)")
    ap.add_argument("--ocr-image", type=Path, help="optional synthetic image path for POST /ocr benchmark")
    ap.add_argument("--out", type=Path, help="write the markdown table here")
    a = ap.parse_args(argv)
    if a.n < 1:
        ap.error("--n must be >= 1")
    ocr_n = (0 if a.local else 5) if a.ocr_n is None else a.ocr_n
    if ocr_n < 0:
        ap.error("--ocr-n must be >= 0")
    if a.ocr_timeout <= 0:
        ap.error("--ocr-timeout must be > 0")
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
    ocr_imgs = default_ocr_images(a.ocr_image) if ocr_n > 0 else []
    try:
        out = bench(url, a.n, ocr_n=ocr_n, ocr_timeout=a.ocr_timeout, ocr_images=ocr_imgs)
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
    ok_text = all(r["errors"] == 0 for r in out["rows"])
    ok_ocr = all(r["errors"] == 0 for r in out["ocr_rows"]) and (out["ocr_first_status"] in (None, 200))
    return 0 if (ok_text and ok_ocr) else 1


if __name__ == "__main__":
    sys.exit(main())
