"""Kiểm cơ học (tầng Q-M của qa/README.md). Không dùng LLM; mọi kết luận đến từ dữ liệu.

Mỗi kiểm tra trả về một trạng thái:
  PASS        đã kiểm và không có vấn đề
  FAIL        đã kiểm và có vấn đề (liệt kê trong `items`)
  UNVERIFIED  không kiểm được (thiếu input, thiếu dữ liệu, cần người xem) – KHÔNG bao giờ được coi là PASS

Dùng:
  python -m qa.scripts.mech_check [--report FILE] [--only a,b] [--reproduce] [--app-url URL] [--out JSON]
Mặc định chạy: pytest, facts, protocol, registry, privacy; thêm wording + numbers khi có --report;
reproduce chỉ chạy khi có --reproduce (cần data/); app chỉ chạy khi có URL (--app-url hoặc qa/app_cases.yaml).
Exit 0 chỉ khi không có FAIL và không có UNVERIFIED.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from pathlib import Path, PurePath

import yaml

from qa.scripts import facts as facts_mod
from qa.scripts.common import PRIVATE, REPO, git, git_state, load_text, numbers_in_vn_text

RESULTS = REPO / "reports/progress1/results.csv"
REGISTRY = REPO / "reports/progress2/registry.csv"
MANIFEST = REPO / "reports/progress2/freeze_manifest.yaml"
RESULT_COLS = ["ngay", "nguoi", "ma", "mo_ta", "gia_thuyet", "phien_ban_du_lieu", "che_do", "macro_f1", "ktc95",
               "delta_f1_p0", "f1_clean", "f1_warning", "f1_seeding", "ghi_chu"]
REGISTRY_COLS = ["ngay", "nguoi", "ma", "gia_thuyet", "du_doan", "ly_do", "phan_tich"]
# các dòng results từ ngày này phải có giả thuyết đăng ký trước trong registry.csv (luật L8, plan-to-w10)
REGISTRY_FROM = dt.date(2026, 11, 18)
NUMBER_WHITELIST = REPO / "qa/number_whitelist.yaml"
APP_CASES = REPO / "qa/app_cases.yaml"
REPRODUCE = REPO / "qa/reproduce.yaml"


def res(cid, status, detail, items=None):
    return {"id": cid, "status": status, "detail": detail, "items": items or []}


# ---------------------------------------------------------------- M1 code
def check_pytest():
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=REPO,
                       capture_output=True, text=True)
    tail = [l for l in p.stdout.strip().splitlines() if l.strip()][-1:] or ["(no output)"]
    return res("M1-pytest", "PASS" if p.returncode == 0 else "FAIL", f"exit {p.returncode}: {tail[0]}")


def check_facts():
    rc = facts_mod.main(["--check"])
    return res("M3-facts-fresh", "PASS" if rc == 0 else "FAIL",
               "facts.yaml matches the repo tables" if rc == 0 else "facts.yaml is stale; regenerate it")


# ---------------------------------------------------------------- M2 protocol
def _read_csv(path):
    with path.open(encoding="utf-8") as f:
        r = csv.DictReader(f)
        return r.fieldnames or [], list(r)


def check_protocol():
    items = []
    cols, rows = _read_csv(RESULTS)
    if cols != RESULT_COLS:
        items.append(f"results.csv columns {cols} != {RESULT_COLS}")
    seen = {}
    for i, r in enumerate(rows, 2):
        if r["che_do"] not in ("cv", "val", "test"):
            items.append(f"line {i}: che_do={r['che_do']!r} not in cv/val/test")
        if r["phien_ban_du_lieu"] not in ("v1", "v2"):
            items.append(f"line {i}: phien_ban_du_lieu={r['phien_ban_du_lieu']!r}")
        if r["che_do"] in ("val", "test"):
            k = (r["che_do"], r["ma"], r["mo_ta"])
            if k in seen:
                items.append(f"line {i}: second {r['che_do']} run of ({r['ma']}, {r['mo_ta'][:60]}), first at line {seen[k]}")
            seen.setdefault(k, i)
    test_rows = [i for i, r in enumerate(rows, 2) if r["che_do"] == "test"]
    if test_rows:
        if not MANIFEST.exists():
            items.append(f"test rows at lines {test_rows} but no {MANIFEST.relative_to(REPO)} (test lock)")
        else:
            man = yaml.safe_load(MANIFEST.read_text(encoding="utf-8")) or {}
            for m in man.get("models", []):
                for need in ("model_id", "sha256", "commit", "config"):
                    if not m.get(need):
                        items.append(f"freeze_manifest: model {m.get('model_id')!r} missing {need}")
    detail = (f"{len(rows)} result rows, {len(seen)} val/test runs, "
              f"{'test sealed (no test rows)' if not test_rows else f'{len(test_rows)} test rows'}")
    return res("M2-protocol", "FAIL" if items else "PASS", detail, items)


def _git_path(path: PurePath, root: PurePath | None = None) -> str:
    """Đường dẫn tương đối theo kiểu git (dấu `/`). Trên Windows `str()` cho dấu `\\`, mà `git show <sha>:<path>`
    chỉ nhận `/`, nên M2-registry đọc không được bản registry cũ và ra UNVERIFIED."""
    return PurePath(path).relative_to(REPO if root is None else root).as_posix()   # REPO đọc lúc gọi (test monkeypatch)


def _blame_times(path: Path) -> dict[int, dt.datetime] | None:
    """Thời điểm commit của từng dòng (1-based). None nếu file chưa được theo dõi bởi git."""
    out = subprocess.run(["git", "-C", str(REPO), "blame", "--line-porcelain", "--", _git_path(path)],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    if out.returncode != 0:
        return None
    times, line, cur = {}, 0, None
    for l in out.stdout.splitlines():
        if l.startswith("committer-time "):
            cur = dt.datetime.fromtimestamp(int(l.split()[1]))
        elif l.startswith("\t"):
            line += 1
            # dòng chưa commit có hash 0000… và committer-time là lúc chạy blame → coi là chưa commit
            times[line] = cur
    sha_lines = [l for l in out.stdout.splitlines() if re.match(r"^[0-9a-f]{40} \d+ \d+", l)]
    for n, l in enumerate(sha_lines, 1):
        if l.startswith("0" * 40):
            times[n] = None
    return times


def _first_added_times(path: Path, key: str = "ma") -> dict[str, dt.datetime] | None:
    """Với mỗi giá trị cột `key`: thời điểm của commit ĐẦU TIÊN mà file có một dòng mang giá trị đó.

    Dùng cho registry.csv thay cho blame: điền `phan_tich` sau khi có kết quả (đúng quy trình) sửa lại dòng,
    nên blame cho thời điểm của lần sửa, làm dòng registry trông như đăng ký SAU dòng kết quả. Thời điểm cần so
    là lúc giả thuyết lần đầu xuất hiện. None nếu file chưa được theo dõi bởi git."""
    rel = _git_path(path)
    out = subprocess.run(["git", "-C", str(REPO), "log", "--reverse", "--format=%H %ct", "--", rel],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    if out.returncode != 0 or not out.stdout.strip():
        return None
    first: dict[str, dt.datetime] = {}
    for line in out.stdout.splitlines():
        sha, ct = line.split()
        show = subprocess.run(["git", "-C", str(REPO), "show", f"{sha}:{rel}"], capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        if show.returncode != 0:            # commit xóa file
            continue
        for row in csv.DictReader(show.stdout.splitlines()):
            v = (row.get(key) or "").strip()
            if v and v not in first:
                first[v] = dt.datetime.fromtimestamp(int(ct))
    return first


def check_registry():
    _, rows = _read_csv(RESULTS)
    new = [(i, r) for i, r in enumerate(rows, 2) if r["ngay"] and dt.date.fromisoformat(r["ngay"]) >= REGISTRY_FROM]
    if not new:
        return res("M2-registry", "PASS", f"no result rows dated {REGISTRY_FROM} or later yet")
    if not REGISTRY.exists():
        return res("M2-registry", "FAIL", f"{len(new)} new result rows but {REGISTRY.relative_to(REPO)} missing",
                   [f"line {i}: {r['ma']}" for i, r in new])
    cols, reg = _read_csv(REGISTRY)
    items = [] if cols == REGISTRY_COLS else [f"registry.csv columns {cols} != {REGISTRY_COLS}"]
    # results: blame (lúc dòng kết quả được commit); registry: lúc mã `ma` lần đầu có trong registry.csv,
    # để việc điền phan_tich sau khi chạy không làm check báo sai
    rt, gt = _blame_times(RESULTS), _first_added_times(REGISTRY)
    if rt is None or gt is None:
        return res("M2-registry", "UNVERIFIED", "registry.csv or results.csv not tracked by git yet", items)
    in_registry = {g["ma"] for g in reg}
    unverified = []
    for i, r in new:
        if r["ma"] not in in_registry:
            items.append(f"results line {i} ({r['ma']}): no registry row with the same ma")
        elif gt.get(r["ma"]) is None or rt.get(i) is None:
            unverified.append(f"results line {i} ({r['ma']}): result or registry row not committed yet")
        elif gt[r["ma"]] > rt[i]:
            items.append(f"results line {i} ({r['ma']}) committed {rt[i]} before its registry row "
                         f"was first committed ({gt[r['ma']]})")
    status = "FAIL" if items else ("UNVERIFIED" if unverified else "PASS")
    return res("M2-registry", status, f"{len(new)} result rows checked against registry", items + unverified)


# ---------------------------------------------------------------- M5 privacy
# SĐT Việt Nam: di động 0[35789]x… hoặc cố định 02x…, có thể tách bằng khoảng trắng/chấm/gạch.
# Không bắt mặt nạ của tác giả (09XXXXXX08), DOI (…-026-12153-5) hay số trong bảng.
PHONE = re.compile(r"(?<![\w/.\-])(?:(?:\+84|0)[35789]|02\d)(?:[\s.\-]?\d){8}(?![\w/\-]|[.,]\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
EMAIL_OK = re.compile(r"@(?:[\w-]+\.)*(hcmus\.edu\.vn|fitus\.edu\.vn|uit\.edu\.vn|anthropic\.com|example\.(?:com|org))$")


def scan_privacy(text: str, where: str) -> list[str]:
    items = []
    for m in PHONE.finditer(text):
        items.append(f"{where}: phone-like number {m.group(0)!r}")
    for m in EMAIL.finditer(text):
        if not EMAIL_OK.search(m.group(0)):
            items.append(f"{where}: e-mail {m.group(0)!r}")
    return items


def check_privacy(report: Path | None):
    files = [p for p in REPO.glob("reports/**/*") if p.suffix in (".md", ".tex", ".txt", ".yaml")]
    files += [p for p in REPO.glob("app/**/*") if p.suffix in (".py", ".md", ".html", ".js", ".json", ".txt")]
    files = [p for p in files if p.name != "facts.yaml"]   # facts.yaml chỉ chứa số của bảng
    items = []
    for p in files:
        items += scan_privacy(p.read_text(encoding="utf-8", errors="replace"), p.relative_to(REPO).as_posix())
    if report:
        items += scan_privacy(load_text(report), report.name)
    return res("M5-privacy", "FAIL" if items else "PASS", f"{len(files) + bool(report)} files scanned", items)


# ---------------------------------------------------------------- M4 wording
CAPTION = re.compile(r"^\s*(Hình|Bảng|Figure|Table)\s*\d", re.I)
WORDING_RULES = [
    ("internal-code", re.compile(r"(?<![\w-])[HB]\d{1,2}[a-d]?(?![\w-])")),
    ("plan-jargon", re.compile(r"\bTuần\s+\d+|\bissue\b|(?<![\w&])#\d{1,3}\b|\bPR\s*#?\d+", re.I)),
    ("broken-ref", re.compile(r"\?\?")),
    ("wrong-course-code", re.compile(r"CSC10043")),
    ("bib-encoding", re.compile(r"Ga”el|Ga\"el")),
    # số kiểu Anh: "0.655" (phần nguyên 0 thì không thể là hàng nghìn) hoặc ≥ 4 chữ số sau dấu chấm ("24.8100")
    ("english-decimal", re.compile(r"(?<![\d.,])(?:0\.\d{2,}|\d+\.\d{4,})(?![\d.])")),
]
CLAIM = re.compile(r"(tốt hơn|vượt trội|vượt|cải thiện|kém hơn|cao hơn rõ|thấp hơn rõ|hiệu quả hơn)", re.I)


def check_wording(report: Path, partial: bool = False):
    text = load_text(report)
    items, claims = [], []
    for ln, line in enumerate(text.splitlines(), 1):
        is_caption = bool(CAPTION.match(line))
        for name, rx in WORDING_RULES:
            if name == "internal-code" and is_caption:
                continue          # caption được giữ mã trong ngoặc (quy ước BC1)
            for m in rx.finditer(line):
                items.append(f"line {ln} [{name}]: …{line[max(0, m.start() - 40):m.end() + 40].strip()}…")
        if CLAIM.search(line):
            claims.append(f"line {ln} [claim, check CI]: {line.strip()[:160]}")
    if not partial and "CSC14005" not in text:   # kiểm cấp toàn văn; bỏ qua khi chỉ kiểm một mục
        items.append("[course-code] 'CSC14005' not found anywhere")
    status = "FAIL" if items else ("UNVERIFIED" if claims else "PASS")
    detail = f"{len(items)} rule hits; {len(claims)} comparative claims need a CI check by the reviewer"
    return res("M4-wording", status, detail, items + claims)


# ---------------------------------------------------------------- M3 numbers
def _load_fact_values():
    data = yaml.safe_load(facts_mod.OUT.read_text(encoding="utf-8")) if facts_mod.OUT.exists() else []
    vals = {}
    for it in data:
        vals.setdefault(Decimal(it["value"]), it["key"])
    return vals


def _whitelist():
    if not NUMBER_WHITELIST.exists():
        return set()
    items = yaml.safe_load(NUMBER_WHITELIST.read_text(encoding="utf-8")) or []
    return {Decimal(str(it["value"])) for it in items}


def match_fact(value: Decimal, decimals: int, facts: dict) -> str | None:
    """Số trong báo cáo khớp một fact nếu bằng fact sau khi làm tròn đến số chữ số đã viết; cho phép đổi tỉ lệ
    sang phần trăm (×100) và ngược lại, và cho phép dấu âm bị bỏ (ví dụ 'giảm 0,03')."""
    q = Decimal(1).scaleb(-decimals)
    for f, key in facts.items():
        for cand in (f, f * 100, f / 100, abs(f), abs(f) * 100):
            for mode in (ROUND_HALF_UP, ROUND_HALF_EVEN):
                if cand.quantize(q, rounding=mode) == value or cand.quantize(q, rounding=mode) == abs(value):
                    return key
    return None


def check_numbers(report: Path, min_int: int = 10):
    text = load_text(report)
    facts, wl = _load_fact_values(), _whitelist()
    if not facts:
        return res("M3-numbers", "UNVERIFIED", "facts.yaml missing; run python -m qa.scripts.facts")
    unmatched, n_checked = [], 0
    for n in numbers_in_vn_text(text):
        if n.decimals == 0 and (abs(n.value) <= min_int or 1900 <= n.value <= 2100):
            continue                       # số nhỏ (số mục, số đếm 1–10) và năm
        ctx = text[max(0, n.pos - 1):n.pos]
        if ctx == "[":
            continue                       # trích dẫn [3]
        n_checked += 1
        if n.value in wl or match_fact(n.value, n.decimals, facts):
            continue
        line = text.count("\n", 0, n.pos) + 1
        snippet = text[max(0, n.pos - 50):n.pos + len(n.raw) + 30].replace("\n", " ")
        unmatched.append(f"line {line}: {n.raw!r} not in facts/whitelist: …{snippet}…")
    status = "FAIL" if unmatched else "PASS"
    return res("M3-numbers", status, f"{n_checked} numbers checked, {len(unmatched)} without a source", unmatched)


# ---------------------------------------------------------------- M6 reproduce
def _link_dir(link: Path, target: Path) -> None:
    """Nối thư mục data/ vào worktree tạm: dùng symlink, rơi sang junction (/J) trên Windows không có quyền symlink."""
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        if sys.platform != "win32":
            raise
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)


def _unlink_dir(link: Path) -> None:
    if link.is_symlink():
        link.unlink()
    elif sys.platform == "win32" and link.exists():
        subprocess.run(["cmd", "/c", "rmdir", str(link)], capture_output=True)


def check_reproduce():
    if not REPRODUCE.exists():
        return res("M6-reproduce", "UNVERIFIED", f"{REPRODUCE.relative_to(REPO)} missing")
    if not (REPO / "data/splits").exists():
        return res("M6-reproduce", "UNVERIFIED", "data/splits not present on this machine")
    # Chạy trong worktree tạm của HEAD (data/ nối bằng symlink/junction): chỉ kiểm phần đã commit và không làm bẩn cây làm việc.
    wt = PRIVATE / "worktrees" / f"repro-{dt.datetime.now():%Y%m%dT%H%M%S}"
    wt.parent.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["git", "-C", str(REPO), "worktree", "add", "--detach", str(wt), "HEAD"],
                      capture_output=True, text=True).returncode != 0:
        return res("M6-reproduce", "UNVERIFIED", "could not create a temporary git worktree")
    items, ok = [], 0
    try:
        _link_dir(wt / "data", REPO / "data")
        for job in yaml.safe_load(REPRODUCE.read_text(encoding="utf-8")) or []:
            p = subprocess.run(job["cmd"], shell=True, cwd=wt, capture_output=True, text=True,
                               env={**__import__("os").environ, "PYTHONPATH": str(wt)})
            if p.returncode != 0:
                items.append(f"{job['cmd']}: exit {p.returncode}: {p.stderr.strip()[-200:]}")
                continue
            diff = subprocess.run(["git", "-C", str(wt), "diff", "--stat", "--", *job["outputs"]],
                                  capture_output=True, text=True).stdout.strip()
            if diff:
                items.append(f"{job['cmd']}: output differs from the committed file: {diff}")
            else:
                ok += 1
    finally:
        _unlink_dir(wt / "data")
        subprocess.run(["git", "-C", str(REPO), "worktree", "remove", "--force", str(wt)], capture_output=True)
    return res("M6-reproduce", "FAIL" if items else "PASS", f"{ok} jobs reproduced byte-identical at HEAD", items)


# ---------------------------------------------------------------- M7 app
def _http(method, url, body=None, headers=None, timeout=60):
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), time.time() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read(), time.time() - t0


def check_app(url: str | None):
    cfg = yaml.safe_load(APP_CASES.read_text(encoding="utf-8")) if APP_CASES.exists() else {}
    url = url or (cfg or {}).get("base_url")
    if not url:
        return res("M7-app", "UNVERIFIED", "no public app URL yet (qa/app_cases.yaml base_url is empty)")
    warmup_note, warmup_secs = "", None
    if cfg.get("warmup"):
        w = cfg["warmup"] if isinstance(cfg["warmup"], dict) else {"path": "/health"}
        w_path = w.get("path", "/health")
        w_timeout = w.get("timeout", 120)
        try:
            w_st, _w_raw, warmup_secs = _http("GET", url.rstrip("/") + w_path, timeout=w_timeout)
            warmup_note = f"; wake-up {w_path} {warmup_secs:.2f}s (status {w_st})"
        except Exception as e:
            warmup_note = f"; wake-up {w_path} failed: {e}"
    items, ok, pending = [], 0, []
    for c in cfg.get("cases", []):
        if c.get("pending"):                # ca chưa chạy được (ví dụ app chưa có luồng ảnh): không tính là PASS
            pending.append(f"{c['name']}: pending: {c['pending']}")
            continue
        body, headers = None, {}
        if "upload" in c:                   # ca ảnh: file sinh tự động, gửi byte thô tới /ocr
            from qa.scripts.app_inputs import make_file
            up = c["upload"]
            _name, body, ctype = make_file(up["kind"])
            headers = {"Content-Type": up.get("content_type", ctype)}
        elif "json" in c:
            payload = dict(c["json"])
            if c.get("repeat_text"):            # tin rất dài: lặp lại câu mẫu n lần
                payload["text"] = payload["text"] * int(c["repeat_text"])
            body, headers = json.dumps(payload).encode(), {"Content-Type": "application/json"}
        req_timeout = max(60, c.get("max_seconds", 30) + 10)
        try:
            status, raw, secs = _http(c.get("method", "GET"), url.rstrip("/") + c["path"], body, headers,
                                      timeout=req_timeout)
        except Exception as e:      # mạng lỗi, timeout
            items.append(f"{c['name']}: request failed: {e}")
            continue
        lo, hi = c.get("expect_status", [200, 299])
        problems = []
        if not lo <= status <= hi:
            problems.append(f"status {status} not in [{lo}, {hi}]")
        if secs > c.get("max_seconds", 30):
            problems.append(f"took {secs:.1f}s > {c.get('max_seconds', 30)}s")
        need_json = bool(c.get("expect_keys") or c.get("expect_values") or c.get("expect_detail_contains"))
        parsed = None
        if need_json:
            try:
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    problems.append("response JSON is not an object")
                    parsed = None
            except ValueError:
                problems.append("response is not JSON")
        if parsed is not None:
            for key in c.get("expect_keys", []):
                if key not in parsed:
                    problems.append(f"missing key {key!r}")
            for key, expected in (c.get("expect_values") or {}).items():
                actual = parsed.get(key)
                if key not in parsed or type(actual) is not type(expected) or actual != expected:
                    problems.append(f"key {key!r} is {actual!r}, expected {expected!r}")
            needle = c.get("expect_detail_contains")
            if needle:
                detail_val = parsed.get("detail")
                if not isinstance(detail_val, str) or needle.lower() not in detail_val.lower():
                    problems.append(f"detail {detail_val!r} does not contain {needle!r}")
        if problems:
            items.append(f"{c['name']}: " + "; ".join(problems))
        else:
            ok += 1
    if not cfg.get("cases"):
        return res("M7-app", "UNVERIFIED", "no cases in qa/app_cases.yaml")
    detail = f"{ok}/{len(cfg['cases'])} cases passed on {url}{warmup_note}"
    if pending:
        detail += f", {len(pending)} pending (not run)"
    status = "FAIL" if items else ("UNVERIFIED" if pending else "PASS")
    out = res("M7-app", status, detail, items + pending)
    if warmup_secs is not None:
        out["warmup_seconds"] = round(warmup_secs, 2)
    return out


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, help="report to check (.pdf/.md/.tex/.txt)")
    ap.add_argument("--only", help="comma-separated check names")
    ap.add_argument("--partial", action="store_true", help="report is one section, skip whole-document checks")
    ap.add_argument("--reproduce", action="store_true")
    ap.add_argument("--app-url")
    ap.add_argument("--out", type=Path, help="write JSON here (default: qa-private/out/mech-<time>.json)")
    a = ap.parse_args(argv)
    plan = ["pytest", "facts", "protocol", "registry", "privacy"]
    if a.report:
        plan += ["wording", "numbers"]
    if a.reproduce:
        plan.append("reproduce")
    if a.app_url or APP_CASES.exists():
        plan.append("app")
    if a.only:
        plan = [p for p in a.only.split(",")]
    run = {"pytest": check_pytest, "facts": check_facts, "protocol": check_protocol, "registry": check_registry,
           "privacy": lambda: check_privacy(a.report), "wording": lambda: check_wording(a.report, a.partial),
           "numbers": lambda: check_numbers(a.report), "reproduce": check_reproduce,
           "app": lambda: check_app(a.app_url)}
    results = [run[p]() for p in plan]
    out = {"kind": "mech", "run_at": dt.datetime.now().isoformat(timespec="seconds"), "git": git_state(),
           "report": str(a.report) if a.report else None, "checks": results}
    path = a.out or PRIVATE / "out" / f"mech-{dt.datetime.now():%Y%m%dT%H%M%S}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    from qa.scripts.summarize import summarize_mech
    print(summarize_mech(out))
    print(f"\nwrote {path}")
    return 0 if all(r["status"] == "PASS" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
