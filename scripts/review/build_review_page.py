"""Dựng trang HTML để đọc tay cặp gần trùng (#8). Chỉ ghi vào data/interim/ (gitignored).

Mỗi cặp: bảng so 6 trường chính, hai văn bản (text_base) đặt cạnh nhau, tô màu chỗ khác
(diff theo từ), nút chấm 1/0, ô ghi chú, nút tải kết quả CSV. Không hiện nhãn. Trang tự nhớ
các ô đã chấm (localStorage).

    python -m scripts.review.build_review_page                                # vòng 1
    python -m scripts.review.build_review_page --blind                        # vòng mù của Phước
    python -m scripts.review.build_review_page --blind --rater dat            # vòng mù của người thứ hai

--blind ẩn cosine, mã tin, tập và tỷ lệ giống theo từ.
"""
import argparse
import difflib
import html
import json
import re

import pandas as pd

from src.data.dedup import INTERIM_DIR
from src.data.split import load_data

parser = argparse.ArgumentParser(description="Build the HTML page for manual pair review.")
parser.add_argument("--blind", action="store_true", help="hide cosine, ids, splits and word overlap")
parser.add_argument("--rater", help="second rater name; reads blind_pairs_<rater>.csv")
args = parser.parse_args()
BLIND = args.blind or bool(args.rater)
if args.rater:
    SRC, OUT, KEY, DL, TITLE = (f"blind_pairs_{args.rater}.csv", f"blind_pairs_{args.rater}.html",
                                f"vijobguard-review8-{args.rater}", f"blind_results_{args.rater}.csv",
                                "Vòng chấm mù")
elif args.blind:
    SRC, OUT, KEY, DL, TITLE = ("blind_pairs.csv", "blind_pairs.html", "vijobguard-review8-blind",
                                "blind_labels.csv", "Vòng chấm mù")
else:
    SRC, OUT, KEY, DL, TITLE = ("review_pairs.csv", "review_pairs.html", "vijobguard-review8",
                                "review_labels.csv", "Đọc tay 20 cặp gần trùng")
interim = INTERIM_DIR

pairs = pd.read_csv(interim / SRC, dtype=str, keep_default_na=False)
# train + val + test + removed của bản hiện hành = toàn bộ 12.054 tin.
posts = pd.concat([load_data(s) for s in ("train", "val", "test", "removed")]).set_index("recruitment_id")
text = posts["text_base"]

TOKEN_RE = re.compile(r"\S+|\n")
KEY_FIELDS = {"title": "Tiêu đề", "job_type": "Ngành nghề", "company_name": "Công ty",
              "location": "Địa điểm", "salary": "Lương", "vacancy": "Số lượng"}


def field(p, f):
    if f == "salary":
        return f"{p['min_salary'] or '?'} – {p['max_salary'] or '?'}"
    return p[f] or "(trống)"


def field_table(a, b):
    rows = []
    for f, name in KEY_FIELDS.items():
        va, vb = field(a, f), field(b, f)
        ta, tb = va.split(), vb.split()
        ops = difflib.SequenceMatcher(None, ta, tb, autojunk=False).get_opcodes()
        cls = "" if va == vb else ' class="diff"'
        rows.append(f"<tr{cls}><th>{name}</th><td>{render(ta, ops, 'a')}</td><td>{render(tb, ops, 'b')}</td></tr>")
    return f'<table class="fields">{"".join(rows)}</table>'


def render(tokens, opcodes, side):
    out = []
    for tag, i1, i2, j1, j2 in opcodes:
        seg = tokens[i1:i2] if side == "a" else tokens[j1:j2]
        if not seg:
            continue
        s = html.escape(" ".join(seg)).replace(" \n ", "<br>").replace("\n", "<br>")
        if tag == "equal":
            out.append(s)
        else:
            out.append(f'<mark class="{"del" if side == "a" else "ins"}">{s}</mark>')
    return " ".join(out)


cards = []
for k, r in pairs.iterrows():
    a, b = text[r["id_a"]], text[r["id_b"]]
    ta, tb = TOKEN_RE.findall(a), TOKEN_RE.findall(b)
    sm = difflib.SequenceMatcher(None, ta, tb, autojunk=False)
    ops = sm.get_opcodes()
    if BLIND:
        head, la, lb = f"Cặp {k + 1}/{len(pairs)}", "A", "B"
    else:
        band = "[0,9; 0,95)" if float(r["sim"]) >= 0.9 else "[0,8; 0,9)"
        head = (f"Cặp {k + 1}/{len(pairs)} · cosine {float(r['sim']):.3f} · khoảng {band} · {r['splits']}"
                f" · giống theo từ {sm.ratio():.0%}")
        la, lb = f"A · {r['id_a']}", f"B · {r['id_b']}"
    cards.append(f"""
<section class="pair" id="p{k}">
  <h2>{head}</h2>
  {field_table(posts.loc[r['id_a']], posts.loc[r['id_b']])}
  <div class="cols">
    <div><h3>{la}</h3><p>{render(ta, ops, 'a')}</p></div>
    <div><h3>{lb}</h3><p>{render(tb, ops, 'b')}</p></div>
  </div>
  <div class="ctl">
    <label><input type="radio" name="s{k}" value="1"> 1 · cùng một tin (đăng lại)</label>
    <label><input type="radio" name="s{k}" value="0"> 0 · hai tin khác nhau</label>
    <input type="text" id="n{k}" placeholder="ghi chú ngắn: khác ở đâu (không ghi SĐT, tên)">
  </div>
</section>""")

ids = json.dumps(pairs[["id_a", "id_b"]].to_dict("records"))
page = f"""<!doctype html><html lang="vi"><head><meta charset="utf-8">
<title>{TITLE}</title>
<style>
body{{font:15px/1.55 -apple-system,system-ui,sans-serif;margin:0 auto;max-width:1400px;padding:16px;color:#1b1b1b;background:#fff}}
header{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:8px 0;z-index:1}}
.pair{{border:1px solid #ddd;border-radius:8px;padding:12px 16px;margin:16px 0}}
.pair.done{{border-color:#3b8a4a}}
h2{{font-size:15px;margin:0 0 8px}} h3{{font-size:13px;color:#666;margin:0 0 4px}}
.cols{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
.cols p{{margin:0;max-height:420px;overflow:auto;background:#fafafa;padding:8px;border-radius:6px}}
mark.del{{background:#f9d0c8}} mark.ins{{background:#c9ecd0}}
.ctl{{display:flex;gap:16px;align-items:center;margin-top:8px;flex-wrap:wrap}}
.ctl input[type=text]{{flex:1;min-width:240px;padding:4px 6px}}
button{{padding:6px 12px;font-size:14px}}
table.fields{{width:100%;border-collapse:collapse;margin:0 0 10px;font-size:14px;table-layout:fixed}}
table.fields th{{width:110px;text-align:left;color:#555;font-weight:600}}
table.fields td,table.fields th{{border-bottom:1px solid #eee;padding:3px 6px;vertical-align:top}}
table.fields tr:not(.diff) td{{color:#888}}
details{{margin:8px 0;font-size:14px}} details ol{{margin:4px 0}}
</style></head><body>
<header><b>#8 · {TITLE}</b> · đã chấm <span id="cnt">0</span>/{len(pairs)} ·
<button onclick="save()">Tải kết quả ({DL})</button>
<div style="font-size:13px;color:#555">Đỏ: chỉ có ở A · Xanh: chỉ có ở B · Dòng xám trong bảng: hai tin giống hệt ở trường đó. Không hiện nhãn để khỏi bị ảnh hưởng khi chấm.</div>
<details><summary><b>Tiêu chí 0/1</b> (bấm để mở)</summary><ol>
<li><b>Cùng công việc?</b> Đọc tiêu đề + nhiệm vụ chính (bỏ qua tên tỉnh, lương, số lượng). Công việc khác (lái xe ↔ phụ kho, tư vấn ↔ kế toán) → <b>0</b>.</li>
<li><b>Cùng bên tuyển?</b> Tên công ty, hoặc cửa hàng/thương hiệu nêu trong mô tả. Hai bên tuyển khác nhau → <b>0</b>. Tên công ty thường bị che thành <code>&lt;XXX&gt;</code>: hai bên cùng <code>&lt;XXX&gt;</code> <b>không</b> có nghĩa là cùng công ty, khi đó dựa vào mô tả (thương hiệu, sản phẩm, cửa hàng).</li>
<li><b>Che phần "nhãn dán"</b> (tỉnh, ngày, liên hệ, con số, thứ tự câu): phần còn lại có đọc như cùng một bài đăng không? Có → <b>1</b>. Có một khối nội dung riêng đáng kể (nhiệm vụ, yêu cầu, chế độ khác hẳn) → <b>0</b>.</li>
</ol>Chỉ cần một câu trả lời "không" là 0. Phân vân thì chọn theo bước 3 và ghi chú lý do.</details></header>
{''.join(cards)}
<script>
const ids = {ids};
function count(){{
  let n = 0;
  ids.forEach((_, k) => {{
    const on = document.querySelector(`input[name=s${{k}}]:checked`);
    document.getElementById("p"+k).classList.toggle("done", !!on); if (on) n++;
  }});
  document.getElementById("cnt").textContent = n;
}}
const KEY = "{KEY}";
function persist(){{
  const st = ids.map((_, k) => {{
    const on = document.querySelector(`input[name=s${{k}}]:checked`);
    return {{s: on ? on.value : "", n: document.getElementById("n"+k).value}};
  }});
  try {{ localStorage.setItem(KEY, JSON.stringify(st)); }} catch (e) {{}}
}}
try {{
  (JSON.parse(localStorage.getItem(KEY)) || []).forEach((v, k) => {{
    if (v.s) document.querySelector(`input[name=s${{k}}][value="${{v.s}}"]`).checked = true;
    document.getElementById("n"+k).value = v.n || "";
  }});
}} catch (e) {{}}
count();
document.addEventListener("change", () => {{ count(); persist(); }});
document.addEventListener("input", persist);
function save(){{
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  const rows = ["id_a,id_b,same_post,note"].concat(ids.map((p, k) => {{
    const on = document.querySelector(`input[name=s${{k}}]:checked`);
    return [p.id_a, p.id_b, on ? on.value : "", q(document.getElementById("n"+k).value)].join(",");
  }}));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\\n") + "\\n"], {{type: "text/csv"}}));
  a.download = "{DL}"; a.click();
}}
</script></body></html>"""
out = interim / OUT
out.write_text(page, encoding="utf-8")
print(f"Wrote {out}")
