"""Tách từ, gán từ loại và nhận diện tên riêng bằng VnCoreNLP, có cache.

PhoBERT học trên văn bản đã tách từ ("học_sinh"), nên đầu vào phải qua bước này.
Chạy VnCoreNLP một lần với cả wseg, pos, ner (Tuần 7 cần POS/NER) và lưu kết quả
theo md5 của văn bản vào data/segmented/, để các lần chạy sau không phải tách lại.

Không đưa "</s>" vào VnCoreNLP: nó bị tách hỏng thành "< / s >". Văn bản dựng bằng
sep=" </s> " (theo docs/data_card.md) đi qua segmented_fields(): che "</s>" bằng " | "
trước khi tách, rồi trả về sau.

Cần Java (JAVA_HOME) và mô hình trong vncorenlp/ (VnCoreNLP-1.2.jar + models/).
"""
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # segment.py → prep → src → ViJobGuard
CACHE_DIR = ROOT / "data" / "segmented"
MODEL_DIR = ROOT / "vncorenlp"
ANNOTATORS = ["wseg", "pos", "ner"]
SEP = " </s> "   # dấu phân cách trường cho PhoBERT (docs/data_card.md)

_model = None   # VnCoreNLP chỉ khởi động được 1 lần mỗi tiến trình, nên giữ lại để dùng chung


def get_model():
    """Khởi động VnCoreNLP ở lần gọi đầu tiên; các lần sau trả lại đúng đối tượng đó."""
    global _model
    if _model is None:
        import py_vncorenlp
        cwd = os.getcwd()   # py_vncorenlp tự đổi thư mục làm việc sang MODEL_DIR
        _model = py_vncorenlp.VnCoreNLP(annotators=ANNOTATORS, save_dir=str(MODEL_DIR))
        os.chdir(cwd)
    return _model


def cache_path(text: str) -> Path:
    """Đường dẫn file cache của một văn bản: data/segmented/<2 ký tự đầu>/<md5>.json."""
    h = hashlib.md5(text.encode("utf-8")).hexdigest()
    return CACHE_DIR / h[:2] / f"{h}.json"


def annotate(text: str) -> list[list[dict]]:
    """Kết quả VnCoreNLP của một văn bản: list các câu, mỗi câu là list các từ
    {"w": từ, "pos": từ loại, "ner": nhãn tên riêng}. Có cache thì đọc, chưa có thì tính rồi lưu."""
    path = cache_path(text)
    if path.exists():                                   # 1. đã tách lần trước → đọc lại
        return json.loads(path.read_text(encoding="utf-8"))

    out = get_model().annotate_text(text.replace("_", " "))   # "_" có sẵn trùng dấu nối âm tiết, làm VnCoreNLP lỗi
    sents = [[{"w": t["wordForm"], "pos": t["posTag"], "ner": t["nerLabel"]} for t in out[i]]
             for i in sorted(out)]                      # 3. chỉ giữ 3 trường cần, theo đúng thứ tự câu

    path.parent.mkdir(parents=True, exist_ok=True)      # 4. tạo thư mục con (vd. cb/) nếu chưa có
    tmp = path.with_suffix(".tmp")                      # 5. ghi ra file tạm trước...
    tmp.write_text(json.dumps(sents, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)                                   #    ...rồi mới đổi tên thành file thật
    return sents


def segmented(text: str) -> str:
    """Văn bản đã tách từ, các từ cách nhau một dấu cách (đầu vào cho PhoBERT)."""
    return " ".join(t["w"] for sent in annotate(text) for t in sent)


def protect_sep(text: str) -> str:
    """Che SEP trước khi đưa vào VnCoreNLP: "|" có sẵn trong nội dung đổi thành "/",
    rồi mỗi "</s>" (cùng khoảng trắng hai bên) đổi thành " | "."""
    return re.sub(r"\s*</s>\s*", " | ", text.replace("|", "/"))


def segmented_fields(text: str) -> str:
    """Như segmented(), cho văn bản dựng bằng sep=SEP: tách từ trên bản đã che rồi trả SEP về.
    Sau khi che, mọi "|" đều là dấu phân cách; VnCoreNLP đôi khi dính nó vào từ bên cạnh
    ("tân_|"), nên cắt theo "|" và bỏ "_" thừa ở hai đầu mỗi trường."""
    parts = segmented(protect_sep(text)).split("|")
    return SEP.join(p.strip(" _") for p in parts)


if __name__ == "__main__":
    import time

    import pandas as pd

    from src.data.clean import normalize_p0
    from src.data.split import VERSION, load_data
    from src.data.text import DEFAULT_ORDER, build_texts

    df = pd.concat([load_data(s) for s in ("train", "val", "test")])   # tự kiểm checksum của bản hiện hành
    built = build_texts(df, sep=SEP).map(normalize_p0)                 # dựng văn bản theo docs/data_card.md
    texts = built.map(protect_sep)

    todo = [t for t in dict.fromkeys(texts) if not cache_path(t).exists()]
    print(f"{VERSION}: {len(texts)} posts, {texts.nunique()} unique texts, {len(todo)} not cached", flush=True)

    failed = []
    start = time.time()
    for i, t in enumerate(todo, 1):
        try:
            annotate(t)
        except Exception as e:   # ghi lại rồi chạy tiếp, không để một tin làm dừng cả lượt
            failed.append((i, repr(e)[:100]))
        if i % 500 == 0 or i == len(todo):
            elapsed = time.time() - start
            rate = i / elapsed
            print(f"  {i}/{len(todo)} | {rate:.1f} posts/s | elapsed {elapsed / 60:.1f} min"
                  f" | about {(len(todo) - i) / rate / 60:.1f} min left", flush=True)

    print(f"\nDone in {(time.time() - start) / 60:.1f} min, {len(failed)} failed")
    for i, err in failed:
        print(f"  post {i}: {err}")

    out = built.map(segmented_fields)
    n_sep = len(DEFAULT_ORDER) - 1   # 19 trường thì có 18 dấu phân cách
    n_ok = (out.str.count("</s>") == n_sep).sum()
    print(f"{n_ok}/{len(out)} posts keep all {n_sep} separators after segmentation")
