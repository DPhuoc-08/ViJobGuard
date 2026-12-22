"""N2 (#228): tin người dùng dán vào giống bao nhiêu tin của tập train.

Chỉ trả SỐ ĐẾM và độ giống cao nhất; không trả văn bản, mã tin hay nhãn của tin ViReCAX
(docs/data_card.md). Kết quả không phải căn cứ để suy ra nhãn.

Cách làm: MinHash trên tập cụm 3 từ liền nhau của văn bản P0, ước lượng độ giống Jaccard.
- Mỗi tin train chỉ còn 256 số, mỗi số giữ 8 bit thấp của giá trị băm nhỏ nhất. Không lưu từ
  vựng, văn bản, mã tin, nhãn; các hàng được sắp lại theo giá trị nên mất cả thứ tự tin.
- Tin train vào chỉ mục ở dạng "post" (tiêu đề + mô tả). Tên trường của dạng "page" ("Mô tả:",
  "Kinh nghiệm:"...) lặp ở mọi tin và làm hai tin khác nhau trông giống nhau.
- Văn bản người dùng đi qua preprocess_free_text(), không qua build_text().

Lý do chọn ngưỡng, số đo và giới hạn: docs/similar_posts.md.

    python -m src.features.similar build --out PATH.npz    # dựng chỉ mục từ train
    python -m src.features.similar eval                    # chọn ngưỡng, chỉ dùng train
    python -m src.features.similar bench --index PATH.npz  # RAM và độ trễ
    python -m src.features.similar count --index PATH.npz --texts DIR   # đếm số khớp của các file .txt
"""
import argparse
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from src.data.clean import preprocess_free_text

FORMAT_VERSION = 1
SHINGLE = 3            # số từ liền nhau trong một cụm
N_HASHES = 256
SEED = 228
PRIME = 2**31 - 1
THRESHOLD = 0.35       # chọn trên train bằng lệnh `eval`
MIN_SHINGLES = 20      # văn bản ngắn hơn thì không so: vài cụm trùng đã đẩy Jaccard lên cao
CHUNK = 1024           # số cụm băm mỗi lượt, để tin dài không tốn nhiều RAM

_VECTORIZER = HashingVectorizer(analyzer="word", token_pattern=r"\w+", ngram_range=(SHINGLE, SHINGLE),
                                n_features=PRIME, binary=True, norm=None, alternate_sign=False)


class Similar(NamedTuple):
    count: int              # số tin train có độ giống >= ngưỡng
    max_similarity: float   # độ giống cao nhất với một tin train, 0..1, làm tròn 2 chữ số


class SimilarIndex(NamedTuple):
    signatures: np.ndarray  # uint8, (số tin, số hàm băm)
    a: np.ndarray           # hệ số các hàm băm; lưu trong file để không phụ thuộc phiên bản numpy
    b: np.ndarray


def _shingles(clean: str) -> np.ndarray:
    """Tập mã băm (không trùng) của các cụm 3 từ."""
    return _VECTORIZER.transform([clean]).indices.astype(np.uint64)


def _signature(shingles: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    low = np.full(len(a), PRIME, dtype=np.uint64)
    for s in range(0, len(shingles), CHUNK):
        h = (shingles[s:s + CHUNK, None] * a + b) % PRIME      # < 2^62 + 2^31, không tràn uint64
        low = np.minimum(low, h.min(axis=0))
    return (low & 0xFF).astype(np.uint8)


def _similarities(signatures: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """Ước lượng Jaccard; trừ phần 8 bit trùng ngẫu nhiên (1/256)."""
    raw = np.count_nonzero(signatures == sig, axis=1) / signatures.shape[1]
    return np.clip((raw - 1 / 256) / (1 - 1 / 256), 0, 1)


def _hash_params() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    return (rng.integers(1, PRIME, N_HASHES, dtype=np.uint64), rng.integers(0, PRIME, N_HASHES, dtype=np.uint64))


def _sign_all(texts: Iterable[str], a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Chữ ký và số cụm của từng văn bản, giữ thứ tự (lệnh `eval` cần thứ tự để loại chính tin đó)."""
    sets = [_shingles(preprocess_free_text(t)) for t in texts]
    sigs = np.array([_signature(s, a, b) for s in sets], dtype=np.uint8).reshape(-1, len(a))
    return sigs, np.array([len(s) for s in sets], dtype=int)


def build_index(texts: Iterable[str]) -> SimilarIndex:
    """Chỉ mục từ các văn bản dạng "post". Bỏ văn bản quá ngắn, sắp lại hàng để mất thứ tự gốc."""
    a, b = _hash_params()
    sigs, sizes = _sign_all(texts, a, b)
    sigs = sigs[sizes >= MIN_SHINGLES]
    return SimilarIndex(sigs[np.lexsort(sigs.T[::-1])], a, b)


def query(index: SimilarIndex, text: str, threshold: float = THRESHOLD) -> Similar | None:
    """Số tin train giống văn bản tự do `text`. None: văn bản quá ngắn để so (khác với 0 tin giống)."""
    shingles = _shingles(preprocess_free_text(text))
    if len(shingles) < MIN_SHINGLES:
        return None
    sims = _similarities(index.signatures, _signature(shingles, index.a, index.b))
    return Similar(int((sims >= threshold).sum()), round(float(sims.max(initial=0)), 2))


def save_index(index: SimilarIndex, path: Path) -> None:
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("index path must end with .npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, version=FORMAT_VERSION, shingle=SHINGLE, **index._asdict())


def load_index(path: Path) -> SimilarIndex:
    with np.load(path, allow_pickle=False) as f:
        if int(f["version"]) != FORMAT_VERSION or int(f["shingle"]) != SHINGLE:
            raise ValueError("similar-post index was built with other settings; rebuild it")
        index = SimilarIndex(f["signatures"], f["a"], f["b"])
    if index.signatures.dtype != np.uint8 or index.signatures.shape[1:] != index.a.shape or index.a.shape != index.b.shape:
        raise ValueError("similar-post index is malformed; rebuild it")
    return index


# ---- Lệnh chạy ngoài app (build và eval cần data/) ----

def _train():
    from src.data.split import load_data
    return load_data("train")


def _variants(df) -> dict[str, list[str]]:
    """Các kiểu văn bản người dùng có thể dán, dựng từ tin train."""
    import re

    from src.data.clean import format_texts

    page, post = (format_texts(df, f).tolist() for f in ("page", "post"))
    rng = np.random.default_rng(SEED)

    def unmask(t: str) -> str:        # dữ liệu đã che tên và số; tin thật ngoài đời thì không
        t = re.sub(r"<x+>", lambda _: f"tên{rng.integers(1000)}", t)
        return re.sub(r"\d+x{3,}\d*", lambda _: f"09{rng.integers(10**8):08d}", t)

    def drop_words(t: str) -> str:    # sửa chữ, OCR sai
        words = t.split()
        return " ".join(w for w, keep in zip(words, rng.random(len(words)) >= 0.1) if keep)

    def first_half(t: str) -> str:
        words = t.split()
        return " ".join(words[:len(words) // 2])

    return {"post": post, "page": page, "page, masks filled": [unmask(t) for t in page],
            "page, 10% words dropped": [drop_words(t) for t in page], "post, first half": [first_half(t) for t in post]}


def evaluate(df, thresholds=(0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6)) -> None:
    """Mỗi tin train làm truy vấn, loại chính nó. Tin "đăng lại" = có tin train khác cùng cluster_id."""
    import pandas as pd

    a, b = _hash_params()
    cluster = df["cluster_id"].to_numpy()
    texts = _variants(df)
    index, sizes = _sign_all(texts["post"], a, b)
    indexed = sizes >= MIN_SHINGLES
    print(f"train posts: {len(df)}, indexed: {indexed.sum()}, too short: {(~indexed).sum()}")
    rows, counts = [], {}
    for name, variant in texts.items():
        sigs, q_sizes = _sign_all(variant, a, b)
        asked = np.flatnonzero(q_sizes >= MIN_SHINGLES)
        hit = np.zeros((len(asked), len(thresholds), 2), dtype=int)     # [..., 0] khác cụm, [..., 1] cùng cụm
        repost = np.zeros(len(asked), dtype=bool)
        for k, i in enumerate(asked):
            sims = _similarities(index, sigs[i])
            others = indexed.copy()
            others[i] = False
            same = cluster == cluster[i]
            repost[k] = (same & others).any()
            for t, th in enumerate(thresholds):
                near = (sims >= th) & others
                hit[k, t] = (near & ~same).sum(), (near & same).sum()
        for t, th in enumerate(thresholds):
            other, own = hit[:, t, 0], hit[:, t, 1]
            shown = (other + own) > 0
            rows.append({"query": name, "threshold": th, "asked": len(asked), "reposts": repost.sum(),
                         "found": (own[repost] > 0).mean(), "false_alarm": (other[~repost] > 0).mean(),
                         "shown": shown.mean(), "shown_correct": (own[shown] > 0).mean(),
                         "count_same_cluster": own.sum() / max(1, (own + other).sum())})
        counts[name] = (asked, hit[:, thresholds.index(THRESHOLD)].sum(axis=1))
    print("\nfound: reposts with >=1 same-cluster hit; false_alarm: non-reposts with any hit; "
          "shown_correct: queries with any hit that have >=1 same-cluster hit")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    for name in ("post", "page"):
        asked, count = counts[name]
        bins = pd.cut(count, [-1, 0, 2, 9, np.inf], labels=["0", "1-2", "3-9", "10+"])
        labels = df["label"].to_numpy()[asked]
        print(f"\nLabel share by number of similar train posts (query={name}, threshold {THRESHOLD}, descriptive only)")
        print(pd.crosstab(bins, labels, normalize="index").round(3).assign(n=pd.Series(bins).value_counts()).to_string())


def bench(path: Path, n: int = 200) -> None:
    """Độ trễ, rồi RAM do Python/numpy cấp phát (tracemalloc, ổn định hơn RSS); văn bản tự soạn."""
    import platform
    import time
    import tracemalloc

    texts = {words: " ".join(f"từ{i}" for i in range(words)) for words in (100, 1000, 10000)}
    t0 = time.perf_counter()
    index = load_index(path)
    load_ms = (time.perf_counter() - t0) * 1e3
    print(f"machine: {platform.platform()} {platform.machine()}, numpy {np.__version__}")
    print(f"posts: {len(index.signatures)}, file: {Path(path).stat().st_size / 2**20:.2f} MB, load: {load_ms:.1f} ms")
    for words, text in texts.items():
        query(index, text)
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            query(index, text)
            times.append((time.perf_counter() - t0) * 1e3)
        print(f"query {words:>5} words ({len(text)} chars): p50 {np.percentile(times, 50):.1f} ms, "
              f"p95 {np.percentile(times, 95):.1f} ms, n={n}")
    del index
    tracemalloc.start()
    index = load_index(path)
    held = tracemalloc.get_traced_memory()[0] / 2**20
    print(f"memory held by the index: {held:.2f} MB")
    for words, text in texts.items():
        tracemalloc.reset_peak()
        query(index, text)
        print(f"extra peak memory, query {words:>5} words: {tracemalloc.get_traced_memory()[1] / 2**20 - held:.2f} MB")
    tracemalloc.stop()


def count(path: Path, texts_dir: Path) -> None:
    """Bao nhiêu văn bản trong thư mục khớp với tin train; chỉ in số tổng."""
    index, files = load_index(path), sorted(Path(texts_dir).glob("*.txt"))
    if not files:
        raise ValueError(f"no .txt files in {texts_dir}")
    found = [r for r in (query(index, f.read_text(encoding="utf-8")) for f in files) if r]
    top = max((r.max_similarity for r in found), default=0)
    print(f"texts: {len(files)}, too short: {len(files) - len(found)}, "
          f"with similar train posts: {sum(r.count > 0 for r in found)}, highest similarity: {top}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Count similar train posts (issue #228)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="build the index from train").add_argument("--out", type=Path, required=True)
    sub.add_parser("eval", help="threshold evidence, train only")
    sub.add_parser("bench", help="RAM and latency").add_argument("--index", type=Path, required=True)
    c = sub.add_parser("count", help="how many texts in a folder have similar train posts")
    c.add_argument("--index", type=Path, required=True)
    c.add_argument("--texts", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        from src.data.clean import format_texts
        index = build_index(format_texts(_train(), "post"))
        save_index(index, args.out)
        print(f"Wrote {len(index.signatures)} signatures to {args.out}")
    elif args.cmd == "eval":
        evaluate(_train())
    elif args.cmd == "count":
        count(args.index, args.texts)
    else:
        bench(args.index)


if __name__ == "__main__":
    main()
