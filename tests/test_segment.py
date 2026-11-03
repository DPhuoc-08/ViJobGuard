from src.prep import segment

TEXT = "công ty an phát tuyển nhân viên tại hà nội. liên hệ ngay."


class FakeModel:
    """Thay VnCoreNLP trong test: không cần Java, nhớ lại các văn bản đã nhận."""

    def __init__(self):
        self.calls = []

    def annotate_text(self, text):
        self.calls.append(text)
        return {0: [{"wordForm": w, "posTag": "N", "nerLabel": "O"} for w in text.split()]}


def use_fake(monkeypatch, tmp_path):
    """Cache ghi vào thư mục tạm, get_model() trả về FakeModel."""
    fake = FakeModel()
    monkeypatch.setattr(segment, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(segment, "get_model", lambda: fake)
    return fake


def test_cache_path_depends_only_on_content(monkeypatch, tmp_path):
    monkeypatch.setattr(segment, "CACHE_DIR", tmp_path)
    p = segment.cache_path(TEXT)
    assert p == segment.cache_path(TEXT)
    assert p != segment.cache_path(TEXT.upper())
    assert p.parent.parent == tmp_path and p.parent.name == p.stem[:2]


def test_second_call_reads_from_cache(monkeypatch, tmp_path):
    fake = use_fake(monkeypatch, tmp_path)
    first = segment.annotate(TEXT)
    second = segment.annotate(TEXT)
    assert len(fake.calls) == 1
    assert first == second
    assert segment.cache_path(TEXT).exists()
    assert not list(tmp_path.rglob("*.tmp"))


def test_underscore_removed_before_vncorenlp(monkeypatch, tmp_path):
    fake = use_fake(monkeypatch, tmp_path)
    segment.annotate("quyền lợi:\n__đầy đủ chế độ")
    assert "_" not in fake.calls[0]


BUILT = "tiêu đề: a | b </s> mô tả: c\n</s> công ty: d"


def test_protect_sep_hides_sep_and_content_pipes():
    assert segment.protect_sep(BUILT) == "tiêu đề: a / b | mô tả: c | công ty: d"


def test_segmented_fields_keeps_every_sep(monkeypatch, tmp_path):
    fake = use_fake(monkeypatch, tmp_path)
    out = segment.segmented_fields(BUILT)
    assert "</s>" not in fake.calls[0]
    assert out.count("</s>") == 2 and "|" not in out


def test_segmented_fields_cleans_pipe_glued_to_word(monkeypatch):
    monkeypatch.setattr(segment, "segmented", lambda text: "q. bình tân_| ngành_nghề : bảo_vệ")
    assert segment.segmented_fields("x </s> y") == "q. bình tân </s> ngành_nghề : bảo_vệ"
