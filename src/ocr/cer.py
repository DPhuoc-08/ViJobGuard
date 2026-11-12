"""Character error rate for OCR output (issue #44).

Both sides are normalized the same way before scoring: Unicode NFC, emoji and other
decorative symbols removed, leading bullets removed, dash variants mapped to "-",
whitespace and line breaks collapsed. Case, digits and Vietnamese marks are kept.
CER uses jiwer's minimum character edit alignment. character_errors() also scores
both sides after removing diacritics, to separate lost or wrong marks from other
errors. For a group of images, corpus CER is total edits / total reference
characters; the mean of per-image CER is a different number.
"""

import re
import unicodedata


def normalize_for_cer(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = "".join(
        c for c in text
        if unicodedata.category(c) != "So" and c not in "\ufe0f\ufe0e\u200d\u20e3"
    )
    lines = [re.sub(r"^\s*(?:(?:=>|[•·*]|[-–—](?=\s))\s*)+", "", line)
             for line in text.splitlines()]
    # Font renders dash variants ambiguously; apply the same mapping on BOTH sides.
    text = "\n".join(lines).translate(str.maketrans({"–": "-", "—": "-", "−": "-"}))
    return " ".join(text.split())


def strip_diacritics(text: str) -> str:
    """Remove tone and vowel marks, keep case: 'Tuyển dụng Đà Nẵng' -> 'Tuyen dung Da Nang'."""
    bare = "".join(c for c in unicodedata.normalize("NFD", text)
                   if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", bare).translate(str.maketrans("đĐ", "dD"))


def character_errors(reference: str, prediction: str) -> dict:
    """Edit counts plus the part of them explained by diacritics.

    edits_no_diacritics scores both sides after strip_diacritics, so
    edits - edits_no_diacritics are errors that disappear once marks are ignored.
    diacritic_lost / diacritic_changed count accented reference letters read as the
    same base letter with no mark at all / with a different set of marks.
    """
    from jiwer import process_characters

    ref, hyp = normalize_for_cer(reference), normalize_for_cer(prediction)
    if not ref:
        raise ValueError("The reference text has no scored characters")
    result = process_characters(ref, hyp)
    edits = result.substitutions + result.deletions + result.insertions
    bare_ref = strip_diacritics(ref)
    bare = process_characters(bare_ref, strip_diacritics(hyp))
    bare_edits = bare.substitutions + bare.deletions + bare.insertions
    lost = changed = 0
    for chunk in result.alignments[0]:
        if chunk.type != "substitute":
            continue
        pairs = zip(ref[chunk.ref_start_idx:chunk.ref_end_idx],
                    hyp[chunk.hyp_start_idx:chunk.hyp_end_idx])
        for r, h in pairs:
            if strip_diacritics(r) == strip_diacritics(h) and r != strip_diacritics(r):
                lost += h == strip_diacritics(h)
                changed += h != strip_diacritics(h)
    return dict(reference_chars=len(ref), substitutions=result.substitutions,
                deletions=result.deletions, insertions=result.insertions,
                edits=edits, cer=edits / len(ref),
                edits_no_diacritics=bare_edits, cer_no_diacritics=bare_edits / len(bare_ref),
                accented_reference_chars=sum(c != strip_diacritics(c) for c in ref),
                diacritic_lost=lost, diacritic_changed=changed)
