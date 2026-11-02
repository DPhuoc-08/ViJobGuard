"""Fixed normalization for the real-image pilot; retain case and Vietnamese marks.

CER uses jiwer's minimum character edit alignment. Corpus CER must be calculated
as total edits / total reference characters, not the mean of per-image CER.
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


def character_errors(reference: str, prediction: str) -> dict:
    from jiwer import process_characters

    ref, hyp = normalize_for_cer(reference), normalize_for_cer(prediction)
    if not ref:
        raise ValueError("Pilot references must contain scored characters")
    result = process_characters(ref, hyp)
    edits = result.substitutions + result.deletions + result.insertions
    return dict(reference_chars=len(ref), substitutions=result.substitutions,
                deletions=result.deletions, insertions=result.insertions,
                edits=edits, cer=edits / len(ref))
