import re


NO_READABLE_TEXT_ANSWER = "No readable text."
STANDALONE_LETTERS = {"a", "i", "v", "x", "l", "c", "d", "m"}


def filter_ocr_answer(answer):
    """Reject answers made entirely of isolated ASCII letter fragments."""
    if not isinstance(answer, str):
        return answer
    text = answer.strip()
    if re.fullmatch(r"[A-Za-z](?:\s+[A-Za-z])*", text) and all(
        token.casefold() not in STANDALONE_LETTERS
        for token in text.split()
    ):
        return NO_READABLE_TEXT_ANSWER
    return answer