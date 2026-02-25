import re


def tokenize(text):
    if text is None:
        return set()
    return set(re.findall(r"[a-zA-Z0-9_]+", str(text).lower()))


def jaccard_similarity(a, b):
    tokens_a = tokenize(a)
    tokens_b = tokenize(b)
    union = tokens_a | tokens_b
    if not union:
        return 0.0
    return len(tokens_a & tokens_b) / len(union)
