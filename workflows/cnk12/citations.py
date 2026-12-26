"""Verbatim span references adapted from the v4 quote-retry worker."""

import re

NOTE = """Evidence transport for this retry only: evidence_spans is a verbatim index of the same response_text. Select supporting spans by their tags (e.g. "@q001") in evidence_quotes and the quote of a critical error. The client replaces tags with the exact corresponding original substrings before validation. Use only exact tags from the index, with no commentary inside each tag. Keep absence or none evidence empty when required. Score independently using the complete response and the original anchors and rules. Do not revise or complete the response."""


def spans(response):
    bits = re.split(r"\n+|(?<=[.!?。！？])(?=\s)", response)
    return {f"@q{i:03d}": bit for i, bit in enumerate((b.strip() for b in bits if b.strip()), 1)}


def resolve(value, index):
    used = {}

    def literal(q):
        if q in index:
            used[q] = index[q]
            return index[q]
        return q  # existing strict validation will check literal quotes including unknown tags

    for item in value["scores"]:
        if isinstance(item["evidence_quotes"], list):
            item["evidence_quotes"] = [literal(q) for q in item["evidence_quotes"]]
    for item in value["critical_errors"]:
        item["quote"] = literal(item["quote"])
    return used
