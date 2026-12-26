"""Lossless line references, retaining whitespace, fences and line terminators exactly."""


def spans(response):
    return {f"@q{i:04d}": line for i, line in enumerate(response.splitlines(keepends=True), 1)}
