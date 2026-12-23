"""TextPost: core / isGarbage / collapseRepeats, ported from the Java reference."""

from __future__ import annotations


def core(s: str) -> str:
    if not s:
        return ""
    return "".join(c for c in s if c.isalnum())


def is_garbage(text: str) -> bool:
    """Detect ASR hallucination loops, but do not discard ordinary echoes.

    * length >= 10 and distinct-character ratio < 0.25
    * length >= 8 and a 2..8 char prefix unit repeats >= 3 times covering >=60%
    """
    t = (text or "").strip()
    if not t:
        return True
    c = core(t)
    n = len(c)
    if n >= 10:
        distinct = len(set(c)) / n
        if distinct < 0.25:
            return True
    if n >= 8:
        limit = min(8, n)
        for unit_len in range(2, limit + 1):
            unit = c[:unit_len]
            count = 0
            i = 0
            while i + unit_len <= n and c[i : i + unit_len] == unit:
                count += 1
                i += unit_len
            if count >= 3 and count * unit_len >= 0.6 * n:
                return True
    return False


def collapse_repeats(s: str, max_unit: int = 40) -> str:
    """Collapse a sentence repeated N times into one copy; does not discard it."""
    c = core(s)
    n = len(c)
    if n < 6:
        return c
    limit = min(max_unit, n // 2)
    for unit_len in range(2, limit + 1):
        unit = c[:unit_len]
        count = 1
        while (count + 1) * unit_len <= n and c[
            count * unit_len : (count + 1) * unit_len
        ] == unit:
            count += 1
        if count >= 2 and count * unit_len >= 0.9 * n:
            return unit
    return c
