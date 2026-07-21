from __future__ import annotations


def _normalize_terms(text: str) -> set[str]:
    return {t.strip().lower() for t in text.split(",") if t.strip()}


def validate_negative_extends_baseline(
    negative: str,
    baseline: str,
    *,
    min_extra_terms: int = 2,
    label: str = "negative_prompt",
) -> None:
    """Require baseline style bans plus frame/scene-specific drift terms."""
    neg = negative.strip()
    if not neg:
        raise RuntimeError(f"Missing {label}.")
    base = baseline.strip()
    if not base:
        return

    neg_lower = neg.lower()
    if base.lower() in neg_lower:
        base_terms = _normalize_terms(base)
        neg_terms = _normalize_terms(neg)
        extra = {t for t in neg_terms if t not in base_terms}
        if len(extra) >= min_extra_terms:
            return

    base_terms = _normalize_terms(base)
    if not base_terms:
        return
    matched = sum(1 for t in base_terms if t in neg_lower)
    if matched < min(2, len(base_terms)):
        raise RuntimeError(
            f"{label} must include style_negative_baseline bans plus "
            f"{min_extra_terms}+ frame-specific drift avoids."
        )

    neg_terms = _normalize_terms(neg)
    extra = {t for t in neg_terms if t not in base_terms}
    if len(extra) < min_extra_terms:
        raise RuntimeError(
            f"{label} must add at least {min_extra_terms} drift-specific avoid terms "
            "beyond the style baseline (e.g. wrong hair color, environment drift)."
        )
