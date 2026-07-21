import pytest

from content_machine.negative_validation import validate_negative_extends_baseline


def test_validate_negative_requires_baseline_plus_extra_terms():
    baseline = "lowres, bad anatomy, photorealistic, watermark"
    with pytest.raises(RuntimeError, match="at least 2 drift-specific"):
        validate_negative_extends_baseline(
            "lowres, bad anatomy, photorealistic, watermark",
            baseline,
            min_extra_terms=2,
        )
    validate_negative_extends_baseline(
        "lowres, bad anatomy, photorealistic, watermark, no red hair drift, no outfit change",
        baseline,
        min_extra_terms=2,
    )
