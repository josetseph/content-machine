from content_machine.timing import (
    beat_image_basename,
    estimate_speech_duration,
    format_time_range,
    format_timestamp,
    image_basename,
    keyframe_image_basename,
    resolve_image_png,
    scene_image_basename,
    scene_image_filename,
    slugify,
)


def test_format_timestamp():
    assert format_timestamp(0) == "0m00s"
    assert format_timestamp(7.5) == "0m07s"
    assert format_timestamp(110) == "1m50s"


def test_format_time_range():
    assert format_time_range(0, 7.2) == "0m00s-0m07s"


def test_image_basename():
    name = image_basename(0, 7, "Mybrow field")
    assert name.startswith("0m00s-0m07s_")
    assert "mybrow" in name


def test_beat_image_basename_stable():
    assert beat_image_basename(1) == "beat_001"
    assert beat_image_basename(35) == "beat_035"


def test_keyframe_image_basename_stable():
    assert keyframe_image_basename(1, "_a") == "scene_01_a"
    assert keyframe_image_basename(12, "b") == "scene_12_b"


def test_scene_image_filename():
    assert scene_image_basename(0) == "scene_000"
    assert scene_image_filename(14) == "scene_014.png"


def test_resolve_image_png(tmp_path):
    img = tmp_path / "scene_000.png"
    img.write_bytes(b"x")
    assert resolve_image_png(tmp_path, "scene_000") == img
    assert resolve_image_png(tmp_path, "scene_000.png") == img

    assert 10 < estimate_speech_duration(30) < 20
