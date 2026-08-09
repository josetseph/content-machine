from content_machine.timing import (
    estimate_speech_duration,
    format_time_range,
    format_timestamp,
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


def test_scene_image_filename():
    assert scene_image_basename(0) == "scene_000"
    assert scene_image_filename(14) == "scene_014.png"


def test_slugify_ascii_and_accents():
    assert slugify("Mybrow Field") == "mybrow_field"
    assert slugify("José") == "jose"


def test_slugify_non_latin_names_stay_distinct():
    a = slugify("山田")
    b = slugify("Пётр")
    assert a != b
    assert a != "scene" and b != "scene"


def test_resolve_image_png(tmp_path):
    img = tmp_path / "scene_000.png"
    img.write_bytes(b"x")
    assert resolve_image_png(tmp_path, "scene_000") == img
    assert resolve_image_png(tmp_path, "scene_000.png") == img

    assert 10 < estimate_speech_duration(30) < 20
