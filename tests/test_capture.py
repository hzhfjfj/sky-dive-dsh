from PIL import Image

from vision_eye.capture import apply_crop, parse_crop


def test_parse_crop_panel_and_none():
    assert parse_crop("panel") == (0.75, 0.37, 0.995, 0.97)
    assert parse_crop("none") is None
    assert parse_crop("0.1,0.2,0.5,0.6") == (0.1, 0.2, 0.5, 0.6)


def test_apply_crop_supports_relative_and_absolute_coordinates():
    image = Image.new("RGB", (100, 100), "white")
    relative = apply_crop(image, parse_crop("0.25,0.25,0.75,0.75"))
    assert relative.size == (50, 50)
    absolute = apply_crop(image, (10, 20, 60, 70))
    assert absolute.size == (50, 50)
