from vision_eye.prompts import extract_json_object


def test_extract_json_object_from_fenced_answer():
    text = '```json\n{"entries":[{"name":"英","text":"英 来了"}],"latest":"英 来了"}\n```'
    assert extract_json_object(text) == {
        "entries": [{"name": "英", "text": "英 来了"}],
        "latest": "英 来了",
    }


def test_extract_json_object_returns_none_for_non_json():
    assert extract_json_object("没有识别到观众") is None
