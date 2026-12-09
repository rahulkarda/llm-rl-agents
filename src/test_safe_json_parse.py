from utils import safe_json_parse


def test_safe_json_parse_valid():
    parsed = safe_json_parse('{"action": 1, "reason": "move north"}')
    assert parsed == {"action": 1, "reason": "move north"}


def test_safe_json_parse_invalid():
    assert safe_json_parse("invalid json string") is None
    assert safe_json_parse("{action: 1}") is None


def test_safe_json_parse_non_string():
    assert safe_json_parse(None) is None
    assert safe_json_parse(123) is None
    assert safe_json_parse([]) is None


if __name__ == "__main__":
    test_safe_json_parse_valid()
    test_safe_json_parse_invalid()
    test_safe_json_parse_non_string()
    print("All safe_json_parse tests passed.")
