from utils import safe_json_parse

if __name__ == "__main__":
    valid_json = '{"action": 0, "thought": "move north"}'
    invalid_json = '{"action": 0, thought: move north}'

    parsed_valid = safe_json_parse(valid_json)
    parsed_invalid = safe_json_parse(invalid_json)

    print("Valid JSON parse result:", parsed_valid)
    print("Invalid JSON parse result:", parsed_invalid)
