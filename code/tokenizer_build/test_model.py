import json
import pytest
from core import decode, encode, train
from model import dumps_model, loads_model


def test_save_load_preserves_every_rule_id_and_encoding(tmp_path):
    rules = train("cacao cacao cacao", 8)
    path = tmp_path / "model.json"
    path.write_text(dumps_model(rules), encoding="utf-8")
    restored = loads_model(path.read_text(encoding="utf-8"))
    assert restored == rules
    assert dumps_model(restored) == path.read_text()
    for text in ("cacao café", "🐙", "", "<eos>"):
        assert encode(text, restored) == encode(text, rules)
        assert decode(encode(text, restored), restored) == text


@pytest.mark.parametrize("field,value", [
    ("version", True), ("version", 2), ("algorithm", "other"),
    ("eos_id", 0), ("eos_id", -1.0), ("rules", {}), ("rules", [[False, 1]]),
    ("rules", [[-1, 1]]), ("rules", [[1.0, 1]]), ("rules", [[256, 1]]),
    ("rules", [[1, 2], [1, 2]]), ("rules", [[1]]), ("rules", [[1, 2, 3]]),
    ("rules", [[1, 2]] * 257), ("rules", [[1, None]]),
])
def test_corrupt_models_are_rejected(field, value):
    data = json.loads(dumps_model(()))
    data[field] = value
    with pytest.raises((TypeError, ValueError)):
        loads_model(json.dumps(data))


@pytest.mark.parametrize("document", ["{}", "[]", "null", "false", "{bad", "[" * 2000,
                                     '{"version": 1, "version": 1}', " " * 65537])
def test_bad_json_shapes_and_resource_limits(document):
    with pytest.raises(ValueError):
        loads_model(document)


def test_payload_growth_is_rejected_before_allocating_payloads():
    data = json.loads(dumps_model(()))
    data["rules"] = [[97, 97]] + [[i, i] for i in range(256, 270)]
    with pytest.raises(ValueError, match="payloads exceed"):
        loads_model(json.dumps(data))


def test_unknown_fields_and_nontext_do_not_coerce():
    data = json.loads(dumps_model(()))
    data["payloads"] = ["guess"]
    with pytest.raises(ValueError):
        loads_model(json.dumps(data))
    with pytest.raises(TypeError):
        loads_model(b"{}")


def test_bounds_accept_empty_and_max_rule_count_without_duplicate_pairs():
    rules = tuple((value, value) for value in range(256))
    assert loads_model(dumps_model(rules)) == rules


def test_save_does_not_silently_normalize_invalid_core_pair_types():
    with pytest.raises(ValueError, match="immutable tuple pairs"):
        dumps_model(([97, 98],))


def test_distinct_ids_may_have_equal_payloads_without_pair_ambiguity():
    rules = ((97, 98), (98, 99), (256, 99), (97, 257))
    assert loads_model(dumps_model(rules)) == rules
    assert decode([258], rules) == decode([259], rules) == "abc"
    assert encode("abc", rules) == [258]
