from collections import Counter

import pytest

from data_generation.world_generator import build_world, validate_world


@pytest.fixture(scope="module")
def world():
    return build_world(42)


def test_deterministic():
    assert build_world(42) == build_world(42)
    assert build_world(42) != build_world(43)


def test_integrity(world):
    validate_world(world)


def test_target_sizes(world):
    c = Counter(n["label"] for n in world["nodes"])
    assert c["Employee"] == 100 and c["Department"] == 10 and c["Team"] == 20
    assert c["Project"] == 30 and c["Technology"] == 50 and c["Policy"] >= 30


def test_tenant_and_access_everywhere(world):
    for x in world["nodes"] + world["edges"]:
        assert x["tenant_id"] == "acme"
        assert x["access_level"] in {"public", "internal", "confidential"}


def test_edge_access_is_max_of_endpoints(world):
    rank = {"public": 0, "internal": 1, "confidential": 2}
    nodes = {(n["label"], n["id"]): n for n in world["nodes"]}
    for e in world["edges"]:
        a, b = nodes[(e["src_label"], e["src"])], nodes[(e["dst_label"], e["dst"])]
        assert rank[e["access_level"]] == max(rank[a["access_level"]], rank[b["access_level"]])


def test_temporal_history_exists(world):
    ended = [e for e in world["edges"] if e.get("valid_to")]
    assert {e["type"] for e in ended} >= {"WORKS_ON", "OWNS", "MEMBER_OF"}


def test_motivating_example_present(world):
    teams = {n["id"]: n["name"] for n in world["nodes"] if n["label"] == "Team"}
    dev = [e for e in world["edges"] if e["type"] == "DEVELOPED_BY" and e["src_label"] == "Technology"]
    techs = {n["id"]: n["name"] for n in world["nodes"] if n["label"] == "Technology"}
    assert any(techs[e["src"]] == "Payment Gateway" and teams[e["dst"]] == "Hyderabad Engineering" for e in dev)
