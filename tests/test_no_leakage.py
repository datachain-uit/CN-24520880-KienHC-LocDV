"""Unit tests preventing Gold/Silver label leakage and split contamination (Review V2)."""

from collections import deque

import pandas as pd
import pytest


def transitive_reachable(edges: set[tuple[str, str, str]], relation: str, start: str) -> set[str]:
    adj: dict[str, set[str]] = {}
    for h, r, t in edges:
        if r == relation:
            adj.setdefault(h, set()).add(t)
    visited: set[str] = set()
    q = deque(adj.get(start, ()))
    while q:
        node = q.popleft()
        if node in visited:
            continue
        visited.add(node)
        q.extend(adj.get(node, ()))
    return visited


def assert_no_leakage(
    train_edges: set[tuple[str, str, str]],
    test_edges: set[tuple[str, str, str]],
    inverse: dict[str, str] | None = None,
    transitive_relations: set[str] | None = None,
) -> None:
    """Assert test triples do not leak into train directly, via inverse, or transitively."""
    inverse = inverse or {}
    transitive_relations = transitive_relations or set()
    leaked: set[tuple[str, str, str]] = set()
    for h, r, t in test_edges:
        if (h, r, t) in train_edges:
            leaked.add((h, r, t))
        elif r in inverse and (t, inverse[r], h) in train_edges:
            leaked.add((h, r, t))
        elif r in transitive_relations and t in transitive_reachable(train_edges, r, h):
            leaked.add((h, r, t))
    assert not leaked, f"{len(leaked)} test edge(s) leaked into train: {sorted(leaked)[:3]}"


def assert_group_split(df: pd.DataFrame, group_col: str = "cluster_id", split_col: str = "split") -> None:
    """Each duplicate cluster (after MinHash/LSH) must belong to exactly one split."""
    n_split = df.groupby(group_col)[split_col].nunique()
    bad = n_split[n_split > 1].index.tolist()
    assert not bad, f"{len(bad)} cluster(s) span multiple splits: {bad[:5]}"


def test_detects_direct_leak() -> None:
    train = {("course_1", "MAPS_TO_SKILL", "skill_1")}
    test = {("course_1", "MAPS_TO_SKILL", "skill_1")}
    with pytest.raises(AssertionError, match="leaked"):
        assert_no_leakage(train, test)


def test_detects_inverse_leak() -> None:
    train = {("skill_1", "MAPS_TO_SKILL_INV", "concept_1")}
    test = {("concept_1", "MAPS_TO_SKILL", "skill_1")}
    with pytest.raises(AssertionError, match="leaked"):
        assert_no_leakage(train, test, inverse={"MAPS_TO_SKILL": "MAPS_TO_SKILL_INV"})


def test_detects_transitive_prereq_leak() -> None:
    train = {
        ("uit::IT001", "PREREQUISITE_OF", "uit::IT002"),
        ("uit::IT002", "PREREQUISITE_OF", "uit::IT003"),
    }
    test = {("uit::IT001", "PREREQUISITE_OF", "uit::IT003")}
    with pytest.raises(AssertionError, match="leaked"):
        assert_no_leakage(train, test, transitive_relations={"PREREQUISITE_OF"})


def test_clean_edges_pass() -> None:
    train = {("uit::IT001", "PREREQUISITE_OF", "uit::IT002")}
    test = {("uit::IT003", "PREREQUISITE_OF", "uit::DS101")}
    assert_no_leakage(
        train,
        test,
        inverse={"MAPS_TO_SKILL": "MAPS_TO_SKILL_INV"},
        transitive_relations={"PREREQUISITE_OF"},
    )


def test_detects_cross_split_cluster() -> None:
    df = pd.DataFrame({"cluster_id": ["c1", "c1", "c2"], "split": ["train", "test", "val"]})
    with pytest.raises(AssertionError, match="cluster"):
        assert_group_split(df)


def test_clean_group_split_passes() -> None:
    df = pd.DataFrame({"cluster_id": ["c1", "c1", "c2", "c3"], "split": ["train", "train", "val", "test"]})
    assert_group_split(df)

