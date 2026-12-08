"""FANC documentation examples stay true to the release (FANC-DOC-001).

Every bodyId and identity label shown in a FANC-scoped example of the
integration guide must exist in the release's neuron table, and every
headline number the guide states must match the prepared tables — so
copy-paste examples and the "what to expect" numbers cannot rot when the
snapshot is refreshed. Uses the prepared tables when present, else the
bundled seed index; skips only when neither exists.
"""

import json
import re
from pathlib import Path

import pytest

pytest.importorskip("pandas")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET = "fanc_v1816"
DOC = "docs/FANC_INTEGRATION.md"

# FANC root ids: 18-digit ints sharing the 648518346 prefix.
BODY_ID_RE = re.compile(r"\b(648518346\d{9})\b")
DATASET_ASSIGN_RE = re.compile(r"dataset\s*=\s*['\"]([^'\"]+)['\"]")


def _table():
    """The FANC neuron table: prepared artifact first, bundled seed second."""
    import pandas as pd

    prepared = (PROJECT_ROOT / "datasets" / DATASET /
                f"{DATASET}_allneurons_neuron_df.parquet")
    if prepared.exists():
        return pd.read_parquet(prepared), "prepared"
    seed = PROJECT_ROOT / "neuron_indexes" / DATASET / "neuron_index.parquet"
    if seed.exists():
        return pd.read_parquet(seed), "seed"
    pytest.skip(f"neither {prepared} nor {seed} exists")


def _metadata():
    path = PROJECT_ROOT / "datasets" / DATASET / f"{DATASET}_metadata.json"
    if not path.exists():
        pytest.skip(f"{path} not prepared")
    return json.loads(path.read_text(encoding="utf-8"))


def test_documented_body_ids_exist():
    frame, _source = _table()
    text = (PROJECT_ROOT / DOC).read_text(encoding="utf-8")
    ids = set(BODY_ID_RE.findall(text))
    assert ids, f"{DOC} no longer carries a FANC bodyId example"
    known = set(frame["bodyId"].astype(str))
    absent = sorted(ids - known)
    assert not absent, (
        f"{DOC} documents bodyIds absent from the {DATASET} table: {absent}")


def test_documented_type_labels_exist():
    frame, _source = _table()
    text = (PROJECT_ROOT / DOC).read_text(encoding="utf-8")
    # labels quoted as the first argument of a get_bodyIds(...) example
    # (letter-leading tokens only: a bodyId example is checked separately)
    labels = set(re.findall(
        r'get_bodyIds\(\s*["\']([A-Za-z][A-Za-z0-9]*)["\']', text))
    assert labels, f"{DOC} no longer carries a get_bodyIds label example"
    known = set(frame["type"].astype(str))
    absent = sorted(labels - known)
    assert not absent, (
        f"{DOC} documents labels absent from the {DATASET} table: {absent}")


def test_every_dataset_assignment_targets_the_release():
    text = (PROJECT_ROOT / DOC).read_text(encoding="utf-8")
    for block in re.findall(r"```[a-z]*\n(.*?)```", text, re.DOTALL):
        for token in DATASET_ASSIGN_RE.findall(block):
            assert token == DATASET, (
                f"{DOC} example targets {token!r}, expected {DATASET!r}")


def test_headline_numbers_match_the_prepared_artifacts():
    frame, source = _table()
    meta = _metadata()
    text = (PROJECT_ROOT / DOC).read_text(encoding="utf-8")
    numbers = {
        "annotated neurons": len(frame),
        "identity-labelled neurons": int(
            frame["type"].astype(str).ne("Unknown").sum()),
    }
    if "proofread" in frame.columns:
        numbers["proofread neurons"] = int(frame["proofread"].sum())
    numbers["synapses"] = meta["synapse_counts"]["total"]
    numbers["neuropils"] = meta["roi_coverage"]["roi_count"]
    assert numbers["neuropils"] == 42
    for name, value in numbers.items():
        assert f"{value:,}" in text, (
            f"{DOC} does not state the current {name} ({value:,}); "
            f"table source: {source}")
    # the census the guide quotes for the type universe
    labels = frame["type"].astype(str)
    distinct = int(labels[labels.ne("Unknown")].nunique())
    assert f"{distinct:,}" in text, (
        f"{DOC} does not state the current distinct-label count ({distinct:,})")


def test_guide_is_linked_from_the_readme():
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/FANC_INTEGRATION.md" in readme
    assert DATASET in readme
