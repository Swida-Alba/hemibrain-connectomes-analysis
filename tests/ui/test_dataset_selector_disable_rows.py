"""Disabled dataset options must really be unselectable.

Browser-verified regression (2026-12-08). NiceGUI maps the selectors'
``{dataset: label}`` options to rows whose ``value`` is an integer index.
The Quasar ``:option-disable`` predicate used to test
``option.value || option.label`` — the index — so no row except index 0 was
ever disabled: BANC stayed selectable in morphology Find Similar, and FANC
inherited the same hole. The earlier tests only checked that the prop string
existed, which is why the defect survived.

Two layers now carry the state: the predicate tests the row ``label``, and
grouped rows carry Quasar's native ``disable`` flag themselves.
"""

import re
import sys
from pathlib import Path

from nicegui import Client
from nicegui.page import page

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ui.components.common import (  # noqa: E402
    dataset_multi_selector,
    dataset_selector,
)

#: one clause of the client predicate, as emitted for a family token
_CLAUSE = re.compile(
    r"String\(option\.label \|\| option\.value\)\.toLowerCase\(\)\.includes\('(?P<token>[a-z]+)'\)")


def _tokens_of(selector):
    """Family tokens the selector's client predicate tests for."""
    source = selector._props[":option-disable"]
    tokens = [m.group("token") for m in _CLAUSE.finditer(source)]
    # the predicate is exactly the OR of its clauses — nothing else
    assert " || ".join(m.group(0) for m in _CLAUSE.finditer(source)) == source.split("=>", 1)[1].strip()
    return tokens


def _emulate_predicate(rows, tokens):
    """The predicate's semantics on the real option rows (index values)."""
    return [
        row for row in rows
        if any(token in str(row.get("label") or row.get("value")).lower()
               for token in tokens)
    ]


def test_predicate_tests_the_label_not_the_option_index():
    client = Client(page("/disable-predicate"))
    with client:
        single = dataset_selector(
            datasets=["male-cns:v1.0", "banc_v888", "fanc_v1816"],
            disable_banc=True, disable_fanc=True,
        )
        multi = dataset_multi_selector(
            datasets=["male-cns:v1.0", "fanc_v1816"], disable_fanc=True,
        )

    for selector, expected_tokens in ((single, ["banc", "fanc"]), (multi, ["fanc"])):
        source = selector._props[":option-disable"]
        assert source.startswith("option => ")
        # the index-first form that silently matched nothing is gone
        assert "option.value || option.label" not in source
        tokens = _tokens_of(selector)
        assert tokens == expected_tokens

        # NiceGUI's real rows: integer values, labels carrying the dataset id
        rows = selector._props["options"]
        assert all(isinstance(row.get("value"), int) for row in rows)
        assert all(str(row["value"]) not in {tok for tok in tokens} for row in rows)
        disabled_rows = _emulate_predicate(rows, tokens)
        disabled_ids = sorted(selector._drocat_disabled_datasets)
        assert disabled_rows, "predicate must match at least one real row"
        for dataset in disabled_ids:
            assert any(dataset in str(row["label"]) for row in disabled_rows), dataset
        assert not any("male-cns" in str(row["label"]) for row in disabled_rows)


def test_grouped_rows_carry_the_native_disable_flag_on_every_copy():
    client = Client(page("/disable-rows"))
    with client:
        single = dataset_selector(
            datasets=["male-cns:v1.0", "banc_v888", "fanc_v1816"],
            disable_banc=True, disable_fanc=True, group_recommended=True,
        )
        multi = dataset_multi_selector(
            datasets=["male-cns:v1.0", "banc_v888", "fanc_v1816"],
            disable_fanc=True, group_recommended=True,
        )

    for selector, disabled_ids in (
        (single, ["banc_v888", "fanc_v1816"]),
        (multi, ["fanc_v1816"]),
    ):
        rows = selector._props["options"]
        # the grouped list repeats recommended datasets in "Available";
        # every copy of a disabled dataset's row must be disabled
        for dataset in disabled_ids:
            copies = [row for row in rows if dataset in str(row.get("label"))]
            assert len(copies) >= 1
            assert all(row.get("disable") is True for row in copies), (dataset, copies)
        for row in rows:
            if not any(d in str(row.get("label")) for d in disabled_ids):
                assert "disable" not in row, row


def test_enabled_selectors_never_mark_rows():
    client = Client(page("/disable-rows-enabled"))
    with client:
        single = dataset_selector(
            datasets=["male-cns:v1.0", "banc_v888", "fanc_v1816"],
            group_recommended=True,
        )
        multi = dataset_multi_selector(
            datasets=["male-cns:v1.0", "fanc_v1816"], group_recommended=True,
        )
    for selector in (single, multi):
        assert ":option-disable" not in selector._props
        assert not any("disable" in row for row in selector._props["options"])


def test_attach_grouped_dataset_options_honors_explicit_disabled_datasets():
    from nicegui import ui
    from ui.components.common import _attach_grouped_dataset_options

    client = Client(page("/explicit-disabled"))
    with client:
        sel = ui.select(
            options={"male-cns:v1.0": "male-cns:v1.0", "fanc_v1816": "fanc_v1816"},
            value="male-cns:v1.0",
        )
        _attach_grouped_dataset_options(sel, disabled_datasets=("fanc_v1816",))
    fanc_rows = [r for r in sel._props["options"] if "fanc_v1816" in str(r.get("label"))]
    assert fanc_rows and all(r.get("disable") is True for r in fanc_rows)
