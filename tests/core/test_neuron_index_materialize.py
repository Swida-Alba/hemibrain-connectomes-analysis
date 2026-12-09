"""The materialized neuron index keeps its metadata columns.

``FindNeuronConnection._read_neuron_index_disk`` projects the index to the
seven columns the engine consumes (a memory cut for large catalogs).
``_materialize_neuron_index`` writes that projection back at the end of
every completed pull -- and every homolog and connectivity-comparison run
ends in ``build_connection_cache`` -- so the rich on-disk index (every
source metadata column, including the cross-dataset label lanes the
viewer, the suggestions and the coverage pools read) was replaced by a
seven-column file until the next initialization rebuilt it.

Caught on 2026-12-09: after a cross-dataset demo round the bundled BANC,
male-cns and FANC seed indexes under ``neuron_indexes/`` had all shrunk to
seven columns, and their search sidecars had lost the label-lane values.
"""

import sys
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from neuron_index_builder import (  # noqa: E402
    build_search_cache_frame,
    is_search_cache_compatible,
    ordered_projection_columns,
    search_cache_path,
)

#: the projection ``_read_neuron_index_disk`` returns
CONSUMED = [
    "bodyId", "type", "instance", "post",
    "downstream_complete", "last_fetched", "connection_count",
]


@pytest.fixture
def fc(tmp_path):
    """A cache-enabled engine shell on an empty project.

    Only the index machinery is real: no dataset is prepared and nothing
    contacts a server.
    """
    import coana

    finder = object.__new__(coana.FindNeuronConnection)
    finder.dataset = "fake:v7"
    finder._dataset_safe = "fake_v7"
    finder.use_cache = True
    finder.script_path = str(tmp_path)
    finder.cache_folder = str(tmp_path / "cache" / "fake_v7")
    finder._neuron_index_cache = None
    finder._neuron_index_dict = {}
    finder._vprint = lambda *args, **kwargs: None
    return finder


def _rich_index(blank_type=False):
    """A materialized index with two metadata lanes beyond the projection."""
    frame = pl.DataFrame({
        "bodyId": ["1", "2"],
        "type": ["" if blank_type else "T1", "T2"],
        "instance": ["T1_L", "T2_R"],
        "fanc_cell_type": ["F1", "F2"],
        "Soma side": ["left", "right"],
        "post": [2, 0],
        "downstream_complete": [False, False],
        "last_fetched": ["", ""],
        "connection_count": [0, 0],
    })
    return frame.select(ordered_projection_columns(frame.columns))


def _write_rich_index(fc, blank_type=False):
    """Seed the on-disk index the way the metadata build writes it."""
    index_path = Path(fc._get_neuron_index_path())
    rich = _rich_index(blank_type=blank_type)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    rich.write_parquet(index_path, compression="zstd")
    build_search_cache_frame(rich).write_parquet(
        search_cache_path(index_path), compression="zstd")
    return rich


def test_materialize_folds_progress_into_the_rich_index(fc):
    rich = _write_rich_index(fc)
    index_path = Path(fc._get_neuron_index_path())
    # The progress sidecar an interrupted pull leaves behind: a neuron of
    # the index and one that is new to it.
    fc._save_neuron_index_state(pd.DataFrame({
        "bodyId": ["1", "3"],
        "downstream_complete": [False, True],
        "last_fetched": ["2026-12-09 00:00:00", "2026-12-09 00:00:00"],
        "connection_count": [5, 0],
    }), force=True)

    assert fc._materialize_neuron_index(remove_state=True) is True

    folded = pl.read_parquet(index_path)
    # same schema in the same order -- nothing was stripped or moved
    assert folded.columns == rich.columns
    by_id = {row["bodyId"]: row for row in folded.rows(named=True)}
    assert set(by_id) == {"1", "2", "3"}
    # progress folded in, metadata kept
    assert by_id["1"]["connection_count"] == 5
    assert by_id["1"]["fanc_cell_type"] == "F1"
    assert by_id["1"]["Soma side"] == "left"
    # an untouched row is exactly as it was
    assert by_id["2"] == {
        "bodyId": "2", "type": "T2", "instance": "T2_R",
        "fanc_cell_type": "F2", "Soma side": "right", "post": 0,
        "downstream_complete": False, "last_fetched": "",
        "connection_count": 0,
    }
    # the new neuron joins with blank metadata until the next projection
    assert by_id["3"]["downstream_complete"] is True
    assert by_id["3"]["type"] is None
    assert by_id["3"]["fanc_cell_type"] is None
    # the search sidecar covers the full schema again
    assert is_search_cache_compatible(
        pl.read_parquet(search_cache_path(index_path)), folded.columns)
    assert not Path(fc._get_neuron_index_state_path()).exists()
    # the in-memory cache stays the narrow projection the engine consumes
    assert list(fc._neuron_index_cache.columns) == CONSUMED


def test_materialize_without_changes_leaves_the_index_bytes_alone(fc):
    """A run that pulled nothing must not modify a bundled seed index: the
    local releases always end their cache build at "all neurons already
    cached"."""
    _write_rich_index(fc)
    index_path = Path(fc._get_neuron_index_path())
    search_path = search_cache_path(index_path)
    before = (index_path.read_bytes(), search_path.read_bytes())

    assert fc._materialize_neuron_index(remove_state=True) is True

    assert (index_path.read_bytes(), search_path.read_bytes()) == before


def test_materialize_keeps_a_seven_column_index_usable(fc):
    """An index that never had more than the projection (a new dataset, or
    one written before this fix) still folds and stays searchable."""
    index_path = Path(fc._get_neuron_index_path())
    index_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "bodyId": ["1"], "type": ["T1"], "instance": [""], "post": [2],
        "downstream_complete": [False], "last_fetched": [""],
        "connection_count": [0],
    }).write_parquet(index_path)
    fc._save_neuron_index_state(pd.DataFrame({
        "bodyId": ["1"], "downstream_complete": [False],
        "last_fetched": ["2026-12-09 00:00:00"], "connection_count": [7],
    }), force=True)

    assert fc._materialize_neuron_index(remove_state=True) is True

    folded = pl.read_parquet(index_path)
    assert folded.columns == CONSUMED
    assert folded["connection_count"].to_list() == [7]
    assert is_search_cache_compatible(
        pl.read_parquet(search_cache_path(index_path)), folded.columns)


def test_validate_and_repair_enrichment_keeps_the_metadata_lanes(fc, tmp_path):
    import coana

    _write_rich_index(fc, blank_type=True)
    index_path = Path(fc._get_neuron_index_path())
    # the metadata table the enrichment reads type/instance from
    safe = coana.canonical_dataset_name(fc.dataset).replace(":", "_").replace(".", "_")
    dataset_dir = Path(fc.script_path) / "datasets" / safe
    dataset_dir.mkdir(parents=True)
    (dataset_dir / f"{safe}_allneurons_neuron_df.csv").write_text(
        "bodyId,type,instance\n1,T1,T1_L\n", encoding="utf-8")

    result = fc.validate_and_repair_cache(quiet=True)

    assert result["types_updated"] == 1
    folded = pl.read_parquet(index_path)
    assert folded.columns == _rich_index().columns
    by_id = {row["bodyId"]: row for row in folded.rows(named=True)}
    assert by_id["1"]["type"] == "T1"
    assert by_id["1"]["fanc_cell_type"] == "F1"
    assert is_search_cache_compatible(
        pl.read_parquet(search_cache_path(index_path)), folded.columns)
