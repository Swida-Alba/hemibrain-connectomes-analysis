"""Offline unit tests for the FANC connectivity cache and per-ROI sidecar."""

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import FANC_file_converter as fanc  # noqa: E402


ID1 = "648518346494476935"
ID2 = "648518346494476936"
ID3 = "648518346494476937"


def _make_fanc_dataset(dataset_dir: Path, extra_edge: bool = False):
    dataset_dir.mkdir(parents=True, exist_ok=True)
    downloads = dataset_dir / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "bodyId": [ID1, ID2, ID3],
        "type": ["DNg12", "Unknown", "MDN"],
    }).to_parquet(
        dataset_dir / "fanc_v1816_allneurons_neuron_df.parquet", index=False
    )

    merged_rows = [
        (ID1, ID2, 10, "HTct_R|IntTct_L"),
        (ID2, ID3, 4, "IntTct_L"),
    ]
    if extra_edge:
        merged_rows.append((ID3, ID1, 8, "ANm_L"))

    pd.DataFrame(
        merged_rows, columns=["bodyId_pre", "bodyId_post", "weight", "roi"]
    ).to_parquet(
        dataset_dir / "fanc_v1816_merged_connections.parquet", index=False
    )

    per_np_rows = [
        (int(ID1), int(ID2), "IntTct_L", 6),
        (int(ID1), int(ID2), "HTct_R", 4),
        (int(ID2), int(ID3), "IntTct_L", 4),
        (int(ID2), int(ID3), "unassigned", 1),
        (int(ID1), 0, "IntTct_L", 9),  # zero-id placeholder must be dropped
    ]
    if extra_edge:
        per_np_rows.append((int(ID3), int(ID1), "ANm_L", 8))

    pd.DataFrame(
        per_np_rows,
        columns=["pre_root_id", "post_root_id", "neuropil", "num_synapses"],
    ).to_parquet(
        downloads / "connections_per_neuropil.parquet", index=False
    )


class TestFancConnectionCache:
    def test_builds_main_cache_sidecar_and_rois_json(self, tmp_path):
        dataset_dir = tmp_path / "datasets" / "fanc_v1816"
        cache_dir = tmp_path / "cache" / "fanc_v1816"
        _make_fanc_dataset(dataset_dir)

        assert fanc.build_connection_cache_from_tables(
            str(dataset_dir), str(cache_dir)
        ) is True

        main_pq = cache_dir / "connections.parquet"
        marker = cache_dir / "connections.parquet.src"
        state_pq = cache_dir / "neuron_index_state.parquet"
        sidecar_pq = cache_dir / "connections_by_roi.parquet"
        rois_json = cache_dir / "available_rois.json"

        assert main_pq.exists()
        assert marker.exists()
        assert state_pq.exists()
        assert sidecar_pq.exists()
        assert rois_json.exists()

        main = pd.read_parquet(main_pq)
        assert list(main.columns) == [
            "bodyId_pre", "bodyId_post", "weight", "roi", "cached_date"
        ]
        assert len(main) == 2

        sidecar = pd.read_parquet(sidecar_pq)
        assert list(sidecar.columns) == [
            "bodyId_pre", "bodyId_post", "weight", "roi", "cached_date"
        ]
        # 5 input rows minus 1 zero-id placeholder = 4 rows
        assert len(sidecar) == 4
        assert "0" not in set(sidecar["bodyId_post"])

        rois = json.loads(rois_json.read_text(encoding="utf-8"))
        assert rois == ["HTct_R", "IntTct_L"]

    def test_idempotent_when_cache_fresh(self, tmp_path):
        dataset_dir = tmp_path / "datasets" / "fanc_v1816"
        cache_dir = tmp_path / "cache" / "fanc_v1816"
        _make_fanc_dataset(dataset_dir)

        assert fanc.build_connection_cache_from_tables(
            str(dataset_dir), str(cache_dir)
        ) is True

        main_mtime = (cache_dir / "connections.parquet").stat().st_mtime_ns
        sidecar_mtime = (
            cache_dir / "connections_by_roi.parquet"
        ).stat().st_mtime_ns
        rois_mtime = (cache_dir / "available_rois.json").stat().st_mtime_ns

        assert fanc.build_connection_cache_from_tables(
            str(dataset_dir), str(cache_dir)
        ) is True

        assert (cache_dir / "connections.parquet").stat().st_mtime_ns == main_mtime
        assert (
            cache_dir / "connections_by_roi.parquet"
        ).stat().st_mtime_ns == sidecar_mtime
        assert (cache_dir / "available_rois.json").stat().st_mtime_ns == rois_mtime

    def test_rebuilds_main_and_sidecar_when_stale(self, tmp_path):
        dataset_dir = tmp_path / "datasets" / "fanc_v1816"
        cache_dir = tmp_path / "cache" / "fanc_v1816"
        _make_fanc_dataset(dataset_dir, extra_edge=False)

        assert fanc.build_connection_cache_from_tables(
            str(dataset_dir), str(cache_dir)
        ) is True
        assert len(pd.read_parquet(cache_dir / "connections.parquet")) == 2
        assert len(pd.read_parquet(cache_dir / "connections_by_roi.parquet")) == 4

        # Update both merged table and per-neuropil product (changes size + mtime).
        _make_fanc_dataset(dataset_dir, extra_edge=True)

        assert fanc.build_connection_cache_from_tables(
            str(dataset_dir), str(cache_dir)
        ) is True
        assert len(pd.read_parquet(cache_dir / "connections.parquet")) == 3
        assert len(pd.read_parquet(cache_dir / "connections_by_roi.parquet")) == 5
        rois = json.loads(
            (cache_dir / "available_rois.json").read_text(encoding="utf-8")
        )
        assert rois == ["ANm_L", "HTct_R", "IntTct_L"]

    def test_missing_merged_table_returns_false(self, tmp_path):
        dataset_dir = tmp_path / "datasets" / "fanc_v1816"
        dataset_dir.mkdir(parents=True)
        assert fanc.build_connection_cache_from_tables(
            str(dataset_dir), str(tmp_path / "cache" / "fanc_v1816")
        ) is False
