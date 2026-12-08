"""Offline unit tests for :mod:`FANC_file_converter`."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import FANC_file_converter as fanc  # noqa: E402
import fanc_public_data as fpd  # noqa: E402


ID1 = "648518346494476935"
ID2 = "648518346494476936"
ID3 = "648518346494476937"


def _write_synthetic_tables(dataset_dir: Path, pre_post_zero: bool = True):
    dataset_dir.mkdir(parents=True, exist_ok=True)
    neurons = pd.DataFrame({
        "bodyId": [ID1, ID2, ID3],
        "type": ["DNg12", "Unknown", "MDN"],
        "instance": ["DNg12", "Unknown", "MDN"],
        "post": [0, 0, 0] if pre_post_zero else [1, 2, 3],
        "pre": [0, 0, 0] if pre_post_zero else [4, 5, 6],
        "proofread": [True, False, True],
    })
    neurons.to_parquet(
        dataset_dir / "fanc_v1816_allneurons_neuron_df.parquet", index=False
    )
    neurons.to_csv(
        dataset_dir / "fanc_v1816_allneurons_neuron_df.csv", index=False
    )

    conns = pd.DataFrame({
        "bodyId_pre": [ID1, ID1, ID3],
        "bodyId_post": [ID2, ID3, ID2],
        "weight": [10, 5, 7],
        "roi": ["IntTct_L", "HTct_R", "IntTct_L"],
    })
    conns.to_parquet(
        dataset_dir / "fanc_v1816_merged_connections.parquet", index=False
    )

    roi_counts = pd.DataFrame({
        "bodyId": [ID1, ID1, ID2, ID3, ID3],
        "roi": ["IntTct_L", "HTct_R", "IntTct_L", "HTct_R", "unassigned"],
        "pre": [10, 5, 0, 0, 1],
        "post": [0, 0, 17, 5, 0],
    })
    roi_counts.to_parquet(
        dataset_dir / "fanc_v1816_allneurons_roi_count_df.parquet", index=False
    )


class TestEnsureFancData:
    def test_rejects_unknown_release(self, tmp_path):
        with pytest.raises(ValueError):
            fanc.ensure_fanc_data("fanc_v999", str(tmp_path / "fanc_v999"))

    def test_prepares_backfills_pre_post_and_writes_metadata(
        self, tmp_path, monkeypatch
    ):
        dataset_dir = tmp_path / "datasets" / "fanc_v1816"
        called = []

        def fake_prepare(dataset_name, target_dir, project_root=None,
                         progress_callback=None):
            called.append(dataset_name)
            _write_synthetic_tables(Path(target_dir), pre_post_zero=True)
            return True

        monkeypatch.setattr(fpd, "prepare_dataset_tables", fake_prepare)

        assert fanc.ensure_fanc_data("fanc", str(dataset_dir)) is True
        assert called == ["fanc_v1816"]
        assert (dataset_dir / "downloads").is_dir()

        # Verify pre/post back-filled in both parquet and CSV.
        pq_df = pd.read_parquet(
            dataset_dir / "fanc_v1816_allneurons_neuron_df.parquet"
        ).set_index("bodyId")
        assert pq_df["pre"].to_dict() == {ID1: 15, ID2: 0, ID3: 7}
        assert pq_df["post"].to_dict() == {ID1: 0, ID2: 17, ID3: 5}

        csv_df = pd.read_csv(
            dataset_dir / "fanc_v1816_allneurons_neuron_df.csv",
            dtype={"bodyId": str},
        ).set_index("bodyId")
        assert csv_df["pre"].to_dict() == {ID1: 15, ID2: 0, ID3: 7}
        assert csv_df["post"].to_dict() == {ID1: 0, ID2: 17, ID3: 5}

        # Verify metadata sidecar keys and counts.
        meta_path = dataset_dir / "fanc_v1816_metadata.json"
        assert meta_path.exists()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["dataset"] == "fanc_v1816"
        assert meta["source"] == fpd.SOURCE_NAME
        assert meta["coverage_notes"] == fpd.COVERAGE_NOTES
        assert meta["neuron_counts"] == {
            "total": 3,
            "typed": 2,
            "untyped": 1,
            "type_coverage": pytest.approx(2 / 3),
        }
        assert meta["synapse_counts"] == {
            "total_presynaptic": 22,
            "total_postsynaptic": 22,
            "total": 22,
        }
        assert meta["roi_coverage"]["status"] == "neuropil_connections_available"
        assert meta["roi_coverage"]["roi_list"] == ["HTct_R", "IntTct_L"]
        assert meta["roi_coverage"]["roi_count"] == 2
        assert meta["roi_coverage"]["neuron_counts_per_roi"] == {
            "HTct_R": 2,
            "IntTct_L": 2,
        }
        assert isinstance(meta["preparation_notes"], list)
        assert len(meta["preparation_notes"]) >= 1
        assert meta["fanc_snapshot"] == {
            "cave_release": "v1816",
            "synapse_prediction": "2022-11",
            "proofread_neurons": 2,
            "total_neurons": 3,
        }

    def test_reuses_existing_tables_without_calling_prepare(
        self, tmp_path, monkeypatch
    ):
        dataset_dir = tmp_path / "datasets" / "fanc_v1816"
        _write_synthetic_tables(dataset_dir, pre_post_zero=False)

        called = []
        monkeypatch.setattr(
            fpd, "prepare_dataset_tables", lambda *a, **k: called.append(a) or True
        )

        assert fanc.ensure_fanc_data("fanc-v1816", str(dataset_dir)) is True
        assert called == []
        # Pre/post were already non-zero so original values stay untouched.
        pq_df = pd.read_parquet(
            dataset_dir / "fanc_v1816_allneurons_neuron_df.parquet"
        ).set_index("bodyId")
        assert pq_df["pre"].to_dict() == {ID1: 4, ID2: 5, ID3: 6}

    def test_failure_prints_guidance_and_returns_false(
        self, tmp_path, monkeypatch, capsys
    ):
        dataset_dir = tmp_path / "datasets" / "fanc_v1816"
        monkeypatch.setattr(
            fpd, "prepare_dataset_tables", lambda *a, **k: False
        )
        assert fanc.ensure_fanc_data("fanc", str(dataset_dir)) is False
        out = capsys.readouterr().out
        assert fpd.BUCKET_HTTP_BASE in out
        assert "CC-BY" in out
        assert "FANC Dataset Downloads" in out

    def test_download_exception_never_raises(self, tmp_path, monkeypatch):
        dataset_dir = tmp_path / "datasets" / "fanc_v1816"

        def boom(*a, **k):
            raise RuntimeError("offline")

        monkeypatch.setattr(fpd, "prepare_dataset_tables", boom)
        assert fanc.ensure_fanc_data("fanc", str(dataset_dir)) is False


class TestMetadataRegeneration:
    def test_strips_stale_error_placeholder(self, tmp_path):
        dataset_dir = tmp_path / "datasets" / "fanc_v1816"
        _write_synthetic_tables(dataset_dir, pre_post_zero=False)
        meta_path = dataset_dir / "fanc_v1816_metadata.json"
        meta_path.write_text(
            json.dumps({
                "dataset": "fanc_v1816",
                "source": "error",
                "error": "previous offline failure",
                "neuron_counts": {"total": 0},
                "custom_keep": "preserved",
            }),
            encoding="utf-8",
        )

        assert fanc.regenerate_fanc_metadata("fanc_v1816", str(dataset_dir)) is True
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert "error" not in meta
        assert meta["source"] == fpd.SOURCE_NAME
        assert meta["custom_keep"] == "preserved"
        assert meta["neuron_counts"]["total"] == 3

    def test_missing_neuron_table_returns_false(self, tmp_path):
        assert fanc.regenerate_fanc_metadata("fanc_v1816", str(tmp_path)) is False

    def test_partial_pre_zero_post_nonzero_still_updates_counts(self, tmp_path):
        dataset_dir = tmp_path / "datasets" / "fanc_v1816"
        _write_synthetic_tables(dataset_dir, pre_post_zero=False)
        neuron_pq = dataset_dir / "fanc_v1816_allneurons_neuron_df.parquet"
        conn_pq = dataset_dir / "fanc_v1816_merged_connections.parquet"
        df = pd.read_parquet(neuron_pq)
        df["pre"] = 0
        df["post"] = [0, 5, 3]
        df.to_parquet(neuron_pq, index=False)

        fanc._update_pre_post_counts_if_zero(neuron_pq, conn_pq)
        reloaded = pd.read_parquet(neuron_pq)
        assert int(reloaded["pre"].sum()) > 0
