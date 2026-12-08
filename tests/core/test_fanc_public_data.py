"""Offline unit tests for :mod:`fanc_public_data`.

All network calls are mocked via monkeypatching ``fanc_public_data.http_get``
and ``fanc_public_data.fetch_range_to_file``.
"""

import io
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import fanc_public_data as fpd  # noqa: E402


ID_A = "648518346494476935"
ID_B = "648518346494476936"
ID_C = "648518346494476937"
ID_D = "648518346494476938"
ID_E = "648518346494476939"
ID_F = "648518346494476940"
ID_G = "648518346494476941"


def _df_to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def _sample_info_df() -> pd.DataFrame:
    t1 = pd.Timestamp("2023-10-16 18:00:00", tz="UTC")
    t2 = pd.Timestamp("2024-04-28 11:00:00", tz="UTC")
    t3 = pd.Timestamp("2024-10-31 23:00:00", tz="UTC")
    rows = [
        # ID_A: central descending neuron with multi-tag identity conflict
        (1, t1, int(ID_A), "central neuron", "primary class"),
        (2, t1, int(ID_A), "descending", "anterior-posterior projection pattern"),
        (3, t1, int(ID_A), "right soma", "soma side"),
        (4, t1, int(ID_A), "soma in brain", "soma segment"),
        (5, t1, int(ID_A), "BDN2", "neuron identity"),
        (6, t2, int(ID_A), "DNg100", "neuron identity"),
        (7, t1, int(ID_A), "Azevedo et al. 2024", "publication"),
        (8, t2, int(ID_A), "Lesser et al. 2024", "publication"),
        (9, t1, int(ID_A), "broken chunkedgraph", "freeform"),
        (10, t2, int(ID_A), "check axon", "freeform"),
        # ID_B: central intrinsic neuron in T1 with hemilineage + same-time synonyms
        (11, t1, int(ID_B), "central neuron", "primary class"),
        (12, t1, int(ID_B), "left soma", "soma side"),
        (13, t1, int(ID_B), "soma in T1", "soma segment"),
        (14, t1, int(ID_B), "7B", "hemilineage"),
        (15, t3, int(ID_B), "moonwalker descending neuron", "neuron identity"),
        (16, t3, int(ID_B), "MDN", "neuron identity"),
        # ID_C: sensory ascending neuron with chordotonal sub class and abdominal neuromere
        (17, t1, int(ID_C), "sensory neuron", "primary class"),
        (18, t1, int(ID_C), "ascending", "anterior-posterior projection pattern"),
        (19, t1, int(ID_C), "chordotonal neuron", "sensory neuron"),
        (20, t1, int(ID_C), "innervates leg", "body part innervated"),
        (21, t1, int(ID_C), "midline soma", "soma side"),
        (22, t1, int(ID_C), "soma in abdominal ganglion", "soma segment"),
        (23, t1, int(ID_C), "soma in A3", "soma in abdominal ganglion"),
        # ID_D: motor neuron with muscle + motor sub class + recency conflict on soma segment
        (24, t1, int(ID_D), "motor neuron", "primary class"),
        (25, t1, int(ID_D), "leg motor neuron", "motor neuron"),
        (26, t1, int(ID_D), "innervates tibia flexor", "muscle innervated"),
        (27, t1, int(ID_D), "soma in T1", "soma segment"),
        (28, t2, int(ID_D), "soma in T2", "soma segment"),
        # ID_E: efferent non-motor neuron
        (29, t1, int(ID_E), "efferent non-motor neuron", "primary class"),
        # ID_F: glia
        (30, t1, int(ID_F), "glia", "primary class"),
    ]
    return pd.DataFrame(
        rows, columns=["id", "created", "pt_root_id", "tag", "tag2"]
    )


def _sample_cells_df() -> pd.DataFrame:
    t1 = pd.Timestamp("2023-12-13 20:00:00", tz="UTC")
    t2 = pd.Timestamp("2024-09-22 21:00:00", tz="UTC")
    # ID_G appears ONLY in cells (verifies union across info and cells).
    # ID_A has two rows in cells: newer cell id 102 should win.
    return pd.DataFrame({
        "id": [101, 102, 200, 700],
        "created": [t1, t2, t1, t1],
        "pt_root_id": [int(ID_A), int(ID_A), int(ID_B), int(ID_G)],
        "tag": ["soma", "soma", "soma", "orphan"],
    })


def _sample_proofread_dfs():
    t1 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    pr1 = pd.DataFrame({
        "pt_root_id": [int(ID_A), int(ID_C)],
        "proofread": [True, False],
        "created": [t1, t1],
    })
    pr2 = pd.DataFrame({
        "pt_root_id": [int(ID_B)],
        "proofread": [True],
        "created": [t1],
    })
    return pr1, pr2


def _sample_nerve_dfs():
    t1 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    neck = pd.DataFrame({
        "pt_root_id": [int(ID_A), int(ID_C)],
        "tag": ["neck connective (right)", "neck connective (left)"],
        "created": [t1, t1],
    })
    periph = pd.DataFrame({
        # ID_C appears in both: peripheral_nerves takes precedence over neck_connective
        "pt_root_id": [int(ID_C)],
        "tag": ["left T1 leg nerve"],
        "created": [t1],
    })
    return neck, periph


class TestReleaseAndPaths:
    @pytest.mark.parametrize("alias", ["fanc", "FANC", "fanc_v1816", "fanc-v1816"])
    def test_valid_releases_pass(self, alias):
        fpd.reject_unknown_fanc_release(alias)

    @pytest.mark.parametrize("bad", ["fanc_v999", "fanc-v2000", "fanc:v100"])
    def test_unknown_release_rejected(self, bad):
        with pytest.raises(ValueError) as exc_info:
            fpd.reject_unknown_fanc_release(bad)
        msg = str(exc_info.value)
        assert "v1816" in msg

    def test_product_paths(self, tmp_path):
        info_path = fpd.product_path("fanc", "information", project_root=tmp_path)
        assert info_path == (
            tmp_path / "datasets" / "fanc_v1816" / "downloads"
            / "neuron_information.parquet"
        )
        np_path = fpd.product_path("fanc-v1816", "per_neuropil", project_root=tmp_path)
        assert np_path == (
            tmp_path / "datasets" / "fanc_v1816" / "downloads"
            / "connections_per_neuropil.parquet"
        )
        with pytest.raises(ValueError):
            fpd.product_path("fanc", "does_not_exist", project_root=tmp_path)


class TestValidators:
    def test_information_validator(self, tmp_path):
        good = tmp_path / "good.parquet"
        _sample_info_df().to_parquet(good, index=False)
        fpd._validate_information(good)

        empty = tmp_path / "empty.parquet"
        _sample_info_df().iloc[0:0].to_parquet(empty, index=False)
        with pytest.raises(ValueError):
            fpd._validate_information(empty)

        missing = tmp_path / "missing.parquet"
        pd.DataFrame({"tag": ["x"], "pt_root_id": [1]}).to_parquet(
            missing, index=False
        )
        with pytest.raises(ValueError):
            fpd._validate_information(missing)

        corrupt = tmp_path / "corrupt.parquet"
        corrupt.write_bytes(b"not parquet")
        with pytest.raises(ValueError):
            fpd._validate_information(corrupt)

    def test_per_neuropil_validator(self, tmp_path):
        good = tmp_path / "np_good.parquet"
        pd.DataFrame({
            "pre_root_id": [int(ID_A)],
            "post_root_id": [int(ID_B)],
            "neuropil": ["IntTct_L"],
            "num_synapses": [5],
        }).to_parquet(good, index=False)
        fpd._validate_per_neuropil(good)

        missing = tmp_path / "np_missing.parquet"
        pd.DataFrame({
            "pre_root_id": [int(ID_A)],
            "post_root_id": [int(ID_B)],
        }).to_parquet(missing, index=False)
        with pytest.raises(ValueError):
            fpd._validate_per_neuropil(missing)

    def test_cells_proofread_nerve_validators(self, tmp_path):
        cells = tmp_path / "cells.parquet"
        _sample_cells_df().to_parquet(cells, index=False)
        fpd._validate_cells(cells)

        bad_cells = tmp_path / "bad_cells.parquet"
        pd.DataFrame({"pt_root_id": [1]}).to_parquet(bad_cells, index=False)
        with pytest.raises(ValueError):
            fpd._validate_cells(bad_cells)

        pr1, _ = _sample_proofread_dfs()
        pr_path = tmp_path / "pr.parquet"
        pr1.to_parquet(pr_path, index=False)
        fpd._validate_proofread(pr_path)

        bad_pr = tmp_path / "bad_pr.parquet"
        pd.DataFrame({"pt_root_id": [1]}).to_parquet(bad_pr, index=False)
        with pytest.raises(ValueError):
            fpd._validate_proofread(bad_pr)

        neck, _ = _sample_nerve_dfs()
        neck_path = tmp_path / "neck.parquet"
        neck.to_parquet(neck_path, index=False)
        fpd._validate_nerve_table(neck_path)

        bad_neck = tmp_path / "bad_neck.parquet"
        pd.DataFrame({"pt_root_id": [1]}).to_parquet(bad_neck, index=False)
        with pytest.raises(ValueError):
            fpd._validate_nerve_table(bad_neck)


class TestDownloadProduct:
    def test_reuse_existing_valid_product(self, tmp_path, monkeypatch):
        local = fpd.product_path("fanc_v1816", "cells", project_root=tmp_path)
        local.parent.mkdir(parents=True)
        _sample_cells_df().to_parquet(local, index=False)

        called = []
        monkeypatch.setattr(
            fpd, "http_get", lambda *a, **k: called.append(a) or None
        )
        got = fpd.download_product("fanc_v1816", "cells", project_root=tmp_path)
        assert got == local
        assert called == []

    def test_quarantine_corrupt_existing_and_redownload(self, tmp_path, monkeypatch):
        local = fpd.product_path("fanc_v1816", "cells", project_root=tmp_path)
        local.parent.mkdir(parents=True)
        local.write_bytes(b"corrupted-bytes")

        payload = _df_to_parquet_bytes(_sample_cells_df())
        monkeypatch.setattr(fpd, "http_get", lambda *a, **k: payload)

        got = fpd.download_product("fanc_v1816", "cells", project_root=tmp_path)
        assert got == local
        assert len(pd.read_parquet(local)) == len(_sample_cells_df())
        assert list(local.parent.glob("cell_ids_v2.parquet.corrupt-*"))

    def test_404_returns_none(self, tmp_path, monkeypatch):
        monkeypatch.setattr(fpd, "http_get", lambda *a, **k: None)
        assert fpd.download_product("fanc", "information", project_root=tmp_path) is None
        assert not fpd.product_path("fanc", "information", project_root=tmp_path).exists()

    def test_invalid_download_never_promoted(self, tmp_path, monkeypatch):
        monkeypatch.setattr(fpd, "http_get", lambda *a, **k: b"garbage-not-parquet")
        assert fpd.download_product("fanc", "information", project_root=tmp_path) is None
        local = fpd.product_path("fanc", "information", project_root=tmp_path)
        assert not local.exists()
        assert not list(local.parent.glob(".*.tmp"))

    def test_per_neuropil_uses_fetch_range_to_file(self, tmp_path, monkeypatch):
        np_df = pd.DataFrame({
            "pre_root_id": [int(ID_A)],
            "post_root_id": [int(ID_B)],
            "neuropil": ["IntTct_L"],
            "num_synapses": [7],
        })
        seen = []

        def fake_range(url, dest, progress_callback=None, force=False):
            seen.append(url)
            np_df.to_parquet(dest, index=False)
            return Path(dest)

        monkeypatch.setattr(fpd, "fetch_range_to_file", fake_range)
        got = fpd.download_product("fanc", "per_neuropil", project_root=tmp_path)
        assert got == fpd.product_path("fanc", "per_neuropil", project_root=tmp_path)
        assert len(seen) == 1
        assert "connectioncountsperneuropil" in seen[0]


class TestResolveIdentityTags:
    def test_empty_returns_unknown(self):
        assert fpd.resolve_identity_tags([]) == ("Unknown", "")

    def test_single_tag(self):
        t1 = pd.Timestamp("2024-01-01", tz="UTC")
        assert fpd.resolve_identity_tags([("DNg12", t1, 1)]) == ("DNg12", "DNg12")

    def test_latest_created_wins(self):
        t1 = pd.Timestamp("2023-10-16", tz="UTC")
        t2 = pd.Timestamp("2024-04-28", tz="UTC")
        rows = [("BDN2", t1, 10), ("DNg100", t2, 20)]
        assert fpd.resolve_identity_tags(rows) == ("DNg100", "BDN2;DNg100")

    def test_same_time_prefers_token_like_then_lex(self):
        t1 = pd.Timestamp("2023-10-18 21:00:00", tz="UTC")
        rows = [
            ("moonwalker descending neuron", t1, 1),
            ("MDN1", t1, 2),
            ("MDN", t1, 3),
        ]
        chosen, prov = fpd.resolve_identity_tags(rows)
        assert chosen == "MDN"
        assert prov == "MDN;MDN1;moonwalker descending neuron"

    def test_same_day_descriptive_alias_added_later_does_not_win(self):
        # Real v1816 case: the alias was created 7 minutes after the compact
        # names on the same day, so recency alone would let it win.  Compact
        # names take precedence (plan §D2 refinement, 2026-12-08 audit).
        t_old = pd.Timestamp("2023-09-07 17:20:00", tz="UTC")
        t_cls = pd.Timestamp("2023-10-18 21:05:00", tz="UTC")
        t_alias = pd.Timestamp("2023-10-18 21:13:00", tz="UTC")
        rows = [
            ("MDN1", t_old, 1),
            ("MDN", t_cls, 2),
            ("moonwalker descending neuron", t_alias, 3),
        ]
        chosen, prov = fpd.resolve_identity_tags(rows)
        assert chosen == "MDN"
        assert prov == "MDN;MDN1;moonwalker descending neuron"

    def test_free_text_only_neuron_keeps_its_descriptive_name(self):
        t1 = pd.Timestamp("2023-10-16", tz="UTC")
        assert (fpd.resolve_identity_tags([("giant fiber", t1, 1)])
                == ("giant fiber", "giant fiber"))

    def test_newer_descriptive_name_replaces_an_older_one(self):
        t1 = pd.Timestamp("2023-06-26", tz="UTC")
        t2 = pd.Timestamp("2024-05-08", tz="UTC")
        rows = [("older descriptive name", t1, 1), ("newer descriptive name", t2, 2)]
        assert (fpd.resolve_identity_tags(rows)
                == ("newer descriptive name",
                    "newer descriptive name;older descriptive name"))


class TestBuildNeuronsDataframe:
    def test_full_mapping_and_column_order(self):
        pr1, pr2 = _sample_proofread_dfs()
        neck, periph = _sample_nerve_dfs()
        df = fpd.build_neurons_dataframe(
            _sample_info_df(), _sample_cells_df(), pr1, pr2, neck, periph
        )

        assert list(df.columns) == fpd.NEURON_COLUMNS
        # Union of info (A..F) and cells (A, B, G) -> 7 unique roots
        assert len(df) == 7
        assert df["bodyId"].tolist() == sorted([ID_A, ID_B, ID_C, ID_D, ID_E, ID_F, ID_G])
        assert all(len(bid) == 18 for bid in df["bodyId"])
        assert (df["post"] == 0).all()
        assert (df["pre"] == 0).all()
        assert df["nt_type"].isna().all()

        by_id = df.set_index("bodyId")

        # ID_A: central descending, multi-tag conflict, neck nerve, proofread pass 1, newer cell id
        a = by_id.loc[ID_A]
        assert a["type"] == "DNg100"
        assert a["instance"] == "DNg100"
        assert a["fanc_identity_tags"] == "BDN2;DNg100"
        assert a["super_class"] == "descending"
        assert a["Class"] == "central_neuron"
        assert pd.isna(a["Sub Class"])
        assert a["Soma side"] == "right"
        assert a["nerve"] == "neck_connective_right"
        assert a["flow"] == "intrinsic"
        assert pd.isna(a["status"])
        assert pd.isna(a["neuromere"])
        assert bool(a["proofread"]) is True
        assert int(a["fanc_cell_id"]) == 102
        assert a["fanc_soma_segment"] == "soma in brain"
        assert a["fanc_projection"] == "descending"
        assert a["fanc_publications"] == "Azevedo et al. 2024;Lesser et al. 2024"
        assert a["fanc_flags"] == "broken chunkedgraph;check axon"
        assert a["fanc_primary_class"] == "central neuron"

        # ID_B: central intrinsic, T1, hemilineage, same-time synonym -> MDN, proofread pass 2
        b = by_id.loc[ID_B]
        assert b["type"] == "MDN"
        assert b["super_class"] == "ventral_nerve_cord_intrinsic"
        assert b["Soma side"] == "left"
        assert b["hemilineage"] == "7B"
        assert b["neuromere"] == "T1"
        assert bool(b["proofread"]) is True
        assert int(b["fanc_cell_id"]) == 200

        # ID_C: sensory ascending, midline soma -> None, A3 neuromere, peripheral nerve wins
        c = by_id.loc[ID_C]
        assert c["type"] == "Unknown"
        assert c["super_class"] == "sensory_ascending"
        assert c["Class"] == "sensory_neuron"
        assert c["Sub Class"] == "chordotonal_neuron"
        assert pd.isna(c["Soma side"])
        assert c["nerve"] == "left_t1_leg_nerve"
        assert c["flow"] == "afferent"
        assert c["neuromere"] == "A3"
        assert bool(c["proofread"]) is False
        assert c["fanc_body_part"] == "innervates leg"
        assert c["fanc_sensory_type"] == "chordotonal neuron"

        # ID_D: motor neuron, newer soma segment T2 wins over T1
        d = by_id.loc[ID_D]
        assert d["super_class"] == "motor"
        assert d["Class"] == "motor_neuron"
        assert d["Sub Class"] == "leg_motor_neuron"
        assert d["flow"] == "efferent"
        assert d["neuromere"] == "T2"
        assert d["fanc_muscle"] == "innervates tibia flexor"
        assert d["fanc_motor_type"] == "leg motor neuron"

        # ID_E: efferent non-motor
        e = by_id.loc[ID_E]
        assert e["super_class"] == "visceral_circulatory"
        assert e["Class"] == "efferent_non_motor_neuron"
        assert e["flow"] == "efferent"

        # ID_F: glia
        f = by_id.loc[ID_F]
        assert f["super_class"] == "glia"
        assert f["Class"] == "glia"
        assert pd.isna(f["flow"])
        assert f["status"] == "GLIA,NOT_A_NEURON"

        # ID_G: only in cells (no primary class)
        g = by_id.loc[ID_G]
        assert g["type"] == "Unknown"
        assert pd.isna(g["super_class"])
        assert int(g["fanc_cell_id"]) == 700


class TestBuildRoiFrames:
    def test_drops_zero_and_aggregates_pre_post(self):
        per_np = pd.DataFrame({
            "pre_root_id": [int(ID_A), int(ID_A), int(ID_B), 0, int(ID_A)],
            "post_root_id": [int(ID_B), int(ID_C), int(ID_A), int(ID_B), 0],
            "neuropil": ["IntTct_L", "unassigned", "IntTct_L", "HTct_R", "HTct_R"],
            "num_synapses": [5, 2, 3, 9, 4],
        })
        out = fpd.build_roi_frames(per_np, {ID_A, ID_B})

        sidecar = out["sidecar"]
        assert list(sidecar.columns) == ["bodyId_pre", "bodyId_post", "weight", "roi"]
        assert len(sidecar) == 3  # both zero-id rows dropped
        assert set(sidecar["bodyId_pre"]) == {ID_A, ID_B}

        assert out["roi_list"] == ["IntTct_L"]  # unassigned excluded; HTct_R dropped with id=0

        counts = out["roi_counts"]
        assert list(counts.columns) == ["bodyId", "roi", "pre", "post"]
        # ID_C is not in neuron_body_ids, so excluded from roi_counts
        assert set(counts["bodyId"]) == {ID_A, ID_B}
        by_pair = counts.set_index(["bodyId", "roi"])
        assert by_pair.loc[(ID_A, "IntTct_L"), "pre"] == 5
        assert by_pair.loc[(ID_A, "IntTct_L"), "post"] == 3
        assert by_pair.loc[(ID_B, "IntTct_L"), "pre"] == 3
        assert by_pair.loc[(ID_B, "IntTct_L"), "post"] == 5
        # 'unassigned' marks synapses outside every named neuropil: kept in
        # the faithful sidecar, never a neuropil of the per-neuron ROI table.
        assert "unassigned" not in set(counts["roi"])
        assert "unassigned" in set(sidecar["roi"])
        assert set(counts["roi"]) == {"IntTct_L"}

    def test_empty_input(self):
        empty = pd.DataFrame(
            columns=["pre_root_id", "post_root_id", "neuropil", "num_synapses"]
        )
        out = fpd.build_roi_frames(empty, [ID_A])
        assert list(out["sidecar"].columns) == [
            "bodyId_pre", "bodyId_post", "weight", "roi"
        ]
        assert len(out["sidecar"]) == 0
        assert list(out["roi_counts"].columns) == ["bodyId", "roi", "pre", "post"]
        assert len(out["roi_counts"]) == 0
        assert out["roi_list"] == []


class TestPrepareDatasetTables:
    def test_prepare_writes_tables_and_reuses_on_second_call(
        self, tmp_path, monkeypatch
    ):
        pr1, pr2 = _sample_proofread_dfs()
        neck, periph = _sample_nerve_dfs()
        per_np = pd.DataFrame({
            "pre_root_id": [int(ID_A), int(ID_A), int(ID_B), 0],
            "post_root_id": [int(ID_B), int(ID_B), int(ID_A), int(ID_A)],
            "neuropil": ["IntTct_L", "HTct_R", "IntTct_L", "IntTct_L"],
            "num_synapses": [4, 6, 3, 9],
        })
        payloads = {
            "neuron_information.parquet": _df_to_parquet_bytes(_sample_info_df()),
            "cell_ids_v2.parquet": _df_to_parquet_bytes(_sample_cells_df()),
            "proofread_first_pass.parquet": _df_to_parquet_bytes(pr1),
            "proofread_second_pass.parquet": _df_to_parquet_bytes(pr2),
            "neck_connective.parquet": _df_to_parquet_bytes(neck),
            "peripheral_nerves.parquet": _df_to_parquet_bytes(periph),
        }
        http_calls = []

        def fake_get(url, timeout=120, attempts=3, note="", progress_callback=None):
            http_calls.append(url)
            for name, blob in payloads.items():
                if url.endswith(name):
                    return blob
            return None

        range_calls = []

        def fake_range(url, dest, progress_callback=None, force=False):
            range_calls.append(url)
            per_np.to_parquet(dest, index=False)
            return Path(dest)

        monkeypatch.setattr(fpd, "http_get", fake_get)
        monkeypatch.setattr(fpd, "fetch_range_to_file", fake_range)

        dataset_dir = tmp_path / "datasets" / "fanc_v1816"
        progress_events = []
        ok = fpd.prepare_dataset_tables(
            "fanc",
            str(dataset_dir),
            project_root=tmp_path,
            progress_callback=lambda cur, tot, msg: progress_events.append(msg),
        )
        assert ok is True
        assert len(http_calls) == 6
        assert len(range_calls) == 1
        assert progress_events

        neurons = pd.read_parquet(
            dataset_dir / "fanc_v1816_allneurons_neuron_df.parquet"
        )
        assert len(neurons) == 7
        assert (dataset_dir / "fanc_v1816_allneurons_neuron_df.csv").exists()

        conns = pd.read_parquet(
            dataset_dir / "fanc_v1816_merged_connections.parquet"
        )
        assert len(conns) == 2
        ab = conns[(conns["bodyId_pre"] == ID_A) & (conns["bodyId_post"] == ID_B)]
        assert int(ab["weight"].iloc[0]) == 10
        assert ab["roi"].iloc[0] == "HTct_R|IntTct_L"

        roi_counts = pd.read_parquet(
            dataset_dir / "fanc_v1816_allneurons_roi_count_df.parquet"
        )
        assert list(roi_counts.columns) == ["bodyId", "roi", "pre", "post"]
        assert len(roi_counts) > 0

        # Second call reuses all existing outputs without hitting the network.
        http_calls.clear()
        range_calls.clear()
        assert fpd.prepare_dataset_tables(
            "fanc", str(dataset_dir), project_root=tmp_path
        ) is True
        assert http_calls == []
        assert range_calls == []

    def test_prepare_returns_false_on_download_failure(self, tmp_path, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("network offline")

        monkeypatch.setattr(fpd, "http_get", boom)
        dataset_dir = tmp_path / "datasets" / "fanc_v1816"
        assert fpd.prepare_dataset_tables(
            "fanc", str(dataset_dir), project_root=tmp_path
        ) is False

    def test_per_neuropil_download_keeps_range_resume_enabled(self, tmp_path, monkeypatch):
        seen_force = []

        def fake_range(url, dest, progress_callback=None, force=False, **kw):
            seen_force.append(force)
            pd.DataFrame({
                "pre_root_id": [int(ID_A)],
                "post_root_id": [int(ID_B)],
                "neuropil": ["IntTct_L"],
                "num_synapses": [5],
            }).to_parquet(dest, index=False)
            return dest

        monkeypatch.setattr(fpd, "fetch_range_to_file", fake_range)
        out = fpd.download_product("fanc_v1816", "per_neuropil", project_root=tmp_path)
        assert out is not None and out.exists()
        assert seen_force == [False]

    def test_prepare_rejects_unknown_release(self, tmp_path):
        with pytest.raises(ValueError):
            fpd.prepare_dataset_tables(
                "fanc_v999", str(tmp_path / "datasets" / "fanc_v999")
            )
