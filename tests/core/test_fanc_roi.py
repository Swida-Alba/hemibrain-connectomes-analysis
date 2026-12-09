"""ROI plumbing for a release whose neuropil names use ``_L`` / ``_R``.

FANC is the first standalone local release that ships ROI data (42 neuropils
named like ``IntTct_L`` / ``IntTct_R``), and three code paths assumed either
no ROI table or the neuPrint ``(L)`` / ``(R)`` spelling (FANC integration
plan, Phase C):

* ``comparison_analyzer._fetch_local_metadata`` read a long-form ROI table
  (``bodyId, roi, pre, post``) as if it were wide (one column per ROI);
* ``roi_screening._flip_roi`` mirrored only ``(L)`` / ``(R)``;
* ``ui.roi_options._HEMISPHERE_SUFFIX`` stripped only ``(L)`` / ``(R)``.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from comparison.comparison_analyzer import ComparisonAnalyzer  # noqa: E402
from comparison.comparison_parameters import ComparisonParameters  # noqa: E402
from roi_screening import _flip_roi, mirror_permutation  # noqa: E402

FANC = "fanc_v1816"


def _analyzer(tmp_path, dataset=FANC):
    params = ComparisonParameters(
        datasets=[dataset], source_neurons=["Src"], target_neurons=["Tgt"],
        max_interlayer=1, thresholds=[1, 3], output_folder=str(tmp_path),
        auto_type_mapping=False, verbose=False)
    analyzer = ComparisonAnalyzer(params, verbose=False)
    safe = analyzer.parameters._sanitize_name(dataset)
    return analyzer, tmp_path / safe, safe


# ---------------------------------------------------------------------------
# side suffixes: both spellings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name,mirror", [
    ("IntTct_L", "IntTct_R"), ("IntTct_R", "IntTct_L"),
    ("AL(L)", "AL(R)"), ("AL(R)", "AL(L)"),
    # midline / unsided names are fixed points
    ("ANm", "ANm"), ("IntTct", "IntTct"), ("ME_L_col_36_28", "ME_L_col_36_28"),
])
def test_flip_roi_mirrors_both_side_spellings(name, mirror):
    assert _flip_roi(name) == mirror
    assert _flip_roi(_flip_roi(name)) == name


def test_mirror_permutation_pairs_underscored_neuropils():
    # a lateral neuropil maps onto its opposite-side partner; an unsided
    # (midline) name is its own mirror point.
    rois = ["IntTct_L", "IntTct_R", "ANm", "HTct_R", "HTct_L"]
    assert mirror_permutation(rois).tolist() == [1, 0, 2, 4, 3]


def test_without_hemisphere_suffix_handles_both_spellings():
    from ui.roi_options import _without_hemisphere_suffix

    strip = _without_hemisphere_suffix
    assert strip("IntTct_L") == strip("IntTct_R") == "IntTct"
    assert strip("AL(L)") == strip("AL(R)") == "AL"
    # inner side letters and unsided names are untouched
    assert strip("ANm") == "ANm"
    assert strip("ME_L_col_36_28") == "ME_L_col_36_28"
    assert strip("LegNp(T1)(L)") == "LegNp(T1)"


# ---------------------------------------------------------------------------
# long-form ROI table through the local-metadata reader
# ---------------------------------------------------------------------------

def test_local_metadata_reads_a_long_form_roi_table(tmp_path, monkeypatch):
    analyzer, folder, safe = _analyzer(tmp_path)
    folder.mkdir()
    pd.DataFrame({"bodyId": ["1", "2", "3"], "type": ["Src", "Tgt", "Unknown"],
                  "pre": [10, 4, 0], "post": [5, 9, 1]}).to_csv(
        folder / f"{safe}_allneurons_neuron_df.csv", index=False)
    pd.DataFrame({
        "bodyId": ["1", "1", "2", "2", "3"],
        "roi": ["IntTct_L", "IntTct_R", "IntTct_L", "unassigned", "HTct_R"],
        "pre": [10, 0, 4, 1, 0],
        "post": [5, 2, 9, 0, 1],
    }).to_parquet(folder / f"{safe}_allneurons_roi_count_df.parquet", index=False)
    monkeypatch.setattr(analyzer, "_get_datasets_folder", lambda: str(tmp_path))

    md = analyzer._fetch_local_metadata(FANC)
    coverage = md["roi_coverage"]
    # every neuropil the table names is listed, including 'unassigned'
    assert coverage["roi_list"] == ["HTct_R", "IntTct_L", "IntTct_R", "unassigned"]
    assert coverage["roi_count"] == 4
    # one neuron per ROI: neuron 3 (Unknown) is still a neuron of the table
    assert coverage["neuron_counts_per_roi"] == {
        "HTct_R": 1, "IntTct_L": 2, "IntTct_R": 1, "unassigned": 1}
    assert md["source"] == "local"
    assert md["neuron_counts"]["typed"] == 2


def test_local_metadata_still_reads_a_wide_form_roi_table(tmp_path, monkeypatch):
    analyzer, folder, safe = _analyzer(tmp_path)
    folder.mkdir()
    pd.DataFrame({"type": ["Src", "Tgt"], "pre": [50, 40], "post": [30, 20]}
                 ).to_csv(folder / f"{safe}_allneurons_neuron_df.csv", index=False)
    pd.DataFrame({"bodyId": [1, 2], "AL": [1, 0], "OL": [0, 1]}).to_csv(
        folder / f"{safe}_allneurons_roi_count_df.csv", index=False)
    monkeypatch.setattr(analyzer, "_get_datasets_folder", lambda: str(tmp_path))

    md = analyzer._fetch_local_metadata(FANC)
    assert sorted(md["roi_coverage"]["roi_list"]) == ["AL", "OL"]
    assert md["roi_coverage"]["neuron_counts_per_roi"] == {"AL": 1, "OL": 1}


def test_local_metadata_without_a_roi_table_reports_none(tmp_path, monkeypatch):
    analyzer, folder, safe = _analyzer(tmp_path)
    folder.mkdir()
    pd.DataFrame({"bodyId": ["1"], "type": ["Src"], "post": [3]}).to_csv(
        folder / f"{safe}_allneurons_neuron_df.csv", index=False)
    monkeypatch.setattr(analyzer, "_get_datasets_folder", lambda: str(tmp_path))
    md = analyzer._fetch_local_metadata(FANC)
    assert md["roi_coverage"]["roi_list"] == []
    assert md["roi_coverage"]["roi_count"] == 0


# ---------------------------------------------------------------------------
# the draft-scope coverage note, in both readers
# ---------------------------------------------------------------------------

def test_coverage_note_states_the_draft_scope_in_both_readers(tmp_path):
    import statvis as sv

    analyzer, _folder, _safe = _analyzer(tmp_path)
    for note in (sv._get_coverage_notes(FANC),
                 analyzer._get_coverage_notes(FANC)):
        assert "Female adult nerve cord" in note
        assert "community draft" in note
        assert "v1816" in note


def test_roi_profile_store_builds_from_fanc_string_bodyid_tables(tmp_path, monkeypatch):
    import json
    import roi_screening

    ds_dir = tmp_path / "datasets" / FANC
    ds_dir.mkdir(parents=True)
    pd.DataFrame({
        "bodyId": ["648518346514740167", "648518346489643212"],
        "type": ["FETi", "SETi"],
        "pre": [10, 5],
        "post": [4, 8],
    }).to_parquet(ds_dir / f"{FANC}_allneurons_neuron_df.parquet", index=False)
    pd.DataFrame({
        "bodyId": ["648518346514740167", "648518346514740167", "648518346489643212"],
        "roi": ["IntTct_L", "IntTct_R", "IntTct_L"],
        "pre": [7, 3, 5],
        "post": [2, 2, 8],
    }).to_parquet(ds_dir / f"{FANC}_allneurons_roi_count_df.parquet", index=False)
    (ds_dir / f"{FANC}_metadata.json").write_text(
        json.dumps({"roi_coverage": {"roi_list": ["IntTct_L", "IntTct_R"]}}),
        encoding="utf-8",
    )

    def _forbid_backfill(*a, **k):
        raise AssertionError("local FANC release must never call NeuPrint backfill")

    monkeypatch.setattr(roi_screening, "backfill_dataset_metadata", _forbid_backfill)
    assert roi_screening._dataset_folder("fanc") == FANC
    assert roi_screening.validate_primary_rois(["IntTct_L", "IntTct_R"], "fanc", str(tmp_path))

    store = roi_screening.RoiProfileStore("fanc", project_root=str(tmp_path)).build()
    assert store.rois == ["IntTct_L", "IntTct_R"]
    assert store.bodyIds.tolist() == [648518346489643212, 648518346514740167]
    assert store.pre.shape == (2, 2)


def test_roi_profile_store_missing_table_names_fanc_converter(tmp_path):
    import roi_screening

    with pytest.raises(roi_screening.RoiScreeningUnavailable, match="FANC_file_converter"):
        roi_screening.RoiProfileStore(FANC, project_root=str(tmp_path)).build()


def test_comparison_analyzer_writes_root_fanc_draft_note_idempotently(tmp_path):
    analyzer, _folder, _safe = _analyzer(tmp_path, dataset=FANC)
    analyzer._write_fanc_draft_note()
    analyzer._write_fanc_draft_note()
    notes_path = Path(analyzer.parameters.full_output_path) / "user_warning_notes.txt"
    assert notes_path.exists()
    text = notes_path.read_text(encoding="utf-8")
    assert text.count("[FANC draft reconstruction]") == 1


def test_coverage_notes_of_other_families_are_unchanged():
    import statvis as sv

    assert sv._get_coverage_notes("banc_v888") == "Full brain and VNC connectome."
    assert sv._get_coverage_notes("manc:v1.2.3") == \
        "Male adult nerve cord (VNC) connectome."
