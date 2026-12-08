"""Hermetic tests for the FANC namespace in the cross-dataset type mapper.

FANC (``fanc_v1816``) is a release-local namespace whose identity labels use
MANC's systematic nomenclature.  Three evidence lanes are licensed
(FANC integration plan §D8):

* the universal same-name identity FANC <-> MANC;
* the BANC ``fanc_cell_type`` label column (direct evidence, ``auto:``
  values must resolve to a known FANC type);
* the MANC hub for FANC <-> male-cns (FANC type -> same-name MANC type ->
  ``mancType`` -> male-cns type).

Synthetic tables only; no network, no local dataset files.
"""

from pathlib import Path

import pytest

from comparison.cross_dataset_type_mapper import (
    BANC_LABEL_COLUMNS,
    BRIDGE_SOURCE_MAP,
    BRIDGE_STANDARD,
    DATASET_PRIORITY,
    DATASET_TO_TYPE_COL,
    ROUTE_MIDS,
    CrossDatasetTypeMapper,
    linker_evidence_tier,
)

MCNS = "male-cns:v1.0"
MANC = "manc:v1.2.1"
BANC = "banc_v888"
FANC = "fanc_v1816"


def _build_mapper(tmp_path: Path) -> CrossDatasetTypeMapper:
    v10 = tmp_path / "mcns_v10.csv"
    v10.write_text(
        "bodyId,type,flywireType,hemibrainType,mancType\n"
        "1,Shared,FwShared,HbShared,MnShared\n"
        "2,Other,FwOther,HbOther,MnOther\n",
        encoding="utf-8",
    )
    v09 = tmp_path / "mcns_v09.csv"
    v09.write_text(
        "bodyId,type,flywireType,hemibrainType,mancType\n"
        "101,Shared,FwShared,HbShared,MnShared\n",
        encoding="utf-8",
    )
    fafb = tmp_path / "fafb.csv"
    fafb.write_text(
        "bodyId,type,additional_type(s)\n"
        "f1,FType,\n"
        "f2,FwShared,\n",
        encoding="utf-8",
    )
    banc = tmp_path / "banc888.csv"
    banc.write_text(
        "bodyId,type,Alternative Cell Type(s),malecns_cell_type,"
        "malecns_match,fafb_cell_type,fafb_match,fanc_cell_type,fanc_match\n"
        "8881,T888,,Shared,1,FType,f1,FancLocal,9001\n"
        "8882,T888,,Shared,1,FType,f1,FancLocal,9001\n"
        "8883,TAuto,,Shared,1,FType,f1,auto:FancLocal,\n"
        "8884,TBadAuto,,Shared,1,FType,f1,auto:NotAFancType,\n"
        "8885,SameName,,,,,,,\n",
        encoding="utf-8",
    )
    # Release-local namespaces (MANC, FANC) are read from
    # ``<workspace>/datasets/<folder>/<folder>_allneurons_neuron_df.csv``.
    datasets = tmp_path / "datasets"
    (datasets / "manc_v1_2_1").mkdir(parents=True)
    (datasets / "manc_v1_2_1" / "manc_v1_2_1_allneurons_neuron_df.csv").write_text(
        "bodyId,type\n"
        "m1,MnShared\n"
        "m2,MnOther\n"
        "m3,FancOnlyShared\n"
        "m4,MancLocal\n",
        encoding="utf-8",
    )
    (datasets / "fanc_v1816").mkdir(parents=True)
    (datasets / "fanc_v1816" / "fanc_v1816_allneurons_neuron_df.csv").write_text(
        "bodyId,type\n"
        "9001,FancLocal\n"
        "9002,MnShared\n"
        "9003,FancOnlyShared\n"
        "9004,FancUnshared\n"
        "9005,SameName\n",
        encoding="utf-8",
    )
    mapper = CrossDatasetTypeMapper(
        workspace_path=str(tmp_path),
        neuron_df_path=str(v10),
        mcns_v09_neuron_df_path=str(v09),
        flywire_neuron_df_paths={
            "flywire_FAFB_v783": str(fafb),
            BANC: str(banc),
        },
        verbose=False,
    )
    assert mapper.load() is True
    return mapper


# ---------------------------------------------------------------------------
# registry: the namespace and its lanes are licensed
# ---------------------------------------------------------------------------

def test_fanc_is_a_registered_release_local_namespace():
    assert DATASET_PRIORITY[-1] == FANC
    assert DATASET_TO_TYPE_COL[FANC] == "type"


def test_fanc_cell_type_is_a_licensed_banc_label_lane():
    assert "fanc_cell_type" in BANC_LABEL_COLUMNS
    for banc in ("banc_v626", BANC):
        assert BRIDGE_SOURCE_MAP[(banc, "fanc_cell_type")] == {FANC}
        assert BRIDGE_STANDARD[(banc, FANC)] == (("fanc_cell_type", banc),)


def test_manc_is_the_licensed_intermediate_to_male_cns():
    # MANC is the licensed intermediate for FANC <-> male-cns in both curated
    # and full-map scopes; crosswalk_route_licensed honors ROUTE_MIDS so the
    # FANC -> (same-name) -> MANC -> (mancType) -> male-cns bridge works in
    # curated scope (aligning FANC partner types with MANC/MCNS/BANC).
    assert ROUTE_MIDS[frozenset({FANC, MCNS})] == {"manc:v1.0", MANC}
    # FANC is never a connector between unrelated endpoints, and no other
    # pair gained a FANC intermediate.
    assert all(
        FANC not in mids
        for pair, mids in ROUTE_MIDS.items()
        if FANC not in pair)


def test_evidence_tiers_for_the_fanc_lane():
    assert linker_evidence_tier("fanc_cell_type", "FancLocal") == \
        "direct curated label"
    assert linker_evidence_tier("fanc_cell_type", "auto:FancLocal") == \
        "direct auto label"


def test_banc_rows_never_connect_fanc_to_another_endpoint():
    # Every licensed edge that lands in FANC starts on a BANC row's
    # fanc_cell_type — nothing routes through FANC to a third dataset.
    landing = {home for (home, column), targets in BRIDGE_SOURCE_MAP.items()
               if FANC in targets and column != "type"}
    assert landing == {"banc_v626", BANC}


# ---------------------------------------------------------------------------
# names
# ---------------------------------------------------------------------------

def _bare_mapper() -> CrossDatasetTypeMapper:
    mapper = CrossDatasetTypeMapper.__new__(CrossDatasetTypeMapper)
    mapper._unsupported_dataset_warnings = set()
    return mapper


@pytest.mark.parametrize("name", ["fanc", "FANC", "fanc-v1816", "fanc:v1816", FANC])
def test_fanc_names_normalize_to_the_release(name):
    mapper = _bare_mapper()
    assert mapper._normalize_dataset_name(name) == FANC
    assert mapper._get_type_mapping_key(name) == FANC


def test_explicit_unknown_release_stays_native():
    mapper = _bare_mapper()
    assert mapper._get_type_mapping_key("fanc_v999") == "fanc_v999"


def test_short_code_and_full_name():
    mapper = _bare_mapper()
    assert mapper._get_base_dataset_short_code(FANC) == "A"
    assert mapper._get_base_dataset_short_code("fanc_v999") == "A"
    assert mapper.get_dataset_full_name(FANC) == "FANC v1816"


# ---------------------------------------------------------------------------
# resolution on synthetic tables
# ---------------------------------------------------------------------------

def test_fanc_type_universe_is_loaded_from_its_own_table(tmp_path):
    mapper = _build_mapper(tmp_path)
    assert FANC in mapper._type_mappings
    assert {"FancLocal", "MnShared", "FancOnlyShared", "FancUnshared"} <= \
        mapper._dataset_types[FANC]


def _decide(mapper, type_name, source, target, **scope):
    decision = mapper.get_mapping_decision(type_name, source, target, **scope)
    return decision["status"], decision["target_types"]


def test_same_name_identity_between_fanc_and_manc(tmp_path):
    mapper = _build_mapper(tmp_path)
    # Same-name identity is bridge-DERIVED evidence: status ``bridged``, with
    # the reached name as the single target, in both directions.
    assert _decide(mapper, "MnShared", FANC, MANC) == ("bridged", ["MnShared"])
    assert _decide(mapper, "MnShared", MANC, FANC) == ("bridged", ["MnShared"])
    # a name both releases carry although the male-cns crosswalk lacks it
    assert _decide(mapper, "FancOnlyShared", FANC, MANC) == (
        "bridged", ["FancOnlyShared"])
    assert _decide(mapper, "FancOnlyShared", MANC, FANC) == (
        "bridged", ["FancOnlyShared"])
    # no shared name -> no mapping
    assert _decide(mapper, "FancUnshared", FANC, MANC) == ("unmapped", [])
    assert _decide(mapper, "MancLocal", MANC, FANC) == ("unmapped", [])


def test_legacy_single_target_lookup_sees_curated_lanes_only(tmp_path):
    # ``get_mapped_type`` is the compatibility API: it reads the curated
    # tables, so it answers for the BANC label lane but not for a walk-derived
    # same-name identity (true of every non-FAFB/BANC pair today).
    mapper = _build_mapper(tmp_path)
    assert mapper.get_mapped_type("T888", BANC, FANC) == "FancLocal"
    assert mapper.get_mapped_type("MnShared", FANC, MANC) is None


def test_manc_hub_reaches_male_cns_in_curated_and_full_scopes(tmp_path):
    mapper = _build_mapper(tmp_path)
    # FANC MnShared --same-name--> MANC MnShared --mancType--> MCNS Shared.
    # Because ROUTE_MIDS licenses MANC for FANC <-> male-cns, the curated walk
    # derives this bridge directly (and full-map corroborates it).
    assert _decide(mapper, "MnShared", FANC, MCNS) == ("bridged", ["Shared"])
    status, targets = _decide(mapper, "MnShared", FANC, MCNS, route_scope="full")
    assert (status, targets) == ("bridged", ["Shared"])
    full = mapper.get_mapping_decision(
        "MnShared", FANC, MCNS, route_scope="full")
    assert "Shared" in full["full_map"]["corroborated"]
    mids = full["full_map"]["mids"]
    assert {"manc:v1.0", MANC} <= set(mids)
    # a FANC-only name has no male-cns counterpart in either scope
    assert _decide(mapper, "FancUnshared", FANC, MCNS) == ("unmapped", [])
    assert _decide(mapper, "FancUnshared", FANC, MCNS, route_scope="full") == (
        "unmapped", [])


def test_male_cns_to_fanc_curated_and_full_scope_connectors(tmp_path):
    mapper = _build_mapper(tmp_path)
    # Curated scope walks the licensed MANC hub directly: Shared -> MnShared.
    assert _decide(mapper, "Shared", MCNS, FANC) == ("bridged", ["MnShared"])
    # Full-map scope ALSO discovers the BANC label lane (Shared -> T888 ->
    # FancLocal) alongside the curated MANC hub (MnShared), yielding fail-closed
    # split evidence with both provenances.
    decision = mapper.get_mapping_decision(
        "Shared", MCNS, FANC, route_scope="full")
    assert decision["status"] == "valid_split_evidence"
    assert decision["target_types"] == ["FancLocal", "MnShared"]
    assert decision["target_type"] is None
    assert decision["target_provenance"]["MnShared"] == {"route": "curated"}
    assert decision["target_provenance"]["FancLocal"] == {
        "route": "transitive via banc_v888",
        "mid": "banc_v888",
        "via_type": "T888",
    }
    # a male-cns type with no route into FANC stays unmapped in both scopes
    assert _decide(mapper, "Other", MCNS, FANC) == ("unmapped", [])
    assert _decide(mapper, "Other", MCNS, FANC, route_scope="full") == (
        "unmapped", [])


def test_fanc_partner_canonicalization_aligns_with_manc_and_mcns(tmp_path):
    from comparison.type_resolver import expand_profile_types

    mapper = _build_mapper(tmp_path)
    assert mapper.get_canonical_type("MnShared", FANC) == "Shared"
    assert mapper.get_canonical_type("MnShared", MANC) == "Shared"
    assert mapper.get_canonical_type("MnShared_L", FANC) == "Shared_L"
    assert mapper.get_canonical_type("FancUnshared", FANC) == "FancUnshared"

    fanc_exp = expand_profile_types(mapper, {"MnShared": 25.0}, FANC, None)
    manc_exp = expand_profile_types(mapper, {"MnShared": 25.0}, MANC, None)
    assert fanc_exp.canonical == {"Shared": 25.0}
    assert manc_exp.canonical == {"Shared": 25.0}

    merge_map = mapper.get_merge_mapping_for_types(
        ["FANC_MnShared", "MANC_MnShared"]
    )
    assert merge_map["FANC_MnShared"] == merge_map["MANC_MnShared"] == "Shared(MnShared)"


def test_coverage_index_retains_fanc_cell_type(tmp_path):
    import polars as pl
    from ui.neuron_index import _metadata_coverage_index

    path = tmp_path / "banc_v888_allneurons_neuron_df.parquet"
    pl.DataFrame({
        "bodyId": ["8881", "8882"],
        "type": ["T888", "T888"],
        "fanc_cell_type": ["FancLocal", "FancLocal"],
    }).write_parquet(path)
    idx = _metadata_coverage_index(BANC, path)
    assert idx is not None
    assert "fanc_cell_type" in idx.columns


def test_banc_label_lane_lands_in_fanc(tmp_path):
    mapper = _build_mapper(tmp_path)
    assert mapper.get_mapped_type("T888", BANC, FANC) == "FancLocal"
    provenance = mapper._bridge_provenance[(BANC, "T888", FANC)]
    assert provenance["column"] == "fanc_cell_type"
    assert provenance["votes"] == {"FancLocal": 2}


def test_banc_auto_labels_must_name_a_known_fanc_type(tmp_path):
    mapper = _build_mapper(tmp_path)
    # ``auto:`` is a provenance tier: a stripped machine label that names a
    # current FANC type participates; an unknown generated token does not.
    assert mapper.get_mapped_type("TAuto", BANC, FANC) == "FancLocal"
    assert mapper.get_mapped_type("TBadAuto", BANC, FANC) is None


def test_banc_same_name_row_maps_to_fanc_by_identity(tmp_path):
    # No label cell on this row: the universal same-name identity reaches
    # FANC through the derivation walk (status ``bridged``).
    mapper = _build_mapper(tmp_path)
    assert _decide(mapper, "SameName", BANC, FANC) == ("bridged", ["SameName"])
    assert _decide(mapper, "SameName", FANC, BANC) == ("bridged", ["SameName"])


def test_fanc_never_bridges_banc_to_a_third_dataset(tmp_path):
    mapper = _build_mapper(tmp_path)
    # T888's fanc_cell_type names FancLocal, which no male-cns type shares;
    # the FANC lane must not manufacture a BANC <-> MCNS route through it.
    assert mapper.get_mapped_type("FancLocal", BANC, MCNS) is None
