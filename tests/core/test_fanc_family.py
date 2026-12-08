"""FANC family identity: the public FANC release is a local-release dataset.

FANC (the female adult nerve cord connectome) is analyzed from the public
CAVE snapshot in its release bucket, exactly like standalone BANC — never
through FlyWire/Codex or neuPrint.  These tests pin the family predicate,
the canonical name, and every name-derived helper that decides where FANC
data lives (folder, cache, neuron index) before any FANC data exists.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flywire_ids import (
    dataset_folder,
    is_banc_dataset,
    is_fafb_dataset,
    is_fanc_dataset,
    is_flywire_dataset,
    is_local_connectome_dataset,
    neuprint_dataset_name,
    resolve_flywire_dataset_dir,
)
from neuron_index_builder import dataset_identifier_from_folder
from utils.naming_utils import (
    DEFAULT_FANC_RELEASE,
    canonical_dataset_name,
    dataset_abbrev,
    dataset_version,
)


class TestPredicates:
    def test_fanc_token_matches_only_fanc(self):
        assert is_fanc_dataset("fanc_v1816")
        assert is_fanc_dataset("FANC")
        assert is_fanc_dataset(" fanc ")
        for other in ("banc_v888", "flywire_FAFB_v783", "male-cns:v1.0",
                      "hemibrain:v1.2.1", "manc:v1.2.3", "", None):
            assert not is_fanc_dataset(other), other

    def test_fanc_is_not_fafb_banc_or_flywire(self):
        for name in ("fanc_v1816", "fanc"):
            assert not is_fafb_dataset(name), name
            assert not is_banc_dataset(name), name
            assert not is_flywire_dataset(name), name

    def test_fanc_is_a_local_connectome_dataset(self):
        assert is_local_connectome_dataset("fanc_v1816")
        assert is_local_connectome_dataset("fanc")
        assert not is_local_connectome_dataset("hemibrain:v1.2.1")

    def test_neuprint_boundary_keeps_the_release_identifier(self):
        # ``fanc_v1816`` must never be rewritten to a neuPrint-style
        # ``fanc:v1.816``: FANC has no neuPrint release.
        assert neuprint_dataset_name("fanc_v1816") == "fanc_v1816"
        assert neuprint_dataset_name("hemibrain_v1_2_1") == "hemibrain:v1.2.1"


class TestCanonicalName:
    def test_bare_and_dash_forms_fold_to_the_default_release(self):
        assert canonical_dataset_name("fanc") == f"fanc_{DEFAULT_FANC_RELEASE}"
        assert canonical_dataset_name("FANC") == "fanc_v1816"
        assert canonical_dataset_name("fanc-v1816") == "fanc_v1816"
        assert canonical_dataset_name("fanc_v1816") == "fanc_v1816"

    def test_version_token_is_read_from_the_release_name(self):
        assert dataset_version("fanc_v1816") == "v1816"

    def test_unknown_release_spelling_is_left_for_the_data_module(self):
        # ``reject_unknown_fanc_release`` owns release validation; the
        # canonicalizer never silently retargets an explicit version.
        assert canonical_dataset_name("fanc_v999") == "fanc_v999"

    def test_colon_form_passes_through_like_banc(self):
        assert canonical_dataset_name("fanc:v1816") == "fanc:v1816"

    def test_other_families_are_untouched(self):
        assert canonical_dataset_name("banc") == "banc_v626"
        assert canonical_dataset_name("flywire_BANC_v888") == "banc_v888"
        assert canonical_dataset_name("flywire_FAFB_v783") == "flywire_FAFB_v783"
        assert canonical_dataset_name("male-cns:v1.0") == "male-cns:v1.0"
        assert canonical_dataset_name("") == ""
        assert canonical_dataset_name(None) == ""


class TestFoldersAndIdentifiers:
    def test_folder_name(self):
        assert dataset_folder("fanc") == "fanc_v1816"
        assert dataset_folder("fanc:v1816") == "fanc_v1816"
        assert dataset_folder("fanc_v1816") == "fanc_v1816"

    def test_folder_identifier_is_not_rewritten_to_a_neuprint_name(self):
        # Regression: ``fanc_v1816`` matches the versioned-folder pattern
        # that turns ``male-cns_v1_0`` into ``male-cns:v1.0``.
        assert dataset_identifier_from_folder("fanc_v1816") == "fanc_v1816"
        assert dataset_identifier_from_folder("banc_v888") == "banc_v888"
        assert dataset_identifier_from_folder("male-cns_v1_0") == "male-cns:v1.0"

    def test_dataset_dir_resolves_from_the_bare_alias(self, tmp_path):
        (tmp_path / "datasets" / "fanc_v1816").mkdir(parents=True)
        assert (resolve_flywire_dataset_dir(tmp_path, "fanc")
                == tmp_path / "datasets" / "fanc_v1816")
        assert resolve_flywire_dataset_dir(tmp_path, "fanc_v999") is None


class TestDisplayCodes:
    def test_abbreviation(self):
        assert dataset_abbrev("fanc_v1816") == "FANC"

    def test_single_character_code_is_unique(self):
        from comparison.comparison_parameters import ComparisonParameters

        codes = ComparisonParameters.DATASET_SHORT_CODES
        assert codes["fanc"] == "A"
        assert sorted(codes.values()).count("A") == 1

    def test_nickname(self):
        from comparison.comparison_parameters import ComparisonParameters

        assert (ComparisonParameters.DEFAULT_DISPLAY_NICKNAMES["fanc"]
                == "FANC")

    def test_canonical_source_rank_orders_fanc_after_banc(self):
        from comparison.comparison_parameters import canonical_source_rank

        assert (canonical_source_rank("fanc_v1816")
                > canonical_source_rank("banc_v888")
                > canonical_source_rank("manc:v1.2.1")
                > canonical_source_rank("flywire_FAFB_v783")
                > canonical_source_rank("male-cns:v1.0"))

    def test_hover_dataset_order_ends_with_fanc(self):
        import comparison.display_labels as dl

        assert dl.DATASET_ORDER[-1] == "fanc_v1816"
        assert dl._dataset_rank("fanc_v1816", None) > dl._dataset_rank("manc:v1.0", None)


class TestDatasetConfig:
    def test_fanc_is_classified_as_its_own_local_family(self):
        from comparison.dataset_config import DatasetConfig

        config = DatasetConfig.from_string("fanc_v1816")
        assert config.is_fanc and config.is_local
        assert not config.is_neuprint
        assert not config.is_banc and not config.is_fafb and not config.is_flywire
        assert "type='fanc'" in repr(config)
        assert config.to_dict()["is_fanc"] is True

    def test_existing_families_are_unchanged(self):
        from comparison.dataset_config import DatasetConfig

        assert not DatasetConfig.from_string("banc_v888").is_fanc
        assert not DatasetConfig.from_string("flywire_FAFB_v783").is_fanc
        assert not DatasetConfig.from_string("hemibrain:v1.2.1").is_fanc


class TestStorageFamily:
    def test_fanc_caches_are_classified_as_offline_rebuildable(self):
        import storage_inventory

        assert storage_inventory._dataset_family("fanc_v1816") == "fanc"
        assert "connections" in storage_inventory._REBUILD_NOTES["fanc"]
        assert storage_inventory._dataset_family("banc_v888") == "banc"
        assert storage_inventory._dataset_family("male-cns_v1_0") == "neuprint"
