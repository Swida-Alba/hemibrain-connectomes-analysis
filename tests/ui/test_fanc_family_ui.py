"""UI-side standalone-FANC categorization, badges, and morphology guard tests.

Mirrors ``tests/ui/test_banc_family_ui.py`` for the third local-release family
(FANC: female adult ventral nerve cord, public CAVE snapshot v1816):

- ``_dataset_label_parts`` tags FANC with ``[FANC]`` and live status refresh
  updates its local status badge.
- ``_dataset_source_rank`` orders FANC after BANC.
- ``dataset_status_card`` renders FANC's own ``FANC`` badge (distinct colour)
  and shows ``viz: unavailable`` with the no-SWC-skeletons reason.
- ``progress_steps_for`` maps FANC Find-Similar runs to the 4-step cache
  protocol (via ``is_local_connectome_dataset``).
- Morphology Find Similar / Comparison selectors disable FANC with an explicit
  reason tooltip and exclude FANC from ``_cross_allowed_datasets``, while
  standard pathfinding / comparison selectors keep FANC enabled.
- Settings tab renders the FANC download card and setup guide, and excludes
  FANC from the NeuPrint download card.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nicegui import Client  # noqa: E402
from nicegui.page import page  # noqa: E402

from ui.components.page_progress import (  # noqa: E402
    METHOD_PROGRESS_STEPS,
    progress_steps_for,
)


# ---------------------------------------------------------------------------
# find_similar_morphology progress protocol
# ---------------------------------------------------------------------------

def _steps(source_key):
    return list(METHOD_PROGRESS_STEPS[("find_similar_morphology", source_key)])


def test_find_similar_progress_maps_fanc_to_cache_protocol():
    steps = progress_steps_for(
        "find_similar_morphology", context={"dataset": "fanc_v1816"})
    assert steps == _steps("cache")
    assert len(steps) == 4


def test_find_similar_progress_maps_bare_fanc_alias_identically():
    steps = progress_steps_for(
        "find_similar_morphology", context={"dataset": "fanc"})
    assert steps == _steps("cache")


# ---------------------------------------------------------------------------
# Labels, rank, and status refresh
# ---------------------------------------------------------------------------

def test_dataset_label_and_source_rank_for_fanc(tmp_path):
    from ui.components.common import (
        _dataset_label_parts,
        _dataset_source_rank,
        _invalidate_dataset_label_cache,
    )
    from ui.dataset_service import DatasetService

    svc = DatasetService()
    svc._datasets_dir = tmp_path / "datasets"
    svc._cache_dir = tmp_path / "cache"
    _invalidate_dataset_label_cache()

    parts = _dataset_label_parts("fanc_v1816", svc)
    assert parts[0] == "fanc_v1816"
    assert "[FANC]" in parts

    # Local tables flip the status tag to local.
    ds_dir = svc._datasets_dir / "fanc_v1816"
    ds_dir.mkdir(parents=True)
    (ds_dir / "fanc_v1816_allneurons_neuron_df.parquet").write_bytes(b"x")
    (ds_dir / "fanc_v1816_merged_connections.parquet").write_bytes(b"x")
    _invalidate_dataset_label_cache()
    parts_local = _dataset_label_parts("fanc_v1816", svc)
    assert "[FANC]" in parts_local
    assert "✓ local" in parts_local

    # Source rank order: NeuPrint < FAFB < BANC < FANC.
    assert (
        _dataset_source_rank("male-cns:v1.0")
        < _dataset_source_rank("flywire_FAFB_v783")
        < _dataset_source_rank("banc_v888")
        < _dataset_source_rank("fanc_v1816")
    )


def test_selector_status_refresh_updates_fanc_option(monkeypatch, tmp_path):
    import ui.dataset_service as ds_mod
    from ui.components.common import (
        dataset_selector,
        refresh_dataset_selector_statuses,
    )
    from ui.dataset_service import DatasetService

    svc = DatasetService()
    svc._datasets_dir = tmp_path / "datasets"
    svc._cache_dir = tmp_path / "cache"
    monkeypatch.setattr(ds_mod, "_dataset_service", svc)

    client = Client(page("/fanc-selector-status-refresh"))
    with client:
        selector = dataset_selector(datasets=["fanc_v1816"])

    assert "[FANC]" in selector.options["fanc_v1816"]
    assert "✓ local" not in selector.options["fanc_v1816"]

    ds_dir = svc._datasets_dir / "fanc_v1816"
    ds_dir.mkdir(parents=True)
    (ds_dir / "fanc_v1816_allneurons_neuron_df.parquet").write_bytes(b"x")
    (ds_dir / "fanc_v1816_merged_connections.parquet").write_bytes(b"x")

    refresh_dataset_selector_statuses(svc)
    assert "[FANC]" in selector.options["fanc_v1816"]
    assert "✓ local" in selector.options["fanc_v1816"]


# ---------------------------------------------------------------------------
# Dataset Availability source badge + viz unavailable chip
# ---------------------------------------------------------------------------

def _badges(client):
    return [
        el
        for el in client.elements.values()
        if type(el).__name__ == "Badge" and getattr(el, "text", "")
    ]


def test_availability_badge_labels_fanc_with_own_color_and_viz_unavailable(
    monkeypatch,
):
    import ui.dataset_service as ds_mod
    from ui.components.common import dataset_status_card
    from ui.dataset_service import CAP_UNAVAILABLE, DatasetInfo

    class _FakeService:
        def get_cached_availability(self):
            fanc = DatasetInfo(
                name="fanc_v1816",
                source="fanc",
                family="fanc",
                local_prepared=True,
                display_name="FANC v1816 (VNC)",
                visualization_state=CAP_UNAVAILABLE,
                visualization_source="no SWC skeletons in public release (meshes only)",
            )
            banc = DatasetInfo(
                name="banc_v888",
                source="banc",
                family="banc",
                local_prepared=True,
                display_name="BANC v888 (CNS)",
            )
            neuprint = DatasetInfo(
                name="male-cns:v1.0",
                source="neuprint",
                family="neuprint",
                available=True,
            )
            return {
                "fanc_v1816": fanc,
                "banc_v888": banc,
                "male-cns:v1.0": neuprint,
            }, None

    monkeypatch.setattr(ds_mod, "get_dataset_service", _FakeService)

    client = Client(page("/fanc-availability-badge"))
    with client:
        dataset_status_card()

    badges = _badges(client)
    texts = [b.text for b in badges]
    assert "FANC" in texts, texts
    assert "BANC" in texts, texts
    assert "NeuPrint" in texts, texts
    assert "viz: unavailable" in texts, texts

    fanc_badge = next(b for b in badges if b.text == "FANC")
    banc_badge = next(b for b in badges if b.text == "BANC")
    np_badge = next(b for b in badges if b.text == "NeuPrint")
    assert fanc_badge._props.get("color") != banc_badge._props.get("color")
    assert fanc_badge._props.get("color") != np_badge._props.get("color")


# ---------------------------------------------------------------------------
# Morphology selector disable_fanc + explicit reason; enabled elsewhere
# ---------------------------------------------------------------------------

def test_dataset_selectors_disable_fanc_only_when_requested():
    from ui.components.common import dataset_multi_selector, dataset_selector

    client = Client(page("/fanc-selector-disable-flag"))
    with client:
        enabled_single = dataset_selector(
            datasets=["male-cns:v1.0", "fanc_v1816"],
            show_local_status=False,
        )
        enabled_multi = dataset_multi_selector(
            datasets=["male-cns:v1.0", "fanc_v1816"],
            show_local_status=False,
        )
        disabled_single = dataset_selector(
            datasets=["male-cns:v1.0", "banc_v888", "fanc_v1816"],
            show_local_status=False,
            disable_banc=True,
            disable_fanc=True,
            group_recommended=True,
        )
        disabled_multi = dataset_multi_selector(
            datasets=["male-cns:v1.0", "fanc_v1816"],
            show_local_status=False,
            disable_fanc=True,
            group_recommended=True,
        )

    assert ":option-disable" not in enabled_single._props
    assert ":option-disable" not in enabled_multi._props

    assert ":option-disable" in disabled_single._props
    assert "fanc" in disabled_single._props[":option-disable"]
    assert "banc" in disabled_single._props[":option-disable"]
    assert "fanc_v1816" in disabled_single._drocat_disabled_datasets
    assert "fanc_v1816" in disabled_single._drocat_disabled_reasons
    assert "skeleton" in disabled_single._drocat_disabled_reasons["fanc_v1816"].lower()
    # Grouped option row carries the disable_reason for FANC.
    fanc_rows = [
        row for row in disabled_single._props["options"]
        if "fanc_v1816" in str(row.get("label", ""))
    ]
    assert fanc_rows and all(row.get("disable_reason") for row in fanc_rows)

    assert ":option-disable" in disabled_multi._props
    assert "fanc" in disabled_multi._props[":option-disable"]
    assert disabled_multi._drocat_disabled_datasets == ["fanc_v1816"]
    assert "mesh" in disabled_multi._drocat_disabled_reasons["fanc_v1816"].lower()


def test_morphology_tab_excludes_and_disables_fanc_with_reason():
    from ui.tabs.morphology import _cross_allowed_datasets, create_morphology_tab

    allowed = _cross_allowed_datasets()
    assert not any("fanc" in str(d).lower() for d in allowed)

    client = Client(page("/morphology-fanc-disabled"))
    with client:
        create_morphology_tab()

    find_selector = next(
        el for el in client.elements.values()
        if getattr(el, "_props", {}).get("label") == "Dataset"
    )
    comp_selector = next(
        el for el in client.elements.values()
        if getattr(el, "_props", {}).get("label") == "Datasets to compare"
    )
    assert "fanc" in str(find_selector._props.get(":option-disable", ""))
    assert "fanc_v1816" in getattr(find_selector, "_drocat_disabled_datasets", [])
    # Intra-dataset Morphology Comparison runs on FANC with a provisional
    # warning (matching BANC); only Find Similar disables FANC.
    assert "fanc" not in str(comp_selector._props.get(":option-disable", ""))

    find_warning = next(
        el for el in client.elements.values()
        if "FANC morphological similarity is deferred"
        in str(getattr(el, "text", ""))
    )
    assert find_warning.visible is False
    find_selector.set_value("fanc_v1816")
    assert find_warning.visible is True

    comp_warning = next(
        el for el in client.elements.values()
        if "FANC morphology comparison runs on wavefront"
        in str(getattr(el, "text", ""))
    )
    assert comp_warning.visible is False
    comp_selector.set_value(["fanc_v1816"])
    assert comp_warning.visible is True


# ---------------------------------------------------------------------------
# Settings tab: FANC download card, setup guide, and NeuPrint isolation
# ---------------------------------------------------------------------------

def test_settings_tab_has_fanc_download_card_and_excludes_from_neuprint():
    from ui.config import FANC_DATASETS, NEUPRINT_DATASETS
    from ui.tabs import settings as settings_module

    client = Client(page("/settings-fanc-card"))
    with client:
        settings_module.create_settings_tab()

    texts = [str(getattr(el, "text", "")) for el in client.elements.values()]
    assert "FANC Dataset Downloads (public bucket)" in texts

    selectors = [
        el for el in client.elements.values()
        if getattr(el, "_props", {}).get("label") == "Dataset"
    ]
    options_sets = [set(el.options) for el in selectors]
    assert any(opts == set(FANC_DATASETS) for opts in options_sets)
    neuprint_options = next(
        opts for opts in options_sets if "hemibrain:v1.2.1" in opts
    )
    assert neuprint_options == set(NEUPRINT_DATASETS)
    assert not set(FANC_DATASETS) & neuprint_options

    expansions = [
        str(el._props.get("label", ""))
        for el in client.elements.values()
        if type(el).__name__ == "Expansion"
    ]
    assert any("FANC v1816" in label for label in expansions), expansions


def test_settings_start_skeleton_pull_refuses_fanc_defensively(monkeypatch):
    """Even if the selector value is forced to FANC, start_skeleton_pull must
    refuse with the no-SWC-skeletons reason and never invoke SkeletonPuller."""
    import ui.skeleton_pull as skel_mod
    from ui.tabs import settings as settings_module

    started = []

    class _GuardSkeletonPuller:
        running = False

        @property
        def state(self):
            return {
                "running": False,
                "done": False,
                "cancelled": False,
                "cancel_requested": False,
                "error": None,
                "summary": None,
                "current": 0,
                "total": 0,
                "info": "",
            }

        def start(self, *args, **kwargs):
            started.append((args, kwargs))
            return True

        def cancel(self):
            pass

    monkeypatch.setattr(skel_mod, "SkeletonPuller", _GuardSkeletonPuller)

    client = Client(page("/settings-fanc-skeleton-guard"))
    with client:
        settings_module.create_settings_tab()

    neuprint_select = next(
        el for el in client.elements.values()
        if getattr(el, "_props", {}).get("label") == "Dataset"
        and "hemibrain:v1.2.1" in set(el.options)
    )
    skel_btn = next(
        el for el in client.elements.values()
        if type(el).__name__ == "Button"
        and "Skeleton" in str(getattr(el, "text", ""))
        and "Cancel" not in str(getattr(el, "text", ""))
    )

    # Programmatically force a FANC value and trigger the click listener.
    # Rebind rather than append: ``options`` is the same list object as the
    # module-level ``NEUPRINT_DATASETS`` (settings passes it straight into
    # ui.select), and appending to it leaked FANC into every later test.
    neuprint_select.options = [*neuprint_select.options, "fanc_v1816"]
    neuprint_select.value = "fanc_v1816"
    click_listener = next(
        listener
        for listener in skel_btn._event_listeners.values()
        if listener.type == "click"
    )
    with client:
        skel_btn._handle_event({"listener_id": click_listener.id, "args": []})

    assert started == []
    texts = [str(getattr(el, "text", "")) for el in client.elements.values()]
    assert any("On-demand per neuron (FANC)" in t for t in texts), texts
    assert any("native public meshes" in t for t in texts), texts


def test_visualization_tab_enables_fanc_and_defaults_synapses_to_skip():
    from ui.tabs.visualization import (
        banc_synapse_view_default,
        banc_synapse_warning,
        create_visualization_tab,
    )

    assert banc_synapse_view_default("fanc_v1816") == "skip"
    assert banc_synapse_warning("fanc_v1816", "skip") is None
    warn = banc_synapse_warning("fanc_v1816", "synapse")
    assert warn and "786 MB" in warn and "PRE-synaptic" in warn

    client = Client(page("/vis-fanc-enabled"))
    with client:
        create_visualization_tab()
    ds_select = next(
        el for el in client.elements.values()
        if getattr(el, "_props", {}).get("label") == "Dataset"
    )
    assert "fanc_v1816" not in getattr(ds_select, "_drocat_disabled_datasets", ())
