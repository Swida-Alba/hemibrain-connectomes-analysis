"""Hermetic tests for ``ui.fanc_pull`` (FancPuller, level status, stall note).

Modelled on the BANC puller tests in ``tests/ui/test_codex_pull.py``. Every
test monkeypatches ``FANC_file_converter`` (and ``fanc_public_data`` when
needed) via ``sys.modules`` so no real bucket download occurs and
``datasets/fanc_v1816/`` is not required to exist.
"""

import sys
import threading
import types
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def _install_stub_converter(
    monkeypatch,
    *,
    ensure_fn=None,
    build_cache_fn=None,
    reject_fn=None,
):
    stub_conv = types.ModuleType("FANC_file_converter")
    # The real converter takes an optional progress_callback(current, total,
    # info); the puller passes one so the card shows byte-level download
    # progress.
    stub_conv.ensure_fanc_data = ensure_fn or (
        lambda dataset, dataset_dir, progress_callback=None: True)
    stub_conv.build_connection_cache_from_tables = build_cache_fn or (
        lambda dataset_dir, cache_dir=None: True
    )
    monkeypatch.setitem(sys.modules, "FANC_file_converter", stub_conv)

    stub_pub = types.ModuleType("fanc_public_data")
    stub_pub.BUCKET_HTTP_BASE = (
        "https://storage.googleapis.com/lee-lab_female-adult-nerve-cord"
    )
    stub_pub.CAVE_RELEASE = "v1816"
    stub_pub.reject_unknown_fanc_release = reject_fn or (lambda dataset: None)
    monkeypatch.setitem(sys.modules, "fanc_public_data", stub_pub)
    return stub_conv, stub_pub


def test_fanc_puller_runs_necessary_level_and_reports_progress(
    monkeypatch, tmp_path
):
    """FancPuller.start runs ensure_fanc_data then build_connection_cache."""
    from ui.fanc_pull import FancPuller, LEVEL_NECESSARY

    calls = []
    seen_progress = []

    def fake_ensure(dataset, dataset_dir, progress_callback=None):
        calls.append(("ensure", dataset, Path(dataset_dir)))
        # Mirror the real converter: byte progress while a product downloads.
        progress_callback(
            67_108_864, 190_593_223, "Downloading FANC per-neuropil connections...")
        seen_progress.append(puller.state)
        return True

    def fake_build_cache(dataset_dir, cache_dir=None):
        calls.append(("cache", Path(dataset_dir), Path(cache_dir)))
        return True

    _install_stub_converter(
        monkeypatch, ensure_fn=fake_ensure, build_cache_fn=fake_build_cache
    )

    puller = FancPuller()
    assert puller.start("fanc_v1816", [LEVEL_NECESSARY], project_root=tmp_path)
    puller._thread.join(timeout=10)
    assert not puller._thread.is_alive()

    # the converter's byte progress reached the puller state mid-download
    assert seen_progress and seen_progress[0]["current"] == 67_108_864
    assert seen_progress[0]["total"] == 190_593_223
    assert seen_progress[0]["info"].startswith("Downloading FANC per-neuropil")

    state = puller.state
    assert state["done"] is True
    assert state["running"] is False
    assert state["error"] is None
    assert state["cancelled"] is False
    assert state["current"] == 2
    assert state["total"] == 2
    assert state["summary"]["completed"] == [LEVEL_NECESSARY]
    assert [c[0] for c in calls] == ["ensure", "cache"]
    assert calls[0][1] == "fanc_v1816"
    assert calls[0][2] == tmp_path / "datasets" / "fanc_v1816"
    assert calls[1][1] == tmp_path / "datasets" / "fanc_v1816"
    assert calls[1][2] == tmp_path / "cache" / "fanc_v1816"


def test_fanc_puller_errors_when_ensure_or_cache_fails(monkeypatch, tmp_path):
    from ui.fanc_pull import FancPuller, LEVEL_NECESSARY

    _install_stub_converter(
        monkeypatch, ensure_fn=lambda d, p, progress_callback=None: False)
    puller = FancPuller()
    assert puller.start("fanc_v1816", [LEVEL_NECESSARY], project_root=tmp_path)
    puller._thread.join(timeout=10)
    state = puller.state
    assert state["done"] is True
    assert state["error"] and "did not complete" in state["error"]

    _install_stub_converter(
        monkeypatch,
        ensure_fn=lambda d, p, progress_callback=None: True,
        build_cache_fn=lambda d, c=None: False,
    )
    puller2 = FancPuller()
    assert puller2.start("fanc_v1816", [LEVEL_NECESSARY], project_root=tmp_path)
    puller2._thread.join(timeout=10)
    state2 = puller2.state
    assert state2["done"] is True
    assert state2["error"] and "cache build did not complete" in state2["error"]


def test_fanc_puller_cancel_and_single_run_guard(monkeypatch, tmp_path):
    """Cancelling during ensure_fanc_data skips the cache build cleanly."""
    from ui.fanc_pull import FancPuller, LEVEL_NECESSARY

    entered = threading.Event()
    release = threading.Event()
    cache_called = []

    def slow_ensure(dataset, dataset_dir, progress_callback=None):
        entered.set()
        release.wait(timeout=5)
        return True

    def track_cache(dataset_dir, cache_dir=None):
        cache_called.append(True)
        return True

    _install_stub_converter(
        monkeypatch, ensure_fn=slow_ensure, build_cache_fn=track_cache
    )

    puller = FancPuller()
    assert puller.start("fanc_v1816", [LEVEL_NECESSARY], project_root=tmp_path)
    assert entered.wait(timeout=5)
    # Concurrent start is refused while running.
    assert puller.start("fanc_v1816", [LEVEL_NECESSARY], project_root=tmp_path) is False

    puller.cancel()
    assert puller.state["cancel_requested"] is True
    release.set()
    puller._thread.join(timeout=10)

    state = puller.state
    assert state["done"] is True
    assert state["running"] is False
    assert state["cancelled"] is True
    assert state["error"] is None
    assert cache_called == []
    assert state["summary"]["completed"] == []


def test_fanc_puller_runs_synapses_level_and_rejects_bulk_skeletons(monkeypatch, tmp_path):
    from ui.fanc_pull import FancPuller, LEVEL_SYNAPSES

    syn_calls = []

    class _StubFpd:
        @staticmethod
        def reject_unknown_fanc_release(dataset):
            return None

        @staticmethod
        def ensure_synapse_derived_table(dataset, dataset_dir, project_root=None,
                                         progress_callback=None):
            syn_calls.append((dataset, Path(dataset_dir), Path(project_root)))
            if progress_callback:
                progress_callback(100, 200, "Downloading synapses...")
            return True

    _install_stub_converter(monkeypatch)
    monkeypatch.setattr("ui.fanc_pull._import_fanc_public_data", lambda: _StubFpd)

    puller = FancPuller()
    assert puller.start("fanc_v1816", [LEVEL_SYNAPSES], project_root=tmp_path)
    puller._thread.join(timeout=10)
    state = puller.state
    assert state["done"] is True
    assert state["error"] is None
    assert state["summary"]["completed"] == [LEVEL_SYNAPSES]
    assert len(syn_calls) == 1 and syn_calls[0][0] == "fanc_v1816"

    with pytest.raises(ValueError, match="skeleton"):
        puller.start("fanc_v1816", ["skeletons"], project_root=tmp_path)
    assert puller.running is False


def test_fanc_stall_note_and_settings_wiring():
    from ui.fanc_pull import FANC_NECESSARY_BYTES, fanc_stall_note

    assert FANC_NECESSARY_BYTES >= 1_000_000_000
    assert fanc_stall_note({"running": True, "last_update_at": 990}, now=1000) is None
    note = fanc_stall_note({"running": True, "last_update_at": 960}, now=1000)
    assert note and "No new progress" in note and "Cancel" in note
    assert fanc_stall_note({"running": False, "last_update_at": 1}, now=1000) is None
    assert (
        fanc_stall_note(
            {"running": True, "cancel_requested": True, "last_update_at": 1},
            now=1000,
        )
        is None
    )

    settings_text = (PROJECT_ROOT / "ui/tabs/settings.py").read_text(encoding="utf-8")
    assert "fanc_stall_note" in settings_text


def test_fanc_level_status_tracks_local_tables_and_cache(tmp_path):
    from ui.fanc_pull import LEVEL_NECESSARY, LEVEL_SYNAPSES, fanc_level_status

    dataset_dir = tmp_path / "datasets" / "fanc_v1816"
    cache_dir = tmp_path / "cache" / "fanc_v1816"
    dataset_dir.mkdir(parents=True)

    status0 = fanc_level_status("fanc_v1816", project_root=tmp_path)
    assert status0[LEVEL_NECESSARY]["complete"] is False
    assert status0[LEVEL_SYNAPSES]["complete"] is False
    assert status0[LEVEL_SYNAPSES]["available"] is True
    assert "786 MB" in status0[LEVEL_SYNAPSES]["detail"]

    (dataset_dir / "fanc_v1816_synapse_table.parquet").write_bytes(b"x")
    status_syn = fanc_level_status("fanc_v1816", project_root=tmp_path)
    assert status_syn[LEVEL_SYNAPSES]["complete"] is True
    assert "3D synapse markers ready" in status_syn[LEVEL_SYNAPSES]["detail"]

    (dataset_dir / "fanc_v1816_merged_connections.parquet").write_bytes(b"x")
    status1 = fanc_level_status("fanc_v1816", project_root=tmp_path)
    assert status1[LEVEL_NECESSARY]["complete"] is False

    (dataset_dir / "fanc_v1816_allneurons_neuron_df.parquet").write_bytes(b"x")
    status2 = fanc_level_status("fanc_v1816", project_root=tmp_path)
    assert status2[LEVEL_NECESSARY]["complete"] is True
    assert status2[LEVEL_NECESSARY]["cache_ready"] is False

    cache_dir.mkdir(parents=True)
    (cache_dir / "connections.parquet").write_bytes(b"x")
    status3 = fanc_level_status("fanc_v1816", project_root=tmp_path)
    assert status3[LEVEL_NECESSARY]["complete"] is True
    assert status3[LEVEL_NECESSARY]["cache_ready"] is True
    assert "connection cache local" in status3[LEVEL_NECESSARY]["detail"]


def test_shared_fanc_puller_singleton():
    from ui.fanc_pull import FancPuller, fanc_puller

    assert isinstance(fanc_puller, FancPuller)
    settings_text = (PROJECT_ROOT / "ui/tabs/settings.py").read_text(encoding="utf-8")
    assert "fanc_puller = FancPuller()" not in settings_text
