"""Real-data e2e: FANC pathfinding on the prepared public release.

Exposes the FANC usage contract on the locally prepared ``fanc_v1816``
tables (skipped when they are absent): constructing the engine for FANC
normalizes to the standalone ``'fanc'`` client with no NeuPrint client, a
synapse-1 request is honoured (the table is unthresholded), a two-hop query
materializes type-level paths, and every run discloses the draft scope.
"""
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DATASET = "fanc_v1816"
MERGED = PROJECT_ROOT / "datasets" / DATASET / f"{DATASET}_merged_connections.parquet"
CACHE = PROJECT_ROOT / "cache" / DATASET / "connections.parquet"

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(
        not (MERGED.exists() and CACHE.exists()),
        reason="local fanc_v1816 tables/cache not prepared"),
]

SOURCE = "INXXX464"
TARGET = "IN16B018"


def _block_network(monkeypatch):
    """Refuse every non-loopback connection: FANC needs no server."""
    import socket

    attempts = []
    connect = socket.socket.connect

    def guarded(self, address):
        host = address[0] if isinstance(address, tuple) else address
        if str(host) not in ("127.0.0.1", "localhost", "::1", "0.0.0.0", ""):
            attempts.append(str(address))
            raise OSError(f"network access attempted: {address}")
        return connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)
    return attempts


class TestFancPathfinding:
    def test_two_hop_paths_and_draft_disclosure(self, tmp_path, monkeypatch):
        import pandas as pd
        from coana import FindNeuronConnection

        attempts = _block_network(monkeypatch)
        fnc = FindNeuronConnection(
            sourceNeurons=[SOURCE], targetNeurons=[TARGET], dataset=DATASET,
            use_cache=True, max_interlayer=1, min_synapse_num=1,
            output_dir=str(tmp_path), verbose_mode="silent",
            _warn_notes=[], custom_source_group_names=[],
            custom_target_group_names=[], kwargs_fetch={})
        assert fnc.client_type == "fanc"
        assert fnc.client_hemibrain is None
        fnc.InitializeNeuronInfo()
        assert fnc.min_synapse_num == 1  # no product floor
        fnc.FindAllPath()

        assert attempts == [], "FANC must never contact a server"
        run_dirs = list(tmp_path.glob("find-paths-complete_FANC_*"))
        assert run_dirs, "expected a materialized run folder"
        paths = pd.read_csv(next(run_dirs[0].glob("*allpaths_type.csv")))
        assert len(paths) >= 1
        assert paths["path"].str.startswith(SOURCE).all()
        assert paths["path"].str.endswith(TARGET).all()
        notes = (run_dirs[0] / "user_warning_notes.txt").read_text(
            encoding="utf-8")
        assert "[FANC draft reconstruction]" in notes
        assert "BANC product floor" not in notes
