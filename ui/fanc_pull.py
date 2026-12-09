"""Background worker for FANC dataset downloads (public release bucket).

Mirrors :class:`BancPuller` for the standalone FANC (female adult ventral
nerve cord) public CAVE release (``v1816``). Supports two levels:

- ``necessary``: downloading the seven bucket parquet products, converting
  the neuron/ROI/merged-connection tables via
  ``FANC_file_converter.ensure_fanc_data``, and building the per-neuron
  connection cache + per-neuropil sidecar (~197 MB downloaded, ~1 GB total on
  disk).
- ``synapses``: downloading the optional per-synapse parquet (~786 MB,
  resumable) and deriving the per-pair synapse table for 3D synapse markers
  via ``fanc_public_data.ensure_synapse_derived_table``.

3D neuron skeletons are derived on demand per neuron from native public
meshes and cached as ``.swc.zst`` (no bulk skeleton pull level). No token is
involved anywhere. One pull at a time.
"""

import threading
import time
from typing import Dict, List, Optional


LEVEL_NECESSARY = "necessary"
LEVEL_SYNAPSES = "synapses"
LEVEL_ORDER = (LEVEL_NECESSARY, LEVEL_SYNAPSES)

FANC_STALL_SECONDS = 30
# ~197 MB bucket downloads + derived neuron/ROI/merged tables + connection
# caches (~1 GB total on disk, with working headroom).
FANC_NECESSARY_BYTES = 1_200_000_000
# ~786 MB raw per-synapse parquet + derived per-pair synapse table + headroom.
FANC_SYNAPSES_BYTES = 1_500_000_000


def _import_fanc_converter():
    """Lazily import FANC_file_converter, degrading cleanly when absent."""
    try:
        import FANC_file_converter
        return FANC_file_converter
    except ImportError:
        try:
            from src import FANC_file_converter
            return FANC_file_converter
        except ImportError as exc:
            raise RuntimeError(
                "FANC data converter (FANC_file_converter) is not available "
                "in this installation."
            ) from exc


def _import_fanc_public_data():
    """Lazily import fanc_public_data, or return None if absent."""
    try:
        import fanc_public_data
        return fanc_public_data
    except ImportError:
        try:
            from src import fanc_public_data
            return fanc_public_data
        except ImportError:
            return None


def _dataset_folder(dataset: str) -> str:
    """Resolve the canonical folder spelling for *dataset*."""
    try:
        from utils.flywire_readiness import dataset_folder
        return dataset_folder(dataset)
    except ImportError:
        try:
            from src.utils.flywire_readiness import dataset_folder
            return dataset_folder(dataset)
        except ImportError:
            return str(dataset or "").strip().replace(":", "_").replace(".", "_")


class FancPuller:
    """One-shot background FANC download manager (one pull at a time)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state: Dict = {
            "running": False,
            "dataset": None,
            "levels": [],
            "phase": "idle",
            "current": 0,
            "total": 0,
            "info": "",
            "done": False,
            "cancelled": False,
            "cancel_requested": False,
            "error": None,
            "summary": None,
            "started_at": None,
            "fetch_started_at": None,
            "last_update_at": None,
        }

    @property
    def state(self) -> Dict:
        with self._lock:
            return dict(self._state)

    @property
    def running(self) -> bool:
        with self._lock:
            return self._state["running"]

    @staticmethod
    def _validate_levels(levels: List[str]) -> List[str]:
        requested = list(levels or [])
        if not requested:
            raise ValueError("Select at least one FANC download level.")
        for level in requested:
            if level == "skeletons":
                raise ValueError(
                    "FANC has no bulk skeletons download level: 3D skeletons "
                    "are derived on demand per neuron from native public "
                    "meshes and cached locally as .swc.zst."
                )
            if level not in LEVEL_ORDER:
                raise ValueError(
                    f"Unsupported FANC download level {level!r}; supported: "
                    f"{list(LEVEL_ORDER)}."
                )
        return requested

    def start(self, dataset: str, levels: List[str],
              project_root=None) -> bool:
        """Start a background pull of *levels* for *dataset*.

        Raises ``ValueError`` when an unavailable/unsupported level (such as
        ``LEVEL_SYNAPSES``) is requested. Returns ``False`` when a pull is
        already running.
        """
        requested = self._validate_levels(levels)
        with self._lock:
            if self._state["running"]:
                return False
            self._state = {
                "running": True,
                "dataset": dataset,
                "levels": requested,
                "phase": "prepare",
                "current": 0,
                "total": 0,
                "info": "Preparing FANC download...",
                "done": False,
                "cancelled": False,
                "cancel_requested": False,
                "error": None,
                "summary": None,
                "started_at": time.time(),
                "fetch_started_at": None,
                "last_update_at": time.time(),
            }
            self._cancel_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            args=(dataset, requested, project_root),
            daemon=True,
            name=f"fanc-pull-{dataset}",
        )
        self._thread.start()
        return True

    def cancel(self) -> None:
        self._cancel_event.set()
        with self._lock:
            self._state["cancel_requested"] = True

    def _progress(self, current: int, total: int, info: str = "") -> None:
        with self._lock:
            self._state["current"] = current
            self._state["total"] = total
            if info:
                self._state["info"] = info
            if self._state["fetch_started_at"] is None and total:
                self._state["fetch_started_at"] = time.time()
            self._state["last_update_at"] = time.time()

    def _phase(self, name: str, msg: str) -> None:
        with self._lock:
            self._state["phase"] = name
            self._state["info"] = msg
            self._state["current"] = 0
            self._state["total"] = 0
            self._state["fetch_started_at"] = None
            self._state["last_update_at"] = time.time()

    def _finish(self, cancelled: bool = False, error: str = None,
                summary: Dict = None) -> None:
        with self._lock:
            if error is not None:
                self._state["error"] = error
                self._state["info"] = "Failed."
            else:
                self._state["cancelled"] = cancelled
                self._state["info"] = "Finished."
            if summary is not None:
                self._state["summary"] = summary
            self._state["done"] = True
            self._state["running"] = False

    def _run(self, dataset: str, levels: List[str], project_root) -> None:
        from pathlib import Path

        try:
            public_data = _import_fanc_public_data()
            if public_data is not None and hasattr(
                public_data, "reject_unknown_fanc_release"
            ):
                public_data.reject_unknown_fanc_release(dataset)

            converter = _import_fanc_converter()
            root = (
                Path(project_root)
                if project_root is not None
                else Path(__file__).resolve().parents[1]
            )
            folder = _dataset_folder(dataset)
            dataset_dir = root / "datasets" / folder
            cache_dir = root / "cache" / folder
            completed: List[str] = []

            if LEVEL_NECESSARY in levels and not self._cancel_event.is_set():
                self._phase(
                    "download",
                    "Preparing FANC metadata + connections (public bucket)...",
                )
                self._progress(
                    0,
                    2,
                    "Preparing FANC metadata + connections (public bucket)...",
                )
                if not converter.ensure_fanc_data(
                        dataset, dataset_dir,
                        progress_callback=lambda pos, total, info=None: (
                            self._progress(pos, total, info or (
                                "Preparing FANC metadata + connections "
                                "(public bucket)...")))):
                    raise RuntimeError(
                        "FANC table preparation did not complete "
                        f"for {dataset}"
                    )
                if not self._cancel_event.is_set():
                    self._phase(
                        "cache",
                        "Building FANC connection cache and per-neuropil "
                        "sidecar...",
                    )
                    self._progress(
                        1,
                        2,
                        "Building FANC connection cache and per-neuropil "
                        "sidecar...",
                    )
                    if not converter.build_connection_cache_from_tables(
                        dataset_dir, cache_dir
                    ):
                        raise RuntimeError(
                            "FANC connection cache build did not complete "
                            f"for {dataset}"
                        )
                    self._progress(2, 2, "FANC tables and caches ready.")
                    completed.append(LEVEL_NECESSARY)

            if LEVEL_SYNAPSES in levels and not self._cancel_event.is_set():
                if public_data is None:
                    raise RuntimeError(
                        "fanc_public_data is required to download FANC synapses"
                    )
                self._phase(
                    "synapses",
                    "Downloading & deriving FANC per-synapse table (~786 MB)...",
                )
                ok = public_data.ensure_synapse_derived_table(
                    dataset,
                    dataset_dir,
                    project_root=root,
                    progress_callback=lambda pos, total, info=None: (
                        self._progress(
                            pos,
                            total,
                            info or "Preparing FANC synapse table (~786 MB)...",
                        )
                    ),
                )
                if not ok:
                    raise RuntimeError(
                        f"FANC synapse table preparation did not complete for {dataset}"
                    )
                if not self._cancel_event.is_set():
                    completed.append(LEVEL_SYNAPSES)

            cancelled = self._cancel_event.is_set()
            self._finish(
                cancelled=cancelled,
                summary={
                    "dataset": dataset,
                    "completed": completed,
                    "elapsed_time": time.time()
                    - (self._state.get("started_at") or time.time()),
                },
            )
        except Exception as exc:
            if self._cancel_event.is_set():
                self._finish(cancelled=True, summary={"dataset": dataset})
            else:
                self._finish(error=f"{type(exc).__name__}: {exc}")


def fanc_stall_note(state: Dict, now: float = None) -> Optional[str]:
    """A no-progress warning for a running FANC pull, or None."""
    if not state.get("running") or state.get("cancel_requested"):
        return None
    last = state.get("last_update_at") or state.get("started_at")
    if not last:
        return None
    idle = (now if now is not None else time.time()) - last
    if idle < FANC_STALL_SECONDS:
        return None
    return (
        f"No new progress for {int(idle)} s — the bucket may be stalled; "
        "Cancel to stop and retry."
    )


def fanc_level_status(dataset: str, project_root=None) -> Dict[str, dict]:
    """Local-presence status per level for the FANC card."""
    from pathlib import Path

    root = (
        Path(project_root)
        if project_root is not None
        else Path(__file__).resolve().parents[1]
    )
    folder = _dataset_folder(dataset)
    dataset_dir = root / "datasets" / folder
    cache_dir = root / "cache" / folder
    connections = dataset_dir / f"{folder}_merged_connections.parquet"
    neurons = dataset_dir / f"{folder}_allneurons_neuron_df.parquet"
    cache_conn = cache_dir / "connections.parquet"
    tables_ready = connections.exists() and neurons.exists()
    cache_ready = cache_conn.exists()
    if tables_ready and cache_ready:
        detail = "✓ metadata, connections tables & connection cache local"
    elif tables_ready:
        detail = (
            "✓ metadata + connections tables local "
            "(connection cache builds on download/first use)"
        )
    else:
        detail = (
            "· tables download automatically on first use "
            "(~197 MB download, ~1 GB on disk)"
        )
    derived_syn = dataset_dir / f"{folder}_synapse_table.parquet"
    raw_syn = (
        dataset_dir
        / "downloads"
        / "synapses_nov2022_human_readable_id_size_prerootid_postrootid_prex_prey_prez_neuropil.parquet"
    )
    syn_complete = derived_syn.exists()
    if syn_complete:
        syn_detail = "✓ per-pair synapse table local (3D synapse markers ready)"
    elif raw_syn.exists():
        syn_detail = (
            "· raw per-synapse parquet present locally "
            "(derives per-pair table on download/first 3D synapse plot)"
        )
    else:
        syn_detail = (
            "· optional (~786 MB download, pre-site 3D synapse markers only)"
        )
    return {
        LEVEL_NECESSARY: {
            "complete": tables_ready,
            "cache_ready": cache_ready,
            "detail": detail,
        },
        LEVEL_SYNAPSES: {
            "complete": syn_complete,
            "available": True,
            "detail": syn_detail,
        },
    }


# Process-wide puller shared across Settings tab renders so reloading the page
# preserves live progress and prevents starting a second concurrent download.
fanc_puller = FancPuller()
