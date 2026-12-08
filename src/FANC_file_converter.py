"""FANC dataset preparation, metadata generation, and connectivity cache builder.

Mirrors :mod:`BANC_file_converter` for the public FANC (female adult
Drosophila ventral nerve cord) CAVE ``v1816`` release, reusing BANC's
connection-cache builder and metadata-sanitization helpers directly.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# Install the UTF-8 stdio guard at the source so CLI/converter status glyphs
# never fail on narrow-codepage consoles — idempotent, never raises.
try:
    from utils.console_encoding import ensure_utf8_stdio
except ImportError:
    try:
        from .utils.console_encoding import ensure_utf8_stdio
    except ImportError:
        ensure_utf8_stdio = None
if ensure_utf8_stdio is not None:
    ensure_utf8_stdio()

try:
    from . import BANC_file_converter as _banc_converter
    from . import fanc_public_data
except ImportError:  # pragma: no cover - src laid bare on sys.path
    import BANC_file_converter as _banc_converter
    import fanc_public_data

try:
    from .flywire_ids import (
        dataset_folder,
        normalize_flywire_id_columns,
    )
except ImportError:  # pragma: no cover - src laid bare on sys.path
    from flywire_ids import (
        dataset_folder,
        normalize_flywire_id_columns,
    )

try:
    from .utils.parquet_utils import (
        parquet_is_reusable,
        parquet_readable,
        write_file_atomic,
        write_parquet_atomic,
    )
except ImportError:  # pragma: no cover - src laid bare on sys.path
    from utils.parquet_utils import (
        parquet_is_reusable,
        parquet_readable,
        write_file_atomic,
        write_parquet_atomic,
    )


_strip_error_placeholder = _banc_converter._strip_error_placeholder

_DEFAULT_PREPARATION_NOTE = (
    "neuron annotations, unthresholded per-neuropil connections, and ROI "
    "counts prepared from the public FANC CAVE v1816 bucket (CC-BY)"
)


def _find_per_neuropil_product(dataset_dir: str) -> str | None:
    """Locate the downloaded per-neuropil parquet inside *dataset_dir*."""
    downloads_dir = os.path.join(dataset_dir, "downloads")
    candidates = [
        os.path.join(downloads_dir, "connections_per_neuropil.parquet"),
        os.path.join(
            downloads_dir,
            fanc_public_data.PRODUCTS["per_neuropil"].rsplit("/", 1)[-1],
        ),
    ]
    for path in candidates:
        if os.path.exists(path) and parquet_readable(path):
            return path
    return None


def update_neuron_pre_post_counts(neuron_path, conn_path,
                                  save_csv_path=None) -> bool:
    """Back-fill ``pre`` and ``post`` columns in the neuron table from connections."""
    print("  Updating neuron pre/post synapse counts from connections...")
    try:
        import polars as pl

        if str(neuron_path).endswith(".parquet"):
            df_neuron = pd.read_parquet(neuron_path)
        else:
            df_neuron = pd.read_csv(neuron_path, dtype={"bodyId": str})

        normalize_flywire_id_columns(df_neuron, ["bodyId"])

        conn_lf = pl.scan_parquet(str(conn_path))
        pre_agg = (
            conn_lf.select(
                pl.col("bodyId_pre").cast(pl.Utf8).alias("bodyId"),
                pl.col("weight"),
            )
            .group_by("bodyId")
            .agg(pl.col("weight").sum().cast(pl.Int64).alias("pre"))
            .collect()
        )
        post_agg = (
            conn_lf.select(
                pl.col("bodyId_post").cast(pl.Utf8).alias("bodyId"),
                pl.col("weight"),
            )
            .group_by("bodyId")
            .agg(pl.col("weight").sum().cast(pl.Int64).alias("post"))
            .collect()
        )

        pre_map = {
            str(k).strip(): int(v)
            for k, v in zip(
                pre_agg["bodyId"].to_list(), pre_agg["pre"].to_list()
            )
            if k is not None
        }
        post_map = {
            str(k).strip(): int(v)
            for k, v in zip(
                post_agg["bodyId"].to_list(), post_agg["post"].to_list()
            )
            if k is not None
        }

        df_neuron["pre"] = (
            df_neuron["bodyId"].map(pre_map).fillna(0).astype("int64")
        )
        df_neuron["post"] = (
            df_neuron["bodyId"].map(post_map).fillna(0).astype("int64")
        )

        if str(neuron_path).endswith(".parquet"):
            write_parquet_atomic(
                neuron_path,
                lambda temp: df_neuron.to_parquet(
                    temp, index=False, compression="snappy"
                ),
            )
        else:
            write_file_atomic(
                neuron_path,
                lambda temp: df_neuron.to_csv(temp, index=False),
            )

        if save_csv_path:
            write_file_atomic(
                save_csv_path,
                lambda temp: df_neuron.to_csv(temp, index=False),
            )

        print("  ✓ Pre/post counts updated.")
        return True
    except Exception as exc:
        print(f"  ⚠️ Error updating pre/post counts: {exc}")
        return False


def _update_pre_post_counts_if_zero(neuron_pq, conn_pq,
                                    save_csv_path=None) -> None:
    """Populate ``pre``/``post`` in the neuron table when both are all zero."""
    if not (parquet_is_reusable(neuron_pq) and parquet_is_reusable(conn_pq)):
        return
    try:
        import pyarrow.parquet as pq

        available = set(pq.ParquetFile(str(neuron_pq)).schema_arrow.names)
        check_cols = [c for c in ("pre", "post") if c in available]
        if len(check_cols) < 2:
            update_neuron_pre_post_counts(
                neuron_pq, conn_pq, save_csv_path=save_csv_path
            )
            return

        df_check = pd.read_parquet(neuron_pq, columns=check_cols)
        pre_sum = int(df_check["pre"].fillna(0).sum())
        post_sum = int(df_check["post"].fillna(0).sum())
        if pre_sum == 0 or post_sum == 0:
            print("  ℹ️  Pre/post counts are 0. Updating from connections...")
            update_neuron_pre_post_counts(
                neuron_pq, conn_pq, save_csv_path=save_csv_path
            )
        else:
            print("  ✓ Pre/post counts already populated.")
    except Exception as exc:
        print(f"  ⚠️ Could not check pre/post counts: {exc}")


def _patch_dataset_metadata(dataset_dir, dataset_name,
                            source: str | None = None,
                            notes: str | None = None) -> None:
    """Record FANC preparation provenance in ``<dataset>_metadata.json``."""
    dataset_name = dataset_folder(dataset_name)
    meta_path = os.path.join(dataset_dir, f"{dataset_name}_metadata.json")
    try:
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8-sig") as handle:
                data = _strip_error_placeholder(json.load(handle))
        else:
            data = {"dataset": dataset_name, "fetched_at": None}
        data["dataset"] = dataset_name
        data["source"] = source or fanc_public_data.SOURCE_NAME
        if notes:
            existing_notes = data.setdefault("preparation_notes", [])
            if isinstance(existing_notes, list) and notes not in existing_notes:
                existing_notes.append(notes)
        data["fetched_at"] = datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        write_file_atomic(
            meta_path,
            lambda temp: Path(temp).write_text(
                json.dumps(data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            ),
        )
    except Exception as exc:
        print(f"  ⚠️ Could not update FANC dataset metadata: {exc}")


def _compute_roi_coverage(dataset_name: str, dataset_dir: str,
                          neuron_ids: list[str]) -> dict:
    """Derive ``roi_coverage`` from the ROI-count table or per-neuropil product."""
    import polars as pl

    roi_count_pq = os.path.join(
        dataset_dir, f"{dataset_name}_allneurons_roi_count_df.parquet"
    )
    roi_list: list[str] = []
    neuron_counts_per_roi: dict[str, int] = {}

    if parquet_is_reusable(roi_count_pq):
        counts_pl = pl.read_parquet(roi_count_pq)
        if counts_pl.height > 0 and "roi" in counts_pl.columns:
            filtered = counts_pl.filter(
                pl.col("roi").is_not_null() & (pl.col("roi") != "unassigned")
            )
            roi_list = sorted(
                str(r) for r in filtered["roi"].unique().to_list()
            )
            active = filtered.filter(
                (pl.col("pre") > 0) | (pl.col("post") > 0)
            )
            per_roi = (
                active.group_by("roi")
                .agg(pl.col("bodyId").n_unique().alias("n"))
                .sort("roi")
            )
            neuron_counts_per_roi = {
                str(r): int(n)
                for r, n in zip(
                    per_roi["roi"].to_list(), per_roi["n"].to_list()
                )
            }
            for roi in roi_list:
                neuron_counts_per_roi.setdefault(roi, 0)
    else:
        per_neuropil_path = _find_per_neuropil_product(dataset_dir)
        if per_neuropil_path is not None:
            frames = fanc_public_data._build_roi_frames_polars(
                per_neuropil_path, neuron_ids, include_sidecar=False
            )
            roi_list = frames["roi_list"]
            counts_pl = frames["roi_counts"]
            if counts_pl.height > 0:
                filtered = counts_pl.filter(
                    pl.col("roi").is_not_null()
                    & (pl.col("roi") != "unassigned")
                    & ((pl.col("pre") > 0) | (pl.col("post") > 0))
                )
                per_roi = (
                    filtered.group_by("roi")
                    .agg(pl.col("bodyId").n_unique().alias("n"))
                    .sort("roi")
                )
                neuron_counts_per_roi = {
                    str(r): int(n)
                    for r, n in zip(
                        per_roi["roi"].to_list(), per_roi["n"].to_list()
                    )
                }
            for roi in roi_list:
                neuron_counts_per_roi.setdefault(roi, 0)

    return {
        "status": "neuropil_connections_available",
        "roi_list": roi_list,
        "roi_count": len(roi_list),
        "neuron_counts_per_roi": neuron_counts_per_roi,
    }


def _regenerate_fanc_metadata(dataset_name, dataset_dir,
                              source: str | None = None) -> bool:
    """Recompute the stats sidecar ``<dataset>_metadata.json`` from the tables.

    Strips any stale error placeholder before merging, derives table-true
    neuron/synapse/ROI counts, and writes atomically.
    """
    import polars as pl

    dataset_name = dataset_folder(dataset_name)
    dataset_dir = str(dataset_dir)
    meta_path = os.path.join(dataset_dir, f"{dataset_name}_metadata.json")
    data = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8-sig") as handle:
                data = _strip_error_placeholder(json.load(handle))
        except Exception:
            data = {}

    neuron_pq = os.path.join(
        dataset_dir, f"{dataset_name}_allneurons_neuron_df.parquet"
    )
    conn_pq = os.path.join(
        dataset_dir, f"{dataset_name}_merged_connections.parquet"
    )
    if not parquet_is_reusable(neuron_pq):
        return False

    neurons = pd.read_parquet(neuron_pq)
    total = int(len(neurons))
    type_vals = (
        neurons["type"].astype("string").fillna("")
        if "type" in neurons.columns
        else pd.Series([""] * total)
    )
    typed = int(
        ((type_vals.str.strip() != "")
         & (type_vals.str.strip() != "Unknown")).sum()
    )
    proofread_neurons = (
        int(neurons["proofread"].fillna(False).astype(bool).sum())
        if "proofread" in neurons.columns
        else 0
    )

    total_synapses = 0
    if parquet_is_reusable(conn_pq):
        weight_sum = (
            pl.scan_parquet(conn_pq)
            .select(pl.col("weight").fill_null(0).sum().alias("w"))
            .collect()["w"][0]
        )
        total_synapses = int(weight_sum or 0)

    neuron_ids = (
        neurons["bodyId"].astype(str).tolist()
        if "bodyId" in neurons.columns
        else []
    )
    roi_coverage = _compute_roi_coverage(dataset_name, dataset_dir, neuron_ids)

    prep_notes = data.get("preparation_notes")
    if not isinstance(prep_notes, list):
        prep_notes = []

    data.update({
        "dataset": dataset_name,
        "source": source or fanc_public_data.SOURCE_NAME,
        "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "neuron_counts": {
            "total": total,
            "typed": typed,
            "untyped": total - typed,
            "type_coverage": (typed / total) if total else 0,
        },
        "synapse_counts": {
            "total_presynaptic": total_synapses,
            "total_postsynaptic": total_synapses,
            "total": total_synapses,
        },
        "roi_coverage": roi_coverage,
        "coverage_notes": fanc_public_data.COVERAGE_NOTES,
        "preparation_notes": prep_notes,
        "fanc_snapshot": {
            "cave_release": fanc_public_data.CAVE_RELEASE,
            "synapse_prediction": "2022-11",
            "proofread_neurons": proofread_neurons,
            "total_neurons": total,
        },
    })

    try:
        write_file_atomic(
            meta_path,
            lambda temp: Path(temp).write_text(
                json.dumps(data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            ),
        )
    except Exception as exc:
        print(f"  ⚠️ Could not regenerate FANC metadata stats: {exc}")
        return False
    return True


regenerate_fanc_metadata = _regenerate_fanc_metadata


def _print_fanc_download_guidance(dataset_name: str, dataset_dir: str) -> None:
    """Print clear guidance when FANC preparation could not complete."""
    downloads_dir = os.path.join(dataset_dir, "downloads")
    print("=" * 64)
    print(f"FANC DATASET PREPARATION INCOMPLETE ({dataset_name})")
    print("Public bucket (CC-BY 4.0, no token required):")
    print(f"  {fanc_public_data.BUCKET_HTTP_BASE}/CAVE/{fanc_public_data.CAVE_RELEASE}/")
    print(f"Target downloads folder: {downloads_dir}")
    print(
        'In the DROCAT app, open Settings > "FANC Dataset Downloads" to '
        "download or retry the FANC CAVE v1816 release products."
    )
    print("=" * 64)


def ensure_fanc_data(dataset, dataset_dir, progress_callback=None) -> bool:
    """Ensure FANC neuron, connection, and metadata tables are ready locally.

    Raises ``ValueError`` for explicit-but-unsupported FANC releases.  Reuses
    existing reusable neuron and merged-connection tables; otherwise prepares
    them from the public GCS bucket via
    :func:`fanc_public_data.prepare_dataset_tables`.  Back-fills ``pre`` and
    ``post`` synapse totals when they are zero and regenerates
    ``<name>_metadata.json``.  Returns ``True`` only when both critical tables
    are reusable; prints download guidance and returns ``False`` on failure.

    ``progress_callback(current, total, info)`` is optional (the UI's download
    card passes one); it receives byte progress while a product downloads and
    is never allowed to break the preparation.
    """
    fanc_public_data.reject_unknown_fanc_release(dataset)
    dataset_name = dataset_folder(dataset)
    dataset_dir = str(dataset_dir)

    print(f"\nChecking FANC data for {dataset_name}...")

    os.makedirs(dataset_dir, exist_ok=True)
    downloads_dir = os.path.join(dataset_dir, "downloads")
    os.makedirs(downloads_dir, exist_ok=True)

    neuron_pq = os.path.join(
        dataset_dir, f"{dataset_name}_allneurons_neuron_df.parquet"
    )
    neuron_csv = os.path.join(
        dataset_dir, f"{dataset_name}_allneurons_neuron_df.csv"
    )
    conn_pq = os.path.join(
        dataset_dir, f"{dataset_name}_merged_connections.parquet"
    )
    roi_pq = os.path.join(
        dataset_dir, f"{dataset_name}_allneurons_roi_count_df.parquet"
    )

    prepared_fresh = False
    if (parquet_is_reusable(neuron_pq) and parquet_is_reusable(conn_pq)
            and parquet_is_reusable(roi_pq)):
        print(f"  ✓ Found existing FANC tables for {dataset_name}.")
    else:
        # prepare_dataset_tables rebuilds only what is missing: with the
        # neuron and connection tables present it just re-derives the ROI
        # count table from the already-downloaded per-neuropil product.
        print(
            "  🌐 Preparing FANC tables from the public release bucket "
            f"(CAVE {fanc_public_data.CAVE_RELEASE}, CC-BY, no token)..."
        )
        try:
            prepared_fresh = bool(
                fanc_public_data.prepare_dataset_tables(
                    dataset_name, dataset_dir,
                    progress_callback=progress_callback,
                )
            )
        except ValueError:
            raise
        except Exception as exc:
            print(f"  ⚠️ FANC public bucket preparation failed: {exc}")
            prepared_fresh = False

    if not (parquet_is_reusable(neuron_pq) and parquet_is_reusable(conn_pq)):
        _print_fanc_download_guidance(dataset_name, dataset_dir)
        return False

    _update_pre_post_counts_if_zero(
        neuron_pq, conn_pq, save_csv_path=neuron_csv
    )

    if prepared_fresh:
        _patch_dataset_metadata(
            dataset_dir,
            dataset_name,
            source=fanc_public_data.SOURCE_NAME,
            notes=_DEFAULT_PREPARATION_NOTE,
        )
    _regenerate_fanc_metadata(dataset_name, dataset_dir)
    return True


def _read_marker(marker_path: str) -> str | None:
    """Return the contents of a ``connections.parquet.src`` marker, or None."""
    if not os.path.exists(marker_path):
        return None
    try:
        with open(marker_path, "r", encoding="ascii") as handle:
            return handle.read().strip()
    except OSError:
        return None


def build_connection_cache_from_tables(dataset_dir, cache_dir=None) -> bool:
    """(Re)build the FANC connectivity cache and per-ROI sidecar artifacts.

    Delegates the primary cache (``connections.parquet``,
    ``neuron_index_state.parquet``, ``connections.parquet.src``) to
    :func:`BANC_file_converter.build_connection_cache_from_tables`, then
    writes:

    - ``connections_by_roi.parquet`` with schema
      ``bodyId_pre, bodyId_post, weight, roi, cached_date`` built from the
      downloaded per-neuropil product when available.
    - ``available_rois.json`` containing the sorted ROI list (excluding
      ``unassigned``).

    Idempotent: when the main cache was already fresh (not rebuilt) and both
    the sidecar parquet and ``available_rois.json`` exist, neither file is
    rewritten.
    """
    import polars as pl

    dataset_dir = str(dataset_dir)
    dataset_name = dataset_folder(
        os.path.basename(os.path.normpath(dataset_dir))
    )
    resolved_cache_dir = cache_dir or os.path.join(
        os.path.dirname(os.path.dirname(os.path.normpath(dataset_dir))),
        "cache",
        dataset_name,
    )
    marker_path = os.path.join(resolved_cache_dir, "connections.parquet.src")
    sig_before = _read_marker(marker_path)

    ok = _banc_converter.build_connection_cache_from_tables(
        dataset_dir, resolved_cache_dir
    )
    if not ok:
        return False

    sig_after = _read_marker(marker_path)
    main_rebuilt = sig_before is None or sig_after != sig_before

    sidecar_path = os.path.join(
        resolved_cache_dir, "connections_by_roi.parquet"
    )
    rois_json_path = os.path.join(resolved_cache_dir, "available_rois.json")

    if (
        not main_rebuilt
        and parquet_is_reusable(sidecar_path)
        and os.path.exists(rois_json_path)
    ):
        return True

    per_neuropil_path = _find_per_neuropil_product(dataset_dir)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if per_neuropil_path is not None:
        print(
            "  ⏳ Building FANC per-ROI connection cache sidecar from "
            f"{os.path.basename(per_neuropil_path)}..."
        )
        lf = pl.scan_parquet(per_neuropil_path)
        schema = lf.collect_schema()
        pre_dtype = schema["pre_root_id"]
        post_dtype = schema["post_root_id"]
        null_filter = (
            pl.col("pre_root_id").is_not_null()
            & pl.col("post_root_id").is_not_null()
        )
        if pre_dtype.is_integer():
            null_filter = null_filter & (pl.col("pre_root_id") > 0)
        elif pre_dtype in (pl.Float32, pl.Float64):
            null_filter = (
                null_filter
                & pl.col("pre_root_id").is_not_nan()
                & (pl.col("pre_root_id") > 0)
            )
        if post_dtype.is_integer():
            null_filter = null_filter & (pl.col("post_root_id") > 0)
        elif post_dtype in (pl.Float32, pl.Float64):
            null_filter = (
                null_filter
                & pl.col("post_root_id").is_not_nan()
                & (pl.col("post_root_id") > 0)
            )

        sidecar_lf = lf.filter(null_filter).select(
            fanc_public_data._id_to_utf8_expr("pre_root_id", pre_dtype).alias(
                "bodyId_pre"
            ),
            fanc_public_data._id_to_utf8_expr(
                "post_root_id", post_dtype
            ).alias("bodyId_post"),
            pl.col("num_synapses").cast(pl.Int64).alias("weight"),
            pl.col("neuropil").cast(pl.Utf8).alias("roi"),
        )
        if not (pre_dtype.is_integer() and post_dtype.is_integer()):
            sidecar_lf = sidecar_lf.filter(
                (pl.col("bodyId_pre") != "0")
                & (pl.col("bodyId_post") != "0")
                & (pl.col("bodyId_pre") != "")
                & (pl.col("bodyId_post") != "")
            )
        sidecar = sidecar_lf.with_columns(
            pl.lit(today).alias("cached_date")
        ).collect()

        write_parquet_atomic(
            sidecar_path,
            lambda temp: sidecar.write_parquet(temp, compression="snappy"),
        )
        roi_list = sorted(
            str(r)
            for r in sidecar["roi"].drop_nulls().unique().to_list()
            if str(r) != "unassigned"
        )
        write_file_atomic(
            rois_json_path,
            lambda temp: Path(temp).write_text(
                json.dumps(roi_list, indent=2), encoding="utf-8"
            ),
        )
        print(
            f"  ✓ FANC per-ROI sidecar written: {sidecar.height:,} rows, "
            f"{len(roi_list)} ROIs -> {sidecar_path}"
        )
    else:
        # Per-neuropil product absent: still emit available_rois.json if
        # the ROI count table exists so ROI-aware callers stay informed.
        roi_count_pq = os.path.join(
            dataset_dir, f"{dataset_name}_allneurons_roi_count_df.parquet"
        )
        if parquet_is_reusable(roi_count_pq):
            counts_pl = pl.read_parquet(roi_count_pq, columns=["roi"])
            roi_list = sorted(
                str(r)
                for r in counts_pl["roi"].drop_nulls().unique().to_list()
                if str(r) != "unassigned"
            )
            write_file_atomic(
                rois_json_path,
                lambda temp: Path(temp).write_text(
                    json.dumps(roi_list, indent=2), encoding="utf-8"
                ),
            )

    return True


if __name__ == "__main__":
    dataset_name = f"fanc_{fanc_public_data.CAVE_RELEASE}"
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir = os.path.join(project_root, "datasets", dataset_name)

    print(f"Running FANC data preparation for {dataset_name}...")
    print(f"Target directory: {dataset_dir}")

    if ensure_fanc_data(dataset_name, dataset_dir):
        build_connection_cache_from_tables(dataset_dir)
