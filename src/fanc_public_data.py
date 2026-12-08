"""Public FANC release data access (GCS bucket, no authentication).

FANC (the female adult Drosophila ventral nerve cord connectome) is analyzed
from its public CC-BY CAVE snapshot (``v1816``) hosted in a Google Cloud
Storage bucket, mirroring the standalone BANC public-data pipeline without
neuPrint or a CAVE token.

Seven parquet products live under ``CAVE/v1816/`` in the bucket:

- ``neuron_information.parquet``: key/value annotations (``tag2`` / ``tag``)
  for every annotated root id.
- ``cell_ids_v2.parquet``: cell index table (``id`` is a cell index, not a
  ``bodyId``).
- ``proofread_first_pass.parquet`` and ``proofread_second_pass.parquet``:
  proofreading status tables.
- ``neck_connective.parquet`` and ``peripheral_nerves.parquet``: nerve entry
  and exit annotations.
- ``synapses_nov2022_human_readable_connectioncountsperneuropil.parquet``:
  unthresholded per-neuropil synapse counts between root ids.
"""

from __future__ import annotations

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

import os
import re
from pathlib import Path
from typing import Iterable, Optional

try:
    from .banc_public_data import (
        _project_root,
        _quarantine_product,
        fetch_range_to_file,
        http_get,
    )
except ImportError:  # pragma: no cover - src laid bare on sys.path
    from banc_public_data import (
        _project_root,
        _quarantine_product,
        fetch_range_to_file,
        http_get,
    )

try:
    from .flywire_ids import (
        canonicalize_flywire_id_expr,
        normalize_flywire_body_id,
    )
except ImportError:  # pragma: no cover - src laid bare on sys.path
    from flywire_ids import (
        canonicalize_flywire_id_expr,
        normalize_flywire_body_id,
    )

try:
    from .utils.naming_utils import (
        FANC_RELEASES,
        canonical_dataset_name,
        dataset_version,
    )
except ImportError:  # pragma: no cover - src laid bare on sys.path
    from utils.naming_utils import (
        FANC_RELEASES,
        canonical_dataset_name,
        dataset_version,
    )

try:
    from .utils.parquet_utils import (
        parquet_is_reusable,
        parquet_readable,
        reclaim_writer_temps,
        replace_with_retry,
        temp_sibling,
        write_parquet_atomic,
    )
except ImportError:  # pragma: no cover - src laid bare on sys.path
    from utils.parquet_utils import (
        parquet_is_reusable,
        parquet_readable,
        reclaim_writer_temps,
        replace_with_retry,
        temp_sibling,
        write_parquet_atomic,
    )


# ---------------------------------------------------------------------------
# Public bucket locations (plain HTTPS, CC-BY snapshot, no token)
# ---------------------------------------------------------------------------

BUCKET_HTTP_BASE = (
    "https://storage.googleapis.com/lee-lab_female-adult-nerve-cord"
)
CAVE_RELEASE = "v1816"

PRODUCTS = {
    "information": f"CAVE/{CAVE_RELEASE}/neuron_information.parquet",
    "cells": f"CAVE/{CAVE_RELEASE}/cell_ids_v2.parquet",
    "proofread_first": f"CAVE/{CAVE_RELEASE}/proofread_first_pass.parquet",
    "proofread_second": f"CAVE/{CAVE_RELEASE}/proofread_second_pass.parquet",
    "neck_connective": f"CAVE/{CAVE_RELEASE}/neck_connective.parquet",
    "peripheral_nerves": f"CAVE/{CAVE_RELEASE}/peripheral_nerves.parquet",
    "per_neuropil": (
        f"CAVE/{CAVE_RELEASE}/"
        "synapses_nov2022_human_readable_connectioncountsperneuropil.parquet"
    ),
}

PRODUCT_SIZES = {
    "information": 2_422_046,
    "cells": 1_053_689,
    "proofread_first": 385_437,
    "proofread_second": 100_307,
    "neck_connective": 154_228,
    "peripheral_nerves": 173_789,
    "per_neuropil": 190_593_223,
}

PRODUCT_LABELS = {
    "information": "FANC neuron annotations",
    "cells": "FANC cell index",
    "proofread_first": "FANC proofreading (first pass)",
    "proofread_second": "FANC proofreading (second pass)",
    "neck_connective": "FANC neck connective annotations",
    "peripheral_nerves": "FANC peripheral nerve annotations",
    "per_neuropil": "FANC per-neuropil connections",
}

SOURCE_NAME = "fanc_public_gcs"
COVERAGE_NOTES = (
    "Female adult nerve cord (VNC) connectome — community draft, "
    "snapshot CAVE v1816 (41% of central neurons proofread)."
)

_LOCAL_PRODUCT_FILENAMES = {
    "per_neuropil": "connections_per_neuropil.parquet",
}

_TOKEN_LIKE_RE = re.compile(r"^[^\s]+$")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_NEUROMERE_RE = re.compile(r"^soma\s+in\s+(T[123]|A\d+)$", re.IGNORECASE)

NEURON_COLUMNS = [
    "bodyId",
    "type",
    "instance",
    "post",
    "pre",
    "super_class",
    "Class",
    "Sub Class",
    "Soma side",
    "hemilineage",
    "nerve",
    "flow",
    "nt_type",
    "status",
    "neuromere",
    "proofread",
    "fanc_cell_id",
    "fanc_identity_tags",
    "fanc_soma_segment",
    "fanc_projection",
    "fanc_publications",
    "fanc_body_part",
    "fanc_muscle",
    "fanc_sensory_type",
    "fanc_motor_type",
    "fanc_flags",
    "fanc_primary_class",
]


# ---------------------------------------------------------------------------
# Release naming & validation
# ---------------------------------------------------------------------------

def _canonical_name(dataset) -> str:
    """Return the canonical spelling used by every FANC release operation."""
    return canonical_dataset_name(str(dataset or "").strip())


def _dataset_folder(dataset) -> str:
    """Map *dataset* to its safe folder name (e.g. ``fanc_v1816``)."""
    return _canonical_name(dataset).replace(":", "_").replace(".", "_")


def reject_unknown_fanc_release(dataset) -> None:
    """Refuse an explicit-but-unsupported FANC release.

    Bare aliases (``fanc``) resolve to ``DEFAULT_FANC_RELEASE`` and pass;
    an identifier carrying an explicit version not in ``FANC_RELEASES``
    (e.g. ``fanc_v999``) raises ``ValueError`` instead of silently serving
    ``v1816`` data under the requested name.
    """
    version = (dataset_version(_canonical_name(dataset)) or "").lower()
    supported = {v.lower() for v in FANC_RELEASES}
    if version and version not in supported:
        raise ValueError(
            f"FANC release {version!r} (from {dataset!r}) is not published "
            f"by the public bucket — supported releases: "
            f"{sorted(FANC_RELEASES)}. Refusing to download a different "
            "release and label it with this dataset name."
        )


def product_path(dataset, key: str, project_root=None) -> Path:
    """Local download path for product *key* under ``datasets/<folder>/downloads/``."""
    if key not in PRODUCTS:
        raise ValueError(
            f"Unknown FANC product key {key!r}; expected one of {list(PRODUCTS)}"
        )
    filename = _LOCAL_PRODUCT_FILENAMES.get(
        key, PRODUCTS[key].rsplit("/", 1)[-1]
    )
    return (
        _project_root(project_root)
        / "datasets"
        / _dataset_folder(dataset)
        / "downloads"
        / filename
    )


# ---------------------------------------------------------------------------
# Product validators & downloads
# ---------------------------------------------------------------------------

def _validate_parquet_product(path: Path, required_columns: set[str],
                              label: str) -> None:
    """Raise ValueError when *path* is unreadable, empty, or missing columns."""
    if not parquet_readable(str(path)):
        raise ValueError(f"FANC {label} product is unreadable or empty")
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(path))
    if pf.metadata.num_rows <= 0:
        raise ValueError(f"FANC {label} product is empty")
    columns = set(pf.schema_arrow.names)
    missing = sorted(required_columns - columns)
    if missing:
        raise ValueError(
            f"FANC {label} product lacks required columns: {missing}"
        )


def _validate_information(path: Path) -> None:
    """Validate ``neuron_information.parquet``."""
    _validate_parquet_product(
        path, {"tag", "tag2", "pt_root_id", "created"}, "information"
    )


def _validate_cells(path: Path) -> None:
    """Validate ``cell_ids_v2.parquet``."""
    _validate_parquet_product(path, {"id", "pt_root_id"}, "cells")


def _validate_proofread(path: Path) -> None:
    """Validate ``proofread_first_pass.parquet`` / ``proofread_second_pass.parquet``."""
    _validate_parquet_product(path, {"pt_root_id", "proofread"}, "proofread")


def _validate_nerve_table(path: Path) -> None:
    """Validate ``neck_connective.parquet`` / ``peripheral_nerves.parquet``."""
    _validate_parquet_product(path, {"pt_root_id", "tag"}, "nerve")


def _validate_per_neuropil(path: Path) -> None:
    """Validate the per-neuropil connection counts parquet."""
    _validate_parquet_product(
        path,
        {"pre_root_id", "post_root_id", "num_synapses", "neuropil"},
        "per-neuropil connections",
    )


_PRODUCT_VALIDATORS = {
    "information": _validate_information,
    "cells": _validate_cells,
    "proofread_first": _validate_proofread,
    "proofread_second": _validate_proofread,
    "neck_connective": _validate_nerve_table,
    "peripheral_nerves": _validate_nerve_table,
    "per_neuropil": _validate_per_neuropil,
}


def download_product(dataset, key: str, project_root=None,
                     force: bool = False,
                     progress_callback=None) -> Optional[Path]:
    """Download and validate one FANC release product into ``downloads/``.

    Existing local files are validated before reuse; unreadable or
    schema-invalid files are quarantined (``*.corrupt-<ns>``) and re-fetched.
    Small products use :func:`http_get` and the large per-neuropil table uses
    :func:`fetch_range_to_file`.  Writes go through a temporary sibling file
    and are atomically promoted only after validation passes.  Returns
    ``None`` on HTTP 404 or when a downloaded file fails validation.
    """
    reject_unknown_fanc_release(dataset)
    if key not in PRODUCTS:
        raise ValueError(
            f"Unknown FANC product key {key!r}; expected one of {list(PRODUCTS)}"
        )

    local = product_path(dataset, key, project_root)
    validator = _PRODUCT_VALIDATORS[key]
    if local.exists() and not force:
        try:
            validator(local)
            return local
        except Exception:
            _quarantine_product(local)

    url = f"{BUCKET_HTTP_BASE}/{PRODUCTS[key]}"
    local.parent.mkdir(parents=True, exist_ok=True)
    reclaim_writer_temps(str(local), "product-download")
    temp = Path(temp_sibling(str(local), "product-download"))

    try:
        if key == "per_neuropil":
            # Keep force=False on the fresh temp sibling so mid-stream retry
            # attempts inside fetch_range_to_file resume from bytes already
            # written instead of truncating back to byte 0.
            got = fetch_range_to_file(
                url, temp, progress_callback=progress_callback, force=False
            )
            if got is None:
                if temp.exists():
                    try:
                        temp.unlink()
                    except OSError:
                        pass
                return None
            downloaded = Path(got)
        else:
            blob = http_get(
                url,
                timeout=120,
                attempts=3,
                note=PRODUCTS[key],
                progress_callback=progress_callback,
            )
            if blob is None:
                return None
            temp.write_bytes(blob)
            downloaded = temp
    except Exception:
        if temp.exists():
            try:
                temp.unlink()
            except OSError:
                pass
        raise

    try:
        validator(downloaded)
    except Exception:
        try:
            downloaded.unlink()
        except OSError:
            pass
        return None

    replace_with_retry(str(downloaded), str(local))
    return local


# ---------------------------------------------------------------------------
# Annotation resolution & neuron table builder
# ---------------------------------------------------------------------------

def _slug(value: Optional[str]) -> Optional[str]:
    """Normalize a human-readable FANC annotation into a lowercase snake slug."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text == "nan":
        return None
    slug = _NON_ALNUM_RE.sub("_", text).strip("_")
    return slug or None


def _clean_tag(value) -> Optional[str]:
    """Return a stripped non-empty string or None."""
    if value is None:
        return None
    if isinstance(value, float) and value != value:
        return None
    text = str(value).strip()
    if not text or text.lower() in ("nan", "<na>", "none"):
        return None
    return text


def _normalize_timestamp(value):
    """Coerce *value* to a timezone-aware UTC pandas.Timestamp, or None."""
    import pandas as pd

    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts


def resolve_identity_tags(rows: Iterable[tuple]) -> tuple[str, str]:
    """Resolve one neuron's ``neuron identity`` rows into ``(type, provenance)``.

    ``rows`` is an iterable of ``(tag, created, annotation_id)`` tuples.

    Resolution rule (plan §D2, refined on the real v1816 audit):

    1. Prefer token-like names (no whitespace: ``^[^\\s]+$``) whenever the
       neuron has any.  Descriptive aliases are added the same day as the
       compact name minutes apart (``MDN`` -> ``moonwalker descending
       neuron`` 7 minutes later), so recency alone would let the alias win;
       on v1816 this step changes exactly 6 of 4,134 labelled neurons.
    2. Among the candidates keep the rows with the maximum ``created``
       timestamp — newer systematic names replace older descriptive ones
       (``BDN2`` -> ``DNg100``).
    3. If multiple remain, pick the lexicographically smallest tag.
    4. Provenance lists every distinct tag sorted and joined with ``;``.

    Empty input returns ``("Unknown", "")``.
    """
    cleaned = []
    for row in rows or ():
        tag_raw = row[0] if len(row) > 0 else None
        created_raw = row[1] if len(row) > 1 else None
        ann_id = row[2] if len(row) > 2 else 0
        tag = _clean_tag(tag_raw)
        if tag is None:
            continue
        cleaned.append((tag, _normalize_timestamp(created_raw), ann_id))

    if not cleaned:
        return ("Unknown", "")

    all_tags = ";".join(sorted({tag for tag, _, _ in cleaned}))

    # Step 1: compact names win over same-day descriptive aliases.
    token_rows = [item for item in cleaned if _TOKEN_LIKE_RE.match(item[0])]
    pool = token_rows if token_rows else cleaned

    # Step 2: the newest of the candidates (a newer systematic name
    # replaces an older descriptive one).
    dated = [item for item in pool if item[1] is not None]
    if dated:
        max_created = max(item[1] for item in dated)
        candidates = [item[0] for item in dated if item[1] == max_created]
    else:
        candidates = [item[0] for item in pool]

    # Step 3: deterministic tie-break.
    chosen = min(candidates)
    return (chosen, all_tags)


def _as_dataframe(obj):
    """Accept a DataFrame, parquet path, or None (empty DataFrame)."""
    import pandas as pd

    if obj is None:
        return pd.DataFrame()
    if isinstance(obj, (str, os.PathLike)):
        return pd.read_parquet(obj)
    return obj


def _extract_valid_root_series(df, column: str = "pt_root_id"):
    """Return a DataFrame subset with canonical string ``_root_id`` (no null/0)."""
    import pandas as pd

    if df is None or len(df) == 0 or column not in df.columns:
        return pd.DataFrame(columns=["_root_id"])

    sub = df[df[column].notna()].copy()
    if len(sub) == 0:
        return pd.DataFrame(columns=["_root_id"])

    roots = []
    keep_mask = []
    for val in sub[column].tolist():
        try:
            rid = normalize_flywire_body_id(val, field=column)
        except Exception:
            roots.append(None)
            keep_mask.append(False)
            continue
        if rid == "0":
            roots.append(None)
            keep_mask.append(False)
        else:
            roots.append(rid)
            keep_mask.append(True)

    sub = sub.loc[keep_mask].copy()
    sub["_root_id"] = [r for r, k in zip(roots, keep_mask) if k]
    return sub


def _latest_single_value(df, value_col: str = "tag") -> dict[str, str]:
    """Pick the most recently created value per ``_root_id`` (ties: lex first)."""
    if len(df) == 0 or value_col not in df.columns:
        return {}

    has_created = "created" in df.columns
    best: dict[str, tuple] = {}
    roots = df["_root_id"].tolist()
    values = df[value_col].tolist()
    created_vals = df["created"].tolist() if has_created else [None] * len(df)

    for rid, raw_val, raw_ts in zip(roots, values, created_vals):
        tag = _clean_tag(raw_val)
        if tag is None:
            continue
        ts = _normalize_timestamp(raw_ts)
        prev = best.get(rid)
        if prev is None:
            best[rid] = (ts, tag)
            continue
        prev_ts, prev_tag = prev
        if ts is not None and prev_ts is None:
            best[rid] = (ts, tag)
        elif ts is not None and prev_ts is not None:
            if ts > prev_ts or (ts == prev_ts and tag < prev_tag):
                best[rid] = (ts, tag)
        elif ts is None and prev_ts is None and tag < prev_tag:
            best[rid] = (ts, tag)

    return {rid: pair[1] for rid, pair in best.items()}


def _latest_cell_ids(cells_df) -> dict[str, int]:
    """Pick the most recently created ``cell_ids_v2.id`` per ``_root_id``."""
    import pandas as pd

    if len(cells_df) == 0 or "id" not in cells_df.columns:
        return {}

    has_created = "created" in cells_df.columns
    best: dict[str, tuple] = {}
    roots = cells_df["_root_id"].tolist()
    ids = cells_df["id"].tolist()
    created_vals = (
        cells_df["created"].tolist() if has_created else [None] * len(cells_df)
    )

    for rid, raw_id, raw_ts in zip(roots, ids, created_vals):
        if raw_id is None or pd.isna(raw_id):
            continue
        cell_id = int(raw_id)
        ts = _normalize_timestamp(raw_ts)
        prev = best.get(rid)
        if prev is None:
            best[rid] = (ts, cell_id)
            continue
        prev_ts, prev_id = prev
        if ts is not None and prev_ts is None:
            best[rid] = (ts, cell_id)
        elif ts is not None and prev_ts is not None:
            if ts > prev_ts or (ts == prev_ts and cell_id < prev_id):
                best[rid] = (ts, cell_id)
        elif ts is None and prev_ts is None and cell_id < prev_id:
            best[rid] = (ts, cell_id)

    return {rid: pair[1] for rid, pair in best.items()}


def _joined_multi_value(df) -> dict[str, str]:
    """Collect sorted distinct ``tag`` values per ``_root_id`` joined with ``;``."""
    if len(df) == 0 or "tag" not in df.columns:
        return {}
    grouped: dict[str, set[str]] = {}
    for rid, raw_val in zip(df["_root_id"].tolist(), df["tag"].tolist()):
        tag = _clean_tag(raw_val)
        if tag is None:
            continue
        grouped.setdefault(rid, set()).add(tag)
    return {rid: ";".join(sorted(tags)) for rid, tags in grouped.items()}


def _map_super_class(primary_class: Optional[str],
                     projection: Optional[str]) -> Optional[str]:
    """Map FANC primary class + AP projection onto BANC-aligned ``super_class``."""
    if primary_class is None:
        return None
    pc = primary_class.strip().lower()
    proj = (projection or "").strip().lower()
    if pc == "glia":
        return "glia"
    if pc == "sensory neuron":
        if proj == "ascending":
            return "sensory_ascending"
        if proj == "descending":
            return "sensory_descending"
        return "sensory"
    if pc == "motor neuron":
        return "motor"
    if pc == "efferent non-motor neuron":
        return "visceral_circulatory"
    if pc == "central neuron":
        if proj in ("ascending", "descending"):
            return proj
        return "ventral_nerve_cord_intrinsic"
    return None


def _map_soma_side(raw_side: Optional[str]) -> Optional[str]:
    """Map ``left soma``/``right soma``/``midline soma`` -> ``left``/``right``/None."""
    if raw_side is None:
        return None
    low = raw_side.strip().lower()
    if low in ("left soma", "left"):
        return "left"
    if low in ("right soma", "right"):
        return "right"
    return None


def _map_flow(primary_class: Optional[str]) -> Optional[str]:
    """Map FANC primary class onto DROCAT flow vocabulary."""
    pc = (primary_class or "").strip().lower()
    if pc == "sensory neuron":
        return "afferent"
    if pc in ("motor neuron", "efferent non-motor neuron"):
        return "efferent"
    if pc == "glia":
        return None
    return "intrinsic"


def _map_neuromere(soma_segment: Optional[str],
                   abdominal_segment: Optional[str]) -> Optional[str]:
    """Extract ``T1``..``T3`` or ``A1``..``An`` neuromere label, else None."""
    for candidate in (abdominal_segment, soma_segment):
        if candidate is None:
            continue
        match = _NEUROMERE_RE.match(candidate.strip())
        if match:
            return match.group(1).upper()
    return None


def build_neurons_dataframe(
    information,
    cells,
    proofread_first,
    proofread_second,
    neck_connective,
    peripheral_nerves,
):
    """Build the DROCAT FANC neuron table from the six annotation products.

    Produces one row per root id in the union of ``pt_root_id`` across
    ``information`` and ``cells``, sorted by ``bodyId`` (exact decimal string).
    Vocabulary aligns with BANC's neuron table so downstream DROCAT analyses
    work uniformly across brain and VNC connectomes.
    """
    import pandas as pd

    info_df = _extract_valid_root_series(_as_dataframe(information))
    cells_df = _extract_valid_root_series(_as_dataframe(cells))
    pr1_df = _extract_valid_root_series(_as_dataframe(proofread_first))
    pr2_df = _extract_valid_root_series(_as_dataframe(proofread_second))
    neck_df = _extract_valid_root_series(_as_dataframe(neck_connective))
    periph_df = _extract_valid_root_series(_as_dataframe(peripheral_nerves))

    all_roots = sorted(
        set(info_df["_root_id"].tolist()) | set(cells_df["_root_id"].tolist())
    )
    if not all_roots:
        empty = pd.DataFrame(columns=NEURON_COLUMNS)
        empty["post"] = empty["post"].astype("int64")
        empty["pre"] = empty["pre"].astype("int64")
        empty["proofread"] = empty["proofread"].astype(bool)
        empty["fanc_cell_id"] = empty["fanc_cell_id"].astype("Int64")
        return empty

    # Split information rows by tag2 category once (O(N)) rather than
    # re-scanning the table per category.
    cat_frames: dict[str, pd.DataFrame] = {}
    if len(info_df) > 0 and "tag2" in info_df.columns:
        for cat, group in info_df.groupby("tag2", dropna=True):
            cat_frames[str(cat)] = group

    empty_info = info_df.iloc[0:0]

    # Identity resolution (multi-tag provenance + recency/token tie-break)
    ident_df = cat_frames.get("neuron identity", empty_info)
    ident_groups: dict[str, list[tuple]] = {}
    if len(ident_df) > 0 and "tag" in ident_df.columns:
        has_created = "created" in ident_df.columns
        has_id = "id" in ident_df.columns
        created_iter = (
            ident_df["created"].tolist()
            if has_created
            else [None] * len(ident_df)
        )
        id_iter = ident_df["id"].tolist() if has_id else [0] * len(ident_df)
        for rid, tag, created, ann_id in zip(
            ident_df["_root_id"].tolist(),
            ident_df["tag"].tolist(),
            created_iter,
            id_iter,
        ):
            ident_groups.setdefault(rid, []).append((tag, created, ann_id))

    resolved_identity = {
        rid: resolve_identity_tags(rows) for rid, rows in ident_groups.items()
    }

    primary_class_map = _latest_single_value(
        cat_frames.get("primary class", empty_info)
    )
    soma_side_map = _latest_single_value(
        cat_frames.get("soma side", empty_info)
    )
    soma_segment_map = _latest_single_value(
        cat_frames.get("soma segment", empty_info)
    )
    abdominal_map = _latest_single_value(
        cat_frames.get("soma in abdominal ganglion", empty_info)
    )
    hemilineage_map = _latest_single_value(
        cat_frames.get("hemilineage", empty_info)
    )
    projection_map = _latest_single_value(
        cat_frames.get("anterior-posterior projection pattern", empty_info)
    )
    body_part_map = _latest_single_value(
        cat_frames.get("body part innervated", empty_info)
    )
    muscle_map = _latest_single_value(
        cat_frames.get("muscle innervated", empty_info)
    )
    sensory_type_map = _latest_single_value(
        cat_frames.get("sensory neuron", empty_info)
    )
    motor_type_map = _latest_single_value(
        cat_frames.get("motor neuron", empty_info)
    )
    publications_map = _joined_multi_value(
        cat_frames.get("publication", empty_info)
    )
    flags_map = _joined_multi_value(cat_frames.get("freeform", empty_info))

    cell_id_map = _latest_cell_ids(cells_df)
    periph_map = _latest_single_value(periph_df)
    neck_map = _latest_single_value(neck_df)

    proofread_set: set[str] = set()
    for pr_df in (pr1_df, pr2_df):
        if len(pr_df) > 0 and "proofread" in pr_df.columns:
            truthy = pr_df["proofread"].fillna(False).astype(bool)
            proofread_set.update(pr_df.loc[truthy, "_root_id"].tolist())

    records = []
    for rid in all_roots:
        type_label, id_tags = resolved_identity.get(rid, ("Unknown", ""))
        primary_class = primary_class_map.get(rid)
        projection = projection_map.get(rid)
        soma_seg = soma_segment_map.get(rid)
        abd_seg = abdominal_map.get(rid)
        motor_type = motor_type_map.get(rid)
        sensory_type = sensory_type_map.get(rid)

        sub_class_raw = motor_type if motor_type is not None else sensory_type
        nerve_raw = periph_map.get(rid)
        if nerve_raw is None:
            nerve_raw = neck_map.get(rid)

        is_glia = (primary_class or "").strip().lower() == "glia"

        records.append({
            "bodyId": rid,
            "type": type_label,
            "instance": type_label,
            "post": 0,
            "pre": 0,
            "super_class": _map_super_class(primary_class, projection),
            "Class": _slug(primary_class),
            "Sub Class": _slug(sub_class_raw),
            "Soma side": _map_soma_side(soma_side_map.get(rid)),
            "hemilineage": hemilineage_map.get(rid),
            "nerve": _slug(nerve_raw),
            "flow": _map_flow(primary_class),
            "nt_type": None,
            "status": "GLIA,NOT_A_NEURON" if is_glia else None,
            "neuromere": _map_neuromere(soma_seg, abd_seg),
            "proofread": rid in proofread_set,
            "fanc_cell_id": cell_id_map.get(rid),
            "fanc_identity_tags": id_tags,
            "fanc_soma_segment": soma_seg,
            "fanc_projection": projection,
            "fanc_publications": publications_map.get(rid, ""),
            "fanc_body_part": body_part_map.get(rid),
            "fanc_muscle": muscle_map.get(rid),
            "fanc_sensory_type": sensory_type,
            "fanc_motor_type": motor_type,
            "fanc_flags": flags_map.get(rid, ""),
            "fanc_primary_class": primary_class,
        })

    result = pd.DataFrame(records, columns=NEURON_COLUMNS)
    result["bodyId"] = result["bodyId"].astype("string")
    result["post"] = result["post"].astype("int64")
    result["pre"] = result["pre"].astype("int64")
    result["proofread"] = result["proofread"].astype(bool)
    result["fanc_cell_id"] = result["fanc_cell_id"].astype("Int64")
    return result.sort_values("bodyId").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Per-neuropil aggregation (sidecar + long-form ROI counts)
# ---------------------------------------------------------------------------

def _id_to_utf8_expr(column: str, dtype):
    """Fast canonical string ID expression (skips regexes on integer columns)."""
    import polars as pl

    if dtype.is_integer():
        return pl.col(column).cast(pl.Utf8)
    return canonicalize_flywire_id_expr(column)


def _build_roi_frames_polars(per_neuropil, neuron_body_ids,
                             include_sidecar: bool = True) -> dict:
    """Polars implementation backing :func:`build_roi_frames` and disk writers.

    Accepts a parquet path, Polars DataFrame, or pandas DataFrame.  Keeps the
    32.3M-row real FANC table fast and memory-bounded.
    """
    import polars as pl

    if isinstance(per_neuropil, (str, os.PathLike)):
        lf = pl.scan_parquet(str(per_neuropil))
    elif isinstance(per_neuropil, pl.DataFrame):
        lf = per_neuropil.lazy()
    else:
        if len(per_neuropil) == 0:
            empty_sidecar = pl.DataFrame(
                schema={
                    "bodyId_pre": pl.Utf8,
                    "bodyId_post": pl.Utf8,
                    "weight": pl.Int64,
                    "roi": pl.Utf8,
                }
            )
            empty_counts = pl.DataFrame(
                schema={
                    "bodyId": pl.Utf8,
                    "roi": pl.Utf8,
                    "pre": pl.Int64,
                    "post": pl.Int64,
                }
            )
            return {
                "sidecar": empty_sidecar,
                "roi_counts": empty_counts,
                "roi_list": [],
            }
        lf = pl.from_pandas(per_neuropil).lazy()

    schema = lf.collect_schema()
    pre_dtype = schema["pre_root_id"]
    post_dtype = schema["post_root_id"]
    pre_expr = pl.col("pre_root_id")
    post_expr = pl.col("post_root_id")

    null_filter = pre_expr.is_not_null() & post_expr.is_not_null()
    if pre_dtype.is_integer():
        null_filter = null_filter & (pre_expr > 0)
    elif pre_dtype in (pl.Float32, pl.Float64):
        null_filter = null_filter & pre_expr.is_not_nan() & (pre_expr > 0)
    if post_dtype.is_integer():
        null_filter = null_filter & (post_expr > 0)
    elif post_dtype in (pl.Float32, pl.Float64):
        null_filter = null_filter & post_expr.is_not_nan() & (post_expr > 0)

    cleaned_lf = lf.filter(null_filter).select(
        _id_to_utf8_expr("pre_root_id", pre_dtype).alias("bodyId_pre"),
        _id_to_utf8_expr("post_root_id", post_dtype).alias("bodyId_post"),
        pl.col("num_synapses").cast(pl.Int64).alias("weight"),
        pl.col("neuropil").cast(pl.Utf8).alias("roi"),
    )
    if not (pre_dtype.is_integer() and post_dtype.is_integer()):
        cleaned_lf = cleaned_lf.filter(
            (pl.col("bodyId_pre") != "0")
            & (pl.col("bodyId_post") != "0")
            & (pl.col("bodyId_pre") != "")
            & (pl.col("bodyId_post") != "")
        )

    sidecar_pl = cleaned_lf.collect() if include_sidecar else None
    source_lf = sidecar_pl.lazy() if sidecar_pl is not None else cleaned_lf

    roi_series = (
        source_lf.select(pl.col("roi"))
        .filter(pl.col("roi").is_not_null() & (pl.col("roi") != "unassigned"))
        .unique()
        .sort("roi")
        .collect()["roi"]
    )
    roi_list = [str(r) for r in roi_series.to_list()]

    id_list = sorted({
        str(b).strip()
        for b in (neuron_body_ids or ())
        if b is not None and str(b).strip() and str(b).strip() != "0"
    })
    # ``unassigned`` marks synapses outside every named neuropil; it is kept
    # in the faithful sidecar but is not a neuropil, so the per-neuron ROI
    # table (which feeds ROI lists and screening) never carries it.
    counted_lf = source_lf.filter(
        pl.col("roi").is_not_null() & (pl.col("roi") != "unassigned"))
    if not id_list:
        roi_counts_pl = pl.DataFrame(
            schema={
                "bodyId": pl.Utf8,
                "roi": pl.Utf8,
                "pre": pl.Int64,
                "post": pl.Int64,
            }
        )
    else:
        ids_df = pl.DataFrame({"bodyId": pl.Series(id_list, dtype=pl.Utf8)}).lazy()

        pre_counts = (
            counted_lf.join(
                ids_df, left_on="bodyId_pre", right_on="bodyId", how="semi"
            )
            .group_by([pl.col("bodyId_pre").alias("bodyId"), "roi"])
            .agg(pl.col("weight").sum().cast(pl.Int64).alias("pre"))
        )
        post_counts = (
            counted_lf.join(
                ids_df, left_on="bodyId_post", right_on="bodyId", how="semi"
            )
            .group_by([pl.col("bodyId_post").alias("bodyId"), "roi"])
            .agg(pl.col("weight").sum().cast(pl.Int64).alias("post"))
        )
        roi_counts_pl = (
            pre_counts.join(
                post_counts, on=["bodyId", "roi"], how="full", coalesce=True
            )
            .with_columns(
                pl.col("pre").fill_null(0).cast(pl.Int64),
                pl.col("post").fill_null(0).cast(pl.Int64),
            )
            .select("bodyId", "roi", "pre", "post")
            .sort(["bodyId", "roi"])
            .collect()
        )

    return {
        "sidecar": sidecar_pl,
        "roi_counts": roi_counts_pl,
        "roi_list": roi_list,
    }


def build_roi_frames(per_neuropil, neuron_body_ids) -> dict:
    """Build per-neuropil sidecar, per-neuron ROI counts, and ROI list.

    Parameters
    ----------
    per_neuropil : pandas.DataFrame (or parquet path / Polars DataFrame)
        Per-neuropil connection counts with columns
        ``pre_root_id, post_root_id, neuropil, num_synapses``.
    neuron_body_ids : iterable of str
        Canonical ``bodyId`` strings to include in ``roi_counts``.

    Returns
    -------
    dict
        ``{"sidecar": DataFrame[bodyId_pre, bodyId_post, weight, roi],
           "roi_counts": DataFrame[bodyId, roi, pre, post],
           "roi_list": list[str]}``.
    """
    frames = _build_roi_frames_polars(
        per_neuropil, neuron_body_ids, include_sidecar=True
    )
    sidecar = frames["sidecar"].to_pandas()
    roi_counts = frames["roi_counts"].to_pandas()
    for col in ("bodyId_pre", "bodyId_post"):
        sidecar[col] = sidecar[col].astype("string")
    roi_counts["bodyId"] = roi_counts["bodyId"].astype("string")
    return {
        "sidecar": sidecar,
        "roi_counts": roi_counts,
        "roi_list": frames["roi_list"],
    }


# ---------------------------------------------------------------------------
# End-to-end dataset table preparation
# ---------------------------------------------------------------------------

def prepare_dataset_tables(dataset, dataset_dir, project_root=None,
                           progress_callback=None) -> bool:
    """Prepare FANC neuron, merged-connection, and ROI-count tables locally.

    Downloads any missing release products from the public bucket (reusing
    validated local files), then writes:

    - ``<name>_allneurons_neuron_df.parquet`` + ``.csv`` (reusing
      :func:`BANC_file_converter.process_neurons_dataframe`)
    - ``<name>_merged_connections.parquet`` (reusing
      :func:`BANC_file_converter.process_connections_dataframe`)
    - ``<name>_allneurons_roi_count_df.parquet`` (long-form ``bodyId, roi,
      pre, post``)

    Existing reusable outputs are skipped without recomputing.  Raises
    ``ValueError`` for unknown FANC releases; returns ``False`` (never raises)
    when a download fails.
    """
    try:
        from .BANC_file_converter import (
            process_connections_dataframe,
            process_neurons_dataframe,
        )
    except ImportError:  # pragma: no cover - src laid bare on sys.path
        from BANC_file_converter import (
            process_connections_dataframe,
            process_neurons_dataframe,
        )

    import pandas as pd

    reject_unknown_fanc_release(dataset)
    dataset_name = _dataset_folder(dataset)
    dataset_dir = str(dataset_dir)
    if project_root is None:
        project_root = str(Path(dataset_dir).parent.parent)

    os.makedirs(dataset_dir, exist_ok=True)

    def _emit(current, total, info):
        if progress_callback is None:
            return
        try:
            progress_callback(current, total, info)
        except Exception:
            pass

    neuron_pq = os.path.join(
        dataset_dir, f"{dataset_name}_allneurons_neuron_df.parquet"
    )
    neuron_csv = os.path.join(
        dataset_dir, f"{dataset_name}_allneurons_neuron_df.csv"
    )
    conn_pq = os.path.join(
        dataset_dir, f"{dataset_name}_merged_connections.parquet"
    )
    roi_count_pq = os.path.join(
        dataset_dir, f"{dataset_name}_allneurons_roi_count_df.parquet"
    )

    need_neurons = not parquet_is_reusable(neuron_pq)
    need_conns = not parquet_is_reusable(conn_pq)
    need_roi_counts = not parquet_is_reusable(roi_count_pq)

    if not (need_neurons or need_conns or need_roi_counts):
        return True

    def _safe_download(key: str) -> Optional[Path]:
        label = PRODUCT_LABELS.get(key, key)
        _emit(0, PRODUCT_SIZES.get(key, 0), f"Downloading {label}...")
        try:
            return download_product(
                dataset_name,
                key,
                project_root=project_root,
                progress_callback=lambda pos, total: _emit(
                    pos, total, f"Downloading {label}..."
                ),
            )
        except Exception as exc:
            print(f"  ⚠️ Failed to download FANC product {key!r}: {exc}")
            return None

    downloaded: dict[str, Path] = {}
    ok = True
    built_neurons = None

    if need_neurons:
        for key in (
            "information",
            "cells",
            "proofread_first",
            "proofread_second",
            "neck_connective",
            "peripheral_nerves",
        ):
            path = _safe_download(key)
            if path is None:
                return False
            downloaded[key] = path

        _emit(0, 0, "Building FANC neuron table...")
        built_neurons = build_neurons_dataframe(
            pd.read_parquet(downloaded["information"]),
            pd.read_parquet(downloaded["cells"]),
            pd.read_parquet(downloaded["proofread_first"]),
            pd.read_parquet(downloaded["proofread_second"]),
            pd.read_parquet(downloaded["neck_connective"]),
            pd.read_parquet(downloaded["peripheral_nerves"]),
        )
        ok = (
            process_neurons_dataframe(
                built_neurons, neuron_pq, save_csv_path=neuron_csv
            )
            and ok
        )

    if need_conns or need_roi_counts:
        per_neuropil_path = _safe_download("per_neuropil")
        if per_neuropil_path is None:
            return False

        if need_conns:
            _emit(0, 0, "Converting FANC merged connections table...")
            ok = (
                process_connections_dataframe(per_neuropil_path, conn_pq)
                and ok
            )

        if need_roi_counts:
            _emit(0, 0, "Aggregating FANC per-neuropil neuron counts...")
            if built_neurons is not None:
                body_ids = built_neurons["bodyId"].astype(str).tolist()
            elif parquet_is_reusable(neuron_pq):
                body_ids = (
                    pd.read_parquet(neuron_pq, columns=["bodyId"])["bodyId"]
                    .astype(str)
                    .tolist()
                )
            else:
                return False

            roi_frames = _build_roi_frames_polars(
                per_neuropil_path, body_ids, include_sidecar=False
            )
            roi_counts_pl = roi_frames["roi_counts"]
            try:
                write_parquet_atomic(
                    roi_count_pq,
                    lambda temp: roi_counts_pl.write_parquet(
                        temp, compression="snappy"
                    ),
                )
            except Exception as exc:
                print(f"  ⚠️ Failed to write FANC ROI count table: {exc}")
                ok = False

    return ok
