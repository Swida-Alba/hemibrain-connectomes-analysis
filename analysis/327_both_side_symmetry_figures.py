#!/usr/bin/env python
"""327 — symmetry from both endpoint sides: L-L, L-R, R-R, R-L mirror pairs.

Question
    The published symmetry score asks only whether a canonical type edge is
    carried by presynaptic neurons on both soma sides. What does the same
    sweep say when the postsynaptic side is read too, so that an edge is split
    into its four directed side classes (L-L, L-R, R-R, R-L) and the score
    measures mirror completeness of the two pairs L-L/R-R and L-R/R-L?

How
    The four classes are separate edges in the pool. Per canonical type pair we
    keep the maximum body-edge weight in each class; at a threshold the class
    edges that reach it form the pool, and a class edge is symmetric when its
    mirror partner is in the pool too:
        score = 2 * (pairs with L-L & R-R + pairs with L-R & R-L) / class edges
    Type edges whose surviving body edges carry no side-known endpoint pair
    form no class edge and therefore leave the denominator — the same strict
    unknown exclusion the `_unknown_excluded` variant uses. The type-edge
    universe, the key policy, the >=3 body-edge floor, the ratio denominator
    and both threshold grids are `322`/`324` unchanged, so `n_type_edges`
    reproduces tables `19`/`23` row for row and only the classification moves.
    The five comparator figures are re-rendered with the new score in panels
    3/6; panels 1/2/4/5 stay identical to the `_unknown_excluded` copies.

Outputs
    data/global_module_compartments/tables/
        25_global_module_both_side_symmetry.csv
        26_full_dataset_both_side_symmetry.csv
    data/global_module_compartments/figures/
        fig1_pan_dataset_comparison_full_dataset_symmetry_both_sides.{png,svg}
        fig1_user_selection_{optic,central_brain,GNG-SEZ,VNC}_both_sides.{png,svg}
    records/2026-12-04_both-side-symmetry/run_manifest_327.json

Gates
    `n_type_edges` equals tables `19`/`23` on every row; class counts sum to
    `n_class_edges`; `n_symmetric_class_edges == 2 * (ipsi + contra)` and never
    exceeds the pool; known + unknown-only type edges sum to `n_type_edges`;
    every defined score is in [0, 1]; in every new SVG panels 1/2/4/5 match the
    `_unknown_excluded` copy after normalizing marker/clip ids and panels 3/6
    differ.

Usage
    python analysis/327_both_side_symmetry_figures.py [--tables-only]
    python analysis/327_both_side_symmetry_figures.py --figures-only
    python analysis/327_both_side_symmetry_figures.py --manifest-only
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import drocat_backend as be  # noqa: E402

be.use_drocat()

OUT = be.PROJECT / "data" / "global_module_compartments"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
RECORD = be.PROJECT / "records" / "2026-12-04_both-side-symmetry"
MODULES = ["optic", "central_brain", "VNC", "GNG/SEZ"]
VOLS = ["FAFB", "MCNS", "BANC"]
FLOORS = list(range(3, 101))
RATIOS_BP = list(range(1, 201))
SYN_TICKS = [3, 25, 50, 75, 100]
SAFE = {"FAFB": "flywire_FAFB_v783", "MCNS": "male-cns_v1_0",
        "BANC": "banc_v888"}
SIDE_COL = {"FAFB": "hemisphere", "MCNS": "somaSide", "BANC": "Soma side"}
SUFFIX = "_both_sides"
BASE_SUFFIX = "_unknown_excluded"
PAN_REF = TABLES / "19_full_dataset_bilateral_share.csv"
MOD_REF = TABLES / "23_global_module_bilateral_edge_share_unknown_excluded.csv"
PAN_OUT = TABLES / "26_full_dataset_both_side_symmetry.csv"
MOD_OUT = TABLES / "25_global_module_both_side_symmetry.csv"
SCORE = "both_side_symmetry_score"
CLASSES = ("LL", "LR", "RR", "RL")


def load(name, file):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def side_frame(vol: str) -> pl.DataFrame:
    d = pl.read_parquet(
        be.NEURON_INDEXES / SAFE[vol] / "neuron_index.parquet",
        columns=["bodyId", SIDE_COL[vol]])
    return (d.with_columns(
        pl.col("bodyId").cast(pl.Utf8),
        pl.col(SIDE_COL[vol]).cast(pl.Utf8).alias("_s"))
        .with_columns(
            pl.when(pl.col("_s").is_in(["left", "L"])).then(pl.lit("L"))
            .when(pl.col("_s").is_in(["right", "R"])).then(pl.lit("R"))
            .otherwise(pl.lit("U")).alias("side"))
        .select("bodyId", "side"))


def class_agg() -> list:
    pre, post = pl.col("pre_side"), pl.col("post_side")
    w = pl.col("weight")
    return [
        w.max().alias("max_all"),
        w.filter((pre == "L") & (post == "L")).max().alias("max_LL"),
        w.filter((pre == "L") & (post == "R")).max().alias("max_LR"),
        w.filter((pre == "R") & (post == "R")).max().alias("max_RR"),
        w.filter((pre == "R") & (post == "L")).max().alias("max_RL"),
    ]


def arrays(stats: pl.DataFrame) -> dict:
    return {k: stats[k].fill_null(0).to_numpy().astype(float)
            for k in ("max_all",) + tuple(f"max_{c}" for c in CLASSES)}


def counts(st: dict, keep: np.ndarray, t: int) -> dict:
    p = {c: keep & (st[f"max_{c}"] >= t) for c in CLASSES}
    ipsi = int((p["LL"] & p["RR"]).sum())
    contra = int((p["LR"] & p["RL"]).sum())
    n_class = int(sum(int(p[c].sum()) for c in CLASSES))
    n_sym = 2 * (ipsi + contra)
    known = int((p["LL"] | p["LR"] | p["RR"] | p["RL"]).sum())
    n_type = int(keep.sum())
    return {
        "n_type_edges": n_type,
        "n_known_type_edges": known,
        "n_unknown_only_type_edges": n_type - known,
        "n_class_edges": n_class,
        "n_class_LL": int(p["LL"].sum()),
        "n_class_LR": int(p["LR"].sum()),
        "n_class_RR": int(p["RR"].sum()),
        "n_class_RL": int(p["RL"].sum()),
        "n_ipsi_mirror_pairs": ipsi,
        "n_contra_mirror_pairs": contra,
        "n_symmetric_class_edges": n_sym,
        SCORE: (n_sym / n_class) if n_class else np.nan,
    }


def sweep(st: dict, ratio: np.ndarray | None, vol: str, module: str | None,
          rows: list) -> None:
    for t in FLOORS:
        c = counts(st, st["max_all"] >= t, t)
        rows.append({"volume": vol, **({"module": module} if module else {}),
                     "axis": "synapse", "threshold": t, **c})
    for bp in RATIOS_BP:
        c = counts(st, ratio >= bp / 1000, 3)
        rows.append({"volume": vol, **({"module": module} if module else {}),
                     "axis": "ratio", "threshold": bp, **c})


def build_pan() -> pd.DataFrame:
    m322 = load("m322", "322_full_dataset_symmetry_panels.py")
    rows = []
    for vol in VOLS:
        print(f"[327] pan {vol}", flush=True)
        km = m322.key_frame(vol)
        side = side_frame(vol).lazy()
        x = (pl.scan_parquet(m322.PAIR_PATH[vol])
             .select("bodyId_pre", "bodyId_post", "weight",
                     "type_pre", "type_post", "pre_typed", "post_typed")
             .with_columns(
                 pl.col("bodyId_pre").cast(pl.Utf8),
                 pl.col("bodyId_post").cast(pl.Utf8),
                 pl.col("type_pre").cast(pl.Utf8),
                 pl.col("type_post").cast(pl.Utf8),
                 pl.col("weight").cast(pl.Int64))
             .filter((pl.col("weight") >= 3)
                     & (pl.col("bodyId_pre") != pl.col("bodyId_post"))
                     & pl.col("pre_typed") & pl.col("post_typed"))
             .join(km.rename({"type": "type_pre", "ckey": "ckey_pre"}).lazy(),
                   on="type_pre", how="left")
             .join(km.rename({"type": "type_post", "ckey": "ckey_post"}).lazy(),
                   on="type_post", how="left")
             .with_columns(
                 pl.coalesce(pl.col("ckey_pre"), pl.concat_str(
                     [pl.lit(f"{vol}::"), pl.col("type_pre")])).alias("key_pre"),
                 pl.coalesce(pl.col("ckey_post"), pl.concat_str(
                     [pl.lit(f"{vol}::"), pl.col("type_post")])).alias("key_post"))
             .join(side.rename({"bodyId": "bodyId_pre", "side": "pre_side"}),
                   on="bodyId_pre", how="left")
             .join(side.rename({"bodyId": "bodyId_post", "side": "post_side"}),
                   on="bodyId_post", how="left")
             .with_columns(pl.col("pre_side").fill_null("U"),
                           pl.col("post_side").fill_null("U"))
             .group_by(["key_pre", "key_post"])
             .agg(*class_agg(), pl.col("weight").sum().alias("weight"),
                  pl.len().alias("n_body_edges"))
             .collect())
        st = arrays(x)
        den = dict(x.group_by("key_post").agg(
            pl.col("weight").sum().alias("den")).iter_rows())
        ratio = np.array([w / den[k] for w, k in
                          zip(x["weight"], x["key_post"])], dtype=float)
        sweep(st, ratio, vol, None, rows)
        print(f"[327] pan {vol}: {x.height:,} type edges at t=3", flush=True)
    return pd.DataFrame(rows)


def build_modules() -> pd.DataFrame:
    m289 = load("m289", "289_global_module_user_selection_figures.py")
    m278 = load("m278", "278_expanded_module_connectivity.py")
    m286 = load("m286", "286_global_module_connectivity.py")
    rows = []
    for vol in VOLS:
        print(f"[327] modules {vol}", flush=True)
        a = m286.load_all(vol)
        x_all = m278.attach(m278.load_edges(vol, a), a, vol).filter(
            pl.col("pre_typed") & pl.col("post_typed"))
        old = pl.read_parquet(
            m289.EXP_PROC / f"module_assignments_expanded_{vol}.parquet").select(
                pl.col("bodyId").cast(pl.Utf8), "module", "module_type")
        clock_types = set(old.filter(pl.col("module") == "clock")[
            "module_type"].to_list())
        key = m289.key_map(vol, clock_types)
        km = pl.DataFrame({"type": list(key), "ckey": list(key.values())})
        side = side_frame(vol)
        x_all = (x_all
                 .join(km.rename({"type": "type_pre", "ckey": "key_pre"}),
                       on="type_pre", how="left")
                 .join(km.rename({"type": "type_post", "ckey": "key_post"}),
                       on="type_post", how="left")
                 .with_columns(
                     pl.coalesce("key_pre", pl.concat_str(
                         [pl.lit(f"{vol}::"), pl.col("type_pre")])).alias("key_pre"),
                     pl.coalesce("key_post", pl.concat_str(
                         [pl.lit(f"{vol}::"), pl.col("type_post")])).alias("key_post"))
                 .join(side.rename({"bodyId": "bodyId_pre", "side": "pre_side"}),
                       on="bodyId_pre", how="left")
                 .join(side.rename({"bodyId": "bodyId_post", "side": "post_side"}),
                       on="bodyId_post", how="left")
                 .with_columns(pl.col("pre_side").fill_null("U"),
                               pl.col("post_side").fill_null("U")))
        x = x_all.filter((pl.col("module_pre") == pl.col("module_post"))
                         & pl.col("module_pre").is_in(MODULES))
        den = (x_all.filter(pl.col("weight") >= 3).group_by("key_post")
               .agg(pl.col("weight").sum().alias("den")))
        for mod in MODULES:
            sub = x.filter(pl.col("module_pre") == mod)
            stats = (sub.group_by(["key_pre", "key_post"])
                     .agg(*class_agg(),
                          pl.col("weight").filter(pl.col("weight") >= 3)
                          .sum().fill_null(0).alias("weight_ge3"))
                     .join(den, on="key_post", how="left")
                     .with_columns((pl.col("weight_ge3") / pl.col("den"))
                                   .alias("ratio")))
            st = arrays(stats)
            ratio = stats["ratio"].to_numpy().astype(float)
            sweep(st, ratio, vol, mod, rows)
            print(f"[327]   {mod}: {stats.height:,} type edges", flush=True)
    return pd.DataFrame(rows)


def check(df: pd.DataFrame, ref: pd.DataFrame, keys: list, label: str) -> dict:
    chk = df.merge(ref[keys + ["n_type_edges"]], on=keys,
                   suffixes=("", "_ref"))
    gates = {
        "rows": len(df),
        "ref_rows": len(ref),
        "n_type_edges_equal": bool((chk.n_type_edges
                                    == chk.n_type_edges_ref).all()),
        "class_sum": bool((df.n_class_LL + df.n_class_LR + df.n_class_RR
                           + df.n_class_RL == df.n_class_edges).all()),
        "symmetric_formula": bool((df.n_symmetric_class_edges
                                   == 2 * (df.n_ipsi_mirror_pairs
                                           + df.n_contra_mirror_pairs)).all()),
        "symmetric_le_pool": bool((df.n_symmetric_class_edges
                                   <= df.n_class_edges).all()),
        "type_edge_partition": bool((df.n_known_type_edges
                                     + df.n_unknown_only_type_edges
                                     == df.n_type_edges).all()),
        "score_in_0_1": bool(df[SCORE].dropna().between(0, 1).all()),
        "undefined_scores": int(df[SCORE].isna().sum()),
    }
    if not (gates["n_type_edges_equal"] and gates["class_sum"]
            and gates["symmetric_formula"] and gates["symmetric_le_pool"]
            and gates["type_edge_partition"] and gates["score_in_0_1"]):
        raise SystemExit(f"[327] {label} gates failed: {gates}")
    return gates


def normalise(svg_text: str) -> str:
    s = re.sub(r'(id="|href="#)m[0-9a-f]{10}', r'\1MID', svg_text)
    return re.sub(r'(id="|url\(#)p[0-9a-f]{10}', r'\1PID', s)


def panels(path: Path) -> dict:
    out = {}
    for el in ET.parse(path).getroot().iter():
        gid = el.get("id")
        if gid and gid.startswith("panel_"):
            out[gid] = hashlib.sha256(
                normalise(ET.tostring(el, encoding="unicode")).encode()
            ).hexdigest()[:12]
    return out


def compare_panels(new: Path, _base: Path):
    base = new.with_name(new.name.replace(SUFFIX, BASE_SUFFIX))
    if not base.is_file():
        raise SystemExit(f"[327] baseline missing: {base}")
    a, b = panels(base), panels(new)
    if set(a) != set(b):
        raise SystemExit(f"[327] panel sets differ: {new}")
    same = sorted(k for k in a if a[k] == b[k])
    diff = sorted(k for k in a if a[k] != b[k])
    if same != ["panel_1", "panel_2", "panel_4", "panel_5"] or \
            diff != ["panel_3", "panel_6"]:
        raise SystemExit(f"[327] {new.name}: panels changed {a} vs {b}")
    return same, diff


def for_render(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["bilateral_edge_share_known_side"] = d[SCORE]
    return d


FIGURE_NAMES = (
    "fig1_pan_dataset_comparison_full_dataset_symmetry_both_sides",
    "fig1_user_selection_optic_both_sides",
    "fig1_user_selection_central_brain_both_sides",
    "fig1_user_selection_GNG-SEZ_both_sides",
    "fig1_user_selection_VNC_both_sides",
)


def refresh_manifest(pan: pd.DataFrame, mod: pd.DataFrame) -> list:
    """Index this run's own outputs; every other manifest entry is preserved."""
    m322 = load("m322", "322_full_dataset_symmetry_panels.py")
    entries = [{"file": str(p.relative_to(OUT)), "sha256": sha256(p),
                "bytes": p.stat().st_size, "rows": len(df)}
               for p, df in ((MOD_OUT, mod), (PAN_OUT, pan))]
    for name in FIGURE_NAMES:
        for ext in (".svg", ".png"):
            p = FIGURES / f"{name}{ext}"
            if not p.is_file():
                raise SystemExit(f"[327] figure missing for the manifest: {p}")
            entries.append({"file": str(p.relative_to(OUT)),
                            "sha256": sha256(p), "bytes": p.stat().st_size})
    m322.update_manifest(entries)
    return entries


def main() -> int:
    tables_only = "--tables-only" in sys.argv
    figures_only = "--figures-only" in sys.argv
    manifest_only = "--manifest-only" in sys.argv
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    RECORD.mkdir(parents=True, exist_ok=True)

    if manifest_only:
        entries = refresh_manifest(pd.read_csv(PAN_OUT), pd.read_csv(MOD_OUT))
        print(f"[327] manifest refreshed with {len(entries)} entries")
        return 0

    if figures_only:
        pan = pd.read_csv(PAN_OUT)
        mod = pd.read_csv(MOD_OUT)
        pan_gates = check(pan, pd.read_csv(PAN_REF),
                          ["volume", "axis", "threshold"], "pan")
        mod_gates = check(mod, pd.read_csv(MOD_REF),
                          ["volume", "module", "axis", "threshold"], "modules")
        print("[327] reusing the written tables", flush=True)
    else:
        pan = build_pan()
        pan_gates = check(pan, pd.read_csv(PAN_REF),
                          ["volume", "axis", "threshold"], "pan")
        pan.to_csv(PAN_OUT, index=False)
        mod = build_modules()
        mod_gates = check(mod, pd.read_csv(MOD_REF),
                          ["volume", "module", "axis", "threshold"], "modules")
        mod.to_csv(MOD_OUT, index=False)
        print(f"[327] tables written: {MOD_OUT.name}, {PAN_OUT.name}", flush=True)

    payload = {
        "generated_at": f"{datetime.now():%Y-%m-%dT%H:%M:%S}",
        "script": "analysis/327_both_side_symmetry_figures.py",
        "definition": "the four side classes are separate edges in the pool; "
                      "score = 2 * (pairs with L-L & R-R + pairs with L-R & "
                      "R-L) / class edges reaching the threshold; type edges "
                      "with no side-known endpoint pair leave the denominator",
        "pan_gates": pan_gates, "module_gates": mod_gates,
        "outputs": [{"file": str(p), "sha256": sha256(p),
                     "bytes": p.stat().st_size, "rows": len(df)}
                    for p, df in ((MOD_OUT, mod), (PAN_OUT, pan))],
    }
    if tables_only:
        (RECORD / "run_manifest_327.json").write_text(
            json.dumps(payload, indent=2) + "\n")
        be.write_provenance(RECORD)
        print("[327] tables only; figures not rendered")
        return 0

    m324 = load("m324", "324_unknown_excluded_symmetry_figures.py")
    m324.SUFFIX = SUFFIX
    m324.FIGURES = FIGURES
    m324.compare_panels = compare_panels
    mod_figs = m324.render_modules(for_render(mod))
    pan_fig = m324.render_pan(for_render(pan))

    figs = [Path(r["svg"]) for r in mod_figs] + [Path(pan_fig["svg"])]
    figs += [Path(str(p).replace(".svg", ".png")) for p in figs]
    payload["module_figures"] = mod_figs
    payload["pan_figure"] = pan_fig
    payload["outputs"] += [{"file": str(p), "sha256": sha256(p),
                            "bytes": p.stat().st_size} for p in figs]
    payload["manifest_entries"] = refresh_manifest(pan, mod)
    (RECORD / "run_manifest_327.json").write_text(
        json.dumps(payload, indent=2) + "\n")
    be.write_provenance(RECORD)
    print("[327] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
