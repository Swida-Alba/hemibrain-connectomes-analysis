#!/usr/bin/env python
"""329 — intra-clock symmetry from both endpoint sides (Figure S8 A, A').

Question
    Figure S8 A/A' draws the intra-clock symmetry score of `296`, which reads
    only the presynaptic soma side and keeps unknown-side-only type edges in
    the denominator. What does the same sweep say when the four directed side
    classes L-L, L-R, R-R, R-L are separate edges in the pool and a class edge
    counts as symmetric when its mirror partner is in the pool too?

How
    `296`'s construction is kept exactly — the published `250` type-edge
    extract gates which type pairs are considered at each threshold, and side
    membership is read from ALL floor bodyId edges of the pair, not from the
    thresholded ones. Only the classification changes: presynaptic side becomes
    the four endpoint classes. A body edge with an unknown-side endpoint forms
    no class edge, so a type pair whose floor body edges carry no side-known
    endpoint pair leaves the pool — the strict unknown exclusion, now on both
    endpoints. Class membership at the floor (not at the threshold) is
    required here: the intra-clock body edges are small (FAFB max 86 synapses,
    BANC max 38), so a per-class threshold test empties the pool at the top of
    the t = 1..50 grid.

Outputs
    data/global_module_compartments/tables/
        27_intra_clock_both_side_symmetry.csv
    data/global_module_compartments/figures/
        fig1_intra_clock_enriched_both_sides.{png,svg}
    records/2026-12-04_both-side-symmetry/run_manifest_329.json

Gates
    `n_type_edges` equals table `21` on every row; class counts sum to the
    pool; `n_symmetric_class_edges == 2 * (ipsi + contra)` and never exceeds
    the pool; known + unknown-only type edges sum to `n_type_edges`; every
    defined score is in [0, 1]; panels 1/2/4/5 of the new SVG match
    `fig1_intra_clock_enriched` after normalizing marker/clip ids and panels
    3/6 differ.

Usage
    python analysis/329_intra_clock_both_side_symmetry.py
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
import _symmetry_ratio_panel as srp  # noqa: E402

OUT = be.PROJECT / "data" / "global_module_compartments"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
SWEEP = be.PROJECT / "data" / "clock-network-32types" / "threshold_sweep_1_50"
STABLES = SWEEP / "tables"
RECORD = be.PROJECT / "records" / "2026-12-04_both-side-symmetry"
DS = ["FAFB", "MCNS", "BANC"]
SAFE = {"FAFB": "flywire_FAFB_v783", "MCNS": "male-cns_v1_0",
        "BANC": "banc_v888"}
SIDE_COL = {"FAFB": "hemisphere", "MCNS": "somaSide", "BANC": "Soma side"}
REF = TABLES / "21_intra_clock_symmetry_score.csv"
TABLE_OUT = TABLES / "27_intra_clock_both_side_symmetry.csv"
BASE_SVG = FIGURES / "fig1_intra_clock_enriched.svg"
STAMP = "fig1_intra_clock_enriched_both_sides"
SYN_TICKS = [1, 10, 20, 30, 40, 50]
RATIO_TICKS = [0, 2, 4, 6, 8, 10]
CLASSES = ("LL", "LR", "RR", "RL")
SCORE = "both_side_symmetry_score"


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
        columns=["bodyId", SIDE_COL[vol]]).with_columns(
            pl.col("bodyId").cast(pl.Utf8),
            pl.col(SIDE_COL[vol]).cast(pl.Utf8).alias("_s"))
    return d.with_columns(
        pl.when(pl.col("_s").is_in(["left", "L"])).then(pl.lit("L"))
        .when(pl.col("_s").is_in(["right", "R"])).then(pl.lit("R"))
        .otherwise(pl.lit("U")).alias("side")).select("bodyId", "side")


def class_membership(vol: str, path: Path) -> pl.DataFrame:
    """Per type pair, which of the four endpoint classes occur at the floor."""
    b = pl.read_csv(path).with_columns(
        pl.col("bodyId_pre").cast(pl.Utf8), pl.col("bodyId_post").cast(pl.Utf8),
        pl.col("type_pre").cast(pl.Utf8), pl.col("type_post").cast(pl.Utf8))
    s = side_frame(vol)
    b = (b.join(s.rename({"bodyId": "bodyId_pre", "side": "pre_side"}),
                on="bodyId_pre", how="left")
         .join(s.rename({"bodyId": "bodyId_post", "side": "post_side"}),
               on="bodyId_post", how="left")
         .with_columns(pl.col("pre_side").fill_null("U"),
                       pl.col("post_side").fill_null("U")))
    pre, post = pl.col("pre_side"), pl.col("post_side")
    agg = []
    for c, (a, z) in zip(CLASSES, (("L", "L"), ("L", "R"), ("R", "R"),
                                   ("R", "L"))):
        agg.append(((pre == a) & (post == z)).any().alias(f"any_{c}"))
    return b.group_by(["type_pre", "type_post"]).agg(*agg)


def counts(j: pl.DataFrame) -> dict:
    p = {c: j[f"any_{c}"].fill_null(False).to_numpy() for c in CLASSES}
    ipsi = int((p["LL"] & p["RR"]).sum())
    contra = int((p["LR"] & p["RL"]).sum())
    pool = int(sum(int(p[c].sum()) for c in CLASSES))
    n_sym = 2 * (ipsi + contra)
    known = int((p["LL"] | p["LR"] | p["RR"] | p["RL"]).sum())
    n_type = j.height
    return {
        "n_type_edges": n_type,
        "n_known_type_edges": known,
        "n_unknown_only_type_edges": n_type - known,
        "n_class_edges": pool,
        "n_class_LL": int(p["LL"].sum()),
        "n_class_LR": int(p["LR"].sum()),
        "n_class_RR": int(p["RR"].sum()),
        "n_class_RL": int(p["RL"].sum()),
        "n_ipsi_mirror_pairs": ipsi,
        "n_contra_mirror_pairs": contra,
        "n_symmetric_class_edges": n_sym,
        SCORE: (n_sym / pool) if pool else np.nan,
    }


def build(m) -> pd.DataFrame:
    rows = []
    for vol in DS:
        print(f"[329] {vol}", flush=True)
        mem = class_membership(vol, m.BODYID[vol])
        te = pl.read_csv(m.EXTRACT[vol]).with_columns(
            pl.col("type_pre").cast(pl.Utf8),
            pl.col("type_post").cast(pl.Utf8),
            pl.col("weight").cast(pl.Int64),
            pl.col("connection_ratio_adj").cast(pl.Float64))
        for t in m.GRID:
            j = te.filter(pl.col("weight") >= t).join(
                mem, on=["type_pre", "type_post"], how="left")
            rows.append({"volume": vol, "axis": "synapse", "threshold": t,
                         **counts(j)})
        for pct in m.ADJ_PCT:
            j = te.filter(pl.col("connection_ratio_adj") >= pct / 1000.0).join(
                mem, on=["type_pre", "type_post"], how="left")
            rows.append({"volume": vol, "axis": "ratio", "threshold": pct / 10.0,
                         **counts(j)})
    return pd.DataFrame(rows)


def check(df: pd.DataFrame) -> dict:
    ref = pd.read_csv(REF)
    chk = df.merge(ref[["volume", "axis", "threshold", "n_type_edges"]],
                   on=["volume", "axis", "threshold"], suffixes=("", "_ref"))
    gates = {
        "rows": len(df), "ref_rows": len(ref),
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
        raise SystemExit(f"[329] gates failed: {gates}")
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


def render(m, share: pd.DataFrame) -> tuple[Path, list, list]:
    m._mpl()
    m.FIGURES = FIGURES
    surv = pd.read_csv(STABLES / "01_edge_survival.csv")
    sim = pd.read_csv(STABLES / "03_pairwise_similarity.csv")
    surv_r = pd.read_csv(STABLES / "04_adjratio_edge_survival.csv")
    sim_r = pd.read_csv(STABLES / "06_adjratio_pairwise_similarity.csv")
    fig, axes = m._panel_fig(3, nrows=2)

    ax = axes[0]
    for ds in DS:
        part = surv.sort_values("threshold")
        m._line(ax, part.threshold, part[f"n_{ds}"] / 32.0, m.THEME[ds], ds,
                f"series-{ds}", marker=m.DS_MARKER[ds], alpha=0.4)
    ax.set_yscale("log"); ax.set_ylim(0.1, 100)
    ax.set_yticks([0.1, 1, 10, 100]); ax.set_yticklabels(["0.1", "1", "10", "100"])
    m._log_minor_ticks(ax)
    ax.set_xlim(0.5, 50.5); ax.set_xticks(SYN_TICKS)
    ax.set_xlabel("synapse-count threshold t"); ax.set_ylabel("edges per type")
    ax.legend(frameon=False, loc="upper right").set_gid("legend"); m._despine(ax)

    ax = axes[1]
    for a, b in m.PAIRS:
        part = sim[sim.pair == m.PAIR_LABEL[(a, b)]].sort_values("threshold")
        m._line(ax, part.threshold, part.jaccard, m.PAIR_HUE[(a, b)],
                m.PAIR_LABEL[(a, b)], f"series-jaccard-{a}-{b}",
                marker=m.PAIR_MARKER[(a, b)], alpha=0.6)
    ax.set_ylim(0, 1); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(0.5, 50.5); ax.set_xticks(SYN_TICKS)
    ax.set_xlabel("synapse-count threshold t"); ax.set_ylabel("Jaccard of edges")
    ax.legend(frameon=False, loc="lower left", fontsize=6.6).set_gid("legend")
    m._despine(ax)

    s = share[share.axis == "synapse"].copy()
    s["module"] = "clock"; s["bilateral_edge_share"] = s[SCORE]
    srp.draw(m, axes[2], s, "synapse", "clock", "lower right",
             syn_ticks=SYN_TICKS, syn_xmin=0.5, syn_xmax=50.5)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    ax = axes[3]
    for ds in DS:
        part = surv_r.sort_values("threshold_pct")
        m._line(ax, part.threshold_pct, part[f"n_{ds}"] / 32.0, m.THEME[ds], ds,
                f"series-{ds}", marker=m.DS_MARKER[ds], alpha=0.4)
    ax.set_yscale("log"); ax.set_ylim(0.1, 100)
    ax.set_yticks([0.1, 1, 10, 100]); ax.set_yticklabels(["0.1", "1", "10", "100"])
    m._log_minor_ticks(ax)
    ax.set_xlim(-0.2, 10.2); ax.set_xticks(RATIO_TICKS)
    ax.set_xlabel("adj. ratio threshold r (%)"); ax.set_ylabel("edges per type")
    ax.legend(frameon=False, loc="upper right").set_gid("legend"); m._despine(ax)

    ax = axes[4]
    for a, b in m.PAIRS:
        part = sim_r[sim_r.pair == m.PAIR_LABEL[(a, b)]].sort_values(
            "threshold_pct")
        m._line(ax, part.threshold_pct, part.jaccard, m.PAIR_HUE[(a, b)],
                m.PAIR_LABEL[(a, b)], f"series-jaccard-{a}-{b}",
                marker=m.PAIR_MARKER[(a, b)], alpha=0.6)
    ax.set_ylim(0, 1); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(-0.2, 10.2); ax.set_xticks(RATIO_TICKS)
    ax.set_xlabel("adj. ratio threshold r (%)"); ax.set_ylabel("Jaccard of edges")
    ax.legend(frameon=False, loc="lower left", fontsize=6.6).set_gid("legend")
    m._despine(ax)

    sr = share[share.axis == "ratio"].copy()
    sr["threshold"] = sr["threshold"] * 10.0
    sr["module"] = "clock"; sr["bilateral_edge_share"] = sr[SCORE]
    srp.draw(m, axes[5], sr, "ratio", "clock", "lower right",
             ratio_ticks=RATIO_TICKS, ratio_xmax=10.2)
    axes[5].set_ylim(0, 1.05)
    axes[5].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    _, svg = m._save(fig, STAMP)
    if svg.read_text().count('id="panel_') != 6:
        raise SystemExit("[329] expected six panel groups")
    a, b = panels(BASE_SVG), panels(svg)
    if set(a) != set(b):
        raise SystemExit("[329] panel sets differ from the baseline")
    same = sorted(k for k in a if a[k] == b[k])
    diff = sorted(k for k in a if a[k] != b[k])
    if same != ["panel_1", "panel_2", "panel_4", "panel_5"] or \
            diff != ["panel_3", "panel_6"]:
        raise SystemExit(f"[329] panels changed {a} vs {b}")
    return svg, same, diff


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    RECORD.mkdir(parents=True, exist_ok=True)
    m = load("m250", "250_intra_clock_threshold_sweep.py")

    share = build(m)
    gates = check(share)
    share.to_csv(TABLE_OUT, index=False)
    svg, same, diff = render(m, share)

    outputs = [TABLE_OUT, svg, svg.with_suffix(".png")]
    m322 = load("m322", "322_full_dataset_symmetry_panels.py")
    m322.update_manifest([
        {"file": str(TABLE_OUT.relative_to(OUT)), "sha256": sha256(TABLE_OUT),
         "bytes": TABLE_OUT.stat().st_size, "rows": len(share)},
        *[{"file": str(p.relative_to(OUT)), "sha256": sha256(p),
           "bytes": p.stat().st_size} for p in outputs[1:]],
    ])
    payload = {
        "generated_at": f"{datetime.now():%Y-%m-%dT%H:%M:%S}",
        "script": "analysis/329_intra_clock_both_side_symmetry.py",
        "definition": "the four endpoint classes are separate edges in the "
                      "pool and class membership is read at the floor, as "
                      "`296` does for the presynaptic side; score = 2 * "
                      "(pairs with L-L & R-R + pairs with L-R & R-L) / class "
                      "edges; type pairs with no side-known endpoint pair "
                      "leave the denominator",
        "gates": gates,
        "figure": {"svg": str(svg), "same_panels": same, "diff_panels": diff},
        "outputs": [{"file": str(p), "sha256": sha256(p),
                     "bytes": p.stat().st_size} for p in outputs],
    }
    (RECORD / "run_manifest_329.json").write_text(
        json.dumps(payload, indent=2) + "\n")
    be.write_provenance(RECORD)
    print("[329] done")
    for vol in DS:
        for axis, thr in (("synapse", 1.0), ("synapse", 50.0),
                          ("ratio", 0.0), ("ratio", 10.0)):
            r = share[(share.volume == vol) & (share.axis == axis)
                      & (share.threshold == thr)]
            if not r.empty:
                print(f"[329] {vol} {axis} {thr}: "
                      f"{r[SCORE].iloc[0]:.4f} pool={int(r.n_class_edges.iloc[0])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
