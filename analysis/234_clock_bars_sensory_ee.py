#!/usr/bin/env python
"""234 — clock-bar figure variant with the E→E sensory wedge split out.

Question
    The `223` clock-bar figure splits E→E into visual / other. Add a third
    E→E wedge for the **non-visual sensory** share (the "other sensory" of
    `232`/`233`), carved out of E→E other, as a new additive figure version.

Inputs
    data/clock-upstream-2hop/dataset_baseline/tables/
        14_clock_bars_fm_dataset_rows.csv   (223 six-segment rows)
    196 build_context/build_gate (adj1) L2 routes with 187 category, for the
    per-clock and per-dataset E→E sensory fraction.

Outputs
    data/clock-upstream-2hop/dataset_baseline/tables/
        19_clock_bars_sensory_rows.csv
    data/clock-upstream-2hop/dataset_baseline/figures/
        clock_bars_fm_with_dataset_baseline_sensory.{png,svg}
    records/<date>_type_mapper-clock-bars-sensory-ee/
        record.md, run_manifest.json, provenance.json

Method
    For FAFB/MCNS at the >1% adj gate, E→E routes (via E, source E) are split
    by the upstream modality (sensory cell_class / sensory superclass, not
    visual). **Central relay types that lie on the sensory→clock paths
    (thermo_hygro / sensory_ascending, `233`) are also treated as sensory.**
    Per clock type the sensory fraction of E→E weight is averaged
    FAFB+MCNS; dataset rows use the equal-type mean over targets. The fraction
    multiplies the row's existing E→E eio and is subtracted from E→E other, so
    every row still sums to 1. No path is recounted beyond the 196 rebuild.

Rule
    Additive variant: the original `223` figure and `14` table are untouched.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ANALYSIS))
import drocat_backend as be  # noqa: E402


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, ANALYSIS / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


m196 = _load("m196", "196_clock_upstream_thresholds.py")
m223 = _load("m223", "223_dataset_baseline_clock_compare.py")
m232 = _load("m232", "232_ee_sensory_nonvisual.py")

OUT = m223.OUT
TABLES = m223.TABLES
FIGURES = m223.FIGURES
BARS = TABLES / "14_clock_bars_fm_dataset_rows.csv"

SEGMENTS7 = [
    ("IE", "#1F4E79", "I→E"),
    ("II", "#6BAED6", "I→I"),
    ("EI", "#2CA02C", "E→I"),
    ("O", "#7B3294", "O (modulatory)"),
    ("EEVIS", "#FDB863", "E→E visual"),
    ("EESENS", "#FDB863", "E→E sensory"),
    ("EEOTH", "#D95F02", "E→E other"),
]


def log(*a):
    print("[234]", *a, flush=True)


def fail(msg):
    raise SystemExit(f"[234] {msg}")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def sensory_frac(l2: pd.DataFrame, relay: set):
    ee = l2[(l2.via_sign == "E") & (l2.sign == "E")].copy()
    cc = ee.cell_class.fillna("")
    sc = ee.superclass.fillna("")
    mask = ((cc.isin(m232.MODALITY) | sc.isin(m232.SENSORY_SUPER)
             | ee.upstream_key.isin(relay))
            & ~ee.category.eq("visual") & ~cc.eq("visual"))
    ee_w = ee.groupby("clock_type").weight.sum()
    se_w = ee[mask].groupby("clock_type").weight.sum()
    per = (se_w / ee_w).replace([np.inf, -np.inf], np.nan)
    per = per[ee_w > 0].fillna(0.0)
    dataset = float(per.mean()) if len(per) else 0.0
    return per.to_dict(), dataset


def sensory_relay_set() -> set:
    """Central relay types on sensory→clock paths (233), treated as sensory.

    Reads the thermo_hygro / sensory_ascending shared paths and collects the
    intermediate (non-source, non-clock) types; clock relays are excluded.
    """
    base = (ROOT / "data" / "clock-paths-32types" / "modules"
            / "fm_shared_all" / "tables" / "1pct" / "input")
    clock = set(m196.m183.CLOCK)
    relay = set()
    for mod in ("thermo_hygro", "sensory_ascending"):
        d = pd.read_csv(base / mod / "shared_paths.csv")
        for p in d.path:
            for tok in p.split("->")[1:-1]:
                key = tok.split("::")[-1]
                if key not in clock:
                    relay.add(key)
    return relay


def main():
    snap = m196.m183.get_mapper_snapshot()
    if not snap.loaded:
        fail(f"type mapper unavailable: {snap.metadata()}")
    relay = sensory_relay_set()
    log(f"sensory-path relay types treated as sensory: {len(relay)}")
    frac = {}
    for lab in ("FAFB", "MCNS"):
        ctx = m196.build_context(lab, snap)
        got = m196.build_gate(ctx, "adj1")
        per, ds = sensory_frac(got["l2"], relay)
        frac[lab] = (per, ds)
        log(f"{lab}: per-clock sensory frac mean {np.mean(list(per.values())):.3f}, "
            f"dataset {ds:.3f}")

    t = pd.read_csv(BARS)
    sens = []
    for r in t.itertuples(index=False):
        ee = float(r.EE_visual_eio) + float(r.EE_other_eio)
        if r.row_type == "clock_type":
            f = np.mean([frac[lab][0].get(r.clock_type, 0.0)
                         for lab in ("FAFB", "MCNS")])
        elif r.row_type == "clock_average":
            lab = "FAFB" if r.label.startswith("FAFB") else "MCNS"
            vals = list(frac[lab][0].values())
            f = float(np.mean(vals)) if vals else 0.0
        else:
            lab = "FAFB" if r.label.startswith("FAFB") else "MCNS"
            f = frac[lab][1]
        s = min(ee * f, float(r.EE_other_eio))
        sens.append(s)
    t["EE_sensory_eio"] = sens
    t["EE_other_eio"] = t.EE_other_eio - t.EE_sensory_eio
    p_tab = TABLES / "19_clock_bars_sensory_rows.csv"
    t.to_csv(p_tab, index=False)
    log(f"rows {len(t)}; sensory eio mean "
        f"{t[t.row_type=='clock_type'].EE_sensory_eio.mean():.4f}")

    fig_clock_bars_sensory(t)

    record = be.new_record("type_mapper-clock-bars-sensory-ee")
    be.preserve_prior_manifest(record)
    be.write_provenance(record)
    prov = be.provenance()
    png = FIGURES / "clock_bars_fm_with_dataset_baseline_sensory.png"
    svg = png.with_suffix(".svg")
    raster = FIGURES / "clock_bars_fm_with_dataset_baseline_sensory_raster.svg"
    run_manifest = {
        "stamp": "v1",
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "question": "clock-bar variant with the E→E sensory wedge",
        "method": "196 adj1 L2 E→E modality fraction + central relays on "
                  "sensory paths (233) x row E→E eio, carved from E→E other; "
                  "additive variant of 223",
        "inputs": [{"path": str(BARS.relative_to(ROOT)), "sha256": sha256(BARS),
                    "bytes": BARS.stat().st_size}],
        "outputs": [{"path": str(p.relative_to(OUT)), "sha256": sha256(p),
                     "bytes": p.stat().st_size}
                    for p in (p_tab, png, svg, raster)],
        "provenance": prov,
    }
    (record / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")
    cm = t[t.row_type == "clock_type"].EE_sensory_eio.mean()
    rec = [
        f"# 234 — clock-bar variant with E→E sensory  "
        f"({datetime.now():%Y-%m-%d})",
        "",
        "**Question.** Show the non-visual sensory share of E→E as its own "
        "wedge in the `223` clock-bar figure.",
        "",
        "**Method.** 196 adj1 L2 E→E routes split by upstream modality; "
        "**central relay types on the sensory→clock paths (`233`) are treated "
        "as sensory**. The per-clock (F/M mean) / dataset sensory fraction of "
        "E→E multiplies the row's E→E eio and is subtracted from E→E other. "
        "Additive variant; the original figure and `14` are untouched.",
        "",
        f"**Result.** 32 clock rows carry a mean E→E sensory wedge of "
        f"**{100*cm:.2f}%** of EIO; rows still sum to 1. Seven segments: I→E, "
        "I→I, E→I, O, E→E visual, E→E sensory, E→E other.",
        "",
        "**Outputs.** `tables/19_clock_bars_sensory_rows.csv`; "
        "`figures/clock_bars_fm_with_dataset_baseline_sensory.{png,svg}`; "
        "`figures/clock_bars_fm_with_dataset_baseline_sensory_raster.svg` "
        "(bars as one embedded raster image; spines/ticks/labels/legend stay "
        "vector).",
        "",
        "**Style.** E→E visual and E→E sensory share the visual colour "
        "(`#FDB863`); the visual wedge carries a `///` slash hatch so the two "
        "remain distinguishable, sensory is plain, the visual→sensory "
        "border is a solid black line, and the plotting area is square "
        "(583.4 × 583.4 pt; width widened, height unchanged). The `///` hatch "
        "is materialized as explicit clipped `<line>` elements in the SVG, "
        "because PowerPoint drops SVG pattern fills on conversion to shapes; "
        "the legend's visual swatch keeps its outline.",
        "",
        "**Caveats.** Sensory = modality cell_class / sensory superclass (not "
        "visual, `232`) **plus the central relay types on sensory→clock paths "
        "(`233`)**, per the user's instruction; the fraction is of E→E weight, "
        "applied to the row's E→E eio. Summary rows use the volume mean / "
        "equal-type fraction.",
        "",
        f"**Provenance.** DROCAT `{prov['drocat_sha']}`, "
        f"dirty={prov['drocat_dirty']}; script "
        "`analysis/234_clock_bars_sensory_ee.py`.",
    ]
    (record / "record.md").write_text("\n".join(rec) + "\n", encoding="utf-8")
    log(f"record: {record}")
    log("DONE")


def _materialize_hatch(path: Path):
    """Replace SVG <pattern> hatch fills with explicit clipped lines.

    PowerPoint drops pattern fills when an SVG is converted to editable
    shapes, so each pattern-filled rectangle (visual wedges + the legend
    swatch) becomes individual 45-degree line segments, pre-clipped to the
    rectangle so no SVG clipPath is needed either.
    """
    import re

    from lxml import etree
    svg = "http://www.w3.org/2000/svg"
    tree = etree.parse(str(path), etree.XMLParser(remove_blank_text=False))
    root = tree.getroot()
    num = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
    for el in list(root.iter(f"{{{svg}}}path")):
        style = el.get("style", "")
        if not re.search(r"fill:\s*url\(#", style):
            continue
        vals = [float(x) for x in num.findall(el.get("d", ""))]
        if len(vals) < 8:
            continue
        xs, ys = vals[0::2], vals[1::2]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        w, h = x1 - x0, y1 - y0
        if w <= 0 or h <= 0:
            continue
        parent = el.getparent()
        idx = parent.index(el)
        stroke = re.search(r"stroke:\s*([^;\"]+)", style)
        legend_swatch = bool(stroke and stroke.group(1).strip() != "none")
        grp = etree.Element(f"{{{svg}}}g")
        if legend_swatch:
            # Preserve the orange E->E background fill behind the materialized hatch lines.
            bg_fill = etree.SubElement(grp, f"{{{svg}}}rect")
            bg_fill.set("x", f"{x0:.6f}")
            bg_fill.set("y", f"{y0:.6f}")
            bg_fill.set("width", f"{w:.6f}")
            bg_fill.set("height", f"{h:.6f}")
            bg_fill.set("style", "fill: #fdb863; stroke: none")
            hatch_parent = etree.SubElement(grp, f"{{{svg}}}g")
        else:
            hatch_parent = grp
        hatch_parent.set("style", "stroke: #8c510a; stroke-width: 0.4; "
                                  "stroke-linecap: butt")
        spacing = 3.6
        k = -h
        while k <= w:
            t0 = max(0.0, -k / h)
            t1 = min(1.0, (w - k) / h)
            if t0 < t1:
                line = etree.SubElement(hatch_parent, f"{{{svg}}}line")
                line.set("x1", f"{x0 + k + t0 * h:.6f}")
                line.set("y1", f"{y1 - t0 * h:.6f}")
                line.set("x2", f"{x0 + k + t1 * h:.6f}")
                line.set("y2", f"{y1 - t1 * h:.6f}")
            k += spacing
        if legend_swatch:
            outline = etree.SubElement(grp, f"{{{svg}}}rect")
            outline.set("x", f"{x0:.6f}")
            outline.set("y", f"{y0:.6f}")
            outline.set("width", f"{w:.6f}")
            outline.set("height", f"{h:.6f}")
            outline.set("style", f"fill: none; stroke: {stroke.group(1).strip()}; "
                                 "stroke-width: 0.7")
        parent.insert(idx, grp)
        parent.remove(el)
    for pat in list(root.iter(f"{{{svg}}}pattern")):
        pid = pat.get("id", "")
        if not any(pid and pid in (e.get("style") or "")
                   for e in root.iter()):
            pat.getparent().remove(pat)
    tree.write(str(path), encoding="utf-8", xml_declaration=True,
               doctype=tree.docinfo.doctype)


def _draw_visual_hatch(ax, y, lefts, vals, k_vis, k_sens,
                       set_gid: bool = False):
    """Draw E->E visual hatch and solid visual/sensory boundary without halo boxes."""
    vis = ax.barh(y, vals[:, k_vis], left=lefts[:, k_vis], height=1.0,
                  facecolor="none", edgecolor="#8C510A", hatch="///",
                  linewidth=0.0, zorder=3)
    if set_gid:
        for p in vis:
            p.set_gid("bar")
    edge = lefts[:, k_vis] + vals[:, k_vis]
    for i, x in enumerate(edge):
        if vals[i, k_vis] > 0 and vals[i, k_sens] > 0:
            ln = ax.plot([x, x], [y[i] - 0.5, y[i] + 0.5], color="#000000",
                         lw=0.35, zorder=5, solid_capstyle="butt")
            if set_gid:
                ln[0].set_gid("boundary")


def write_raster_bars_svg(d: pd.DataFrame):
    """New SVG variant: the plotted bars are one embedded raster image.

    The bars (segments + hatch + visual/sensory border + row edges) render to
    a single PNG embedded at the axes rectangle; spines, ticks, labels, title,
    legend and on-bar values stay vector. Spine lines are not in the raster.
    """
    import base64
    import io
    import re

    import matplotlib.pyplot as plt
    from lxml import etree
    from matplotlib.patches import Rectangle
    svg = "http://www.w3.org/2000/svg"
    xlink = "http://www.w3.org/1999/xlink"
    src = FIGURES / "clock_bars_fm_with_dataset_baseline_sensory.svg"
    out = FIGURES / "clock_bars_fm_with_dataset_baseline_sensory_raster.svg"
    tree = etree.parse(str(src), etree.XMLParser(remove_blank_text=False))
    root = tree.getroot()
    axes = next(g for g in root.iter(f"{{{svg}}}g") if g.get("id") == "axes_1")
    bg = next(g for g in axes if g.get("id") == "patch_2")
    nums = [float(x) for x in
            re.findall(r"[-+]?\d*\.?\d+", bg.find(f"{{{svg}}}path").get("d"))]
    xs, ys = nums[0::2], nums[1::2]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = x1 - x0, y1 - y0

    d = d.reset_index(drop=True)
    n_ind = int((d.row_type == "clock_type").sum())
    n_avg = int((d.row_type == "clock_average").sum())
    n_base = int((d.row_type == "dataset_baseline").sum())
    gap = 0.5
    y_ind = np.arange(n_ind, dtype=float)
    y_avg = (n_ind - 1) + (1.0 + gap) + np.arange(n_avg, dtype=float)
    y_base = y_avg[-1] + (1.0 + gap) + np.arange(n_base, dtype=float)
    y = np.concatenate([y_ind, y_avg, y_base])
    cols = ["IE_eio", "II_eio", "EI_eio", "O_eio",
            "EE_visual_eio", "EE_sensory_eio", "EE_other_eio"]
    vals = d[cols].to_numpy(float)
    k_vis = [i for i, (key, _, _) in enumerate(SEGMENTS7) if key == "EEVIS"][0]
    k_sens = [i for i, (key, _, _) in enumerate(SEGMENTS7) if key == "EESENS"][0]

    dpi = 400
    plt.rcParams["hatch.linewidth"] = 0.4
    fig = plt.figure(figsize=(w / 72, h / 72), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(y[-1] + 0.5, -0.5)
    lefts = m223._stacked(ax, vals, 1.0, positions=y, segments=SEGMENTS7)
    _draw_visual_hatch(ax, y, lefts, vals, k_vis, k_sens, set_gid=False)
    for yy in y:
        ax.add_patch(Rectangle((0, yy - 0.5), 1, 1.0, fill=False,
                               edgecolor="#4D4D4D", linewidth=0.35, zorder=6))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()

    for g in list(root.iter(f"{{{svg}}}g")):
        if g.get("id") in ("bars", "rowedge", "boundary"):
            g.getparent().remove(g)
    img = etree.Element(f"{{{svg}}}image")
    img.set("x", f"{x0:.6f}")
    img.set("y", f"{y0:.6f}")
    img.set("width", f"{w:.6f}")
    img.set("height", f"{h:.6f}")
    img.set("preserveAspectRatio", "none")
    img.set(f"{{{xlink}}}href", f"data:image/png;base64,{b64}")
    axes.insert(list(axes).index(bg) + 1, img)
    tree.write(str(out), encoding="utf-8", xml_declaration=True,
               doctype=tree.docinfo.doctype)
    log(f"raster-bars svg: {out.name} ({len(b64)} b64 chars)")


def fig_clock_bars_sensory(d: pd.DataFrame):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    plt.rcParams["hatch.linewidth"] = 0.4
    m223._mpl()
    d = d.reset_index(drop=True)
    n_ind = int((d.row_type == "clock_type").sum())
    n_avg = int((d.row_type == "clock_average").sum())
    n_base = int((d.row_type == "dataset_baseline").sum())
    gap = 0.5
    y_ind = np.arange(n_ind, dtype=float)
    y_avg = (n_ind - 1) + (1.0 + gap) + np.arange(n_avg, dtype=float)
    y_base = y_avg[-1] + (1.0 + gap) + np.arange(n_base, dtype=float)
    y = np.concatenate([y_ind, y_avg, y_base])
    cols = ["IE_eio", "II_eio", "EI_eio", "O_eio",
            "EE_visual_eio", "EE_sensory_eio", "EE_other_eio"]
    vals = d[cols].to_numpy(float)
    fig, ax = plt.subplots(figsize=(10.7, 9.4))
    ax.set_box_aspect(1)
    lefts = m223._stacked(ax, vals, 1.0, positions=y, segments=SEGMENTS7,
                          gid="bar")
    # visual and sensory share the visual colour; the visual wedge carries a
    # slash hatch overlay so the two remain distinguishable
    k_vis = [i for i, (key, _, _) in enumerate(SEGMENTS7) if key == "EEVIS"][0]
    k_sens = [i for i, (key, _, _) in enumerate(SEGMENTS7) if key == "EESENS"][0]
    _draw_visual_hatch(ax, y, lefts, vals, k_vis, k_sens, set_gid=True)
    for i in range(len(d)):
        for k, (key, color, _label) in enumerate(SEGMENTS7):
            v = vals[i, k]
            if v < 0.02:
                continue
            txt = ax.text(lefts[i, k] + v / 2, y[i], f"{100*v:.0f}",
                          ha="center", va="center", zorder=7,
                          fontsize=5.8 if v >= 0.04 else 4.8,
                          color=("white" if color in ("#1F4E79", "#7B3294",
                                                      "#2CA02C")
                                 else "#222222"))
            txt.set_gid("on-bar-value")
    ax.set_yticks(y)
    ax.set_yticklabels(d.label.tolist(), fontsize=6.0)
    labels = ax.get_yticklabels()
    for tt in labels:
        tt.set_gid("y-tick-label")
    for tt in labels[-(n_avg + n_base):]:
        tt.set_fontweight("bold")
        tt.set_fontsize(6.4)
    ax.set_ylim(y[-1] + 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels([f"{100*v:.0f}" for v in (0, .2, .4, .6, .8, 1)])
    ax.set_xlabel("seven-segment E/I/O share (%)", fontsize=8.2)
    ax.set_ylabel("clock type (F/M mean) / per-volume mean / dataset",
                  fontsize=7.4)
    ax.xaxis.label.set_gid("x-axis-label")
    ax.yaxis.label.set_gid("y-axis-label")
    ax.set_title(
        "FAFB+MCNS mean of the 32 clock types (realized 183, His=I)\n"
        "E→E split into visual / sensory / other",
        fontsize=10.2)
    ax.title.set_gid("title")
    handles = []
    for key, c, l in SEGMENTS7:
        if key == "EEVIS":
            handles.append(Patch(facecolor=c, edgecolor="#8C510A",
                                 hatch="///", label=l))
        else:
            handles.append(Patch(facecolor=c, label=l))
    ax.legend(handles=handles, loc="upper center", ncol=7, frameon=False,
              fontsize=7.0, bbox_to_anchor=(0.5, -0.065)).set_gid("legend")
    for tt in ax.get_xticklabels():
        tt.set_gid("x-tick-label")
    ax.grid(False)
    for yy in y:
        r = Rectangle((0, yy - 0.5), 1, 1.0, fill=False,
                      edgecolor="#4D4D4D", linewidth=0.35, zorder=6)
        r.set_gid("rowedge")
        ax.add_patch(r)
    m223._despine(ax)
    fig.tight_layout()
    m223._save(fig, "clock_bars_fm_with_dataset_baseline_sensory")
    m223._group_svg(FIGURES / "clock_bars_fm_with_dataset_baseline_sensory.svg")
    _materialize_hatch(FIGURES / "clock_bars_fm_with_dataset_baseline_sensory.svg")
    write_raster_bars_svg(d)


if __name__ == "__main__":
    main()