#!/usr/bin/env python
"""328 — Figure 2 (page 4) and Figure S1 (page 12) with both-side symmetry.

Task
    Copy Figure 2 and Figure S1 out of the 1122-2 A4 deck into a new two-page
    file whose ten symmetry panels carry the both-side score of `327`: the four
    side classes L-L, L-R, R-R, R-L are separate edges in the pool, and a class
    edge is symmetric when its mirror partner (L-L/R-R, L-R/R-L) is in the pool
    too. Unknown-side exclusion stays strict: a body edge with an unknown-side
    endpoint forms no class edge, so those type edges leave the denominator.
      page 4  D/D'  pan-dataset full scope      (table 26)
              H/H'  optic global module         (table 25)
      page 12 D/D'  central-brain module        (table 25)
              H/H'  GNG/SEZ module              (table 25)
              L/L'  VNC module, two series      (table 25)
    Every other panel, schematic, coverage picture, axis, tick, label, legend
    and caption run is untouched, so the deck's style is unchanged.

Method
    Each target panel's existing markers are fitted to the values the deck
    currently holds (table 24 for pan D/D', table 23 for the four modules) and
    the fit must be exact. Markers then move to the both-side score and each
    line's custGeom is rewritten through the new marker centres, preserving
    grouping, colours, 1.1165 pt line widths, marker glyphs and every text
    position. The page-4 D-D' caption already states the both-side definition
    and is left alone; the page-12 definition line is reworded for the four
    classes. Notes point at the `_both_sides` SVG copies.

Outputs
    article-level/KRL-clock-connectome-A4-20261122-2_fig2-S1-both-side-symmetry.pptx
    records/2026-12-04_both-side-symmetry/run_manifest_328.json

Gates
    Old-value fit residual <= 2 EMU; 3 series (2 for VNC) with 98/200 markers;
    polylines have matching point counts; no undefined score; new values stay
    inside the panel's 0-1 span; protected XML hashes of every non-series shape
    unchanged on both pages; new deck has 2 slides, 3 / 8 pictures, page
    numbers 4 / 12; source deck sha unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import drocat_backend as be  # noqa: E402

from pptx import Presentation  # noqa: E402
from pptx.util import Pt  # noqa: E402

DECK = (be.PROJECT / "article-level"
        / "KRL-clock-connectome-A4-20261122-2.pptx")
OUT = (be.PROJECT / "article-level"
       / "KRL-clock-connectome-A4-20261122-2_fig2-S1-both-side-symmetry.pptx")
FIG = be.PROJECT / "data" / "global_module_compartments" / "figures"
TABLES = be.PROJECT / "data" / "global_module_compartments" / "tables"
RECORD = be.PROJECT / "records" / "2026-12-04_both-side-symmetry"
OLD_PAN = pd.read_csv(TABLES / "24_full_dataset_bilateral_share_unknown_excluded.csv")
OLD_MOD = pd.read_csv(TABLES / "23_global_module_bilateral_edge_share_unknown_excluded.csv")
NEW_PAN = pd.read_csv(TABLES / "26_full_dataset_both_side_symmetry.csv")
NEW_MOD = pd.read_csv(TABLES / "25_global_module_both_side_symmetry.csv")
SCORE = "both_side_symmetry_score"
OLD_COL = "bilateral_edge_share_known_side"

P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
COLOR_VOL = {"FF7F0E": "FAFB", "1F77B4": "MCNS", "2CA02C": "BANC"}
PANELS = (
    {"page": 3, "gid": 9594, "label": "D", "axis": "synapse", "n": 98,
     "scope": "pan"},
    {"page": 3, "gid": 9595, "label": "D’", "axis": "ratio", "n": 200,
     "scope": "pan"},
    {"page": 3, "gid": 7567, "label": "H", "axis": "synapse", "n": 98,
     "scope": "optic"},
    {"page": 3, "gid": 7568, "label": "H’", "axis": "ratio", "n": 200,
     "scope": "optic"},
    {"page": 11, "gid": 8262, "label": "D", "axis": "synapse", "n": 98,
     "scope": "central_brain"},
    {"page": 11, "gid": 7900, "label": "D’", "axis": "ratio", "n": 200,
     "scope": "central_brain"},
    {"page": 11, "gid": 7903, "label": "H", "axis": "synapse", "n": 98,
     "scope": "GNG/SEZ"},
    {"page": 11, "gid": 7905, "label": "H’", "axis": "ratio", "n": 200,
     "scope": "GNG/SEZ"},
    {"page": 11, "gid": 7895, "label": "L", "axis": "synapse", "n": 98,
     "scope": "VNC"},
    {"page": 11, "gid": 7893, "label": "L’", "axis": "ratio", "n": 200,
     "scope": "VNC"},
)
SVG_SWAP = {
    "pan": ("fig1_pan_dataset_comparison_full_dataset_symmetry_unknown_excluded.svg",
            "fig1_pan_dataset_comparison_full_dataset_symmetry_both_sides.svg"),
    "optic": ("fig1_user_selection_optic_unknown_excluded.svg",
              "fig1_user_selection_optic_both_sides.svg"),
    "central": ("fig1_user_selection_central_brain_unknown_excluded.svg",
                "fig1_user_selection_central_brain_both_sides.svg"),
    "gng": ("fig1_user_selection_GNG-SEZ_unknown_excluded.svg",
            "fig1_user_selection_GNG-SEZ_both_sides.svg"),
    "vnc": ("fig1_user_selection_VNC_unknown_excluded.svg",
            "fig1_user_selection_VNC_both_sides.svg"),
}
NOTES_SWAP = {4: ("pan", "optic"), 12: ("central", "gng", "vnc")}
S1_LINE = ("Symmetry scores use the four side classes (L-L, L-R, R-R, R-L); "
           "edges with an unknown-side endpoint leave the denominator.")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fail(msg: str):
    raise SystemExit(f"[328] {msg}")


def find_shape(shapes, sid):
    for sh in shapes:
        if sh.shape_id == sid:
            return sh
        if str(sh.shape_type).startswith("GROUP"):
            got = find_shape(sh.shapes, sid)
            if got is not None:
                return got
    return None


def ancestor_top(slide, sid):
    for sh in slide.shapes:
        if sh.shape_id == sid:
            return sh
        if str(sh.shape_type).startswith("GROUP"):
            if find_shape(sh.shapes, sid) is not None:
                return sh
    return None


def line_color(sp):
    ln = sp._element.find(f".//{A}ln")
    if ln is None:
        return None
    clr = ln.find(f".//{A}srgbClr")
    return clr.get("val") if clr is not None else None


def series_groups(panel, n):
    out = []
    for ch in panel.shapes:
        try:
            kids = list(ch.shapes)
        except AttributeError:
            continue
        if len(kids) != 2 or "FREEFORM" not in str(kids[0].shape_type):
            continue
        if len(list(kids[1].shapes)) == n:
            out.append((ch, kids[0], list(kids[1].shapes)))
    return out


def replace_custgeom(line, w, h, xs, ys):
    spPr = line._element.spPr
    old = spPr.find(f"{A}custGeom")
    if old is None:
        fail(f"{line.name}: no custGeom")
    idx = list(spPr).index(old)
    spPr.remove(old)
    cust = etree.Element(f"{A}custGeom")
    for tag in ("avLst", "gdLst", "ahLst", "cxnLst"):
        etree.SubElement(cust, f"{A}{tag}")
    etree.SubElement(cust, f"{A}rect", l="0", t="0", r=str(w), b=str(h))
    paths = etree.SubElement(cust, f"{A}pathLst")
    path = etree.SubElement(paths, f"{A}path", w=str(w), h=str(h), fill="none")
    mv = etree.SubElement(path, f"{A}moveTo")
    etree.SubElement(mv, f"{A}pt", x=str(xs[0]), y=str(ys[0]))
    for x, y in zip(xs[1:], ys[1:]):
        ln = etree.SubElement(path, f"{A}lnTo")
        etree.SubElement(ln, f"{A}pt", x=str(x), y=str(y))
    spPr.insert(idx, cust)


def freeze_slide_number(slide, number):
    for fld in slide.shapes._spTree.iter(A + "fld"):
        if fld.get("type") == "slidenum":
            run = etree.Element(A + "r")
            etree.SubElement(run, A + "rPr", lang="zh-CN",
                             altLang="en-US", smtClean="0")
            etree.SubElement(run, A + "t").text = str(number)
            fld.getparent().replace(fld, run)


def values(frame, scope, axis, vol, col):
    if scope == "pan":
        q = frame[(frame.volume == vol) & (frame.axis == axis)]
    else:
        q = frame[(frame.module == scope) & (frame.volume == vol)
                  & (frame.axis == axis)]
    q = q.sort_values("threshold")
    return q.threshold.to_numpy(), q[col].to_numpy()


def protected_hashes(slides, panels, series_ids):
    out = {}
    for page in sorted({p["page"] for p in panels}):
        slide = slides[page]
        pids = {p["gid"] for p in panels if p["page"] == page}
        tops = {ancestor_top(slide, pid).shape_id for pid in pids}
        skip = series_ids[page]
        for sh in slide.shapes:
            if sh.shape_id in tops:
                for ch in sh.shapes:
                    if ch.shape_id in pids or ch.shape_id in skip:
                        continue
                    out[f"p{page} top-child {sh.shape_id}/{ch.shape_id}"] = \
                        hashlib.sha256(etree.tostring(ch._element)).hexdigest()
            else:
                out[f"p{page} top {sh.shape_id}"] = hashlib.sha256(
                    etree.tostring(sh._element)).hexdigest()
        for pid in pids:
            grp = find_shape(slide.shapes, pid)
            for ch in grp.shapes:
                if ch.shape_id in skip:
                    continue
                out[f"p{page} panel-child {pid}/{ch.shape_id}"] = \
                    hashlib.sha256(etree.tostring(ch._element)).hexdigest()
    return out


def update_caption(slide12):
    cap = next((sh for sh in slide12.shapes if sh.has_text_frame
                and sh.text_frame.text.startswith("Figure S1")), None)
    if cap is None:
        fail("page 12 caption not found")
    hits = 0
    for para in cap.text_frame.paragraphs:
        if para.text.strip().startswith("Symmetry scores exclude"):
            for run in para.runs:
                run.text = ""
            para.runs[0].text = S1_LINE
            hits += 1
    if hits != 1:
        fail(f"page 12 definition line: {hits} paragraphs replaced")


def update_notes(slide4, slide12):
    for slide, page in ((slide4, 4), (slide12, 12)):
        text = slide.notes_slide.notes_text_frame.text
        for key in NOTES_SWAP[page]:
            old_name, new_name = SVG_SWAP[key]
            old_path, new_path = str(FIG / old_name), str(FIG / new_name)
            if old_path not in text:
                fail(f"page {page} notes missing {old_name}")
            text = text.replace(old_path, new_path)
        if "_unknown_excluded.svg" in text:
            fail(f"page {page} notes still cite an unknown-excluded SVG")
        for key in NOTES_SWAP[page]:
            if str(FIG / SVG_SWAP[key][1]) not in text:
                fail(f"page {page} notes lost {SVG_SWAP[key][1]}")
        slide.notes_slide.notes_text_frame.text = text


def main() -> int:
    for path in (DECK, TABLES / "26_full_dataset_both_side_symmetry.csv",
                 TABLES / "25_global_module_both_side_symmetry.csv"):
        if not Path(path).is_file():
            fail(f"missing input {path}")
    for _old, new_name in SVG_SWAP.values():
        if not (FIG / new_name).is_file():
            fail(f"missing figure {new_name}")
    deck_sha = sha256(DECK)
    prs = Presentation(str(DECK))
    slides = {3: prs.slides[3], 11: prs.slides[11]}

    collected = {}
    series_ids = {3: set(), 11: set()}
    for panel in PANELS:
        grp = find_shape(slides[panel["page"]].shapes, panel["gid"])
        if grp is None:
            fail(f"page {panel['page']+1}: panel {panel['label']} not found")
        ss = series_groups(grp, panel["n"])
        if len(ss) not in (3, 2):
            fail(f"page {panel['page']+1} {panel['label']}: "
                 f"{len(ss)} series groups")
        collected[panel["gid"]] = ss
        series_ids[panel["page"]] |= {s[0].shape_id for s in ss}
    before = protected_hashes(slides, PANELS, series_ids)

    report = []
    for panel in PANELS:
        seen = set()
        for _sgrp, line, markers in collected[panel["gid"]]:
            vol = COLOR_VOL.get(line_color(line))
            if vol is None or vol in seen:
                fail(f"{panel['label']}: bad/duplicate colour "
                     f"{line_color(line)}")
            seen.add(vol)
            old_frame = OLD_PAN if panel["scope"] == "pan" else OLD_MOD
            new_frame = NEW_PAN if panel["scope"] == "pan" else NEW_MOD
            ot, ov = values(old_frame, panel["scope"], panel["axis"], vol,
                            OLD_COL)
            nt, nv = values(new_frame, panel["scope"], panel["axis"], vol,
                            SCORE)
            if len(ot) != panel["n"] or len(nt) != panel["n"] \
                    or not np.array_equal(ot, nt):
                fail(f"{panel['label']} {vol}: threshold grids do not align")
            if np.isnan(nv).any():
                bad = nt[np.isnan(nv)].tolist()
                fail(f"{panel['label']} {vol}: undefined score at "
                     f"thresholds {bad}")
            markers.sort(key=lambda m: m.left + m.width / 2)
            cx = np.array([m.left + m.width / 2 for m in markers], float)
            cy = np.array([m.top + m.height / 2 for m in markers], float)
            bx, ax = np.polyfit(ot, cx, 1)
            if np.max(np.abs(ax + bx * ot - cx)) > 2:
                fail(f"{panel['label']} {vol}: x mapping is not affine")
            by, ay = np.polyfit(ov, cy, 1)
            res = np.max(np.abs(ay + by * ov - cy))
            if res > 2:
                fail(f"{panel['label']} {vol}: old fit residual {res} EMU")
            ny = ay + by * nv
            lo, hi = sorted((ay, ay + by))
            if ny.min() < lo - 2 or ny.max() > hi + 2:
                fail(f"{panel['label']} {vol}: new values leave 0-1")
            for m, y in zip(markers, ny):
                m.top = int(round(y - m.height / 2))
            off_x, w = line.left, line.width
            raw_x = [m.left + m.width / 2 - off_x for m in markers]
            if min(raw_x) < -2 or max(raw_x) > w + 2:
                fail(f"{panel['label']} {vol}: marker x leaves line bbox")
            top = int(math.floor(ny.min()))
            height = max(1, int(math.ceil(ny.max() - top)))
            line.top = top
            line.height = height
            xs = [min(w, max(0, int(round(x)))) for x in raw_x]
            ys = [min(height, max(0, int(round(y - top)))) for y in ny]
            replace_custgeom(line, w, height, xs, ys)
            report.append({
                "page": panel["page"] + 1, "panel": panel["label"],
                "scope": panel["scope"], "volume": vol,
                "markers": len(markers), "path_points": len(xs),
                "old_fit_max_residual_emu": round(float(res), 3),
                "old_start": float(ov[0]), "old_end": float(ov[-1]),
                "new_start": float(nv[0]), "new_end": float(nv[-1]),
            })
    after = protected_hashes(slides, PANELS, series_ids)
    if before != after:
        changed = sorted(set(before) - set(after)) + [
            k for k in before if k in after and before[k] != after[k]]
        fail(f"non-series shapes changed: {changed}")

    update_notes(slides[3], slides[11])
    update_caption(slides[11])
    freeze_slide_number(slides[3], 4)
    freeze_slide_number(slides[11], 12)

    keep = {3, 11}
    for idx, sld_id in enumerate(list(prs.slides._sldIdLst)):
        if idx not in keep:
            prs.part.drop_rel(sld_id.get(R + "id"))
            prs.slides._sldIdLst.remove(sld_id)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    if sha256(DECK) != deck_sha:
        fail("source deck changed during the run")

    check = Presentation(str(OUT))
    if len(check.slides) != 2:
        fail(f"new deck has {len(check.slides)} slides")
    pics = [sum(1 for sh in s.shapes._spTree.iter(P + "pic"))
            for s in check.slides]
    if pics != [3, 8]:
        fail(f"picture counts {pics}, expected [3, 8]")
    for page, slide in ((3, check.slides[0]), (11, check.slides[1])):
        num = "4" if page == 3 else "12"
        if num not in [sh.text_frame.text.strip() for sh in slide.shapes
                       if sh.has_text_frame]:
            fail(f"page {num} number not frozen")
        for panel in [p for p in PANELS if p["page"] == page]:
            grp = find_shape(slide.shapes, panel["gid"])
            if grp is None:
                fail(f"page {page+1}: lost {panel['label']}")
            ss = series_groups(grp, panel["n"])
            if len(ss) not in (3, 2):
                fail(f"page {page+1} {panel['label']}: {len(ss)} series")
            new_frame = NEW_PAN if panel["scope"] == "pan" else NEW_MOD
            for _sgrp, line, markers in ss:
                path = line._element.find(f".//{A}pathLst/{A}path")
                if len(path) != panel["n"]:
                    fail(f"page {page+1} {panel['label']}: "
                         f"line has {len(path)} points")
                vol = COLOR_VOL.get(line_color(line))
                _t, nv = values(new_frame, panel["scope"], panel["axis"],
                                vol, SCORE)
                cy = np.array([m.top + m.height / 2 for m in
                               sorted(markers,
                                      key=lambda m: m.left + m.width / 2)])
                b, a = np.polyfit(nv, cy, 1)
                if np.max(np.abs(a + b * nv - cy)) > 2:
                    fail(f"page {page+1} {panel['label']} {vol}: "
                         f"new values do not decode")
    for slide, label in ((check.slides[0], "page 4"),
                         (check.slides[1], "page 12")):
        text = slide.notes_slide.notes_text_frame.text
        if "_unknown_excluded.svg" in text:
            fail(f"{label} notes still cite an unknown-excluded SVG")
        if "_both_sides.svg" not in text:
            fail(f"{label} notes cite no both-sides SVG")
    if not any(S1_LINE in sh.text_frame.text for sh in check.slides[1].shapes
               if sh.has_text_frame):
        fail("page 12 definition line not written")

    RECORD.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": f"{datetime.now():%Y-%m-%dT%H:%M:%S}",
        "script": "analysis/328_both_side_symmetry_deck.py",
        "source_deck": {"path": str(DECK), "sha256": deck_sha},
        "output_deck": {"path": str(OUT), "sha256": sha256(OUT),
                        "bytes": OUT.stat().st_size, "slides": 2,
                        "pictures": pics},
        "definition": "the four side classes are separate edges in the pool; "
                      "a class edge is symmetric when its mirror partner is "
                      "in the pool; unknown-side endpoints leave the "
                      "denominator",
        "panels": report,
        "gates": {
            "old_fit_residual_emu": 2, "no_undefined_score": True,
            "series_D_H_L": 3, "series_VNC": 2,
            "markers": {"synapse": 98, "ratio": 200},
            "protected_shapes_unchanged": True,
            "pictures": [3, 8], "page_numbers": [4, 12],
            "source_deck_unchanged": True,
            "notes_updated": True, "caption_updated": True,
        },
    }
    (RECORD / "run_manifest_328.json").write_text(
        json.dumps(payload, indent=2) + "\n")
    be.write_provenance(RECORD)
    print(f"[328] wrote {OUT}")
    for r in report:
        print(f"[328] p{r['page']} {r['panel']} {r['volume']}: "
              f"{r['old_start']:.4f}->{r['new_start']:.4f} ... "
              f"{r['old_end']:.4f}->{r['new_end']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
