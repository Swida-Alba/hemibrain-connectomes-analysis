#!/usr/bin/env python
"""330 — Figure 2, Figure S1 and Figure S8 with both-side symmetry.

Task
    Extend `328`'s two-page deck with a third page holding the updated
    Figure S8 (deck page 19), whose A/A' intra-clock symmetry panels carry the
    both-side score of `329`. The ten Figure 2 / Figure S1 panels are refitted
    exactly as in `328`; the two S8 panels are refitted the same way:
      page 4  D/D'  pan-dataset full scope      (table 26)
              H/H'  optic global module         (table 25)
      page 12 D/D'  central-brain module        (table 25)
              H/H'  GNG/SEZ module              (table 25)
              L/L'  VNC module, two series      (table 25)
      page 19 A/A'  intra-clock symmetry        (table 27)
    Every other panel, schematic, coverage picture, axis, tick, label, legend
    and caption run is untouched.

Method
    Each target panel's markers are fitted to the values the source deck holds
    (tables 24/23 for pages 4 and 12, table 21 for page 19) and the fit must be
    exact; markers then move to the both-side score and each line's custGeom is
    rewritten through the new marker centres. Notes point at the `_both_sides`
    SVGs. The page-4 and page-19 captions already describe the both-side
    reading ("shared L-L and R-R, L-R and R-L" / "same as Figure 2") and are
    left alone; the page-12 definition line is reworded for the four classes.

Outputs
    article-level/KRL-clock-connectome-A4-20261122-2_fig2-S1-S8-both-side-symmetry.pptx
    archive/2026-12-04_fig2-S1-both-side-before-S8/
        KRL-clock-connectome-A4-20261122-2_fig2-S1-both-side-symmetry.pptx
    records/2026-12-04_both-side-symmetry/run_manifest_330.json

Gates
    Old-value fit residual <= 2 EMU; 3 series (2 for VNC) with 98/200 markers
    on pages 4/12 and 50/101 on page 19; polylines have matching point counts;
    no undefined score; new values stay inside each panel's 0-1 span; protected
    XML hashes of every non-series shape unchanged on all three pages; new deck
    has 3 slides, 3 / 8 / 2 pictures, page numbers 4 / 12 / 19; source deck sha
    unchanged.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import drocat_backend as be  # noqa: E402

from pptx import Presentation  # noqa: E402
from pptx.util import Pt  # noqa: E402


def load(name, file):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m328 = load("m328", "328_both_side_symmetry_deck.py")
find_shape, ancestor_top = m328.find_shape, m328.ancestor_top
line_color, series_groups = m328.line_color, m328.series_groups
replace_custgeom, freeze_slide_number = m328.replace_custgeom, m328.freeze_slide_number
protected_hashes, sha256, fail = m328.protected_hashes, m328.sha256, m328.fail
COLOR_VOL, A, P, R = m328.COLOR_VOL, m328.A, m328.P, m328.R

DECK = m328.DECK
OUT = (be.PROJECT / "article-level"
       / "KRL-clock-connectome-A4-20261122-2_fig2-S1-S8-both-side-symmetry.pptx")
PRIOR = m328.OUT
ARCHIVE = be.PROJECT / "archive" / "2026-12-04_fig2-S1-both-side-before-S8"
FIG, TABLES, RECORD = m328.FIG, m328.TABLES, m328.RECORD
SCORE, OLD_COL = m328.SCORE, m328.OLD_COL
S8_OLD = pd.read_csv(TABLES / "21_intra_clock_symmetry_score.csv")
S8_NEW = pd.read_csv(TABLES / "27_intra_clock_both_side_symmetry.csv")
S8_SVG = ("fig1_intra_clock_enriched.svg",
          "fig1_intra_clock_enriched_both_sides.svg")

PANELS = list(m328.PANELS) + [
    {"page": 18, "gid": 11, "label": "A", "axis": "synapse", "n": 50,
     "scope": "clock"},
    {"page": 18, "gid": 913, "label": "A’", "axis": "ratio", "n": 101,
     "scope": "clock"},
]
KEEP = {3, 11, 18}
PAGE_NUM = {3: "4", 11: "12", 18: "19"}
PICS = [3, 8, 2]


def values(panel, vol, new: bool):
    scope, axis = panel["scope"], panel["axis"]
    if scope == "clock":
        frame = S8_NEW if new else S8_OLD
        col = SCORE if new else "symmetry_score"
        q = frame[(frame.volume == vol) & (frame.axis == axis)]
    else:
        old_frame = m328.OLD_PAN if scope == "pan" else m328.OLD_MOD
        new_frame = m328.NEW_PAN if scope == "pan" else m328.NEW_MOD
        frame = new_frame if new else old_frame
        col = SCORE if new else OLD_COL
        q = (frame[(frame.volume == vol) & (frame.axis == axis)] if scope == "pan"
             else frame[(frame.module == scope) & (frame.volume == vol)
                        & (frame.axis == axis)])
    q = q.sort_values("threshold")
    return q.threshold.to_numpy(), q[col].to_numpy()


def update_notes(slides):
    for page, keys in ((3, ("pan", "optic")), (11, ("central", "gng", "vnc")),
                       (18, ("clock",))):
        slide = slides[page]
        text = slide.notes_slide.notes_text_frame.text
        if keys == ("clock",):
            old_path = str(FIG / S8_SVG[0])
            if old_path not in text:
                fail(f"page 19 notes missing {S8_SVG[0]}")
            text = text.replace(old_path, str(FIG / S8_SVG[1]))
            if str(FIG / S8_SVG[1]) not in text:
                fail("page 19 notes lost the both-sides SVG")
        else:
            for key in keys:
                old_name, new_name = m328.SVG_SWAP[key]
                old_path = str(FIG / old_name)
                if old_path not in text:
                    fail(f"page {page+1} notes missing {old_name}")
                text = text.replace(old_path, str(FIG / new_name))
        if "_unknown_excluded.svg" in text:
            fail(f"page {page+1} notes still cite an unknown-excluded SVG")
        slide.notes_slide.notes_text_frame.text = text


def main() -> int:
    for path in (DECK, PRIOR, TABLES / "27_intra_clock_both_side_symmetry.csv",
                 FIG / S8_SVG[1]):
        if not Path(path).is_file():
            fail(f"missing input {path}")
    for _old, new_name in m328.SVG_SWAP.values():
        if not (FIG / new_name).is_file():
            fail(f"missing figure {new_name}")
    deck_sha = sha256(DECK)
    prs = Presentation(str(DECK))
    slides = {p: prs.slides[p] for p in KEEP}

    collected, series_ids = {}, {p: set() for p in KEEP}
    for panel in PANELS:
        grp = find_shape(slides[panel["page"]].shapes, panel["gid"])
        if grp is None:
            fail(f"page {panel['page']+1}: panel {panel['label']} not found")
        ss = series_groups(grp, panel["n"])
        if len(ss) not in (3, 2):
            fail(f"page {panel['page']+1} {panel['label']}: {len(ss)} series")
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
            ot, ov = values(panel, vol, new=False)
            nt, nv = values(panel, vol, new=True)
            if len(ot) != panel["n"] or len(nt) != panel["n"] \
                    or not np.array_equal(ot, nt):
                fail(f"{panel['label']} {vol}: threshold grids do not align")
            if np.isnan(nv).any():
                fail(f"{panel['label']} {vol}: undefined score at "
                     f"{nt[np.isnan(nv)].tolist()}")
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

    update_notes(slides)
    m328.update_caption(slides[11])
    for page, num in PAGE_NUM.items():
        freeze_slide_number(slides[page], num)

    for idx, sld_id in enumerate(list(prs.slides._sldIdLst)):
        if idx not in KEEP:
            prs.part.drop_rel(sld_id.get(R + "id"))
            prs.slides._sldIdLst.remove(sld_id)
    if PRIOR.exists():
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        shutil.move(str(PRIOR), str(ARCHIVE / PRIOR.name))
    prs.save(str(OUT))
    if sha256(DECK) != deck_sha:
        fail("source deck changed during the run")

    check = Presentation(str(OUT))
    if len(check.slides) != 3:
        fail(f"new deck has {len(check.slides)} slides")
    pics = [sum(1 for sh in s.shapes._spTree.iter(P + "pic"))
            for s in check.slides]
    if pics != PICS:
        fail(f"picture counts {pics}, expected {PICS}")
    for i, page in enumerate(sorted(KEEP)):
        slide = check.slides[i]
        if PAGE_NUM[page] not in [sh.text_frame.text.strip()
                                  for sh in slide.shapes if sh.has_text_frame]:
            fail(f"page {PAGE_NUM[page]} number not frozen")
        for panel in [p for p in PANELS if p["page"] == page]:
            grp = find_shape(slide.shapes, panel["gid"])
            if grp is None:
                fail(f"page {page+1}: lost {panel['label']}")
            ss = series_groups(grp, panel["n"])
            if len(ss) not in (3, 2):
                fail(f"page {page+1} {panel['label']}: {len(ss)} series")
            for _sgrp, line, markers in ss:
                path = line._element.find(f".//{A}pathLst/{A}path")
                if len(path) != panel["n"]:
                    fail(f"page {page+1} {panel['label']}: "
                         f"line has {len(path)} points")
                vol = COLOR_VOL.get(line_color(line))
                _t, nv = values(panel, vol, new=True)
                cy = np.array([m.top + m.height / 2 for m in
                               sorted(markers,
                                      key=lambda m: m.left + m.width / 2)])
                b, a = np.polyfit(nv, cy, 1)
                if np.max(np.abs(a + b * nv - cy)) > 2:
                    fail(f"page {page+1} {panel['label']} {vol}: "
                         f"new values do not decode")
        text = slide.notes_slide.notes_text_frame.text
        if "_unknown_excluded.svg" in text:
            fail(f"page {page+1} notes still cite an unknown-excluded SVG")
        if "_both_sides.svg" not in text:
            fail(f"page {page+1} notes cite no both-sides SVG")
    if not any(m328.S1_LINE in sh.text_frame.text
               for sh in check.slides[1].shapes if sh.has_text_frame):
        fail("page 12 definition line not written")

    RECORD.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": f"{datetime.now():%Y-%m-%dT%H:%M:%S}",
        "script": "analysis/330_both_side_symmetry_deck_with_S8.py",
        "source_deck": {"path": str(DECK), "sha256": deck_sha},
        "output_deck": {"path": str(OUT), "sha256": sha256(OUT),
                        "bytes": OUT.stat().st_size, "slides": 3,
                        "pictures": pics},
        "archived_previous_deck": str(ARCHIVE / PRIOR.name),
        "panels": report,
        "gates": {
            "old_fit_residual_emu": 2, "no_undefined_score": True,
            "markers": {"page4_12": {"synapse": 98, "ratio": 200},
                        "page19": {"synapse": 50, "ratio": 101}},
            "protected_shapes_unchanged": True,
            "pictures": PICS, "page_numbers": ["4", "12", "19"],
            "source_deck_unchanged": True,
            "notes_updated": True, "caption_updated": True,
        },
    }
    (RECORD / "run_manifest_330.json").write_text(
        json.dumps(payload, indent=2) + "\n")
    be.write_provenance(RECORD)
    print(f"[330] wrote {OUT}")
    for r in report:
        if r["scope"] == "clock":
            print(f"[330] p{r['page']} {r['panel']} {r['volume']}: "
                  f"{r['old_start']:.4f}->{r['new_start']:.4f} ... "
                  f"{r['old_end']:.4f}->{r['new_end']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
