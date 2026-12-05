# Symmetry from both endpoint sides (L-L, L-R, R-R, R-L) for Figure 2 and Figure S1

Generated 2026-12-04 from DROCAT `ab2c7cfd` (**dirty** — see `provenance.json`).
Follow-up to the known-side symmetry lane (`322`/`324`–`326`).

## Question

The published symmetry score reads only the presynaptic soma side: a canonical
type edge is "shared" when its presynaptic bodyIds span both sides. The page-4
caption of the 1122-2 deck, however, already describes the both-side reading —
"(D-D′) symmetric (shared L-L and R-R, L-R and R-L) type-type edge proportion
among side-annotated edges" — so the panels and the caption disagreed. This run
recomputes the score from **both** endpoint sides and re-renders the five
comparators behind Figure 2 and Figure S1.

## Definition

The four directed side classes are **separate edges in the pool**. Per canonical
type pair we keep the maximum body-edge weight in each class; at a threshold the
class edges that reach it form the pool, and a class edge is symmetric when its
mirror partner is in the pool too:

```
both_side_symmetry_score =
    2 * (type pairs with L-L & R-R  +  type pairs with L-R & R-L)
    / (class edges reaching the threshold)
```

A body edge with an unknown-side endpoint forms no class edge, so a type edge
whose surviving body edges carry no side-known endpoint pair leaves the
denominator entirely — the same **strict unknown exclusion** the
`_unknown_excluded` variant uses, now applied to both endpoints. The type-edge
universe, key policy, ≥3 body-edge floor, ratio denominator and both threshold
grids are `322`/`324` unchanged.

## Data

- `tables/25_global_module_both_side_symmetry.csv` — the four global modules,
  3,576 rows. `n_type_edges` reproduces table `23` row for row.
- `tables/26_full_dataset_both_side_symmetry.csv` — the full-dataset scope,
  894 rows. `n_type_edges` reproduces table `19` row for row.

Both carry `n_class_LL/LR/RR/RL`, `n_ipsi_mirror_pairs`,
`n_contra_mirror_pairs`, `n_symmetric_class_edges`, `n_known_type_edges`,
`n_unknown_only_type_edges` and the score.

## Results

Full-dataset scope (table `26`), with the pre-only known-side score of table
`24` for comparison:

| axis | FAFB | MCNS | BANC |
|---|---:|---:|---:|
| t = 3 | 0.6435 (0.4961) | 0.6504 (0.5069) | 0.4658 (0.3437) |
| t = 100 | 0.7529 (0.6174) | 0.7519 (0.6196) | 0.5947 (0.4641) |
| r = 0.1 % | 0.7279 (0.6117) | 0.7569 (0.6597) | 0.5011 (0.3833) |
| r = 20 % | 0.9317 (0.8943) | 0.9713 (0.9601) | 0.7779 (0.7269) |

Modules (table `25`), t = 3 / r = 20 %:

| module | FAFB | MCNS | BANC |
|---|---:|---:|---:|
| optic | 0.7232 / 0.9640 | 0.7304 / 0.9735 | 0.4411 / 0.8595 |
| central_brain | 0.6313 / 0.9467 | 0.6345 / 0.9780 | 0.4148 / 0.7542 |
| GNG/SEZ | 0.6647 / 0.8702 | 0.6539 / 0.9787 | 0.3969 / 0.7226 |
| VNC | — | 0.6533 / 0.9374 | 0.5189 / 0.7927 |

The both-side score is higher than the pre-only score everywhere, because its
denominator counts class edges rather than type edges and mirror partners are
common. Every curve still rises with the threshold, and the volume ordering
(FAFB ≈ MCNS > BANC) is unchanged.

## Figures

Five new copies; panels 1/2/4/5 are hash-identical to the `_unknown_excluded`
copies and only the symmetry panels 3/6 differ:

- `fig1_pan_dataset_comparison_full_dataset_symmetry_both_sides.{png,svg}`
- `fig1_user_selection_{optic,central_brain,GNG-SEZ,VNC}_both_sides.{png,svg}`

Producer `analysis/327_both_side_symmetry_figures.py`; the existing figures are
untouched. `data/global_module_compartments/manifest.json` was refreshed with
`327 --manifest-only` in a second pass (12 entries added, all others preserved).

## Deck

`archive/2026-12-04_fig2-S1-both-side-before-S8/KRL-clock-connectome-A4-20261122-2_fig2-S1-both-side-symmetry.pptx`
(sha256 `ca3a25f4…`, 6,150,081 bytes) holds **two pages**, Figure 2 (page 4)
and Figure S1 (page 12), copied out of `KRL-clock-connectome-A4-20261122-2.pptx`
(sha256 `5cb20155…`, unchanged). Ten symmetry panels were refitted in place as
native freeforms by `analysis/328_both_side_symmetry_deck.py`:

- page 4: D/D′ full-dataset pan, H/H′ optic;
- page 12: D/D′ central brain, H/H′ GNG/SEZ, L/L′ VNC.

28 series in total, 98 markers on the synapse axis and 200 on the ratio axis,
old-value fit residual ≤ 0.577 EMU. Axes, ticks, labels, panel letters, legends,
schematics, coverage pictures (3 on page 4, 8 on page 12) and every other shape
are hash-identical; page numbers are frozen to 4 and 12. Notes point at the
`_both_sides` SVGs. The page-4 D–D′ caption needed no change — it already stated
the both-side definition — and the page-12 definition line now reads "Symmetry
scores use the four side classes (L-L, L-R, R-R, R-L); edges with an unknown-side
endpoint leave the denominator."

The earlier two-page known-side deck
(`KRL-clock-connectome-A4-20261122_fig2-DD-full-symmetry.pptx`) is a parallel
variant, not a superseded one, and stays in place.

## Verification

- Tables: 894 / 3,576 rows; `n_type_edges` equals tables `19`/`23` on every
  row; class counts sum to `n_class_edges`; `n_symmetric_class_edges ==
  2 * (ipsi + contra)` and never exceeds the pool; known + unknown-only type
  edges sum to `n_type_edges`; every defined score is in [0, 1]. Undefined
  scores: 0 in the pan table, 298 in the module table — exactly the FAFB/VNC
  rows, since VNC has no FAFB data.
- Figures: panels 1/2/4/5 match the `_unknown_excluded` baseline after
  normalizing matplotlib's marker and clip ids; panels 3/6 differ; six
  `panel_N` groups in every SVG.
- Deck: 2 slides, 3/8 pictures, page numbers 4/12, all 28 series decode to the
  new tables within 2 EMU, no undefined score, no non-series shape changed.
- Rendered through LibreOffice and inspected (page 4 and page 12).

## Caveats

1. **Not comparable to the pre-only score.** The pool is class edges, not type
   edges, so the two scores answer different questions; the both-side values
   are higher by construction and the earlier `_unknown_excluded` figures stay
   the reference for the presynaptic reading.
2. **The annotation requirement tightened.** Both endpoints must be side-known.
   Type edges with no side-known endpoint pair at t = 3: pan FAFB 1.35 %,
   MCNS 6.12 %, BANC 1.97 %; at r = 20 % pan MCNS reaches **32.77 %** (pre-only
   21.69 %). Modules at t = 3 run from 0.00 % (optic FAFB) to 12.01 % (VNC
   MCNS). Quote the pool size with any extreme value.
3. **`drocat_dirty: true`.** DROCAT's working tree carried uncommitted
   `docs/ui_guides/*.html` edits during this run, so these numbers tie to no
   commit — a working figure, not a quotable one, until DROCAT is committed and
   the run repeated.
4. FAFB's side column is `hemisphere`, which the lane calls "soma side"
   throughout; that assumption is unchanged here and still unverified.
5. VNC has no FAFB row; table `25` carries NaN for FAFB/VNC and the plots omit
   the series.
6. BANC's full pair table drops edges with an endpoint outside its index, so
   BANC values remain lower bounds.

## Files

- `analysis/327_both_side_symmetry_figures.py`, `run_manifest_327.json`
- `analysis/328_both_side_symmetry_deck.py`, `run_manifest_328.json`
- `data/global_module_compartments/tables/25_…csv`, `26_…csv`
- five SVG/PNG pairs under `data/global_module_compartments/figures/`
- `data/global_module_compartments/README.md`, `manifest.json`
- `archive/2026-12-04_fig2-S1-both-side-before-S8/KRL-clock-connectome-A4-20261122-2_fig2-S1-both-side-symmetry.pptx`

# Figure S8 A, A′ — intra-clock symmetry on the same both-side pool

Generated 2026-12-04 from DROCAT `ab2c7cfd` (**dirty** — see `provenance.json`).
Same lane, same definition, applied to the intra-clock sweep behind deck
page 19.

## Definition

`296`'s construction is kept exactly: the published `250` type-edge extract
gates which type pairs are considered at each threshold, and side membership is
read from **all floor bodyId edges** of the pair rather than from the
thresholded ones. Only the classification changes — presynaptic side becomes
the four endpoint classes L-L, L-R, R-R, R-L, each a separate edge in the pool,
symmetric when its mirror partner is in the pool too. A type pair whose floor
body edges carry no side-known endpoint pair leaves the denominator.

Class membership is read at the floor **by necessity**, not by preference: the
intra-clock body edges are small (FAFB max 86 synapses, BANC max 38), so a
per-class threshold test empties the pool — measured on this data, the pool
falls to 8 class edges at t = 50 for FAFB and to 0 for BANC, which would leave
the top of the curve undefined.

## Data

`tables/27_intra_clock_both_side_symmetry.csv` — 453 rows (3 volumes ×
(50 synapse + 101 ratio)). `n_type_edges` reproduces table `21` row for row.

## Results

| axis | FAFB | MCNS | BANC |
|---|---:|---:|---:|
| t = 1 → 50 | 0.7986 → 0.9642 | 0.7985 → 0.9653 | 0.4793 → 0.9677 |
| r = 0 → 10 % | 0.7986 → 0.9630 | 0.7985 → 1.0000 | 0.4793 → 1.0000 |

The pre-only score of table `21` ran 0.7750 → 1.0000 (FAFB), 0.7275 → 1.0000
(MCNS) and 0.3111 → 1.0000 (BANC). The both-side curves start higher and end
slightly below 1.0, because the pool counts class edges and an edge can be
carried by one mirror pair only.

Pool sizes: 1,728 class edges at t = 1 falling to 307 at t = 50 for FAFB; at
r = 10 % the pool is 27 (FAFB), 24 (MCNS) and 32 (BANC) — small, so quote the
count with any value near the ratio end.

## Figure

`figures/fig1_intra_clock_enriched_both_sides.{png,svg}` — panels 1/2/4/5
hash-identical to `fig1_intra_clock_enriched`, panels 3/6 on the new score.
Producer `analysis/329_intra_clock_both_side_symmetry.py`; the baseline figure
is untouched.

## Deck

`article-level/archived/KRL-clock-connectome-A4-20261122-2_fig2-S1-S8-both-side-symmetry.pptx`
(sha256 `bfd16517…`, 6,382,766 bytes) holds **three pages** — Figure 2
(page 4), Figure S1 (page 12) and Figure S8 (page 19) — copied out of
`KRL-clock-connectome-A4-20261122-2.pptx` (sha256 `5cb20155…`, unchanged).
`analysis/330_both_side_symmetry_deck_with_S8.py` refits all twelve panels as
native freeforms: the ten of `328` plus S8 A (group 11, 50 markers) and A′
(group 913, 101 markers). 34 series in total, old-value fit residual
≤ 0.824 EMU, every non-series shape hash-identical, page numbers frozen to
4 / 12 / 19, pictures 3 / 8 / 2. Notes point at the `_both_sides` SVGs; the
page-19 caption needed no change because it already reads "(A, A′) intra-clock
symmetry score along thresholds increasing, **same as Figure 2**".

The two-page deck of `328` is superseded and archived at
`archive/2026-12-04_fig2-S1-both-side-before-S8/`.

## Verification

- Table 27: 453 rows, `n_type_edges` equals table `21` on every row, class
  counts sum to the pool, `n_symmetric_class_edges == 2 * (ipsi + contra)` and
  never exceeds it, known + unknown-only type edges sum to `n_type_edges`,
  every score in [0, 1], no undefined score.
- Figure: panels 1/2/4/5 match `fig1_intra_clock_enriched` after normalizing
  marker and clip ids; panels 3/6 differ; six `panel_N` groups.
- Deck: 3 slides, pictures [3, 8, 2], page numbers 4/12/19, all 34 series
  decode to tables 25/26/27 within 2 EMU, no undefined score, no non-series
  shape changed, source deck sha unchanged.
- Rendered through LibreOffice and inspected (page 19).
- The A/A′ legend labels render clipped ("FAF", "MCN", "BAN") and the
  "symmetry score" y-label sits over the tick labels. This is **pre-existing in
  the source deck** — page 19 of `KRL-clock-connectome-A4-20261122-2.pptx`
  renders identically — and the protected-shape gate proves no non-series shape
  was touched here.

## Caveats

1. **Not comparable to table `21`.** The old S8 score kept unknown-side-only
   type edges in the denominator; the both-side pool cannot, because such edges
   form no class edge.
2. **Small pools at the ratio end** — 24 to 32 class edges at r = 10 %.
3. **`drocat_dirty: true`**, as for the rest of this record.
