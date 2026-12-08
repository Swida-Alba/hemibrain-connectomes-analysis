# FANC Data Integration

DROCAT analyzes **FANC** — the female adult *Drosophila* ventral nerve cord
connectome — from the public CC-BY snapshot of its release bucket as the
standalone dataset **`fanc_v1816`**. Like standalone BANC, FANC never goes
through neuPrint, FlyWire/Codex or a CAVE token: neuron metadata, neuropil
tables and connections are downloaded from the bucket, converted into local
tables and cached on disk.

- Dataset identifier: `fanc_v1816` (the bare alias `fanc` canonicalizes to it)
- Source: `https://storage.googleapis.com/lee-lab_female-adult-nerve-cord/`,
  folder `CAVE/v1816/` — plain HTTPS, CC-BY 4.0, no token
- Cite: Azevedo et al. 2024, *Nature* (DOI `10.1038/s41586-024-07389-x`);
  Phelps et al. 2021, *Cell*
- Folders: `datasets/fanc_v1816/`, `cache/fanc_v1816/`,
  `neuron_indexes/fanc_v1816/`

## What is supported

| Capability | Status |
| --- | --- |
| Connectivity, pathfinding (Complete Paths, Shortest Paths, Network) | ✅ local tables, unthresholded |
| Cross-dataset comparison, homolog finding | ✅ like any other dataset |
| Automatic cross-dataset type mapping | ✅ MANC same-name identity, BANC `fanc_cell_type` lane, MANC connector to male-cns |
| Neuropil (ROI) data | ✅ 42 neuropils; per-neuropil connections and per-neuron ROI counts |
| Neuron search / neuron index viewer | ✅ with FANC-specific columns (hemilineage, proofread, publications…) |
| 3D neuron rendering (skeletons) | ❌ the bucket publishes neuron **meshes**, not SWC skeletons |
| Morphology find-similar / comparison | ❌ refused with a reason (no skeletons) |
| Synapse markers | ❌ not prepared in this release |
| NeuronBridge driver-line search | not hosted by NeuronBridge; the selector reports it |

## The reconstruction is a community draft — read this first

FANC is reconstructed and proofread by a distributed community. The public
snapshot is a fixed, citable state of that work:

| Measure (v1816) | Value |
| --- | --- |
| Annotated neurons | 22,007 |
| Proofread neurons | 8,340 (41% of the 15,645 central neurons) |
| Neurons with an identity label | 4,134 (18.8%), 1,378 distinct labels |
| Predicted synapses | 45,055,925 |
| Synapses between two annotated neurons | 16.7% |
| Synapses between two proofread neurons | 7.1% |
| Synapses from an annotated neuron to an unannotated segment | 51.5% |

A FANC path is therefore a statement about the **annotated subgraph**: 51.5%
of a neuron's output synapses end on segments that are not part of any
annotated neuron yet. Every run records this in `user_warning_notes.txt`:

```
[FANC draft reconstruction] the standalone FANC release is a community
draft (snapshot CAVE v1816): 8,340 of 22,007 neurons are proofread and
16.7% of synapses connect two annotated neurons. Paths traverse annotated
neurons only; incoming-weight denominators include inputs from
unannotated segments.
```

Report that scope whenever a FANC result is reported. The `proofread`
column lets an analysis be restricted to proofread neurons.

## Data Preparation (automatic)

Selecting `fanc_v1816` (Settings → **FANC Dataset Downloads**, or any
analysis) prepares the data once, with no login and no token:

1. **Download** (~197 MB): the seven CAVE `v1816` products —
   `neuron_information`, `cell_ids_v2`, the two proofread tables, the neck
   connective and peripheral nerve tables, and the unthresholded
   per-neuropil connection counts (190.6 MB).
2. **Neuron table** `fanc_v1816_allneurons_neuron_df.{parquet,csv}`:
   22,007 rows, one per annotated root id (exact 18-digit decimal strings).
3. **Connections** `fanc_v1816_merged_connections.parquet`: 31,481,534
   pairs, 45,055,923 synapses — **unthresholded**.
4. **Per-neuron ROI table** `fanc_v1816_allneurons_roi_count_df.parquet`
   (long form `bodyId, roi, pre, post`, 107,810 rows).
5. **Caches** (derived automatically on first use):
   `cache/fanc_v1816/connections.parquet` (same rows as the merged table),
   `connections_by_roi.parquet` (32,312,765 rows, one per pair × neuropil),
   `available_rois.json` (the 42 neuropils).
6. **Sidecar** `fanc_v1816_metadata.json` with `source: fanc_public_gcs`,
   neuron/synapse counts, `roi_coverage` and a `fanc_snapshot` block.

Existing valid tables are reused; a missing or corrupt product is
quarantined (`*.corrupt-*`) and re-fetched. Preparation is the same from a
terminal:

```bash
python src/FANC_file_converter.py
```

The live, continuously proofread FANC segmentation is *not* used: it is
available only to the FANC community (PI membership), whereas the bucket
snapshot is open. A newer snapshot would be a new dataset identifier.

## Neuron table and labels

The CAVE annotation table is key/value (`tag2` = category, `tag` = value).
DROCAT pivots it into one row per neuron, using BANC's vocabulary so the
two Lee-lab VNC releases read alike:

| Column | Source | Values |
| --- | --- | --- |
| `type` / `instance` | `neuron identity` | resolved label, else `Unknown` |
| `pre`, `post` | derived | summed outgoing / incoming synapses |
| `super_class` | primary class + projection | `descending`, `ascending`, `motor`, `sensory`, `sensory_ascending`, `sensory_descending`, `ventral_nerve_cord_intrinsic`, `glia`, `visceral_circulatory` |
| `Class`, `Sub Class` | primary class; sensory/motor subtype | `central_neuron`, `motor_neuron`, `leg_motor_neuron`, … |
| `Soma side` | `soma side` | `left`, `right` (midline → empty) |
| `hemilineage` | `hemilineage` | `7B`, `20A.22A`, … |
| `neuromere` | soma segment | `T1`…`T3`, `A1`…`A10` |
| `nerve` | peripheral nerve / neck connective | `left_t1_leg_nerve`, `neck_connective_right`, … |
| `flow` | derived | `afferent`, `efferent`, `intrinsic` |
| `status` | derived | `GLIA,NOT_A_NEURON` for the 1,969 glia |
| `proofread` | proofread tables | boolean |
| `fanc_cell_id` | `cell_ids_v2.id` | a cell index, **not** a bodyId |
| `fanc_identity_tags` | `neuron identity` | every label the neuron received |
| `fanc_soma_segment`, `fanc_projection`, `fanc_publications`, `fanc_body_part`, `fanc_muscle`, `fanc_sensory_type`, `fanc_motor_type`, `fanc_flags`, `fanc_primary_class` | respective tags | provenance |

**Label rule.** 112 neurons carry more than one identity tag. The resolved
`type` prefers token-like names (no whitespace) over same-day descriptive
aliases, then the most recently created tag, then the lexicographically
first — e.g. `BDN2` → `DNg100` (newer systematic name) and the four
moonwalker descending neurons keep `MDN` rather than the alias
`moonwalker descending neuron`. All tags stay in `fanc_identity_tags`.

The labels use **MANC's systematic nomenclature** (`DNg12`, `AN08B099`,
`IN04B081`); 1,113 of the 1,378 labels are MANC v1.2.3 types.

## Pathfinding & connectivity

- The connection table is unthresholded: a `Min Synapse Count` of 1 or 2 is
  honoured. (BANC's public product bakes in a floor of 3; FANC has none.)
  Pairs with ≥3 synapses reproduce the released `countthresh3` product row
  for row (1,878,389 pairs, 11,803,885 synapses).
- Never contacts neuPrint. `use_cache=False` is unsupported and raises a
  clear error.
- Incoming-weight denominators (ratio mode) include inputs from
  unannotated segments — the full predicted input of each neuron.
- Per-neuropil connections: `cache/fanc_v1816/connections_by_roi.parquet`
  (`bodyId_pre, bodyId_post, weight, roi, cached_date`).

## Cross-dataset type bridges

`fanc_v1816` is a release-local namespace in the automatic type mapper
(see [AUTO_TYPE_MAPPING.md](AUTO_TYPE_MAPPING.md#fanc-namespace-fanc_v1816)):

1. **Same-name identity with MANC** (`manc:v1.0`, `manc:v1.2.1`) — reported
   as `bridged` (bridge-derived evidence). On the real tables 1,113 of the
   1,378 FANC types resolve to MANC v1.2.1.
2. **BANC → FANC** through the BANC `fanc_cell_type` column — a curated
   label lane (`auto:` cells must name a known FANC type). 2,277 BANC types
   land in FANC through it. `fanc_match` / `fanc_nblast_match` are never
   read.
3. **FANC ↔ male-cns** through the licensed MANC connector (`ROUTE_MIDS`):
   `DNg12` (FANC) → `DNg12` (MANC, same-name) → `DNg12_e` (male-cns v1.0,
   `mancType`), available in both curated and full-map scopes so partner
   types align across FANC, MANC, male-cns, and BANC. In full-map scope
   (`route_scope='full'`), BANC `fanc_cell_type` acts as an additional
   corroborating/split connector. 933 FANC types reach male-cns this way.

Use `get_mapping_decision` / `resolve_valid_targets`; the compatibility
API `get_mapped_type` reads only curated tables and does not see lane 1.

## ROI / neuropil data

- 42 neuropils, named with `_L` / `_R` suffixes (`IntTct_L`, `HTct_R`,
  `ANm`, `mVAC_L`, …) — the BANC convention. `unassigned` (synapses outside
  every named neuropil) is kept in the per-neuropil sidecar but is not a
  neuropil: it is absent from every ROI list and from the per-neuron ROI
  table.
- DROCAT's side-suffix handling accepts both spellings: neuPrint's
  `AL(L)` / `AL(R)` and the underscore style, for "ignore L/R" and for
  bilateral mirroring.
- The ROI names differ from MANC's (`IntTct`, `HTct(UTct-T3)(R)`): there is
  no FANC ↔ MANC ROI-name correspondence yet.
- ROI meshes / outlines: the bucket ships template outlines
  (`VNC_templates/JRC2018_VNC_FEMALE/volume_meshes`, 23 labelled volumes in
  JRC2018_VNC_FEMALE space); they are not wired into the 3D viewer in this
  release.

## What is not available

- **3D neuron rendering and morphology.** The bucket publishes neuron meshes
  (native FANC space and registered to JRC2018_VNC_FEMALE), not SWC
  skeletons, and DROCAT's rendering pipeline is skeleton-based. Morphology
  find-similar, morphology comparison and skeleton visualisation refuse
  FANC with an explicit reason; nothing falls into a FAFB, CAVE or neuPrint
  path.
- **Synapse markers.** The per-synapse table (45,055,925 rows, 786 MB) is in
  the bucket but is not prepared.
- **NeuronBridge.** NeuronBridge does not host FANC bodies; the driver-line
  search reports the dataset as unavailable.

## Local files and disk usage

≈ 1.07 GB after preparation:

| Keep (needed) | Size |
| --- | --- |
| `datasets/fanc_v1816/downloads/` — the seven products | 197 MB |
| `fanc_v1816_allneurons_neuron_df.{parquet,csv}` | 4.2 MB |
| `fanc_v1816_merged_connections.parquet` | 292 MB |
| `fanc_v1816_allneurons_roi_count_df.parquet` | 0.8 MB |
| `cache/fanc_v1816/connections.parquet` | 292 MB |
| `cache/fanc_v1816/connections_by_roi.parquet` | 291 MB |

`connections.parquet` + `.src`, `neuron_index_state.parquet` and the two
`connections_by_roi` / `available_rois.json` files are rebuilt offline from
the local tables and the downloaded per-neuropil product (keep
`downloads/connections_per_neuropil.parquet` for that).

## Usage

```python
from coana import FindNeuronConnection

# first use downloads the public snapshot and builds tables + caches
fnc = FindNeuronConnection(
    dataset="fanc_v1816",
    sourceNeurons=["INXXX464"],
    targetNeurons=["IN16B018"],
    max_interlayer=0,
    min_synapse_num=1,      # honoured: the FANC table is unthresholded
)
fnc.FindAllPath()
```

Neuron search accepts the identity labels, bodyIds and — through the dict
filter's auto-search — the other string columns (see
[NEURON_QUERY_FORMAT.md](NEURON_QUERY_FORMAT.md)):

```python
import statvis
statvis.get_bodyIds("DNg12", "fanc_v1816", return_simple=True)      # 41 neurons
statvis.get_bodyIds({"exact": "DNg12"}, "fanc_v1816",
                    return_simple=True)                            # same 41
statvis.get_bodyIds("648518346494476935", "fanc_v1816",
                    return_simple=True)                            # one neuron, by root id
statvis.get_bodyIds({"contains": "16B"}, "fanc_v1816",
                    return_simple=True)                            # 372: hemilineage 16B
statvis.get_bodyIds({"regex": "^descending$"}, "fanc_v1816",
                    return_simple=True)                            # super_class / projection
```

The dict filter takes **operators** (`contains`, `startswith`, `endswith`,
`regex`, `exact`, …) that match in any string column; a bare
`{"column": value}` is not a filter form — it is ignored and returns every
neuron. There is no boolean filter, so "proofread only" is not a query;
select proofread neurons from the neuron table's `proofread` column.

In the UI: select `fanc_v1816` (badge `[FANC]`) in any pathfinding or
comparison selector. Settings → **FANC Dataset Downloads** prepares or
repairs the tables and reports progress.

A run first indexes the whole 31.5M-row cache, which takes roughly 1–3
minutes and several GB of memory on a laptop; later steps are fast.

## Notes

- Root ids are kept as exact decimal strings (18 digits); `fanc_cell_id` is
  a cell index used by BANC's `fanc_match` column, never a bodyId.
- There is no neurotransmitter annotation in the snapshot (`nt_type` is
  empty), and no electrical synapses.
- Type coverage is 18.8%: most neurons are `Unknown`. Query them by bodyId
  or by `super_class` / `hemilineage` / `proofread`.
- The snapshot's synapse predictions date from November 2022; the paper's
  own analysis used CAVE materialisation v840.
