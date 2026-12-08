---
name: drocat-usage
description: Layer-1 tab-matched direct analyses for DROCAT v4.5.1. Run, explain, debug, and safely execute the exact backend tools each UI tab drives, without reopening the NiceGUI UI. Use when an agent needs to reproduce a specific UI tab's scientific analysis end-to-end — pathfinding (complete/shortest/network), Connectivity tab (find homolog via connectivity profiles, profile comparison), Morphology tab (find similar via skeleton shape), cross-dataset comparison, NeuronBridge (lines/neurons/co-labeling), FlyLight download, 3D skeleton / path visualization, or dataset & cache management — from a direct Python call using the tab's own parameters.
---

# DROCAT Direct Analysis — Layer 1 (Tab-Matched)

This is the **tab-matched** layer: for each UI tab it reproduces the exact backend
tool that tab invokes, using the same parameters the UI builds. Use it when a
request maps to one of the UI tabs and you want the UI-plugin-equivalent analysis
run as a direct script. For free-form composition of backend functions across
modules, use the [Layer-2 backend skill](../drocat-backend/SKILL.md). For
installation/environment repair, use the [install skill](../drocat-install/SKILL.md).

Keep the UI out of the execution path: build a focused script or run the tool
directly, execute it in the versioned environment, inspect the generated
artifacts, and report the exact parameters and output paths.

## Completion contract

Unless the user explicitly asks for a plan or diagnosis only, finish the
requested operation end-to-end in the current agent session:

1. select the matching tab recipe (or chain two recipes);
2. prepare the smallest safe run with the tab's parameters;
3. execute it with the requested parameters;
4. validate exit status and generated artifacts; and
5. report the command, output paths, counts, warnings, and any scientific
   limitation.

Do not stop after reading source files, creating a run script, or printing a
command. Ask the user only for a required credential, scientific choice, or
approval; otherwise continue until the task is complete. If a real blocker
remains, state the exact blocker and the last completed step.

## Shared runtime

1. Confirm the repository root and branch before running anything:

   ```bash
   cd /path/to/repo
   git branch --show-current
   git status --short
   ```

   Use branch `v4.5.1`. If the checkout is elsewhere, resolve that path first; do
   not clone a second copy over an existing project.

2. Use Python 3.11 in the `drocat-4.5.1` environment. Prefer
   `conda run -n drocat-4.5.1 ...` for a reproducible non-interactive command;
   an already activated environment is also acceptable. Set
   `PYTHONNOUSERSITE=1` so user-site packages cannot shadow the pinned
   environment.

3. Run a script through the shared launcher so template relative paths resolve
   from the script's own directory and `PYTHONPATH` is set for `src/`, the repo
   root, and `vispath-subproject/src`:

   ```bash
   python skills/drocat-usage/scripts/run_direct.py \
     --conda-env drocat-4.5.1 \
     --script scripts/FindPath.py
   ```

   Use `--dry-run` to inspect the resolved command and working directory. The
   files under `scripts/` are configuration templates, not a stable CLI — copy a
   template into `archive/scripts_local/` (or patch an explicitly requested
   source file) before a real scientific run.

4. Never print, commit, or paste `config.json`, API keys, cookies, or full
   authentication environment variables. Read credentials through the repository
   token manager or the environment. Ask before changing tokens, downloading
   large datasets, or deleting/replacing result folders.

5. Preserve the example templates. Before a substantial edit, copy the script to a
   run-specific file or create a new script in an explicitly named output
   directory. Use `apply_patch`/`SearchReplace` for code changes, then compile the
   changed file and run the smallest relevant test.

6. Use absolute output paths when possible. Keep each run isolated, record the
   dataset, source/target queries, filters, cache mode, and output directory, and
   inspect the generated CSV/HTML/JSON before claiming success.

## Choose the tab recipe

Each tab recipe in [`tabs/`](tabs/) follows the same shape: the `tool_key`, the
backend import/class/method, the exact parameters the UI builds, the method call,
expected outputs, and a runnable launcher command.

| UI Tab | Tab recipe | Backend tool_key → class.method |
| --- | --- | --- |
| Complete Paths | [find-path.md](tabs/find-path.md) | `find_path` → `FindNeuronConnection.FindAllPath` |
| Shortest Paths | [find-shortest.md](tabs/find-shortest.md) | `find_shortest` → `FindNeuronConnection.FindShortestPath` |
| Network | [network.md](tabs/network.md) | `find_network` → `FindNeuronConnection.FindNetwork` |
| Connectivity · Comparison | [connectivity-profiling.md](tabs/connectivity-profiling.md) | `connectivity_profiling` → `ConnectivityProfileComparer.run` |
| Connectivity · Find Homolog | [find-homologs.md](tabs/find-homologs.md) | `find_homologs` → `HomologFinder.find_homologs_multi` (cross-dataset homologs; Target = Source for intra-dataset similar search) |
| Morphology · Find Similar | [find-similar.md](tabs/find-similar.md) | `find_similar_morphology` → `MorphologyComparer.find_similar` |
| Morphology · Comparison | [morphology-comparison.md](tabs/morphology-comparison.md) | `morphology_comparison` → `MorphologyProfileComparer.run` |
| Paths (Cross-Dataset) | [inter-dataset.md](tabs/inter-dataset.md) | `inter_dataset` → `ComparisonParameters` + `ComparisonAnalyzer.run_comparison` |
| Type Validation (Cross-Dataset) | [type-validation.md](tabs/type-validation.md) | `type_mapping_validation` → `MappingValidationConfig` + `MappingValidator.run` (TM VEV bodyId-level mapping validation) |
| Find Driver Lines | [nb-find-lines.md](tabs/nb-find-lines.md) | `nb_find_lines` → `NeuronBridgeFinder.find_lines_batch`; `nb_find_lines_expanded` → `ExpandedLineFinder.run` (coverage-routed cross-dataset name expansion) |
| Find EM Neurons | [nb-find-neuron.md](tabs/nb-find-neuron.md) | `nb_find_neuron` → `NeuronBridgeFinder.find_neurons_batch` |
| Co-Labeling Analysis | [nb-colabel.md](tabs/nb-colabel.md) | `nb_colabel` → `NeuronBridgeFinder.analyze_colabeling` |
| FlyLight Downloader | [flylight.md](tabs/flylight.md) | `flylight_download` → `FlyLightDownloader.download` |
| 3D Skeleton + Net-Viz | [visualization.md](tabs/visualization.md) | `plot3d_skeleton` → `VisualizeSkeleton.plot_neurons`; `plot_path` → `VisualizePath.visualize` |
| Settings / Datasets & Cache | [settings.md](tabs/settings.md) | dataset_service, `SkeletonPuller`, cache builders |

## Custom grouping and label mapping (cross-cutting)

Three comparison backends accept a **LabelMapper preset JSON** (the format
the grouping board exports — see the in-app guide
`docs/ui_guides/label_mapper.html`): Connectivity ▸ Comparison
(`custom_mapping_file` defines the comparison rows; `label_mapping_file`
applies the same labels as a tier-0 overlay without touching rows, and
`group_partners_by_mapping` collapses the partner/feature space through
the groups), Morphology ▸ Comparison (`custom_mapping_file` for custom
rows; `label_mapping_file` for the overlay and for expanding a query token
that names a group label), and the cross-dataset
morphology run (`label_mapping_file`). A loaded preset is the **tier-0
identity**: labels are never re-resolved through the auto type mapper,
bodyId axes read `{bodyId}_{label}({native})` (dropped when the label
already is the native name), and the cross run writes a label-aligned
`morph_labeltype_matrix.csv` beside the native one. On the multi-dataset
connectivity lane the preset also drives the inter-dataset **anchors**: a
queried item anchors only when its label is a profile row in ≥ 2 datasets,
names resolve exactly first (so a label containing `+`, `.` or `(` keeps its
own row instead of being regex-expanded into its family), and every item that
forms no anchor is disclosed in `parameters.json → dropped_inter_anchors`,
repeated in `README.txt` and shown as a report chip. The legacy
`group_map_csv` CSV input on the profiling comparer is retired (raises
with migration guidance).

## Standard agent workflow

1. **Clarify the analysis**: dataset (NeuPrint vs FAFB/BANC local), source/target
   queries, direct vs multi-hop and max layers, thresholds and filters, desired
   output format (CSV/XLSX/HTML/images/PDF/PPTX), output folder, and whether cache
   may be used. If underspecified, make the smallest safe assumption and state it
   before any remote query.
2. **Open the matching tab recipe** in [`tabs/`](tabs/), not the whole repo.
3. **Prepare** the focused run script from the recipe's parameters (explicit
   values, absolute output path, `showfig=False` for unattended runs).
4. **Execute** via the launcher and capture the exit code and last log lines.
5. **Inspect** the generated files (rows/HTML content) — a zero exit code alone is
   not enough.
6. **Report** the exact run command, parameters that matter, output folder,
   row/file counts, warnings, and any follow-up visualization.

## Direct-script safety and repair

- Validate dataset spelling against the configured dataset list before an API
  call. NeuPrint names include versions (`hemibrain:v1.2.1`, `male-cns:v0.9`);
  FAFB uses `flywire_FAFB_v783`; standalone BANC uses `banc_v888` or
  `banc_v626`; standalone FANC uses `fanc_v1816`.
- Keep `use_cache=True` for repeat work. Use `cache_only=True` only after checking
  cache coverage.
- Prefer CSV for large intermediate tables; use Excel only when the user needs
  workbook sheets.
- Limit the run with `edgeN_limit`/`max_paths_bodyid`/`graph_edge_limit_bodyid`
  before generating an interactive HTML.
- For 3D renders start with `skeleton_mode="line"` and disable exports during a
  first smoke test; use tube/WebDriver/PDF/video only after the HTML is valid.
- For PlotPath pass `path_file` from a completed FindPath result; use
  `generate_empty_network=True` and `path_file=None` only for an empty editable
  Cytoscape canvas.
- When modifying a backend, reproduce the bug with the smallest local fixture,
  patch the narrowest function, run `python -m py_compile` and the relevant tests,
  then rerun the original command.
- Do not "fix" a failing run by silently lowering thresholds, switching datasets,
  or disabling validation. Explain the trade-off and ask if it affects the
  scientific interpretation.

## Chaining tabs

For workflows that need more than one function (e.g. FindPath → PlotPath, or
similar-neuron → 3D skeleton), see [references/combinations.md](references/combinations.md).

## Post-run analysis tools

- `scripts/PathsPairReport.py <run_dir>` — per-source-target-pair HTML
  report from a completed pathfinding run (writes into the run folder).
- `scripts/TypeLevelRefill.py <run_dir> --connections <dataset
  connections.parquet> --neuron-table <allneurons csv> [--in-run]` —
  type-level connection-strength refill for runs whose applied threshold
  exceeded the asked threshold (Edge Budget floor / StrongestFirst bite):
  standalone records quantifying the budget-cut bodyId mass behind the
  existing `connection_type.csv` rows. See
  `docs/core-features/TypeLevelRefill.md`.
- `scripts/CorridorDeepDive.py <run_dir>` — Fast mode (the corridor
  lane; the run itself is Complete mode unless the Run Mode control is `fast`): re-enumerates at the ASKED
  threshold restricted to validated top-M* type corridors per
  source-target pair × hop length
  (`--certify-actual` upgrades the selection from bound-guided
  representatives to the true strongest actual routes per class),
  writing `route_scope_paths/` (walk rows with both ratio flavors —
  plain + adjusted — per-path bodyId rows, scope connection table,
  provenance with gap partition, content-hashed plan.json, mirror
  heatmap/network, and the lane's OWN second round: the validated chains
  re-valued at synapse >= 1 through the refill's forward+backward layered
  filter as `route_full_paths_type.csv` /
  `route_full_carrying_paths_type.csv` / `route_full_type_pairs.csv`,
  with denominators in `route_type_incoming.csv` (synapse >= 1) and
  `route_type_incoming_asked.csv` (the lane's asked tier), plus mirror
  pages `route_full_type_network.html` / `route_full_type_heatmap.html`).
  One run selects ONE mutually exclusive lane via Run Mode
  (Complete / Fast / Type-pruned): `complete` is the Complete pipeline,
  `fast` is the Fast corridor lane standalone, `typed` is the type-pruned
  complete lane standalone — both lane-only modes skip the Complete
  pipeline entirely, so their `route_paths_type.csv` is the run's only
  path table. Fast and typed share one file/schema/report contract (same
  columns, mirror pages and synapse >= 1 full-scope round by default;
  typed omits `route_paths_bodyId.csv` with a `bodyId_export=not_applicable`
  disclosure). On shortest runs the typed lane ignores the min-hop store
  and rebuilds the full-floor bodyId source. Legacy off/on/auto/both
  normalize to complete; a lane never modifies the run's own outputs.
  Visualization metric bases (Synapses / Ratio / Adj. Ratio (>= <the recorded tier>) /
  Refilled) are selectable on the heatmap toggle and the network +
  Sankey Connection-Metric selectors when the data carries them.

## References

- [Tab recipes](tabs/) — one per UI tab
- [Tool catalog and backend contracts](references/tool-catalog.md)
- [Workflow recipes](references/workflow-recipes.md)
- [Cross-tab combinations](references/combinations.md)
- [Datasets, authentication, and output files](references/datasets-and-auth.md)
