"""Standalone ``client_type='fanc'``: the FANC release never falls into the
FAFB/Codex, CAVE or NeuPrint machinery (FANC integration plan, Phase B).

Covers:
* the FANC client-type normalization (default/'neuprint'/'fanc' all land on
  'fanc'; other values are rejected; BANC/FAFB/NeuPrint datasets are
  untouched);
* the shared public-bucket-release predicate behind the guard sites;
* ``_ensure_complete_dataset`` early-returning for 'fanc' (never the doomed
  ``sv.pull_dataset``);
* ``_fetch_api_connections`` and ``_fetch_incoming_connections_online``
  serving FANC cache misses from the SAME merged table and never reaching
  the NeuPrint fetch (bucket guidance, not FAFB codex instructions, on a
  total miss);
* the CAVE adapter guards and the metadata/type fallbacks;
* the draft-scope disclosure and the absence of a product floor;
* ``_ensure_fanc_connection_cache`` honoring the table builder's False
  return.

Heavy collaborators are monkeypatched; tables are synthetic; no network.
"""

import os
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import coana  # noqa: E402

FANC = 'fanc_v1816'
A, B, C = '648518346494476935', '648518346488056599', '648518346477672087'


def _make_fc(dataset=FANC, **attrs):
    """A FindNeuronConnection shell whose ``__post_init__`` never ran."""
    fc = object.__new__(coana.FindNeuronConnection)
    fc._vprint = lambda msg="", level="full", end="\n", flush=False: None
    fc.verbose_mode = "silent"
    fc.progress_events = False
    fc._warn_notes = []
    fc.dataset = dataset
    fc.client_type = 'neuprint'
    fc.script_path = str(PROJECT_ROOT)
    for key, value in attrs.items():
        setattr(fc, key, value)
    return fc


def _recording_fc(tmp_path, dataset=FANC, **attrs):
    """A shell rooted at *tmp_path* that records every printed note."""
    notes = []
    fc = _make_fc(dataset=dataset, **attrs)
    fc.script_path = str(tmp_path)
    fc._vprint = lambda msg="", level="full", end="\n", flush=False: (
        notes.append(str(msg)))
    return fc, notes


def _write_merged(tmp_path, dataset=FANC, rows=None):
    """A synthetic merged table under ``<tmp>/datasets/<dataset>/``."""
    rows = rows or [(A, B, 5), (A, C, 2), (B, C, 7), (C, A, 1)]
    frame = pd.DataFrame(rows, columns=['bodyId_pre', 'bodyId_post', 'weight'])
    frame['roi'] = 'IntTct_L'
    folder = tmp_path / 'datasets' / dataset
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(folder / f'{dataset}_merged_connections.parquet', index=False)
    return folder


# ---------------------------------------------------------------------------
# client_type normalization
# ---------------------------------------------------------------------------

def test_fanc_default_neuprint_normalizes_to_fanc():
    fc = _make_fc(client_type='neuprint')
    fc._normalize_client_type()
    assert fc.client_type == 'fanc'


def test_fanc_explicit_fanc_stays():
    fc = _make_fc(client_type='fanc')
    fc._normalize_client_type()
    assert fc.client_type == 'fanc'


@pytest.mark.parametrize('bad', ['flywire', 'banc', 'cave'])
def test_fanc_rejects_other_client_types(bad):
    fc = _make_fc(client_type=bad)
    with pytest.raises(ValueError, match="not valid for FANC"):
        fc._normalize_client_type()


def test_banc_rejection_message_is_unchanged():
    fc = _make_fc(dataset='banc_v888', client_type='flywire')
    with pytest.raises(ValueError, match="not valid for BANC dataset 'banc_v888'"):
        fc._normalize_client_type()


def test_other_families_are_unaffected():
    fc = _make_fc(dataset='hemibrain:v1.2.1', client_type='neuprint')
    fc._normalize_client_type()
    assert fc.client_type == 'neuprint'

    fc = _make_fc(dataset='flywire_FAFB_v783', client_type='neuprint')
    fc._normalize_client_type()
    assert fc.client_type == 'flywire'

    fc = _make_fc(dataset='banc_v888', client_type='neuprint')
    fc._normalize_client_type()
    assert fc.client_type == 'banc'


# ---------------------------------------------------------------------------
# the shared public-bucket-release predicate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('dataset,expected', [
    ('banc_v888', True), ('fanc_v1816', True), ('fanc', True),
    ('flywire_FAFB_v783', False), ('hemibrain:v1.2.1', False),
    ('male-cns:v1.0', False), ('', False),
])
def test_is_public_bucket_release(dataset, expected):
    assert coana.is_public_bucket_release(dataset) is expected


def test_bucket_release_labels_and_preparation_hints():
    assert coana._bucket_release_label('banc_v888') == 'BANC'
    assert coana._bucket_release_label('fanc_v1816') == 'FANC'
    assert coana._bucket_release_preparation('banc_v888') == \
        'BANC_file_converter.ensure_banc_data'
    assert coana._bucket_release_preparation('fanc_v1816') == \
        'FANC_file_converter.ensure_fanc_data'


def test_cache_only_never_skips_the_local_table():
    # FANC connectivity IS the local merged table: a cache-only run must
    # still fall through to it, exactly as for BANC.
    assert coana.cache_only_skips_local_fetch(FANC, True) is False
    assert coana.cache_only_skips_local_fetch('banc_v888', True) is False
    assert coana.cache_only_skips_local_fetch('hemibrain:v1.2.1', True) is True


# ---------------------------------------------------------------------------
# _ensure_complete_dataset: never the NeuPrint per-init download
# ---------------------------------------------------------------------------

def test_ensure_complete_dataset_early_returns_for_fanc(monkeypatch):
    import statvis as sv
    called = []
    monkeypatch.setattr(sv, 'pull_dataset', lambda *a, **k: called.append(a))
    fc = _make_fc(client_type='fanc', cache_only=False)
    assert fc._ensure_complete_dataset() is None
    assert called == []


# ---------------------------------------------------------------------------
# _fetch_api_connections: FANC cache misses served from the merged table
# ---------------------------------------------------------------------------

def test_fetch_api_connections_serves_fanc_from_merged_table(tmp_path):
    _write_merged(tmp_path)
    fc = _make_fc(client_type='fanc', use_cache=True, cache_only=False,
                  _banc_local_conn_cache=None)
    fc.script_path = str(tmp_path)
    api_conn = fc._fetch_api_connections([A], None)
    assert api_conn is not None and not api_conn.empty
    assert set(api_conn['bodyId_pre'].astype(str)) == {A}
    assert set(api_conn['bodyId_post'].astype(str)) == {B, C}
    assert int(api_conn['weight'].sum()) == 7
    assert {'bodyId_pre', 'bodyId_post', 'weight', 'roi'} <= set(api_conn.columns)
    assert fc._banc_local_conn_cache is not None


def test_fetch_api_connections_fanc_never_reaches_neuprint(
        tmp_path, monkeypatch):
    _write_merged(tmp_path)
    for name in ('fetch_adjacencies', 'fetch_simple_connections'):
        monkeypatch.setattr(coana, name, lambda *a, **k: (_ for _ in ()).throw(
            AssertionError('neuprint reached')))
    fc, notes = _recording_fc(tmp_path, client_type='fanc', use_cache=True,
                              cache_only=False, _banc_local_conn_cache=None)
    assert fc._fetch_api_connections([A], None) is not None
    assert not any('codex.flywire.ai' in n for n in notes)


def test_fetch_api_connections_fanc_total_miss_names_bucket_guidance(tmp_path):
    fc, notes = _recording_fc(tmp_path, dataset='fanc_v999', client_type='fanc',
                              use_cache=True, cache_only=False,
                              _banc_local_conn_cache=None)
    assert fc._fetch_api_connections(['123'], None) is None
    joined = '\n'.join(notes)
    assert 'codex.flywire.ai' not in joined
    assert 'FANC' in joined


def test_fetch_api_connections_fanc_keeps_single_synapse_edges(tmp_path):
    # The FANC table is unthresholded: a lookup returns synapse-1 edges too.
    # (BANC's product bakes in a floor of 3; FANC has none.)
    _write_merged(tmp_path)
    fc = _make_fc(client_type='fanc', use_cache=True, cache_only=False,
                  _banc_local_conn_cache=None)
    fc.script_path = str(tmp_path)
    api_conn = fc._fetch_api_connections([A, B, C], None)
    assert sorted(api_conn['weight'].tolist()) == [1, 2, 5, 7]


# ---------------------------------------------------------------------------
# a real instance: construction wires FANC without any server
# ---------------------------------------------------------------------------

def _fanc_connection(tmp_path, monkeypatch, **overrides):
    """A real FindNeuronConnection for FANC, with the bucket fetch stubbed.

    Construction runs ``__post_init__`` -> ``_prepare_fanc_data``; the stub
    keeps the test offline (production only ever constructs FANC with
    ``use_cache=True`` — the init guard rejects the online-only mode).
    ``script_path`` points at an empty tmp root, so every table lookup
    misses and the fallback branches under test are reachable.
    """
    monkeypatch.setattr(coana.FindNeuronConnection,
                        "_prepare_fanc_data", lambda self: None)
    monkeypatch.setattr(coana.FindNeuronConnection,
                        "_ensure_fanc_connection_cache", lambda self: None)
    return coana.FindNeuronConnection(
        sourceNeurons=[A],
        targetNeurons=[B],
        dataset=FANC,
        use_cache=True,
        verbose_mode="full",
        script_path=str(tmp_path),
        _warn_notes=[],
        custom_source_group_names=[],
        custom_target_group_names=[],
        kwargs_fetch={},
        **overrides,
    )


def test_construction_wires_fanc_without_a_server(tmp_path, monkeypatch):
    import statvis as sv
    pulled = []
    monkeypatch.setattr(sv, 'pull_dataset', lambda *a, **k: pulled.append(a))
    fnc = _fanc_connection(tmp_path, monkeypatch)
    assert fnc.client_type == 'fanc'
    assert fnc.version == 1816
    # no NeuPrint client was built and nothing was pulled from a server
    assert fnc.client_hemibrain is None
    assert fnc._ensure_complete_dataset() is None
    assert pulled == []
    assert fnc._dataset_safe == FANC


# ---------------------------------------------------------------------------
# target-rooted incoming rows
# ---------------------------------------------------------------------------

def test_fetch_incoming_connections_read_the_merged_table(
        tmp_path, monkeypatch):
    folder = _write_merged(tmp_path)
    monkeypatch.setattr(coana, 'resolve_flywire_dataset_dir',
                        lambda script_path, dataset: folder)
    fc, _ = _recording_fc(tmp_path, client_type='fanc', use_cache=True)
    rows = fc._fetch_incoming_connections_online([C])
    assert set(rows['bodyId_pre'].astype(str)) == {A, B}
    assert set(rows['bodyId_post'].astype(str)) == {C}
    assert rows['bodyId_pre'].astype(str).tolist() == [str(A), str(B)]


def test_fetch_incoming_connections_missing_table_names_fanc(
        tmp_path, monkeypatch):
    monkeypatch.setattr(coana, 'resolve_flywire_dataset_dir',
                        lambda script_path, dataset: None)
    fc, _ = _recording_fc(tmp_path, client_type='fanc', use_cache=True)
    with pytest.raises(RuntimeError, match='ensure_fanc_data'):
        fc._fetch_incoming_connections_online([C])
    with pytest.raises(RuntimeError, match='FANC incoming connections'):
        fc._fetch_incoming_connections_online([C])


# ---------------------------------------------------------------------------
# CAVE guards, metadata fallbacks, bulk-fetch labels
# ---------------------------------------------------------------------------

def _forbid_cave(fnc, monkeypatch):
    def no_cave():
        raise AssertionError("CAVE fetcher must not be built for FANC")

    def no_flywire_online(*args, **kwargs):
        raise AssertionError("FAFB CAVE online fetch must not serve FANC")

    monkeypatch.setattr(fnc, "_get_cave_fetcher", no_cave)
    monkeypatch.setattr(fnc, "_fetch_flywire_neurons_online", no_flywire_online)


def test_cave_adapter_refuses_fanc(tmp_path):
    fc = _make_fc(client_type='fanc', _cave_fetcher=None)
    with pytest.raises(RuntimeError, match="FANC dataset 'fanc_v1816' does not use CAVE"):
        fc._get_cave_fetcher()
    fc.min_synapse_num, fc.min_traversal_probability = 1, 0.0
    with pytest.raises(RuntimeError, match="FANC dataset 'fanc_v1816' has no CAVE connection path"):
        fc._fetch_connections_with_cave_api([A])


def test_cave_guards_keep_banc_messages_verbatim():
    fc = _make_fc(dataset='banc_v888', client_type='banc', _cave_fetcher=None)
    with pytest.raises(RuntimeError, match="BANC dataset 'banc_v888' does not use CAVE"):
        fc._get_cave_fetcher()


def test_neuron_fetch_missing_table_skips_online_without_cave(
        tmp_path, monkeypatch, capsys):
    fnc = _fanc_connection(tmp_path, monkeypatch)
    _forbid_cave(fnc, monkeypatch)
    df = fnc._fetch_from_dataset_or_api([A], ["bodyId", "type"])
    assert df.empty
    out = capsys.readouterr().out
    assert "ensure_fanc_data" in out
    assert "codex.flywire.ai" not in out


def test_type_resolution_missing_table_skips_online_without_cave(
        tmp_path, monkeypatch, capsys):
    fnc = _fanc_connection(tmp_path, monkeypatch)
    _forbid_cave(fnc, monkeypatch)
    df = fnc._fetch_neurons_by_types(["DNg12"], columns=["bodyId", "type"])
    assert df.empty
    out = capsys.readouterr().out
    assert "ensure_fanc_data" in out
    assert "codex.flywire.ai" not in out


def test_metadata_enrichment_names_fanc(tmp_path, monkeypatch, capsys):
    fnc = _fanc_connection(tmp_path, monkeypatch)
    _forbid_cave(fnc, monkeypatch)
    monkeypatch.setattr(coana, 'resolve_flywire_dataset_dir',
                        lambda script_path, dataset: str(tmp_path / 'datasets' / FANC))
    monkeypatch.setattr(fnc, '_load_neuron_index', lambda: pd.DataFrame())
    monkeypatch.setattr(fnc, '_save_neuron_index_state', lambda *a, **k: None)
    fnc._update_neuron_index_after_fetch(
        pd.DataFrame(), upstream_bodyIds=[A], downstream_bodyIds=['1'])
    assert 'no online metadata API for FANC' in capsys.readouterr().out


def test_bulk_fetch_error_names_the_release(tmp_path, monkeypatch):
    # The bulk fetch resolves the table from the module's own project root,
    # not from ``script_path`` — hide it so this stays hermetic on a machine
    # that has the real FANC table prepared.
    monkeypatch.setattr(coana, 'resolve_flywire_dataset_dir',
                        lambda script_path, dataset: None)
    fc = _make_fc(client_type='fanc', use_cache=True)
    fc.script_path = str(tmp_path)
    with pytest.raises(RuntimeError, match='Bulk fetch requires the prepared FANC local'):
        fc._fetch_connections_bulk([A], None)


def test_bulk_fetch_serves_fanc_from_the_prepared_table(monkeypatch):
    """Real-table integration (skipped without the prepared release)."""
    merged = PROJECT_ROOT / 'datasets' / FANC / f'{FANC}_merged_connections.parquet'
    if not merged.exists():
        pytest.skip('local fanc_v1816 merged table not prepared')
    monkeypatch.setattr(coana, 'resolve_flywire_dataset_dir',
                        lambda script_path, dataset: merged.parent)
    fc = _make_fc(client_type='fanc', use_cache=True)
    rows = fc._fetch_connections_bulk(['648518346467462919'], None)
    assert {'bodyId_pre', 'bodyId_post', 'weight', 'roi'} <= set(rows.columns)
    assert set(rows['bodyId_pre'].astype(str)) == {'648518346467462919'}
    assert len(rows) > 100  # an unthresholded table keeps the single-synapse tail


def test_prepare_refuses_the_online_only_mode():
    fc = _make_fc(client_type='fanc', use_cache=False, force_API_fetching=True)
    with pytest.raises(RuntimeError, match='FANC uses a standalone public-bucket fetch'):
        fc._prepare_fanc_data()


def test_ensure_neuprint_client_returns_early_after_post_init_dataset_change(monkeypatch):
    fc = _make_fc(dataset=FANC, client_type='neuprint', cache_only=False)
    fc.client_hemibrain = None
    # If _ensure_neuprint_client tries to import/construct neuprint.Client it fails.
    import sys as _sys
    monkeypatch.setitem(_sys.modules, 'neuprint', None)
    fc._ensure_neuprint_client()
    assert fc.client_hemibrain is None


def test_pull_missing_incoming_totals_never_hits_neuprint_when_local_table_missing(
        tmp_path, monkeypatch):
    fc = _make_fc(dataset=FANC, client_type='fanc', use_cache=True)
    fc.script_path = str(tmp_path)
    monkeypatch.setattr(fc, '_local_connectome_table_paths', lambda: (None, None))
    monkeypatch.setattr(
        fc, '_ensure_neuprint_client',
        lambda: (_ for _ in ()).throw(AssertionError('must not contact NeuPrint')),
    )
    out = fc._pull_missing_incoming_totals(['648518346467462919'], level='bodyId_post', min_weight=1)
    assert out == {}


def test_cave_data_fetcher_isolates_and_refuses_fanc(tmp_path, monkeypatch):
    from cave_data_fetcher import CAVEDataFetcher, load_repaired_skeletons

    monkeypatch.setenv('CAVE_TOKEN', 'secret-fafb-token')
    fetcher = CAVEDataFetcher(dataset=FANC, project_root=str(tmp_path), verbose=False)
    assert fetcher.cave_token is None
    with pytest.raises(RuntimeError, match='FANC'):
        _ = fetcher.cave_client
    with pytest.raises(RuntimeError, match='FANC'):
        fetcher.fetch_connections([A])
    assert load_repaired_skeletons(FANC, [A], project_root=str(tmp_path)) == {}


def test_fanc_3d_readiness_and_morphology_comparison_vs_find_similar(tmp_path, monkeypatch):
    from morphology import MorphologyComparer, fetch_skeletons_on_demand_batch
    from morphology_comparison import MorphologyProfileComparer
    from utils.flywire_readiness import (
        FlyWireSkeletonAccessError,
        flywire_skeleton_readiness,
        require_flywire_skeleton_access,
    )

    status = flywire_skeleton_readiness(FANC, project_root=tmp_path)
    assert status["is_fanc"] is True and status["ready"] is True
    assert status["cave_token"] is False and status["flywire_codex"] is False
    assert require_flywire_skeleton_access(FANC, project_root=tmp_path, log=lambda *_: None)["ready"] is True

    # Batch fetcher delegates to fanc_public_data.fetch_fanc_swc (never NeuPrint)
    import fanc_public_data
    monkeypatch.setattr(fanc_public_data, "fetch_fanc_swc", lambda *a, **k: None)
    assert fetch_skeletons_on_demand_batch(FANC, [A], project_root=str(tmp_path)) == {}

    # Intra-dataset MorphologyProfileComparer runs with a provisional note (like BANC)
    mpc = MorphologyProfileComparer(dataset=FANC, query=['DNg12'], output_dir=str(tmp_path))
    assert any("provisional" in n.lower() for n in mpc._resolution_notes)

    # Find Similar stays deferred (like BANC)
    mc = MorphologyComparer(dataset=FANC, query='DNg12', output_dir=str(tmp_path))
    with pytest.raises(FlyWireSkeletonAccessError, match="deferred"):
        mc.find_similar()


# ---------------------------------------------------------------------------
# disclosure and product floor
# ---------------------------------------------------------------------------

def test_draft_scope_is_disclosed_on_every_run():
    fc = _make_fc(client_type='fanc')
    fc._apply_fanc_disclosure()
    assert len(fc._warn_notes) == 1
    assert '[FANC draft reconstruction]' in fc._warn_notes[0]
    assert '8,340 of 22,007' in fc._warn_notes[0]
    assert '16.7%' in fc._warn_notes[0]


@pytest.mark.parametrize('dataset', ['banc_v888', 'flywire_FAFB_v783', 'hemibrain:v1.2.1'])
def test_draft_scope_note_is_fanc_only(dataset):
    fc = _make_fc(dataset=dataset)
    fc._apply_fanc_disclosure()
    assert fc._warn_notes == []


@pytest.mark.parametrize('basis', ['synapse', 'connection_ratio'])
def test_no_product_floor_is_applied_to_fanc(basis):
    # The FANC table is unthresholded: a synapse-1 request stays at 1.
    fc = _make_fc(client_type='fanc', min_synapse_num=1,
                  weight_basis=basis, dataset=FANC)
    fc._apply_banc_product_floor()
    assert fc.min_synapse_num == 1
    assert fc._warn_notes == []


# ---------------------------------------------------------------------------
# _ensure_fanc_connection_cache: honors the False return
# ---------------------------------------------------------------------------

def test_cache_refresh_true_short_circuits(monkeypatch):
    ffc = pytest.importorskip('FANC_file_converter')
    calls = {'build': 0, 'ensure': 0}
    monkeypatch.setattr(ffc, 'build_connection_cache_from_tables',
                        lambda d, c: calls.__setitem__('build', calls['build'] + 1) or True)
    monkeypatch.setattr(ffc, 'ensure_fanc_data',
                        lambda ds, d: calls.__setitem__('ensure', calls['ensure'] + 1) or True)
    fc = _make_fc(client_type='fanc', use_cache=False)
    fc._ensure_fanc_connection_cache()
    assert calls == {'build': 1, 'ensure': 0}


def test_cache_refresh_false_triggers_ensure_and_rebuild(monkeypatch, tmp_path):
    ffc = pytest.importorskip('FANC_file_converter')
    calls = {'build': 0, 'ensure': 0}

    def _build(dataset_dir, cache_dir):
        calls['build'] += 1
        return calls['build'] > 1

    monkeypatch.setattr(ffc, 'build_connection_cache_from_tables', _build)
    monkeypatch.setattr(ffc, 'ensure_fanc_data',
                        lambda ds, d: calls.__setitem__('ensure', calls['ensure'] + 1) or True)
    fc = _make_fc(client_type='fanc', use_cache=False)
    fc.script_path = str(tmp_path)
    fc._ensure_fanc_connection_cache()
    assert calls == {'build': 2, 'ensure': 1}


def test_cache_refresh_absent_tables_raise_with_instructions(monkeypatch, tmp_path):
    ffc = pytest.importorskip('FANC_file_converter')
    monkeypatch.setattr(ffc, 'build_connection_cache_from_tables', lambda d, c: False)
    monkeypatch.setattr(ffc, 'ensure_fanc_data', lambda ds, d: False)
    # The method imports the instructions helper from its own module.
    import utils.flywire_readiness as readiness
    printed = []
    monkeypatch.setattr(readiness, 'print_download_instructions',
                        lambda ds, d: printed.append(ds))
    fc = _make_fc(client_type='fanc', use_cache=False)
    fc.script_path = str(tmp_path)
    # A library failure raises; it must not kill the host process.
    with pytest.raises(RuntimeError, match='FANC tables'):
        fc._ensure_fanc_connection_cache()
    assert printed == [FANC]


def test_prepare_uses_the_fanc_converter(monkeypatch, tmp_path):
    ffc = pytest.importorskip('FANC_file_converter')
    calls = []
    monkeypatch.setattr(ffc, 'ensure_fanc_data',
                        lambda ds, d: calls.append(('ensure', ds)) or True)
    monkeypatch.setattr(ffc, 'build_connection_cache_from_tables',
                        lambda d, c: calls.append(('build', d)) or True)
    fc = _make_fc(client_type='fanc', use_cache=True)
    fc.script_path = str(tmp_path)
    fc._prepare_fanc_data()
    assert [c[0] for c in calls] == ['ensure', 'build']
    assert calls[0][1] == FANC
    assert calls[1][1] == os.path.join(str(tmp_path), 'datasets', FANC)
