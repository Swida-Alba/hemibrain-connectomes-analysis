"""Hermetic tests for FANC Milestone 2: 3D rendering, mesh->SWC, and synapses.

Covers:
- Phase G: legacy precomputed mesh decoder (raw + gzip), soma-spoke pruning,
  wavefront skeletonization on a synthetic soma+neurite mesh, ``has_vnc_soma``
  gating, ``fetch_fanc_swc`` caching with ``fanc_mesh_wavefront`` provenance
  and ``fanc_cell_id`` 404 fallback.
- Phase F: native/render spaces (``FANC``), camera orientation invariant and
  unreachable-selection fallback, VNC-only template info, native volume-mesh
  ROI resolution (aliases ``ITD_HC``/``ITD_HT`` + ``_L``/``_R`` hemisphere
  split), zero NeuPrint/FAFB fallback.
- Phase H: voxel-scaled per-pair synapse table derivation (4.3 x 4.3 x 45 nm),
  ``_plot_synapses`` pre-site scatter enforcement and ``pre_post`` refusal.
"""

from __future__ import annotations

import gzip
import json
import struct
import sys
from pathlib import Path

import navis
import numpy as np
import pandas as pd
import pytest
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import fanc_public_data as fpd  # noqa: E402
import skeleton_provenance as sp  # noqa: E402
from visualize_skeleton import (  # noqa: E402
    VisualizeSkeleton,
    dataset_native_space,
    dataset_render_space,
    dataset_view_cameras,
)

FANC = "fanc_v1816"


def _encode_legacy_mesh(vertices: np.ndarray, faces: np.ndarray,
                        compress: bool = False) -> bytes:
    v = np.asarray(vertices, dtype="<f4").reshape(-1, 3)
    f = np.asarray(faces, dtype="<u4").reshape(-1, 3)
    blob = struct.pack("<I", len(v)) + v.tobytes() + f.tobytes()
    return gzip.compress(blob) if compress else blob


def _synthetic_soma_and_neurite_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Simple watertight soma bulb + elongated neurite tube in nm."""
    soma = trimesh.creation.icosphere(subdivisions=3, radius=4000.0)
    soma.apply_translation([100_000.0, 500_000.0, 100_000.0])
    neurite = trimesh.creation.cylinder(radius=600.0, height=40_000.0, sections=16)
    neurite.apply_translation([100_000.0, 500_000.0, 120_000.0])
    combined = trimesh.util.concatenate([soma, neurite])
    return (
        np.asarray(combined.vertices, dtype=np.float32),
        np.asarray(combined.faces, dtype=np.uint32),
    )


def _bare_visualizer(tmp_path: Path, dataset: str = FANC) -> VisualizeSkeleton:
    vs = object.__new__(VisualizeSkeleton)
    vs.dataset = dataset
    vs.client_type = "fanc"
    vs.script_path = str(tmp_path)
    vs.brain_mesh = "native"
    vs.vnc_mesh = False
    vs.FAFB_template_correction = True
    vs.backend = "plotly"
    vs.skip_synapse = False
    vs.synapse_mode = "cone"
    vs.cache_neurons = True
    vs.skeleton_mode = "line"
    vs.show_soma = True
    vs._vprint = lambda *a, **k: None
    return vs


# ---------------------------------------------------------------------------
# Phase G: mesh decoding, soma-spoke prune, skeletonization, caching
# ---------------------------------------------------------------------------

class TestMeshDecodeAndSkeletonize:
    @pytest.mark.parametrize("compress", [False, True])
    def test_decode_legacy_precomputed_mesh_roundtrip(self, compress):
        verts = np.array([[0, 0, 0], [100, 0, 0], [0, 200, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.uint32)
        raw = _encode_legacy_mesh(verts, faces, compress=compress)
        out_v, out_f = fpd.decode_legacy_precomputed_mesh(raw)
        assert np.allclose(out_v, verts)
        assert np.array_equal(out_f, faces)

    def test_decode_rejects_truncated_fragment(self):
        with pytest.raises(ValueError, match="Truncated"):
            fpd.decode_legacy_precomputed_mesh(b"\x01")
        with pytest.raises(ValueError, match="Truncated"):
            fpd.decode_legacy_precomputed_mesh(struct.pack("<I", 10) + b"\x00" * 12)

    def test_prune_soma_spokes_removes_trapped_stubs_keeps_neurite(self):
        # Root 1 at soma (r=5000nm): child 2->3 stays within 3000nm (spoke),
        # child 4->5 exits to 25000nm (real neurite).
        swc = pd.DataFrame({
            "node_id": [1, 2, 3, 4, 5],
            "label": [1, 0, 0, 0, 0],
            "x": [0.0, 1500.0, 3000.0, 0.0, 0.0],
            "y": [0.0, 0.0, 0.0, 10000.0, 25000.0],
            "z": [0.0, 0.0, 0.0, 0.0, 0.0],
            "radius": [5000.0, 800.0, 400.0, 1200.0, 500.0],
            "parent_id": [-1, 1, 2, 1, 4],
        })
        pruned = fpd._prune_soma_spokes(swc, soma_nid=1)
        assert len(pruned) == 3
        assert pruned["y"].max() == 25000.0
        assert pruned["x"].max() == 0.0
        assert pruned["node_id"].tolist() == [1, 2, 3]

    def test_skeletonize_fanc_mesh_builds_single_tree_and_respects_soma_flag(self):
        verts, faces = _synthetic_soma_and_neurite_mesh()
        with_soma = fpd.skeletonize_fanc_mesh(verts, faces, body_id=42, has_vnc_soma=True)
        assert with_soma is not None
        assert isinstance(with_soma, navis.TreeNeuron)
        assert len(with_soma.subtrees) == 1
        assert int((with_soma.nodes["label"] == 1).sum()) == 1
        assert with_soma.soma is not None

        no_soma = fpd.skeletonize_fanc_mesh(verts, faces, body_id=42, has_vnc_soma=False)
        assert no_soma is not None
        assert int((no_soma.nodes["label"] == 1).sum()) == 0
        assert no_soma.soma is None

    def test_fetch_fanc_swc_cell_id_fallback_and_cache_provenance(
            self, tmp_path, monkeypatch):
        ds_dir = tmp_path / "datasets" / FANC
        ds_dir.mkdir(parents=True)
        bid = 648518346499664987
        cid = 12935
        pd.DataFrame({
            "bodyId": [str(bid), "648518346523998725"],
            "fanc_cell_id": pd.Series([cid, 10788], dtype="Int64"),
            "super_class": ["ascending", "descending"],
            "fanc_soma_segment": ["soma in T2", "soma in brain"],
        }).to_parquet(ds_dir / f"{FANC}_allneurons_neuron_df.parquet", index=False)

        verts, faces = _synthetic_soma_and_neurite_mesh()
        fetched_segids = []

        def fake_fetch(layer_path, segid, timeout=180):
            fetched_segids.append(segid)
            if segid == cid:
                return verts, faces
            return None

        monkeypatch.setattr(fpd, "fetch_precomputed_mesh_http", fake_fetch)
        fpd._CELL_ID_MAP_CACHE.clear()
        fpd._SOMA_IN_VNC_CACHE.clear()

        # First call: misses by root_id, falls back to fanc_cell_id, caches .swc.zst
        n = fpd.fetch_fanc_swc(FANC, bid, project_root=tmp_path, use_cache=True)
        assert n is not None
        assert fetched_segids == [bid, cid]
        assert n._drocat_source == sp.FANC_MESH_WAVEFRONT
        cache_file = (
            tmp_path / "cache" / FANC / "skeletons" / "raw_skeletons" / f"{bid}.swc.zst"
        )
        assert cache_file.exists()

        # Second call: served from cache without touching network
        fetched_segids.clear()
        n_cached = fpd.fetch_fanc_swc(FANC, bid, project_root=tmp_path, use_cache=True)
        assert n_cached is not None
        assert fetched_segids == []
        assert n_cached._drocat_source == sp.FANC_MESH_WAVEFRONT
        assert len(n_cached.nodes) == len(n.nodes)

        # Unproofread / missing everywhere -> None cleanly
        assert fpd.fetch_fanc_swc(FANC, 648518346000000001, project_root=tmp_path) is None


# ---------------------------------------------------------------------------
# Phase F: coordinate spaces, cameras, native volume outlines
# ---------------------------------------------------------------------------

class TestFancRenderSpaceAndCameras:
    def test_native_and_render_space_are_fanc(self):
        assert dataset_native_space(FANC) == "FANC"
        assert dataset_native_space("fanc") == "FANC"
        assert dataset_render_space(FANC) == "FANC"

    def test_view_cameras_match_native_fanc_axes(self):
        cams = dataset_view_cameras(FANC, brain_mesh="native", distance=1.0)
        # Anterior = -Y, Dorsal = -Z, Fly's Left = -X
        assert cams["Front"]["eye"] == {"x": 0.0, "y": -1.0, "z": 0.0}
        assert cams["Front"]["up"] == {"x": 0.0, "y": 0.0, "z": -1.0}
        assert cams["Top"]["eye"] == {"x": 0.0, "y": 0.0, "z": -1.0}
        assert cams["Top"]["up"] == {"x": 0.0, "y": 1.0, "z": 0.0}
        assert cams["Bottom"]["eye"] == {"x": 0.0, "y": 0.0, "z": 1.0}
        assert cams["Bottom"]["up"] == {"x": 0.0, "y": -1.0, "z": 0.0}
        assert cams["Left"]["eye"] == {"x": -1.0, "y": 0.0, "z": 0.0}
        assert cams["Right"]["eye"] == {"x": 1.0, "y": 0.0, "z": 0.0}

        # Unreachable brain_mesh selections keep the native FANC cameras
        for sel in ("FAFB", "BANC", "male-cns"):
            assert dataset_view_cameras(FANC, brain_mesh=sel, distance=1.0) == cams

    def test_template_info_and_tilt_guard(self, tmp_path, monkeypatch):
        vs = _bare_visualizer(tmp_path)
        dummy_vol = navis.Volume(
            trimesh.creation.box(extents=[100.0, 200.0, 50.0]), name="FANC outline"
        )
        monkeypatch.setattr(vs, "_get_fanc_template_volume", lambda: dummy_vol)
        info = vs._get_template_info()
        assert info["source"] == "FANC"
        assert info["target"] == "FANC"
        assert info["skip_transform"] is True
        assert info["mesh_name"] == "FANC (VNC outline)"
        assert vs._needs_skeleton_transform() is False
        assert vs._fafb_tilt_applies() is False
        vs.brain_mesh = "FAFB"
        assert vs._fafb_tilt_applies() is False

    def test_process_fanc_layer_runs_tube_and_line_modes(self, tmp_path):
        vs = _bare_visualizer(tmp_path)
        vs.skeleton_mesh_simplification = 0.5
        vs.soma_mesh_simplification = None
        vs.soma_region_radius = 15000
        verts, faces = _synthetic_soma_and_neurite_mesh()
        tree = fpd.skeletonize_fanc_mesh(verts, faces, body_id=42, has_vnc_soma=True)

        vs.skeleton_mode = "tube"
        meshed, already_simp = vs._process_fanc_layer(navis.NeuronList([tree]), "fast")
        assert already_simp is True
        assert len(meshed) == 1
        assert isinstance(meshed[0], navis.MeshNeuron)
        assert meshed[0].id == 42

        vs.skeleton_mode = "line"
        lined, already_simp_l = vs._process_fanc_layer(navis.NeuronList([tree]), "fast")
        assert already_simp_l is False
        assert len(lined) == 1
        assert isinstance(lined[0], navis.TreeNeuron)

    def test_roi_resolution_aliases_and_hemisphere_split(self, tmp_path):
        vs = _bare_visualizer(tmp_path)
        cache_dir = tmp_path / "cache" / FANC
        cache_dir.mkdir(parents=True)
        (cache_dir / "region_name_map.json").write_text(
            json.dumps({
                "FANC outline": 1,
                "VNC neuropil": 2,
                "ProNm": 4647,
                "WTct": 4653,
                "ITD halt. chi.": 4640,
                "ITD halt. tr.": 4641,
            }),
            encoding="utf-8",
        )

        assert vs._resolve_fanc_roi_spec("ProNm_L") == (4647, "ProNm", "L")
        assert vs._resolve_fanc_roi_spec("ProNm_R") == (4647, "ProNm", "R")
        assert vs._resolve_fanc_roi_spec("WTct") == (4653, "WTct", None)
        assert vs._resolve_fanc_roi_spec("ITD_HC_L") == (4640, "ITD halt. chi.", "L")
        assert vs._resolve_fanc_roi_spec("ITD_HT_R") == (4641, "ITD halt. tr.", "R")
        assert vs._resolve_fanc_roi_spec("NoSuchROI") == (None, None, None)

        # Bilateral mesh split around FANC_MIDLINE_X_NM: left < midline, right >= midline
        left_box = trimesh.creation.box(extents=[20_000.0, 20_000.0, 20_000.0])
        left_box.apply_translation([120_000.0, 500_000.0, 100_000.0])
        right_box = trimesh.creation.box(extents=[20_000.0, 20_000.0, 20_000.0])
        right_box.apply_translation([230_000.0, 500_000.0, 100_000.0])
        bilat = navis.Volume(trimesh.util.concatenate([left_box, right_box]), name="ProNm")

        only_l = vs._split_fanc_hemisphere_volume(bilat, "L", "ProNm_L")
        only_r = vs._split_fanc_hemisphere_volume(bilat, "R", "ProNm_R")
        assert float(only_l.vertices[:, 0].max()) < fpd.FANC_MIDLINE_X_NM
        assert float(only_r.vertices[:, 0].min()) > fpd.FANC_MIDLINE_X_NM


# ---------------------------------------------------------------------------
# Phase H: voxel-scaled per-pair synapse table & pre-site guard
# ---------------------------------------------------------------------------

class TestFancSynapseTable:
    def test_ensure_synapse_derived_table_scales_voxels_to_nm(
            self, tmp_path, monkeypatch):
        raw_path = tmp_path / "raw_syn.parquet"
        pd.DataFrame({
            "pre_root_id": [100, 100, 0, 200],
            "post_root_id": [200, 200, 200, 300],
            "pre_x": [1000, 3000, 500, 2000],
            "pre_y": [2000, 4000, 500, 1000],
            "pre_z": [10, 30, 5, 20],
        }).to_parquet(raw_path, index=False)

        monkeypatch.setattr(fpd, "ensure_synapse_table", lambda *a, **k: raw_path)
        ds_dir = tmp_path / "datasets" / FANC
        ok = fpd.ensure_synapse_derived_table(FANC, ds_dir, project_root=tmp_path)
        assert ok is True

        derived = ds_dir / f"{FANC}_synapse_table.parquet"
        assert derived.exists()
        out = pd.read_parquet(derived)
        # Zero root-id row dropped; two (100, 200) rows aggregated -> syn_count=2
        assert len(out) == 2
        row = out[(out["pre_root_id"] == 100) & (out["post_root_id"] == 200)].iloc[0]
        assert int(row["syn_count"]) == 2
        # Mean voxel (2000, 3000, 20) * (4.3, 4.3, 45.0) nm
        assert np.isclose(row["x_pre"], 2000.0 * 4.3, rtol=1e-5)
        assert np.isclose(row["y_pre"], 3000.0 * 4.3, rtol=1e-5)
        assert np.isclose(row["z_pre"], 20.0 * 45.0, rtol=1e-5)
        # Pre-site only: post columns are not duplicated on disk
        assert "x_post" not in out.columns

    def test_plot_synapses_refuses_pre_post_for_fanc(self, tmp_path):
        vs = _bare_visualizer(tmp_path)
        vs.synapse_mode = "pre_post"
        messages = []
        vs._vprint = lambda msg, **k: messages.append(str(msg))
        vs.plot_synapses()
        assert any("FANC release does not publish" in m for m in messages)
