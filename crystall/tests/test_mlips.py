import os
import json
import tempfile
from unittest.mock import patch, MagicMock

from crystall.adapters.mlips import (
    _objectives_json_key,
    _upsert_objectives_json,
    MLIPAdapter,
)
from crystall.calculators import BaseCalculator, Objective, ObjectiveRegistry, _is_done


def test_is_done():
    """Test _is_done helper for restart logic."""
    requested = [
        "ORB_V2_RELAX_E",
        "ORB_V2_RELAX_F",
    ]

    assert _is_done(None, requested) is False
    assert _is_done({"objectives": {}}, requested) is False
    assert (
        _is_done(
            {"objectives": {"ORB_V2_RELAX_E": -3.0}},
            requested,
        )
        is False
    )
    assert (
        _is_done(
            {
                "objectives": {
                    "ORB_V2_RELAX_E": -3.0,
                    "ORB_V2_RELAX_F": 0.05,
                }
            },
            requested,
        )
        is True
    )


def test_upsert_objectives_json_idempotency():
    """Test that JSON upsert works and is idempotent with flat dir/file keys."""
    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = os.path.join(tmpdir, "test_obj.json")
        entry_key = _objectives_json_key(os.path.join(tmpdir, "structs"), "test.vasp")
        assert entry_key == "structs/test.vasp"

        # Upsert 1: initial data
        _upsert_objectives_json(json_path, entry_key, {"key1": "val1"})
        with open(json_path) as f:
            data = json.load(f)
        assert data[entry_key]["objectives"] == {"key1": "val1"}

        # Upsert 2: append data
        _upsert_objectives_json(json_path, entry_key, {"key2": "val2"})
        with open(json_path) as f:
            data = json.load(f)
        assert data[entry_key]["objectives"] == {"key1": "val1", "key2": "val2"}

        # Upsert 3: overwrite data
        _upsert_objectives_json(json_path, entry_key, {"key1": "val1_new"})
        with open(json_path) as f:
            data = json.load(f)
        assert data[entry_key]["objectives"] == {"key1": "val1_new", "key2": "val2"}


def test_mlipadapter_host_side_state_a_skip():
    """Test that State A skips worker dispatch and re-exports directly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = os.path.join(tmpdir, "objectives.json")
        filename = "test.vasp"
        file_path = os.path.join(tmpdir, filename)
        with open(file_path, "w") as f:
            f.write("mock poscar")

        # Mock an existing State A entry
        mock_entry = {
            "objectives": {
                "MACE_RELAX_E": -5.0,
                "MACE_RELAX_EF": -5.0,
                "MACE_RELAX_F": 0.01,
                "MACE_RELAX_STRESS": 1.0,
                "MACE_RELAX_VOL": 10.0,
                "MACE_RELAX_STRUCT": {
                    "__crystall_pymatgen_structure__": "mock structure"
                },
            }
        }
        _upsert_objectives_json(
            json_path,
            _objectives_json_key(tmpdir, filename),
            mock_entry["objectives"],
        )

        adapter = MLIPAdapter("MACE")
        # Ensure it doesn't try to actually do heavy operations
        adapter._assert_device_supported = MagicMock()
        adapter._assert_os_supported = MagicMock()
        adapter.setup_env = MagicMock()
        adapter._print_results_section = MagicMock()

        with patch.object(adapter, "_dispatch_worker") as mock_dispatch:
            result = adapter.run_on_structure(file_path)

        assert result["name"] == filename
        assert result["objectives"]["MACE_RELAX_E"] == -5.0
        mock_dispatch.assert_not_called()


def test_mlip_worker_state_b_warm_restart():
    """Test that State B logic warm restarts via trajectory file."""
    # Since worker is an embedded string, we test that the trajectory path
    # logic exists and is correctly requested via _request_extras.
    adapter = MLIPAdapter("MACE")
    adapter._current_output_dir = "/tmp"
    adapter._current_output_stem_prefix = "MACE_"
    adapter._current_persist_traj = True

    extras = adapter._request_extras()
    assert extras["traj_dir"] == "/tmp"
    assert extras["traj_prefix"] == "MACE_"
    assert extras["persist_traj"] is True
    assert "objective_spec" not in extras, (
        "objective_spec is injected by BaseCalculator._dispatch_worker, not _request_extras"
    )

    worker_script = adapter._run_code()
    assert 'req.get("objective_spec", [])' in worker_script
    assert "atoms = _AseTraj(traj_path)[-1]" in worker_script
    assert "atoms = read(filepath, format=fmt_hint)" in worker_script
    assert "opt.attach(_traj_writer.write, interval=1)" in worker_script


def test_worker_state_b_is_not_skipped():
    """Worker contract should stay spec-driven and keep relaxation fallthrough paths."""
    from crystall.adapters.mlips import MLIPAdapter

    adapter = MLIPAdapter("MACE")
    worker_script = adapter._run_code()
    assert 'req.get("objective_spec", [])' in worker_script
    assert "groups = {}" in worker_script
    assert 'dict(dispatch_identity).get("model") == "ase_relax"' in worker_script


def test_persist_traj_false_deletes_traj_file():
    """After a successful relaxation, .traj is deleted when persist_traj=False."""
    from crystall.adapters.mlips import MLIPAdapter

    adapter = MLIPAdapter("MACE")
    worker_script = adapter._run_code()
    assert "if not persist_traj and os.path.isfile(traj_path)" in worker_script
    assert "os.remove(traj_path)" in worker_script


def test_persist_traj_true_sets_request_field():
    """persist_traj=True must propagate into the worker request via _request_extras."""
    from crystall.adapters.mlips import MLIPAdapter

    adapter = MLIPAdapter("MACE")
    adapter._current_output_dir = "/tmp"
    adapter._current_output_stem_prefix = "MACE_"
    adapter._current_persist_traj = True
    extras = adapter._request_extras()
    assert extras["persist_traj"] is True


def test_persist_traj_false_sets_request_field():
    """persist_traj=False (default) must propagate into the worker request."""
    from crystall.adapters.mlips import MLIPAdapter

    adapter = MLIPAdapter("MACE")
    adapter._current_output_dir = "/tmp"
    adapter._current_output_stem_prefix = "MACE_"
    adapter._current_persist_traj = False
    extras = adapter._request_extras()
    assert extras["persist_traj"] is False


def test_worker_cold_start_fallback_present():
    """Worker must fall back to reading from the input file when .traj is absent/unreadable."""
    from crystall.adapters.mlips import MLIPAdapter

    adapter = MLIPAdapter("MACE")
    worker_script = adapter._run_code()
    # Warm-restart path
    assert "_AseTraj(traj_path)[-1]" in worker_script
    # Cold-start fallback path
    assert "atoms = read(filepath, format=fmt_hint)" in worker_script
    # Fallback-of-fallback (format-agnostic)
    assert "atoms = read(filepath)" in worker_script


def test_run_on_directory_state_a_skips_worker(tmp_path):
    """State A files must be returned from the JSON without dispatching to the worker."""
    from unittest.mock import MagicMock, patch
    from crystall.adapters.mlips import MLIPAdapter, _upsert_objectives_json

    # Set up a fake input directory with one structure file
    (tmp_path / "structs").mkdir()
    struct_file = tmp_path / "structs" / "Fe2O3.vasp"
    struct_file.write_text("mock poscar content")

    results_dir = tmp_path / "MACE_structs"
    results_dir.mkdir()
    json_path = tmp_path / "objectives.json"

    # Pre-populate a complete State A entry
    complete_objectives = {
        "MACE_RELAX_E": -3.0,
        "MACE_RELAX_EF": -3.0,
        "MACE_RELAX_F": 0.01,
        "MACE_RELAX_STRESS": 0.5,
        "MACE_RELAX_VOL": 10.0,
        "MACE_RELAX_STRUCT": {"__crystall_pymatgen_structure__": "mock poscar"},
    }
    _upsert_objectives_json(
        str(json_path), "structs/Fe2O3.vasp", complete_objectives
    )

    adapter = MLIPAdapter("MACE")
    adapter._assert_device_supported = MagicMock()
    adapter._assert_os_supported = MagicMock()
    adapter._print_results_section = MagicMock()

    with patch.object(adapter, "_dispatch_worker", return_value=[]) as mock_dw:
        results = adapter.run_on_directory(
            str(tmp_path / "structs"),
            results_dir=str(results_dir),
        )
        mock_dw.assert_not_called()
    assert len(results) == 1
    assert results[0]["name"] == "Fe2O3.vasp"


# ───────────────────────────────────────────────────────────────────────────────
# Fix 8: behaviour-level tests (State B progression, traj cleanup policy)
# ───────────────────────────────────────────────────────────────────────────────


def test_state_b_dispatches_worker(tmp_path):
    """State B entries must cause worker dispatch (not be silently returned).

    A partial JSON entry (State B) + one structure file means
    missing_paths is non-empty, so self._dispatch_worker must be called
    exactly once with that path.
    """
    from unittest.mock import MagicMock, patch
    from crystall.adapters.mlips import MLIPAdapter, _upsert_objectives_json

    # Set up a fake directory with one structure file
    struct_dir = tmp_path / "structs"
    struct_dir.mkdir()
    struct_file = struct_dir / "Fe2O3.vasp"
    struct_file.write_text("mock poscar")

    results_dir = tmp_path / "MACE_structs"
    results_dir.mkdir()
    json_path = tmp_path / "objectives.json"

    # Populate a partial (State B) entry: only RELAX_E is present, RELAX_F is missing
    partial_objectives = {
        "MACE_RELAX_E": -3.0,
    }
    _upsert_objectives_json(str(json_path), "structs/Fe2O3.vasp", partial_objectives)

    adapter = MLIPAdapter("MACE")
    adapter._assert_device_supported = MagicMock()
    adapter._assert_os_supported = MagicMock()
    adapter._print_results_section = MagicMock()

    with patch.object(adapter, "_dispatch_worker", return_value=[]) as mock_dw:
        adapter.run_on_directory(
            str(struct_dir),
            results_dir=str(results_dir),
        )

    # State B must not be silently skipped — worker must be called once
    mock_dw.assert_called_once()
    call_args = mock_dw.call_args[0][0]  # first positional arg: file_paths list
    assert any("Fe2O3.vasp" in fp for fp in call_args), (
        "State B path must be included in the worker dispatch call"
    )


def test_traj_cleanup_persist_false(tmp_path):
    """The worker script owns transient trajectory cleanup."""
    from crystall.adapters.mlips import MLIPAdapter

    adapter = MLIPAdapter("MACE")
    worker_script = adapter._run_code()
    assert "if not persist_traj and os.path.isfile(traj_path):" in worker_script
    assert "os.remove(traj_path)" in worker_script


def test_traj_cleanup_persist_true(tmp_path):
    """When persist_traj=True, os.remove must NOT be called on the .traj file."""
    from unittest.mock import MagicMock, patch
    from crystall.adapters.mlips import MLIPAdapter

    struct_file = tmp_path / "Al.vasp"
    struct_file.write_text("mock poscar")
    traj_path = tmp_path / "MACE_Al.traj"
    traj_path.write_text("")

    adapter = MLIPAdapter("MACE")
    adapter._assert_device_supported = MagicMock()
    adapter._assert_os_supported = MagicMock()
    adapter._print_results_section = MagicMock()

    worker_result = [
        {
            "name": "Al.vasp",
            "objectives": {
                "MACE_RELAX_E": -3.5,
                "MACE_RELAX_F": 0.01,
                "MACE_RELAX_STRESS": 0.3,
                "MACE_RELAX_VOL": 11.0,
                "MACE_RELAX_STRUCT": {"__crystall_pymatgen_structure__": "mock"},
            },
        }
    ]

    with (
        patch.object(adapter, "_dispatch_worker", return_value=worker_result),
        patch("os.remove") as mock_remove,
    ):
        adapter.run_on_structure(
            str(struct_file),
            persist_traj=True,
        )

    traj_calls = [c for c in mock_remove.call_args_list if ".traj" in str(c)]
    assert not traj_calls, (
        "os.remove must NOT be called on the .traj file when persist_traj=True"
    )


def test_layer2_dependencies():
    """Test that _layer2_dependencies reads torch packages from mlips.json if present, falling back if not."""
    # Test fallback path (no 'torch' key exists in MACE config in mlips.json)
    adapter = MLIPAdapter("MACE")
    deps = adapter._layer2_dependencies()
    assert deps == [
        "torch==2.9.1",
        "torch-geometric==2.7.0",
        "ase>=3.27.0",
        "setuptools",
    ]

    # Test reading custom torch packages from config
    with patch.dict(adapter._config, {"torch": ["torch==2.4.0"]}):
        deps = adapter._layer2_dependencies()
        assert deps == ["torch==2.4.0", "ase>=3.27.0", "setuptools"]


def test_run_on_directory_sibling_dirs_do_not_collide_in_objectives_json(tmp_path):
    """Same-named structure files in sibling directories must be isolated in objectives.json."""
    dir_a = tmp_path / "set_a"
    dir_b = tmp_path / "set_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "Fe2O3.vasp").write_text("poscar A")
    (dir_b / "Fe2O3.vasp").write_text("poscar B")

    adapter = MLIPAdapter("MACE")
    adapter._assert_device_supported = MagicMock()
    adapter._assert_os_supported = MagicMock()
    adapter._print_results_section = MagicMock()

    def _make_worker_res(energy: float):
        return [
            {
                "name": "Fe2O3.vasp",
                "objectives": {
                    "MACE_RELAX_E": energy,
                    "MACE_RELAX_EF": energy,
                    "MACE_RELAX_F": 0.01,
                    "MACE_RELAX_STRESS": 0.2,
                    "MACE_RELAX_VOL": 10.0,
                    "MACE_RELAX_STRUCT": {"__crystall_pymatgen_structure__": "mock"},
                },
            }
        ]

    with patch.object(
        adapter, "_dispatch_worker", return_value=_make_worker_res(-3.0)
    ) as dw_a:
        res_a = adapter.run_on_directory(str(dir_a))
        dw_a.assert_called_once()

    with patch.object(
        adapter, "_dispatch_worker", return_value=_make_worker_res(-5.5)
    ) as dw_b:
        res_b = adapter.run_on_directory(str(dir_b))
        # Must NOT false-hit set_a's cache entry
        dw_b.assert_called_once()

    assert res_a[0]["name"] == "Fe2O3.vasp"
    assert res_a[0]["objectives"]["MACE_RELAX_E"] == -3.0
    assert res_b[0]["name"] == "Fe2O3.vasp"
    assert res_b[0]["objectives"]["MACE_RELAX_E"] == -5.5

    with open(tmp_path / "objectives.json") as f:
        saved = json.load(f)

    assert saved["set_a/Fe2O3.vasp"]["objectives"]["MACE_RELAX_E"] == -3.0
    assert saved["set_b/Fe2O3.vasp"]["objectives"]["MACE_RELAX_E"] == -5.5


def test_piped_static_directory_isolated_from_unrelaxed_directory(tmp_path):
    """Static objectives on unrelaxed dir must not poison piped static run on relaxed dir."""

    class _DummyStatic(BaseCalculator):
        name = "DummySta"
        objectives = ObjectiveRegistry(
            [
                Objective(
                    code="DUMMY_EF",
                    description="Dummy EF",
                    dispatch_key=(("model", "dummy"),),
                    backend="Dummy",
                )
            ]
        )

        def is_env_ready(self) -> bool:
            super().is_env_ready()
            return True

        def _run_code(self) -> str:
            return ""

    struct_dir = tmp_path / "structs"
    relaxed_dir = tmp_path / "MACE_structs"
    struct_dir.mkdir()
    relaxed_dir.mkdir()
    (struct_dir / "Fe2O3.vasp").write_text("unrelaxed")
    (relaxed_dir / "Fe2O3.vasp").write_text("relaxed")

    static_adapter = _DummyStatic()

    # 1) Run static adapter directly on unrelaxed directory
    with patch.object(
        static_adapter,
        "_dispatch_worker",
        return_value=[{"name": "Fe2O3.vasp", "objectives": {"DUMMY_EF": -1.0}}],
    ) as dw_unrelaxed:
        static_adapter.run_on_directory(str(struct_dir))
        dw_unrelaxed.assert_called_once()

    # 2) Run MLIPAdapter with piped static_adapter on struct_dir -> relaxed_dir
    mlip = MLIPAdapter("MACE", static=[static_adapter])
    mlip._assert_device_supported = MagicMock()
    mlip._assert_os_supported = MagicMock()
    mlip._print_results_section = MagicMock()

    mlip_worker_out = [
        {
            "name": "Fe2O3.vasp",
            "objectives": {
                "MACE_RELAX_E": -4.0,
                "MACE_RELAX_EF": -1.2,
                "MACE_RELAX_F": 0.01,
                "MACE_RELAX_STRESS": 0.1,
                "MACE_RELAX_VOL": 10.0,
            },
        }
    ]

    with (
        patch.object(mlip, "_dispatch_worker", return_value=mlip_worker_out),
        patch.object(
            static_adapter,
            "_dispatch_worker",
            return_value=[{"name": "Fe2O3.vasp", "objectives": {"DUMMY_EF": -2.5}}],
        ) as dw_relaxed,
    ):
        merged = mlip.run_on_directory(str(struct_dir), results_dir=str(relaxed_dir))
        dw_relaxed.assert_called_once()

    assert merged[0]["name"] == "Fe2O3.vasp"
    assert merged[0]["objectives"]["MACE_DUMMY_EF"] == -2.5

    with open(tmp_path / "objectives.json") as f:
        saved = json.load(f)

    assert saved["structs/Fe2O3.vasp"]["objectives"]["DUMMY_EF"] == -1.0
    assert saved["structs/Fe2O3.vasp"]["objectives"]["MACE_DUMMY_EF"] == -2.5
    assert saved["MACE_structs/Fe2O3.vasp"]["objectives"]["DUMMY_EF"] == -2.5


def test_crystall_search_get_calculator_objectives_with_flat_json_keys(tmp_path):
    """CrystALLSearch.get_calculator_objectives works on both fresh and cached flat-key runs."""
    import crystall

    proto_dir = tmp_path / "protos"
    proto_dir.mkdir()
    (proto_dir / "Fe2O3.vasp").write_text("poscar")

    adapter = MLIPAdapter("MACE")
    adapter._assert_device_supported = MagicMock()
    adapter._assert_os_supported = MagicMock()
    adapter._print_results_section = MagicMock()
    adapter.is_env_ready = MagicMock(return_value=True)

    cas = object.__new__(crystall.CrystALLSearch)
    cas.prototype_path = str(proto_dir)
    cas.prototypes = [{"index": 1, "name": "Fe2O3.vasp"}]
    cas.supported_calculators = {"MACE": adapter}
    cas.available_calculators = {"MACE": adapter.objectives.codes()}
    cas.predicted_objectives = []

    worker_out = [
        {
            "name": "Fe2O3.vasp",
            "objectives": {"MACE_RELAX_E": -4.25},
        }
    ]

    # Fresh run writes "protos/Fe2O3.vasp" into objectives.json and merges into prototypes
    with patch.object(adapter, "_dispatch_worker", return_value=worker_out) as dw_fresh:
        cas.get_calculator_objectives("MACE", objectives=["MACE_RELAX_E"])
        dw_fresh.assert_called_once()

    assert cas.prototypes[0]["MACE_RELAX_E"] == -4.25
    assert "MACE_RELAX_E" in cas.predicted_objectives

    # Cached run reads "protos/Fe2O3.vasp" from objectives.json and still matches bare prototype name
    cas.prototypes = [{"index": 1, "name": "Fe2O3.vasp"}]
    with patch.object(adapter, "_dispatch_worker", return_value=[]) as dw_cached:
        cas.get_calculator_objectives("MACE", objectives=["MACE_RELAX_E"])
        dw_cached.assert_not_called()

    assert cas.prototypes[0]["MACE_RELAX_E"] == -4.25


def test_mlipadapter_dispersion_config_naming_and_worker_contract():
    """Dispersion isolates objective/ref keys, shares micro-env, and wires SumCalculator + TorchDFTD3Calculator."""
    import warnings

    base = MLIPAdapter("ORB")
    d3 = MLIPAdapter("ORB", dispersion="d3")
    d2 = MLIPAdapter("ORB", dispersion="d2", dispersion_xc="pbesol", dispersion_cutoff=15.0)

    # Same underlying micro-env path
    assert d3._env_path() == base._env_path()
    assert d2._env_path() == base._env_path()

    # Isolated objective codes, output labels, and matbench cache keys
    assert "ORB_D3_BJ_RELAX_E" in d3.objectives.codes()
    assert d3._output_label == "ORB-D3-BJ"
    assert d3._ref_cache_key == "ORB_D3_BJ_PBE"
    assert "ORB_D2_RELAX_EF" in d2.objectives.codes()
    assert d2._output_label == "ORB-D2"
    assert d2._ref_cache_key == "ORB_D2_PBESOL_C15"

    # Layer 2 adds torch-dftd only when dispersion is active
    assert "torch-dftd>=0.5.0" not in base._layer2_dependencies()
    assert "torch-dftd>=0.5.0" in d3._layer2_dependencies()

    # Worker request extras and embedded worker code
    extras = d3._request_extras()
    assert extras["dispersion"] == {
        "method": "d3",
        "damping": "bj",
        "xc": "pbe",
        "cutoff": None,
        "device": "cpu",
    }
    worker_script = d3._run_code()
    assert "SumCalculator([calc, d_calc])" in worker_script
    assert "TorchDFTD3Calculator(" in worker_script
    assert "40.0 * Bohr" in worker_script
    assert "atoms.get_forces()" in worker_script
    assert "atoms.get_stress(voigt=True)" in worker_script

    # No double-counting warning on ORB-D3
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        MLIPAdapter("ORB-D3", dispersion="d3")
    assert not caught

    # Invalid dispersion / damping raises ValueError
    try:
        MLIPAdapter("ORB", dispersion="d2", dispersion_damping="bj")
        assert False, "Expected ValueError for D2 with bj damping"
    except ValueError:
        pass


def test_mlipadapter_dispersion_conditional_duecredit_and_existing_env_install():
    """torch-dftd citation (without Grimme) triggers only when dispersion is active; missing pkg auto-installs."""
    import crystall.calculators as calc_mod

    base = MLIPAdapter("ORB")
    d3 = MLIPAdapter("ORB", dispersion="d3")

    collector = calc_mod._ensure_duecredit()
    before_paths = {path for (path, _) in collector.citations}
    assert "crystall.backends.torch-dftd" not in before_paths

    base._cite_at_runtime()
    after_base_paths = {path for (path, _) in collector.citations}
    assert "crystall.backends.ORB" in after_base_paths
    assert "crystall.backends.torch-dftd" not in after_base_paths

    d3._cite_at_runtime()
    after_d3_paths = {path for (path, _) in collector.citations}
    assert "crystall.backends.torch-dftd" in after_d3_paths
    assert not any("grimme" in str(k).lower() for k in collector.citations)

    # Pre-existing micro-env missing torch_dftd triggers uv pip install
    d3.is_env_ready = MagicMock(return_value=True)
    probe_fail = MagicMock(returncode=1)
    install_ok = MagicMock(returncode=0)
    with patch("subprocess.run", side_effect=[probe_fail, install_ok]) as mock_sp:
        d3._helper_ensure_dispersion_installed()
    assert mock_sp.call_count == 2
    assert "torch-dftd>=0.5.0" in mock_sp.call_args_list[1].args[0]
