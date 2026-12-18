from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import install
import md_adapter

WORKER_PATH = HERE.parents[1] / "skills/spiral-md/scripts/md_worker.py"
spec = importlib.util.spec_from_file_location("md_worker", WORKER_PATH)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

TPR_DUMP = """
integrator = md
tcoupl = V-rescale
pcoupl = No
coulombtype = PME
vdw-type = Cut-off
pbc = xyz
free-energy = no
dt = 0.002
tinit = 0
nsteps = 50000
init-step = 0
pme-order = 6
fourier-nx = 80
fourier-ny = 80
fourier-nz = 80
natoms = 33420
rcoulomb = 1
epsilon-r = 1
nstxout-compressed = 100
nstenergy = 100
box[0]={8, 0, 0}
box[1]={0, 8, 0}
box[2]={0, 0, 8}
"""
PROFILE = {"max_steps": 50000, "pme_orders": [6],
           "environment": {"SPIRAL_GPU_GENERAL_EXPERIMENT": "1"}}


class ContractTests(unittest.TestCase):
    def test_registration_and_operations_agree(self):
        self.assertEqual(set(md_adapter.public_contracts()),
                         set(md_adapter.REGISTRATION["operations"]) - {"describe"})

    def test_only_simulate_occupies_gpu(self):
        source = (HERE / "upstream/execution.py").read_text(encoding="utf-8")
        patched = install.extend_execution(source)
        self.assertIn('(\"spiral-md\", \"simulate\")', patched)
        self.assertNotIn('(\"spiral-md\", \"analyze\")', patched)

    def test_hooks_parse_and_are_idempotent(self):
        source = (HERE / "upstream/execution.py").read_text(encoding="utf-8")
        patched = install.extend_execution(source)
        self.assertEqual(install.extend_execution(patched), patched)
        self.assertEqual(patched.count("from .md_adapter import"), 2)

    def test_incompatible_gateway_is_refused(self):
        with self.assertRaisesRegex(ValueError, "incompatible"):
            install.extend_execution("GPU_OPERATIONS = set()\n")

    def test_no_executable_or_environment_in_public_inputs(self):
        for contract in md_adapter.public_contracts().values():
            allowed = contract["required"] + contract["optional"]
            self.assertFalse(set(allowed) & {"command", "argv", "environment", "gmx", "checkpoint"})

    def test_md_gpu_placement_is_exclusive_without_mutating_inputs(self):
        parameters = {"duration_ns": 0.1}
        placed = md_adapter.placement_parameters("spiral-md", parameters)
        self.assertEqual(placed["performance_mode"], "latency")
        self.assertNotIn("performance_mode", parameters)

    def test_generation_placement_is_unchanged(self):
        parameters = {"sample_count": 16}
        self.assertIs(md_adapter.placement_parameters("spiral-flowr-generate", parameters), parameters)

    def test_placement_hooks_are_idempotent(self):
        for name in ("runtime.py", "scheduler.py", "gpu.py"):
            source = (HERE / "upstream" / name).read_text(encoding="utf-8")
            patched = install.extend_placement(source, name)
            self.assertEqual(install.extend_placement(patched, name), patched)

    def test_gpu_broker_honors_exclusive_md_placement(self):
        execution = types.ModuleType("md_broker_test.execution")
        execution.GPU_OPERATIONS = {("spiral-md", "simulate"), ("spiral-flowr-generate", "generate")}
        broker = types.ModuleType("md_broker_test.gpu")
        broker.__package__ = "md_broker_test"
        source = install.extend_placement((HERE / "upstream/gpu.py").read_text(), "gpu.py")
        with patch.dict(sys.modules, {"md_broker_test.execution": execution}):
            exec(compile(source, "md-broker-test", "exec"), broker.__dict__)
        with patch.dict("os.environ", {"FMMG_GPU_DEVICES": "0,1"}), \
             patch.object(broker, "_active_load", return_value=({"0": 1, "1": 0}, {"0": False, "1": False})), \
             patch.object(broker, "device_memory_mib", return_value={"0": (24000, 24000), "1": (24000, 24000)}):
            device, status = broker.place(md_adapter.placement_parameters("spiral-md", {}), None)
        self.assertEqual((device, status), ("1", "placed"))

    def test_active_md_reservation_blocks_new_generation(self):
        execution = types.ModuleType("md_broker_test.execution")
        execution.GPU_OPERATIONS = {("spiral-md", "simulate")}
        broker = types.ModuleType("md_broker_test.gpu")
        broker.__package__ = "md_broker_test"
        source = install.extend_placement((HERE / "upstream/gpu.py").read_text(), "gpu.py")
        with patch.dict(sys.modules, {"md_broker_test.execution": execution}):
            exec(compile(source, "md-broker-test", "exec"), broker.__dict__)
        from unittest.mock import MagicMock
        directory = MagicMock()
        (directory / "STATUS.json").read_text.return_value = '{"status":"RUNNING"}'
        state = MagicMock()
        state._recent_job_dirs.return_value = [directory]
        state.get_request.return_value = {"skill": "spiral-md", "operation": "simulate",
                                          "parameters": {}, "placement": {"gpu_devices": "0"}}
        with patch.dict("os.environ", {"FMMG_GPU_DEVICES": "0"}):
            counts, exclusive = broker._active_load(state)
        self.assertEqual(counts["0"], 1)
        self.assertTrue(exclusive["0"])


class TprTests(unittest.TestCase):
    def setUp(self):
        self.settings = worker.parse_tpr_dump(TPR_DUMP)

    def reject(self, key, value, message):
        self.settings[key] = value
        with self.assertRaisesRegex(ValueError, message):
            worker.validate_tpr(self.settings, PROFILE, 0.1)

    def test_valid_native_duration(self):
        self.assertEqual(worker.validate_tpr(self.settings, PROFILE, 0.1), 50000)

    def test_shorter_native_duration(self):
        self.assertEqual(worker.validate_tpr(self.settings, PROFILE, 0.01), 5000)

    def test_preflight_has_no_compute_steps(self):
        self.assertIsNone(worker.validate_tpr(self.settings, PROFILE, None))

    def test_nonintegral_duration(self):
        with self.assertRaisesRegex(ValueError, "integer number"):
            worker.validate_tpr(self.settings, PROFILE, 0.0000025)

    def test_public_release_does_not_promise_ten_ns(self):
        with self.assertRaisesRegex(ValueError, "limit.*0.1 ns"):
            worker.validate_tpr(self.settings, PROFILE, 10)

    def test_npt_is_not_silently_changed(self):
        self.reject("pcoupl", "c-rescale", "pcoupl")

    def test_unsupported_order_is_not_rewritten(self):
        self.reject("pme-order", 4, "PME order")

    def test_hmr_timestep_is_not_silently_used(self):
        self.reject("dt", 0.004, "dt")

    def test_initial_step_requires_supported_restart_path(self):
        self.reject("init-step", 50000, "step zero")

    def test_fep_is_refused(self):
        self.reject("free-energy", "yes", "free-energy")

    def test_ljpme_is_refused(self):
        self.reject("vdw-type", "pme", "vdw-type")

    def test_nonorthorhombic_box_is_refused(self):
        box = copy.deepcopy(self.settings["box_nm"])
        box[0][1] = 0.1
        self.reject("box_nm", box, "orthorhombic")

    def test_no_trajectory_sampling_is_refused(self):
        self.reject("nstxout-compressed", 100000, "compressed coordinates")

    def test_no_energy_sampling_is_refused(self):
        self.reject("nstenergy", 0, "energy samples")

    def test_nan_box_is_refused(self):
        box = copy.deepcopy(self.settings["box_nm"])
        box[0][0] = float("nan")
        self.reject("box_nm", box, "invalid periodic box")

    def test_general_grid_must_be_explicit(self):
        with self.assertRaisesRegex(ValueError, "general-grid"):
            worker.validate_tpr(self.settings, {**PROFILE, "environment": {}}, 0.1)

    def test_oversized_grid_is_refused(self):
        self.reject("fourier-nx", 300, "grid")

    def test_missing_tpr_fields_are_not_guessed(self):
        with self.assertRaisesRegex(ValueError, "missing dt"):
            worker.parse_tpr_dump(TPR_DUMP.replace("dt = 0.002", ""))


class ReceiptTests(unittest.TestCase):
    def test_native_completion(self):
        stdout = "SPIRAL native: device coordinates\nSPIRAL native destroy: calls=50001 limit=50001 status=0"
        log = "Performance: 200.123 0.1\nFinished mdrun"
        result = worker.summarize_completion(stdout, log, "SPIRAL native: device coordinates", 50000)
        self.assertEqual(result["ns_per_day"], 200.123)

    def test_stock_fallback_cannot_pass(self):
        with self.assertRaisesRegex(ValueError, "native path"):
            worker.summarize_completion("", "Finished mdrun", "SPIRAL native:", 50000)

    def test_lincs_warnings_do_not_pass(self):
        with self.assertRaisesRegex(ValueError, "constraint"):
            worker.summarize_completion("SPIRAL native: LINCS WARNING", "Finished mdrun", "SPIRAL native:", 50000)

    def test_incomplete_calls_do_not_pass(self):
        with self.assertRaisesRegex(ValueError, "call-count"):
            worker.summarize_completion("SPIRAL native: destroy: calls=1 status=0", "Finished mdrun", "SPIRAL native:", 50000)

    def test_valid_infinite_reaction_field_parameter_is_not_a_measured_error(self):
        stdout = "SPIRAL native: device coordinates\nSPIRAL native destroy: calls=101 status=0"
        log = "epsilon-rf = inf\nFinished mdrun"
        worker.summarize_completion(stdout, log, "SPIRAL native: device coordinates", 100)

    def test_measured_nonfinite_values_are_refused(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            worker.summarize_completion("SPIRAL native: Total Energy = nan", "Finished mdrun", "SPIRAL native:", 100)

    def test_energy_qc_finite_samples(self):
        text = '@ s0 legend "Potential"\n@ s1 legend "Total Energy"\n@ s2 legend "Temperature"\n0 -10 10 300\n1 -11 10 299\n'
        self.assertTrue(worker.energy_quality(text)["finite"])

    def test_energy_qc_nonfinite_samples(self):
        text = '@ s0 legend "Potential"\n@ s1 legend "Total Energy"\n@ s2 legend "Temperature"\n0 -10 10 300\n1 -11 nan 299\n'
        with self.assertRaisesRegex(ValueError, "non-finite"):
            worker.energy_quality(text)

    def test_trajectory_coverage(self):
        text = 'Reading frame 0 time 0.000\n# Atoms 33420\nLast frame 500 time 100.000\n'
        self.assertEqual(worker.trajectory_quality(text, worker.parse_tpr_dump(TPR_DUMP), 50000)["frames"], 501)

    def test_partial_atom_trajectory_is_refused(self):
        text = 'Reading frame 0 time 0.000\n# Atoms 420\nLast frame 500 time 100.000\n'
        with self.assertRaisesRegex(ValueError, "full prepared system"):
            worker.trajectory_quality(text, worker.parse_tpr_dump(TPR_DUMP), 50000)

    def test_truncated_trajectory_is_refused(self):
        text = 'Reading frame 0 time 0.000\n# Atoms 33420\nLast frame 100 time 20.000\n'
        with self.assertRaisesRegex(ValueError, "requested simulation duration"):
            worker.trajectory_quality(text, worker.parse_tpr_dump(TPR_DUMP), 50000)

    def test_analysis_normalization_requires_original_engine_components(self):
        request = {"profiles_path": "unused", "simulation": {"inspection": {
            "engine_profile": "example", "engine_components": [{"sha256": "old"}]}}}
        with patch.object(worker, "load_profile", return_value=({}, [{"sha256": "new"}], "version")):
            with self.assertRaisesRegex(ValueError, "differ from the simulation"):
                worker.normalize_trajectory(request)

    def test_foreign_trajectory_cannot_pass_hash_check(self):
        request = {"operation": "analyze", "simulation": {"output_sha256": {"tpr": "old"}},
                   "tpr_path": str(WORKER_PATH)}
        with self.assertRaisesRegex(ValueError, "tpr hash mismatch"):
            worker.validate_request(request)

    def test_profile_example_is_disabled(self):
        config = json.loads((HERE / "profiles.example.json").read_text())
        self.assertFalse(next(iter(config["profiles"].values()))["enabled"])

    def test_ambient_research_flags_are_removed(self):
        profile = {"cpu_threads": 1, "environment": {"SPIRAL_GPU_NATIVE": "1"}}
        with patch.dict("os.environ", {"SPIRAL_UNVALIDATED_CORRECTION": "1", "GMX_PME_NUM_THREADS": "32"}):
            env = worker.engine_environment(profile, Path("/job/md"), "1")
        self.assertNotIn("SPIRAL_UNVALIDATED_CORRECTION", env)
        self.assertNotIn("GMX_PME_NUM_THREADS", env)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1")


if __name__ == "__main__":
    unittest.main()
