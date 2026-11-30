"""The gates' Core ML models keep every prediction input alive, and a
classifier is gated on the path its manifest serves (no Core ML needed:
stand-ins replace the model and the compute plan)."""

import unittest
import weakref

import numpy as np

from sidekick_convert import gates, manifest
from sidekick_convert.core import GateFailure


class PredictionInputs(unittest.TestCase):
    def test_inputs_outlive_the_call(self):
        class StandIn:
            def predict(self, feed):
                return {"y": feed["x"] * 2}

        m = gates._Model(StandIn())
        x = np.ones((1, 8), dtype=np.float32)
        alive = weakref.ref(x)
        out = m.predict({"x": x})["y"]
        del x
        self.assertIsNotNone(alive(), "the input array was freed after predict() returned")
        np.testing.assert_array_equal(out, np.full((1, 8), 2.0, dtype=np.float32))



class ServedPath(unittest.TestCase):
    def test_manifest_compute_units(self):
        self.assertEqual(manifest.served_path({}), "CPU_AND_NE")
        for value, units in [("cpu_and_ne", "CPU_AND_NE"), ("cpu_and_gpu", "CPU_AND_GPU"),
                             ("cpu_only", "CPU_ONLY"), ("all", "ALL")]:
            self.assertEqual(manifest.served_path({"compute_units": value}), units)
        with self.assertRaises(SystemExit):
            manifest.served_path({"compute_units": "gpu"})

    def test_the_served_path_is_gated(self):
        gpu = gates.ClassifierGates.paths("CPU_AND_GPU")
        self.assertEqual(gpu, {"gated_paths": ("CPU_AND_GPU",), "report_paths": ("CPU_AND_NE", "CPU_ONLY"),
                               "plan_required": False, "served": "CPU_AND_GPU"})
        ane = gates.ClassifierGates.paths("CPU_AND_NE")
        self.assertEqual(ane, {"gated_paths": ("CPU_AND_NE",), "report_paths": ("CPU_ONLY",),
                               "plan_required": True, "served": "CPU_AND_NE"})

    def test_the_plan_gates_only_an_ane_served_model(self):
        summary = {"ane": 1, "assigned": 10, "share": 0.1, "off": {"linear": 9}}

        def failing_gate(compiled, min_ane):
            raise GateFailure("compute plan: 1/10 ops on the ANE")

        read_for = []

        def report(compiled, units="CPU_AND_NE"):
            read_for.append(units)
            return summary

        saved = gates._plan.gate, gates._plan.report
        gates._plan.gate, gates._plan.report = failing_gate, report
        try:
            off_ane = gates.ClassifierGates(**{**gates.ClassifierGates.paths("CPU_AND_GPU"),
                                               "gated_paths": (), "report_paths": ()})
            self.assertIs(off_ane.coreml("model.mlmodelc", 128, [], None, False)["plan"], summary)
            self.assertEqual(read_for, ["CPU_AND_GPU"])  # the plan of the units it is served with
            on_ane = gates.ClassifierGates(**{**gates.ClassifierGates.paths("CPU_AND_NE"),
                                              "gated_paths": (), "report_paths": ()})
            with self.assertRaises(GateFailure):
                on_ane.coreml("model.mlmodelc", 128, [], None, False)
        finally:
            gates._plan.gate, gates._plan.report = saved


class UnservedAne(unittest.TestCase):
    """D56: a model served off the Neural Engine has nothing loaded or
    compiled for the ANE during conversion, and its ANE path is recorded as
    not graded; --grade-unserved-ane restores the ANE path. Stand-ins
    replace Core ML, and record which compute units were asked for."""

    def job(self, served, override=False, gates_=None):
        from types import SimpleNamespace
        from sidekick_convert.core import sequence_port
        g = gates_ or gates.ClassifierGates(**gates.ClassifierGates.paths(served))
        return SimpleNamespace(name="m", gates=g, grade_unserved_ane=override, ports=[sequence_port("input_ids")],
                               output="logits")

    def test_only_a_model_served_off_the_ane_skips_it(self):
        from sidekick_convert import core
        for served in ("CPU_AND_GPU", "CPU_ONLY"):
            why = core.ane_not_graded(self.job(served))
            self.assertIn("not served on the Neural Engine", why)
            self.assertIn("D56", why)
            self.assertIsNone(core.ane_not_graded(self.job(served, override=True)), "the override grades it")
        for served in ("CPU_AND_NE", "ALL"):
            self.assertIsNone(core.ane_not_graded(self.job(served)))
        # Unknown: no job, gates that don't name their units (EmbeddingGates),
        # or ClassifierGates without a served path: graded as today.
        self.assertIsNone(core.ane_not_graded(None))
        self.assertIsNone(core.ane_not_graded(self.job(None, gates_=gates.EmbeddingGates())))
        self.assertIsNone(core.ane_not_graded(self.job(None, gates_=gates.ClassifierGates())))

    def run_gates(self, served, override=False):
        from sidekick_convert.core import Case
        ref = np.array([2.0, -1.0, 0.5])
        loaded = []

        class StandIn:
            def predict(self, feed):
                return {"logits": ref[None, :].copy()}

        def model(compiled, path):
            loaded.append(path)
            return StandIn()

        job = self.job(served, override)
        saved = gates._model, gates._plan.report, gates._plan.gate
        gates._model = model
        def summary(units):
            return {"units": units, "ane": 0, "gpu": 1, "cpu": 0, "assigned": 1, "share": 0.0, "off": {}}

        gates._plan.report = lambda compiled, units="CPU_AND_NE": summary(units)
        gates._plan.gate = lambda compiled, min_ane=0.8: summary("CPU_AND_NE")
        try:
            out = job.gates.coreml("model.mlmodelc", 8, [Case(ids=[5, 6, 7], ref=ref)], job, False)
        finally:
            gates._model, gates._plan.report, gates._plan.gate = saved
        return out, loaded, job.gates.describe_coreml(out)

    def test_a_gpu_served_classifier_loads_nothing_on_the_ane(self):
        out, loaded, lines = self.run_gates("CPU_AND_GPU")
        self.assertEqual(loaded, ["CPU_AND_GPU", "CPU_ONLY"])
        self.assertEqual(out["plan"]["units"], "CPU_AND_GPU")   # read for the served units only
        self.assertEqual(list(out["CPU_AND_NE"]), ["not_graded"])
        self.assertIn("[CPU_AND_NE] not graded: not served on the Neural Engine", "\n".join(lines))
        self.assertEqual(out["CPU_AND_GPU"]["flips"], 0)

    def test_the_override_and_an_ane_served_model_load_the_ane(self):
        _, loaded, _ = self.run_gates("CPU_AND_GPU", override=True)
        self.assertEqual(loaded, ["CPU_AND_GPU", "CPU_AND_NE", "CPU_ONLY"])
        out, loaded, _ = self.run_gates("CPU_AND_NE")
        self.assertEqual(loaded, ["CPU_AND_NE", "CPU_ONLY"])
        self.assertIn("n", out["CPU_AND_NE"])

    def test_no_alternative_ane_plan_is_read(self):
        from sidekick_convert import core, plan
        read = []
        saved = plan.report
        plan.report = lambda compiled, units="CPU_AND_NE": read.append(units) or {"units": units}
        try:
            self.assertEqual(core.alternative_plans(self.job("CPU_AND_GPU"), "model.mlmodelc"), {})
            self.assertEqual(read, [])
            self.assertEqual(list(core.alternative_plans(self.job("CPU_AND_GPU", override=True), "m")),
                             ["CPU_AND_NE"])
            self.assertEqual(list(core.alternative_plans(self.job("CPU_ONLY"), "m")), ["CPU_AND_GPU"])
            self.assertEqual(list(core.alternative_plans(self.job("CPU_AND_NE"), "m")), ["CPU_AND_GPU"])
        finally:
            plan.report = saved

    def test_shared_weights_are_compared_off_the_ane(self):
        from sidekick_convert import core, shared_weights
        self.assertEqual(shared_weights.compared_units(), ("CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE"))
        self.assertEqual(shared_weights.compared_units(False), ("CPU_ONLY", "CPU_AND_GPU"))
        asked = []

        def share(job, programs, cases, work, compile_mlmodelc, ane_limited, log=print, units=None):
            asked.append(units)
            return {"chunks": {}}

        saved = shared_weights.share
        shared_weights.share = share
        try:
            for served, override in (("CPU_AND_GPU", False), ("CPU_AND_GPU", True), ("CPU_AND_NE", False)):
                job = self.job(served, override)
                job.negative_control = False
                core._share_weights(job, {}, {}, "work", {})
        finally:
            shared_weights.share = saved
        self.assertEqual(asked, [("CPU_ONLY", "CPU_AND_GPU"), shared_weights.UNITS, shared_weights.UNITS])

    def test_an_embedder_served_off_the_ane_is_gated_on_its_own_path(self):
        from types import SimpleNamespace
        from sidekick_convert.core import Case
        ane = gates.EmbeddingGates()
        self.assertEqual((ane.units(), ane.plan_required), ("CPU_AND_NE", True))   # unknown: the ANE, as before
        self.assertEqual(ane._paths(), ane.parity)
        gpu = gates.EmbeddingGates(served="CPU_AND_GPU")
        self.assertFalse(gpu.plan_required)
        self.assertEqual(gpu._paths(), {"CPU_AND_NE": 0.999, "CPU_ONLY": 0.999, "CPU_AND_GPU": 0.999})
        ref = np.array([0.6, 0.8])
        loaded, plans = [], []

        class StandIn:
            def predict(self, feed):
                return {"e": ref[None, :].copy()}

        def model(compiled, path):
            loaded.append(path)
            return StandIn()

        def report(compiled, units="CPU_AND_NE"):
            plans.append(units)
            return {"units": units, "ane": 0, "gpu": 1, "cpu": 0, "assigned": 1, "share": 0.0, "off": {}}

        job = SimpleNamespace(name="m", gates=gpu, grade_unserved_ane=False, ports=self.job("CPU_AND_GPU").ports,
                              output="e")
        saved = gates._model, gates._plan.report, gates._plan.gate
        gates._model, gates._plan.report = model, report
        gates._plan.gate = None    # the ANE verdict must not run
        try:
            out = gpu.coreml("model.mlmodelc", 8, [Case(ids=[5, 6, 7], ref=ref)], job, False)
        finally:
            gates._model, gates._plan.report, gates._plan.gate = saved
        self.assertEqual((loaded, plans), (["CPU_ONLY", "CPU_AND_GPU"], ["CPU_AND_GPU"]))
        self.assertEqual(list(out["CPU_AND_NE"]), ["not_graded"])
        self.assertIn("[CPU_AND_NE] not graded", "\n".join(gpu.describe_coreml(out)))

    def test_the_recipes_read_the_manifests_served_path(self):
        from sidekick_convert import recipes
        gpu, ane = {"compute_units": "cpu_and_gpu"}, {}
        c = gates.ClassifierGates(dp_gate=0.03)
        self.assertIs(recipes.served_gates(c, ane), c)        # served on the ANE: exactly as given
        g = recipes.served_gates(c, gpu)
        self.assertEqual((g.gated_paths, g.report_paths, g.plan_required, g.served, g.dp_gate),
                         (("CPU_AND_GPU",), ("CPU_AND_NE", "CPU_ONLY"), False, "CPU_AND_GPU", 0.03))
        named = gates.ClassifierGates(**gates.ClassifierGates.paths("CPU_ONLY"))
        self.assertIs(recipes.served_gates(named, gpu), named)  # a converter that names its path keeps it
        e = gates.EmbeddingGates()
        self.assertIs(recipes.served_gates(e, ane), e)
        self.assertEqual(recipes.served_gates(e, gpu).served, "CPU_AND_GPU")
        with self.assertRaises(SystemExit):
            recipes.served_gates(c, {"compute_units": "gpu"})

    def test_every_converter_reads_its_served_path_and_takes_the_flag(self):
        # A converter building its own ClassifierGates gates the manifest's
        # path (ClassifierGates.paths); every Core ML job takes the shared
        # flags, --grade-unserved-ane among them (D56).
        import re
        from pathlib import Path
        tools = Path(gates.__file__).resolve().parents[1]
        for f in sorted(tools.glob("convert_*.py")):
            text = f.read_text()
            self.assertNotIn('gated_paths=("CPU_AND_NE"', text, f.name)
            if "ClassifierGates(" in re.sub(r"from sidekick_convert\.gates import ClassifierGates", "", text):
                self.assertIn("ClassifierGates.paths(manifest.served_path(", text, f.name)
            if "core.Job(" in text or "recipes.embedder(" in text or "recipes.classifier(" in text:
                self.assertIn("**cli.job_options(args)", text, f.name)

    def test_measure_classifier_follows_the_served_path(self):
        try:
            import measure_classifier
        except ImportError as e:
            self.skipTest(f"measure_classifier needs coremltools and safetensors: {e}")
        self.assertEqual(measure_classifier.default_paths({}), "ane,cpu,gpu")
        self.assertEqual(measure_classifier.default_paths({"compute_units": "all"}), "ane,cpu,gpu")
        self.assertEqual(measure_classifier.default_paths({"compute_units": "cpu_and_gpu"}), "cpu,gpu")
        with self.assertRaises(SystemExit):
            measure_classifier.default_paths({"compute_units": "gpu"})

    def test_the_flag_reaches_the_job(self):
        from sidekick_convert import cli
        args = cli.parse("t", argv=["src", "dst"])
        self.assertFalse(cli.job_options(args)["grade_unserved_ane"])
        args = cli.parse("t", argv=["src", "dst", "--grade-unserved-ane"])
        self.assertTrue(cli.job_options(args)["grade_unserved_ane"])


class AneWeightCap(unittest.TestCase):
    """A model served on the ANE whose weights pass the Neural Engine's
    per-program limit is refused, unless the job ignores the limit; then the
    bypass is recorded (a sparse file stands in for the weights)."""

    def compiled(self, size):
        import tempfile
        from pathlib import Path
        d = Path(tempfile.mkdtemp()) / "model.mlmodelc"
        (d / "weights").mkdir(parents=True)
        with open(d / "weights" / "weight.bin", "wb") as f:
            f.truncate(size)
        return d

    def job(self, ignore=False, ane=True, chunk_ports=None):
        from types import SimpleNamespace
        return SimpleNamespace(name="big-model", gates=SimpleNamespace(plan_required=ane),
                               ignore_ane_weight_cap=ignore, backbone=SimpleNamespace(chunk_ports=chunk_ports))

    def test_over_the_limit_fails_and_names_the_options(self):
        from sidekick_convert import core, plan
        over = self.compiled(plan.MAX_ANE_PROGRAM_WEIGHT_BYTES + 2**20)
        with self.assertRaises(GateFailure) as caught:
            core.check_ane_weights(self.job(), 512, over)
        message = str(caught.exception)
        self.assertTrue(message.startswith("big-model's 512 bucket has 1.001 GiB of weights, over the Neural "
                                           "Engine's 1 GiB per-program limit (MAX_ANE_PROGRAM_WEIGHT_BYTES)"))
        for option in ("cpu_and_gpu", "--int8-embedding", "--ignore-ane-weight-cap"):
            self.assertIn(option, message)
        # chunking is offered only for a backbone that implements it
        self.assertNotIn("--chunks", message)
        with self.assertRaises(GateFailure) as caught:
            core.check_ane_weights(self.job(chunk_ports=("input_ids",)), 512, over)
        self.assertIn("--chunks auto", str(caught.exception))

    def test_the_bypass_warns_and_is_recorded(self):
        import tempfile
        import tomllib
        from pathlib import Path
        from sidekick_convert import core, plan
        over = self.compiled(plan.MAX_ANE_PROGRAM_WEIGHT_BYTES + 2**20)
        note = core.check_ane_weights(self.job(ignore=True), 512, over)
        self.assertIn("bucket 512 has 1.001 GiB", note)
        manifest = Path(tempfile.mkdtemp()) / "classifier.toml"
        manifest.write_text('id = "big-model"\n')
        core.note_bypass(manifest, [note])
        text = manifest.read_text()
        self.assertIn("# Converted with --ignore-ane-weight-cap:", text)
        self.assertEqual(tomllib.loads(text), {"id": "big-model"})

    def test_within_the_limit_or_off_the_ane_passes(self):
        from sidekick_convert import core, plan
        self.assertIsNone(core.check_ane_weights(self.job(), 128, self.compiled(int(0.964 * 2**30))))
        over = self.compiled(plan.MAX_ANE_PROGRAM_WEIGHT_BYTES + 1)
        self.assertIsNone(core.check_ane_weights(self.job(ane=False), 128, over))


class PlacementRecord(unittest.TestCase):
    """The [placement] table an installed manifest gets: sidekick_coreml's
    PlanSummary counts per bucket, for the units the model is served with."""

    def summary(self, units, ane, gpu, cpu, unassigned, off):
        return {"units": units, "ane": ane, "gpu": gpu, "cpu": cpu, "unassigned": unassigned,
                "total": ane + gpu + cpu + unassigned, "off": off}

    def test_counts_match_the_runtime_summary(self):
        from sidekick_convert import plan
        ops = [plan.Op("const", "none", ["w"]), plan.Op("linear", "NeuralEngine", ["a"]),
               plan.Op("gather", "CPU", ["b"]), plan.Op("matmul", "GPU", ["c"]), plan.Op("const", "none", ["d"])]
        s = plan.summarize(ops)
        self.assertEqual((s["ane"], s["gpu"], s["cpu"], s["unassigned"], s["total"]), (1, 1, 1, 2, 5))
        self.assertEqual(s["off"], {"gather": 1, "matmul": 1})

    def test_the_table_parses_as_the_runtime_reads_it(self):
        import tomllib
        from sidekick_convert import plan
        plans = {512: self.summary("CPU_AND_GPU", 0, 300, 14, 400, {"matmul": 290, "gather": 1}),
                 128: self.summary("CPU_AND_GPU", 0, 290, 12, 380, {"matmul": 280})}
        text = 'id = "m"\n' + plan.placement_toml(plans, "Apple M1 Max", "25A354", "2026-10-01")
        p = tomllib.loads(text)["placement"]
        self.assertEqual({k: p[k] for k in ("compute_units", "chip", "macos_build", "date")},
                         {"compute_units": "cpu_and_gpu", "chip": "Apple M1 Max", "macos_build": "25A354",
                          "date": "2026-10-01"})
        self.assertEqual(list(p["buckets"]), ["128", "512"])
        self.assertEqual(p["buckets"]["512"], {"ane": 0, "gpu": 300, "cpu": 14, "unassigned": 400, "total": 714,
                                               "off_ane_ops": {"gather": 1, "matmul": 290}})

    def test_one_set_of_units_per_table(self):
        from sidekick_convert import plan
        plans = {128: self.summary("CPU_AND_NE", 1, 0, 0, 0, {}), 256: self.summary("CPU_AND_GPU", 0, 1, 0, 0, {})}
        with self.assertRaises(ValueError):
            plan.placement_toml(plans, "chip", "build", "2026-10-01")


if __name__ == "__main__":
    unittest.main()
