"""The publishing tools: the checksum ledger (tools/ledger.py), the licence
audit's validator (tools/licences.py) and the model-card generator
(tools/model_card.py). Standard library only; no model is read.

    python3 -m unittest discover -s tools/tests -t tools -v
"""

import copy
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

import ledger  # noqa: E402
import licences  # noqa: E402
import model_card  # noqa: E402
import mteb_transfer  # noqa: E402

SOURCE = "BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MANIFEST = """id = "bge-small-en-v1.5"
backend = "coreml"
artifact = "model_{seq}.mlmodelc"
tokenizer = "tokenizer.json"
dims = 384
buckets = [128, 256]
max_seq_len = 256
"""


def make_build(root, shared=True):
    """A model directory shaped like a two-bucket Core ML install, its
    weights one file hard-linked into both buckets (D49) when `shared`."""
    root = Path(root)
    root.mkdir(parents=True)
    (root / "manifest.toml").write_text(MANIFEST)
    (root / "tokenizer.json").write_text("{}")
    first = None
    for seq in (128, 256):
        prog = root / f"model_{seq}.mlmodelc"
        (prog / "weights").mkdir(parents=True)
        (prog / "model.mil").write_text(f"program {seq}")
        (prog / "coremldata.bin").write_bytes(bytes([seq % 256]) * 8)
        meta = [{"storagePrecision": "Float16", "userDefinedMetadata": {
            "com.github.apple.coremltools.version": "9.0", "com.github.apple.coremltools.conversion_date": "2026-10-01",
            "com.github.apple.coremltools.source": "torch==2.7.0"}}]
        (prog / "metadata.json").write_text(json.dumps(meta))
        weight = prog / "weights" / "weight.bin"
        if shared and first is not None:
            os.link(first, weight)
        else:
            weight.write_bytes(b"weights" * 100 + (b"" if shared else bytes([seq % 256])))
            first = weight
    return root


CHAT_MANIFEST = """id = "minicpm5-2b"
task = "text-generation"
source = { repo = "openbmb/MiniCPM5-2B", revision = "f97400052a43d642bbc6e9975e2397e3ae6a6b52" }
interface = "kv-state-1"
tokenizer = "tokenizer.json"

[decoder]
artifact = "decoder.{chunk}.mlmodelc"
chunks = 2
context_length = 2033

[build]
weights = "palette8"
"""


def make_chat_build(root):
    """A model directory shaped like a two-chunk chat build (D53)."""
    root = Path(root)
    root.mkdir(parents=True)
    (root / "chat.toml").write_text(CHAT_MANIFEST)
    (root / "tokenizer.json").write_text("{}")
    (root / "chat_template.jinja").write_text("{{ messages }}")
    (root / "embedding.safetensors").write_bytes(b"embedding")
    (root / "rope.safetensors").write_bytes(b"rope")
    for i in range(2):
        prog = root / f"decoder.{i}.mlmodelc"
        (prog / "weights").mkdir(parents=True)
        (prog / "model.mil").write_text(f"chunk {i}")
        (prog / "weights" / "weight.bin").write_bytes(bytes([i]) * 64)
    return root


def run(*argv):
    out = io.StringIO()
    old = sys.argv
    sys.argv = ["ledger.py", *argv]
    try:
        with redirect_stdout(out):
            ledger.main()
    finally:
        sys.argv = old
    return out.getvalue()


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.ledger = self.dir / "ledger.json"
        self.build = make_build(self.dir / "build")

    def tearDown(self):
        self.tmp.cleanup()

    def add(self, *extra):
        return run("--ledger", str(self.ledger), "add", str(self.build), "--recorded", "2026-10-23", *extra)

    def entry(self):
        return json.loads(self.ledger.read_text())["builds"][0]

    def test_add_records_a_shared_file_once(self):
        self.add()
        b = self.entry()
        self.assertEqual(b["layout"], "shared")
        self.assertEqual(b["buckets"], [128, 256])
        self.assertEqual(b["source"], SOURCE)
        self.assertEqual(b["produced"]["coremltools"], "9.0")
        self.assertEqual(b["quantization"], "fp16")
        weights = [e for e in b["files"] if e["paths"][0].endswith("weight.bin")]
        self.assertEqual(len(weights), 1)
        self.assertEqual(weights[0]["paths"], ["model_128.mlmodelc/weights/weight.bin",
                                               "model_256.mlmodelc/weights/weight.bin"])
        self.assertTrue(b["id"].startswith("bge-small-en-v1.5/coreml/fp16/"))
        self.assertEqual(ledger.problems(json.loads(self.ledger.read_text()), ledger.load_models()), [])

    def test_separate_layout(self):
        make_build(self.dir / "sep", shared=False)
        run("--ledger", str(self.ledger), "add", str(self.dir / "sep"))
        b = self.entry()
        self.assertEqual(b["layout"], "separate")
        self.assertEqual(sum(1 for e in b["files"] if e["paths"][0].endswith("weight.bin")), 2)

    def test_fingerprint_matches_mteb_transfer(self):
        self.add()
        self.assertEqual(self.entry()["fingerprint"], mteb_transfer.fingerprint(self.build))

    def test_add_is_idempotent(self):
        self.add()
        self.add()
        self.assertEqual(len(json.loads(self.ledger.read_text())["builds"]), 1)

    def test_verify(self):
        self.add()
        self.assertIn("matches", run("--ledger", str(self.ledger), "verify", str(self.build)))
        (self.build / "model_128.mlmodelc" / "model.mil").write_text("changed")
        with self.assertRaises(SystemExit) as e:
            run("--ledger", str(self.ledger), "verify", str(self.build))
        self.assertIn("compiled program: sha256 differs: model_128.mlmodelc/model.mil", str(e.exception))

    def test_a_fetched_install_verifies_without_its_fetch_record(self):
        self.add()
        (self.build / "fetch.toml").write_text('repository = "sidekickd/example"\n')
        self.assertIn("matches", run("--ledger", str(self.ledger), "verify", str(self.build)))
        self.add()  # adding the install records nothing new
        self.assertEqual(len(json.loads(self.ledger.read_text())["builds"]), 1)
        self.assertNotIn("fetch.toml", [p for e in self.entry()["files"] for p in e["paths"]])

    def test_adding_a_fetched_install_first_records_the_clean_build(self):
        clean = make_build(self.dir / "clean")
        (self.build / "fetch.toml").write_text('repository = "sidekickd/example"\n')
        self.add()
        run("--ledger", str(self.ledger), "add", str(clean), "--recorded", "2026-10-23")
        self.assertEqual(len(json.loads(self.ledger.read_text())["builds"]), 1)

    def test_a_fetch_record_inside_a_build_is_part_of_it(self):
        self.add()
        (self.build / "model_128.mlmodelc" / "fetch.toml").write_text("part of the build\n")
        with self.assertRaises(SystemExit) as e:
            run("--ledger", str(self.ledger), "verify", str(self.build))
        self.assertIn("model_128.mlmodelc/fetch.toml", str(e.exception))

    def test_verify_names_a_split_shared_file(self):
        self.add()
        w = self.build / "model_256.mlmodelc" / "weights" / "weight.bin"
        w.unlink()
        w.write_bytes(b"other")
        with self.assertRaises(SystemExit) as e:
            run("--ledger", str(self.ledger), "verify", str(self.build))
        self.assertIn("weights: a shared file split", str(e.exception))

    def test_verify_partial(self):
        self.add()
        bid = self.entry()["id"]
        for p in sorted((self.build / "model_256.mlmodelc").rglob("*"), reverse=True):
            p.rmdir() if p.is_dir() else p.unlink()
        (self.build / "model_256.mlmodelc").rmdir()
        with self.assertRaises(SystemExit):
            run("--ledger", str(self.ledger), "verify", str(self.build), "--id", bid)
        self.assertIn("matches", run("--ledger", str(self.ledger), "verify", str(self.build), "--id", bid,
                                     "--partial"))

    def test_sums_give_the_same_build(self):
        self.add()
        hashed = self.entry()
        sums = self.dir / "SHA256SUMS"
        out = subprocess.run(["shasum", "-a", "256"] + [str(p.relative_to(self.dir)) for p in sorted(self.build.rglob("*"))
                                                        if p.is_file()],
                             cwd=self.dir, capture_output=True, text=True, check=True).stdout
        sums.write_text(out.replace("  build/", "  ./build/"))
        other = self.dir / "other.json"
        run("--ledger", str(other), "add", "--sums", str(sums), "--sums-prefix", "build/",
            "--model", "bge-small-en-v1.5", "--variant", "fp16")
        b = json.loads(other.read_text())["builds"][0]
        self.assertEqual(b["id"], hashed["id"])
        self.assertEqual(b["evidence"], "sha256sums")
        self.assertTrue(all(e["size"] is None for e in b["files"]))
        self.assertEqual(ledger.problems(json.loads(other.read_text()), ledger.load_models()), [])

    def test_sums_leave_out_a_top_level_fetch_record(self):
        self.add()
        hashed = self.entry()
        (self.build / "fetch.toml").write_text('repository = "sidekickd/example"\n')
        sums = self.dir / "SHA256SUMS"
        out = subprocess.run(["shasum", "-a", "256"] + [str(p.relative_to(self.dir)) for p in sorted(self.build.rglob("*"))
                                                        if p.is_file()],
                             cwd=self.dir, capture_output=True, text=True, check=True).stdout
        sums.write_text(out)
        other = self.dir / "other.json"
        run("--ledger", str(other), "add", "--sums", str(sums), "--sums-prefix", "build/",
            "--model", "bge-small-en-v1.5", "--variant", "fp16")
        self.assertEqual(json.loads(other.read_text())["builds"][0]["id"], hashed["id"])
        # deeper in the build, a file of that name is part of it
        (self.build / "model_128.mlmodelc" / "fetch.toml").write_text("part of the build\n")
        out = subprocess.run(["shasum", "-a", "256"] + [str(p.relative_to(self.dir)) for p in sorted(self.build.rglob("*"))
                                                        if p.is_file()],
                             cwd=self.dir, capture_output=True, text=True, check=True).stdout
        sums.write_text(out)
        third = self.dir / "third.json"
        run("--ledger", str(third), "add", "--sums", str(sums), "--sums-prefix", "build/",
            "--model", "bge-small-en-v1.5", "--variant", "fp16")
        paths = [p for e in json.loads(third.read_text())["builds"][0]["files"] for p in e["paths"]]
        self.assertIn("model_128.mlmodelc/fetch.toml", paths)
        self.assertNotIn("fetch.toml", paths)

    def test_grades_from_matching_reports(self):
        self.add()
        files = ledger.flatten(self.entry()["files"])
        weights = ledger.bucket_weights(files)
        reports = self.dir / "reports"
        reports.mkdir()
        rec = {"id": "bge-small-en-v1.5", "buckets": [{"bucket": b, "weights": w} for b, w in weights.items()],
               "paths": [{"path": "ane", "letter": "A"}, {"path": "gpu", "letter": "B"}]}
        (reports / "match.json").write_text(json.dumps({"chip": "Apple M1 Max", "macos": "macOS 27.0", "models": [rec]}))
        wrong = copy.deepcopy(rec)
        wrong["buckets"][0]["weights"] = "000000000000"
        (reports / "other.json").write_text(json.dumps({"chip": "Apple M1 Max", "models": [wrong]}))
        grades = ledger.matching_grades("bge-small-en-v1.5", files, [reports], any_report=True)
        self.assertEqual([(g["path"], g["grade"], g["report"]) for g in grades],
                         [("coreml-ane", "A", "match.json"), ("coreml-gpu", "B", "match.json")])
        self.assertEqual(ledger.matching_grades("bge-small-en-v1.5", files, [reports]), [])

    def test_onnx_grades_from_matching_file_hashes(self):
        sha = {name: hashlib.sha256(name.encode()).hexdigest() for name in ("graph", "data", "tok", "manifest")}
        files = {"model.onnx": (sha["graph"], 10), "model.onnx_data": (sha["data"], 20),
                 "tokenizer.json": (sha["tok"], 5), "manifest.toml": (sha["manifest"], 1)}
        reports = self.dir / "reports"
        reports.mkdir()

        def report(name, recorded):
            rec = {"id": "bge-small-en-v1.5", "buckets": [], "paths": [{"path": "onnx-cpu", "letter": "A"}],
                   "files": [{"path": p, "sha256": s} for p, s in recorded.items()]}
            (reports / name).write_text(json.dumps({"chip": "Apple M1 Max", "macos": "macOS 27.0", "models": [rec]}))

        report("match.json", {"model.onnx": sha["graph"], "model.onnx_data": sha["data"], "tokenizer.json": sha["tok"]})
        report("other-weights.json", {"model.onnx": sha["graph"], "model.onnx_data": "0" * 64})
        report("other-path.json", {"int8/model.onnx": sha["graph"]})
        report("no-graph.json", {"tokenizer.json": sha["tok"]})
        (reports / "no-hashes.json").write_text(json.dumps({"chip": "Apple M1 Max", "models": [
            {"id": "bge-small-en-v1.5", "buckets": [], "paths": [{"path": "onnx-cpu", "letter": "A"}]}]}))
        grades = ledger.matching_grades("bge-small-en-v1.5", files, [reports], any_report=True)
        self.assertEqual([(g["path"], g["grade"], g["report"]) for g in grades], [("onnx-cpu", "A", "match.json")])

    def test_chat_build_and_its_d54_grade(self):
        chat = make_chat_build(self.dir / "chat")
        reports = self.dir / "reports"
        reports.mkdir()
        graded = [{"path": rel, "sha256": hashlib.sha256((chat / rel).read_bytes()).hexdigest()}
                  for rel in sorted(str(f.relative_to(chat)) for f in chat.rglob("*") if f.is_file())
                  if rel != "chat.toml"]
        fam = {"positions": 10, "kl_mean": 1e-3, "kl_p99": 1e-2, "top1": 0.99, "grade": "B"}
        digest = ledger.chat_manifest_digest((chat / "chat.toml").read_text())
        # the worse path by letter first: C at a lower mean KL beats B at a higher one
        report = {"rubric": "D54", "model": "minicpm5-2b", "chip": "Apple M1 Max", "macos": "macOS 27.0 (26A428)",
                  "files": graded, "manifest_digest": digest, "grade": "C", "stable": True,
                  "paths": {"generation": {"families": {"prose": dict(fam, grade="C", kl_p99=5e-2)}},
                            "prompt": {"families": {"prose": dict(fam, kl_mean=2e-3)}}}}
        (reports / "causal-lm-minicpm5-2b.json").write_text(json.dumps(report))
        for name, other in (("stale.json", dict(report, files=[dict(graded[0], sha256="0" * 64)] + graded[1:])),
                            ("subset.json", dict(report, files=graded[1:])),
                            ("superset.json", dict(report, files=graded + [{"path": "x", "sha256": "0" * 64}])),
                            ("manifest.json", dict(report, manifest_digest="0" * 64))):
            (reports / name).write_text(json.dumps(other))
        # graded_os, written after grading, doesn't detach the grade
        text = (chat / "chat.toml").read_text()
        (chat / "chat.toml").write_text(text.replace("[decoder]", 'graded_os = "macOS 27.0"\n\n[decoder]', 1))
        task = self.dir / "task-check.json"
        task.write_text(json.dumps({"passed": True, "families": {"titles": {
            "metric": "rouge_l", "candidate": 0.45, "reference": 0.44, "difference": 0.01, "passed": True, "n": 20,
            "identical_replies": 0.95, "rule": "ROUGE-L, at most 3 points below"}}}))
        run("--ledger", str(self.ledger), "add", str(chat), "--reports", str(reports), "--any-report",
            "--task-check", str(task))
        b = self.entry()
        self.assertEqual((b["variant"], b["quantization"], b["buckets"], b["chunks"], b["max_seq_len"]),
                         ("palette8", "8-bit palettes", [], 2, 2033))
        self.assertTrue(b["id"].startswith("minicpm5-2b/coreml/palette8/"))
        [g] = b["grades"]
        self.assertEqual((g["path"], g["grade"], g["rubric"], g["report"]), ("coreml-ane", "C", "D54",
                                                                            "causal-lm-minicpm5-2b.json"))
        self.assertEqual(g["families"]["prose"], {"kl_mean": 1e-3, "kl_p99": 5e-2, "top1": 0.99, "grade": "C",
                                                  "positions": 10})
        self.assertTrue(g["task_check"]["passed"])
        self.assertEqual(ledger.problems(json.loads(self.ledger.read_text()), ledger.load_models()), [])
        self.assertIn("matches", run("--ledger", str(self.ledger), "verify", str(chat)))
        (chat / "embedding.safetensors").write_bytes(b"other")
        with self.assertRaises(SystemExit) as e:
            run("--ledger", str(self.ledger), "verify", str(chat))
        self.assertIn("host tables: sha256 differs", str(e.exception))

    def test_a_chat_build_with_unknown_weights_is_refused(self):
        chat = make_chat_build(self.dir / "chat")
        (chat / "chat.toml").write_text(CHAT_MANIFEST.replace('weights = "palette8"', 'weights = "int4"'))
        with self.assertRaises(SystemExit) as e:
            run("--ledger", str(self.ledger), "add", str(chat))
        self.assertIn("'int4'", str(e.exception))

    def test_check_refuses_a_tampered_entry(self):
        self.add()
        data = json.loads(self.ledger.read_text())
        data["builds"][0]["files"][0]["sha256"] = "0" * 64
        found = ledger.problems(data, ledger.load_models())
        self.assertTrue(any("digest doesn't match" in p for p in found), found)

    def test_a_path_not_graded_is_recorded_with_why(self):
        # D56: the parity suite lists the ANE path of a model served off the
        # Neural Engine under `not_graded`; the ledger records it with no
        # letter, beside the paths that were graded.
        self.add()
        weights = ledger.bucket_weights(ledger.flatten(self.entry()["files"]))
        reports = self.dir / "reports"
        reports.mkdir()
        why = "not graded: the model isn't served on the Neural Engine (D56)"
        rec = {"id": "bge-small-en-v1.5", "buckets": [{"bucket": b, "weights": w} for b, w in weights.items()],
               "paths": [{"path": "gpu", "letter": "A"}, {"path": "cpu", "letter": "C"}],
               "not_graded": [{"path": "ane", "reason": why}]}
        (reports / "r.json").write_text(json.dumps({"chip": "Apple M1 Max", "macos": "macOS 27.0", "models": [rec]}))
        self.add("--reports", str(reports), "--any-report")
        grades = self.entry()["grades"]
        self.assertEqual([(g["path"], g["grade"], g.get("not_graded")) for g in grades],
                         [("coreml-ane", None, why), ("coreml-gpu", "A", None), ("coreml-cpu", "C", None)])
        self.assertEqual(ledger.problems(json.loads(self.ledger.read_text()), ledger.load_models()), [])
        self.assertIn("ane:not-graded cpu:C gpu:A", run("--ledger", str(self.ledger), "list"))

    def test_check_wants_a_letter_or_why_not_never_both(self):
        self.add()
        data = json.loads(self.ledger.read_text())
        g = {"path": "coreml-ane", "chip": "Apple M1 Max", "os": None, "report": "r.json"}
        for bad in ({**g, "grade": None}, {**g, "grade": None, "not_graded": ""},
                    {**g, "grade": "A", "not_graded": "why"}, {**g, "grade": "not graded"}):
            data["builds"][0]["grades"] = [bad]
            self.assertTrue(any("bad grade" in p for p in ledger.problems(data, ledger.load_models())), bad)
        for good in ({**g, "grade": "F"}, {**g, "grade": None, "not_graded": "why"}):
            data["builds"][0]["grades"] = [good]
            self.assertEqual(ledger.problems(data, ledger.load_models()), [], good)

    def test_published(self):
        self.add()
        bid = self.entry()["id"]
        run("--ledger", str(self.ledger), "published", bid, "--repo", "owner/bge-small-en-v1.5-coreml",
            "--revision", "abc", "--sidekick", "0.16.0", "--date", "2026-10-24")
        self.assertEqual(self.entry()["published"][0]["revision"], "abc")
        self.assertEqual(ledger.problems(json.loads(self.ledger.read_text()), ledger.load_models()), [])


class CommittedDataTest(unittest.TestCase):
    def test_ledger_is_valid(self):
        self.assertEqual(ledger.problems(ledger.load(), ledger.load_models()), [])

    def test_licences_are_valid(self):
        self.assertEqual(licences.problems(), [])


def entry(**kw):
    base = {
        "source": "a/b@" + "0" * 40, "licence": "MIT", "licence_sources": ["https://example.org/licence"],
        "base_model": "", "base_model_licence": "", "base_model_licence_sources": [],
        "training_disclosure": "full",
        "training_data": [{"name": "d", "licence": "MIT", "terms": "permissive",
                           "source": "https://example.org/d", "stage": "fine-tune"}],
        "base_pretraining": "", "custom_terms": [], "concerns": [], "tier": "1", "reason": "r",
        "unverified": [], "read": "2026-10-21", "licence_text": "mit.txt",
    }
    base.update(kw)
    return {k: v for k, v in base.items() if v is not None}


class LicencesTest(unittest.TestCase):
    def check(self, e):
        return licences.problems({"schema": licences.SCHEMA, "models": {"m": e}}, {"m": {"source": e["source"]}})

    def test_tier_one(self):
        self.assertEqual(self.check(entry()), [])

    def test_floor(self):
        sa = [{"name": "s", "licence": "CC-BY-SA-4.0", "terms": "share-alike", "source": "https://e.org", "stage": "x"}]
        nc = [{"name": "n", "licence": "CC-BY-NC-4.0", "terms": "non-commercial", "source": "https://e.org", "stage": "x"}]
        self.assertEqual(licences.floor_tier(entry(training_data=sa)), "2a")
        self.assertEqual(licences.floor_tier(entry(training_disclosure="partial")), "2a")
        self.assertEqual(licences.floor_tier(entry(concerns=["unnamed-synthetic-generator"])), "2a")
        # non-commercial training data is disclosed, not gated: only travelling terms are 2b
        self.assertEqual(licences.floor_tier(entry(training_data=nc, concerns=["non-commercial-data"])), "2a")
        self.assertEqual(licences.floor_tier(entry(concerns=["use-policy"])), "2b")
        self.assertEqual(licences.floor_tier(entry(concerns=["custom-terms"])), "2b")
        found = self.check(entry(training_data=nc, concerns=["non-commercial-data"], tier="2b"))
        self.assertTrue(any("puts it at 2a" in p for p in found), found)

    def test_an_unverified_licence_counts_as_unknown_and_is_named(self):
        unv = [{"name": "u", "licence": "unverified", "terms": "unknown", "source": "https://e.org", "stage": "x"}]
        tier, reasons = licences.floor_verdict(entry(training_data=unv))
        self.assertEqual((tier, reasons), ("2a", ["u: licence unverified"]))
        self.assertEqual(licences.floor_verdict(entry()), ("1", []))
        unv[0]["terms"] = "permissive"
        found = self.check(entry(training_data=unv, tier="2a"))
        self.assertTrue(any("unverified licence has unknown terms" in p for p in found), found)

    def test_tier_must_follow_the_data(self):
        sa = [{"name": "s", "licence": "CC-BY-SA-4.0", "terms": "share-alike", "source": "https://e.org", "stage": "x"}]
        found = self.check(entry(training_data=sa, concerns=["copyleft-data"], tier="1"))
        self.assertTrue(any("puts it at 2a" in p for p in found), found)
        self.assertEqual(self.check(entry(training_data=sa, concerns=["copyleft-data"], tier="2a")), [])

    def test_concerns_must_match_the_data(self):
        nc = [{"name": "n", "licence": "CC-BY-NC-4.0", "terms": "non-commercial", "source": "https://e.org", "stage": "x"}]
        found = self.check(entry(training_data=nc, tier="2a"))
        self.assertTrue(any("non-commercial data" in p for p in found), found)

    def test_hub_ids(self):
        d = [{"name": "MS MARCO", "licence": "MS MARCO terms (non-commercial research only)", "terms": "non-commercial",
              "hub": ["microsoft/ms_marco"], "source": "https://github.com/microsoft/msmarco", "stage": "x"},
             {"name": "NQ", "licence": "CC-BY-SA-3.0", "terms": "share-alike", "stage": "x",
              "source": "https://huggingface.co/datasets/google-research-datasets/natural_questions/blob/" + "0" * 40 + "/README.md"}]
        self.assertEqual(licences.hf_datasets(entry(training_data=d)),
                         ["microsoft/ms_marco", "google-research-datasets/natural_questions"])
        d[0]["hub"] = ["not an id"]
        found = self.check(entry(training_data=d, concerns=["non-commercial-data", "copyleft-data"], tier="2a"))
        self.assertTrue(any("hub must be a list" in p for p in found), found)

    def test_tier_three_needs_its_terms(self):
        found = self.check(entry(tier="3", licence="L", licence_text=None))
        self.assertTrue(any("tier 3" in p for p in found), found)
        terms = [{"name": "L", "url": "https://e.org/l", "requires": "a revenue cap"}]
        self.assertEqual(self.check(entry(tier="3", licence="L", licence_text=None, custom_terms=terms,
                                          concerns=["custom-terms"])), [])
        found = self.check(entry(tier="3", licence="L", custom_terms=terms, concerns=["custom-terms"]))
        self.assertTrue(any("ships nothing" in p for p in found), found)

    def test_licence_text(self):
        found = self.check(entry(licence_text=None))
        self.assertTrue(any("set licence_text" in p for p in found), found)
        found = self.check(entry(licence_text="apache-2.0.txt"))
        self.assertTrue(any("is the Apache-2.0 text" in p for p in found), found)
        found = self.check(entry(licence_text="nowhere.txt"))
        self.assertTrue(any("isn't in docs/data/licence-texts/index.toml" in p for p in found), found)
        self.assertEqual(licences.text_problems(), [])

    def test_page_licence_id(self):
        # the comparison page's short id: SPDX ids as they are, custom licences by a one-word name
        self.assertEqual(licences.short_id(entry()), "MIT")
        self.assertEqual(licences.short_id(entry(licence="Gemma Terms of Use")), "Gemma")
        found = self.check(entry(tier="3", licence="Some Custom Licence", licence_text=None,
                                 custom_terms=[{"name": "L", "url": "https://e.org/l", "requires": "x"}],
                                 concerns=["custom-terms"]))
        self.assertTrue(any("no short id" in p for p in found), found)

    def test_licence_url_prefers_the_licence_text(self):
        card = "https://huggingface.co/a/b/blob/" + "0" * 40 + "/README.md"
        text = "https://huggingface.co/a/b/blob/" + "0" * 40 + "/LICENSE"
        self.assertEqual(licences.licence_url(entry(licence_sources=[card, text])), text)
        self.assertEqual(licences.licence_url(entry(licence_sources=[card])), card)

    def test_links_must_be_pinned(self):
        found = self.check(entry(licence_sources=["https://huggingface.co/a/b/blob/main/README.md"]))
        self.assertTrue(any("isn't pinned" in p for p in found), found)


BGE_COREML = "bge-small-en-v1.5/coreml/fp16/f1b85f22e0b4"


class ModelCardTest(unittest.TestCase):
    def test_tier_2a_card(self):
        card = model_card.render("nli-minilm2-l6-h768")[0]
        self.assertTrue(card.startswith("---\nlicense: apache-2.0\n"))
        self.assertIn("library_name: coreml", card)
        self.assertIn("**Licence: Apache-2.0 · publishing tier 2a.**", card)
        self.assertNotIn("extra_gated_prompt", card)
        self.assertIn("## Checksums", card)

    def test_a_tokenizer_json_that_differs_from_upstream_is_named(self):
        changes = lambda model: next(l for l in model_card.render(model)[0].splitlines()
                                     if l.startswith("| Changes in this repository"))
        self.assertIn("`tokenizer.json` re-serialized", changes("nli-minilm2-l6-h768"))
        self.assertIn("built by transformers from the upstream vocabulary", changes("nlptown-sentiment"))
        self.assertNotIn("tokenizer.json", changes("bge-small-en-v1.5"))

    def test_tokenizer_change_rules(self):
        a, b = "a" * 64, "b" * 64
        build = lambda sha: {"files": [{"sha256": sha, "paths": ["tokenizer.json"]},
                                       {"sha256": "c" * 64, "paths": ["sub/tokenizer.json"]}]}
        change = model_card.tokenizer_change
        self.assertEqual(change("x", {}, [{"files": []}]), "")  # no tokenizer.json shipped
        self.assertEqual(change("x", {"upstream_tokenizer": a}, [build(a)]), "")
        self.assertIn("re-serialized",
                      change("x", {"upstream_tokenizer": a, "tokenizer_change": "reserialized"}, [build(b)]))
        self.assertIn("built by transformers",
                      change("x", {"upstream_tokenizer": "none", "tokenizer_change": "generated"}, [build(b)]))
        for m, builds in [({}, [build(a)]),                                                 # not recorded
                          ({"upstream_tokenizer": "a" * 63}, [build(a)]),                   # not a sha256
                          ({"upstream_tokenizer": a}, [build(b)]),                          # differs, no reason
                          ({"upstream_tokenizer": a, "tokenizer_change": "generated"}, [build(b)]),
                          ({"upstream_tokenizer": "none", "tokenizer_change": "reserialized"}, [build(b)]),
                          ({"upstream_tokenizer": a, "tokenizer_change": "reserialized"}, [build(a)]),
                          ({"upstream_tokenizer": a, "tokenizer_change": "reserialized"}, [build(a), build(b)])]:
            with self.assertRaises(SystemExit, msg=(m, len(builds))):
                change("x", m, builds)

    def test_front_matter_is_complete(self):
        card = model_card.render("bge-small-en-v1.5", build_ids=[BGE_COREML])[0]
        front = card.split("---\n")[1]
        for key in ("license: mit", "base_model: BAAI/bge-small-en-v1.5", "base_model_relation: quantized",
                    "library_name: coreml", "pipeline_tag: feature-extraction", "tags:"):
            self.assertIn(key, front)

    def test_card_holds_only_what_is_particular_to_it(self):
        card = model_card.render("bge-small-en-v1.5", build_ids=[BGE_COREML], ref="v9.9.9")[0]
        sections = re.findall(r"^## (.+)$", card, re.M)
        self.assertEqual(sections, ["Download", "Fidelity", "Benchmark scores", "Training data", "Original model",
                                    "Checksums"])
        # one fetch command, nothing general copied in: no install steps, no grade scale, no convert recipe
        self.assertEqual(card.count("```sh"), 1)
        self.assertIn("sidekickd fetch bge-small-en-v1.5\n", card)
        for general in ("hf download", "shasum -a 256 -c ../", "symlink", "0.9999 (indistinguishable",
                        "tools/ledger.py verify", "cpu_and_ne", "max_seq_len", 'layout = "shared"'):
            self.assertNotIn(general, card)
        # the shared weights file once, with its three paths, inside a collapsed block
        self.assertIn("<details><summary><code>fp16/</code>: ledger build <code>" + BGE_COREML, card)
        self.assertIn("<br>`model_256.mlmodelc/weights/weight.bin`", card)
        # docs links pinned to the ref
        links = re.findall(r"\(https://github\.com/ironblock/sidekick/blob/([^/]+)/", card)
        self.assertTrue(links)
        self.assertEqual(set(links), {"v9.9.9"})
        self.assertIn("Needs sidekick 9.9.9 or later.", card)

    def test_grades_of_these_files_are_marked(self):
        card = model_card.render("bge-small-en-v1.5", build_ids=[BGE_COREML])[0]
        self.assertIn("| Neural Engine (default) | Apple M1 Max | macOS 27.0 | **A** | 0.99997 | This build |", card)
        self.assertIn("| GPU | Intel Xeon W-3235 | macOS 26.6.2 | **A** | 0.999999 | Unconfirmed |", card)

    def test_doc_links_resolve(self):
        self.assertEqual(model_card.link_problems(model_card.DOCS), [])

    def test_slug(self):
        self.assertEqual(model_card.slug("D49 — One weights file per chunk, shared by every bucket"),
                         "d49--one-weights-file-per-chunk-shared-by-every-bucket")
        self.assertEqual(model_card.slug("ONNX Runtime on the CPU (`onnx-cpu`)"), "onnx-runtime-on-the-cpu-onnx-cpu")
        self.assertEqual(model_card.slug("Classifiers (`/v1/classify`)"), "classifiers-v1classify")

    def test_non_commercial_data_is_a_notice_not_a_gate(self):
        card = model_card.render("qwen3-embedding-0.6b")[0]
        front = card.split("---\n")[1]
        self.assertIn("licence-tier-2a", front)
        self.assertNotIn("extra_gated", front)
        self.assertIn("- microsoft/ms_marco\n", front)
        self.assertIn("- google-research-datasets/natural_questions\n", front)
        self.assertNotIn("--accept-terms", card)
        self.assertIn("**Training data with non-commercial terms.**", card)
        self.assertIn("**The data:** MS MARCO (non-commercial research only).", card)
        self.assertNotIn("MS MARCO: MS MARCO terms", card)
        self.assertIn("legally unsettled", card)
        self.assertIn("gives no assurance", card)
        self.assertIn("these files are distributed under Apache-2.0, as the original model is", card)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            model_card.write(Path(tmp) / "q", "qwen3-embedding-0.6b", "onnx", None, None)
            self.assertFalse((Path(tmp) / "q" / "TERMS.md").exists())
            model_card.write(Path(tmp) / "g", "embeddinggemma-300m", "coreml", None, None)
            self.assertTrue((Path(tmp) / "g" / "TERMS.md").exists())

    def test_tier_2b_card_is_gated(self):
        card = model_card.render("embeddinggemma-300m")[0]
        self.assertIn("license: gemma", card)
        self.assertIn("extra_gated_prompt: |-", card)
        self.assertIn("Gemma Prohibited Use Policy", card)
        self.assertIn("--accept-terms embeddinggemma-300m", card)

    def test_onnx_card_lists_the_publishers_export(self):
        card = model_card.render("bge-small-en-v1.5", "onnx")[0]
        self.assertIn("library_name: onnx", card)
        self.assertIn("828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35", card)

    def test_licence_files_written(self):
        texts = TOOLS.parent / "docs" / "data" / "licence-texts"
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            model_card.write(Path(tmp) / "bge", "bge-small-en-v1.5", "coreml", [BGE_COREML], "o")
            self.assertEqual((Path(tmp) / "bge" / "LICENSE").read_bytes(),
                             (texts / "flagopen-flagembedding.LICENSE").read_bytes())
            self.assertFalse((Path(tmp) / "bge" / "NOTICE").exists())
            model_card.write(Path(tmp) / "lumma", "lumma-fev-0.1b", "coreml", None, "o")
            self.assertEqual((Path(tmp) / "lumma" / "NOTICE").read_bytes(),
                             (texts / "frontiersmind-lumma-fev-0.1b.NOTICE").read_bytes())
            model_card.write(Path(tmp) / "roberta", "roberta-large-mnli", "coreml", None, "o")
            mit = (Path(tmp) / "roberta" / "LICENSE").read_text()
            self.assertIn("Copyright (c) the authors of FacebookAI/roberta-large-mnli", mit)
            self.assertNotIn("<copyright holders>", mit)
        card = model_card.render("bge-small-en-v1.5", build_ids=[BGE_COREML])[0]
        self.assertIn("| Licence file | `LICENSE`: the upstream licence text, with its copyright line, from "
                      "[FlagOpen/FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding/blob/", card)

    def test_owner(self):
        self.assertEqual(model_card.owner(), "sidekickd")
        self.assertEqual(model_card.repo_id(model_card.owner(), "bge-small-en-v1.5", "coreml"),
                         "sidekickd/bge-small-en-v1.5-coreml")

    def test_tier_three_is_refused(self):
        with self.assertRaises(SystemExit):
            model_card.render("lfm2.5-embedding-350m")

    def test_every_card_renders(self):
        with redirect_stdout(io.StringIO()):
            model_card.check()


# A synthetic zero-shot classifier for card tests, so they don't depend on
# any registry model's committed data (which changes when a model is regraded).
SYNTHETIC = "synthetic-nli"


def GRADE(path, letter, report="parity-synthetic.json"):
    return {"path": path, "chip": "Apple M1 Max", "os": "macOS 27.0 (26A428)", "grade": letter, "report": report}


def ROW(path, letter, served=False, source="parity-synthetic.json"):
    """A models.json row for SYNTHETIC."""
    return {"model": SYNTHETIC, "path": path, "precision": "fp32" if path == "onnx-cpu" else "fp16",
            "chip": "Apple M1 Max", "os": "macOS 27.0", "runtime": "Core ML", "served": served, "grade": letter,
            "error_kind": "dp", "error": 0.003, "error_text": "3.0e-3", "ratio": None, "note": None,
            "source": source}


def synthetic_card(compute_units, grades, rows, backend="coreml", family="RoBERTa"):
    """SYNTHETIC's card, rendered with `--ref v9.9.9`, from one build with
    `grades` and models.json `rows`, its manifest serving it with
    `compute_units` (None: the Neural Engine). model_card's inputs are
    restored afterwards."""
    from unittest import mock
    if not model_card.INPUTS:
        model_card.INPUTS.update(model_card.load_inputs())
    saved = copy.deepcopy(model_card.INPUTS)
    source = "example/synthetic-nli@" + "0" * 40
    variant = "fp32" if backend == "onnx" else "fp16"
    served = {None: "coreml-ane", "cpu_and_gpu": "coreml-gpu", "cpu_only": "coreml-cpu"}[compute_units]
    manifest = {"id": SYNTHETIC, "task": "zero-shot-classification", "buckets": [128], "max_seq_len": 512,
                "classify": {"format": "nli"}}
    if compute_units:
        manifest["compute_units"] = compute_units
    try:
        inputs = model_card.INPUTS
        inputs["models"][SYNTHETIC] = {"name": "synthetic-nli", "family": family, "task": "classify",
                                       "source": source, "served": "onnx-cpu" if backend == "onnx" else served}
        inputs["licences"][SYNTHETIC] = {
            "source": source, "licence": "MIT", "licence_sources": ["https://example.com/README.md"],
            "base_model": "example/synthetic-base@" + "1" * 40, "base_model_licence": "MIT",
            "base_model_licence_sources": ["https://example.com/base/README.md"], "training_disclosure": "full", "training_data": [], "custom_terms": [],
            "licence_text": "mit.txt", "concerns": [], "tier": "2a", "reason": "Synthetic.", "unverified": []}
        inputs["ledger"]["builds"].append({
            "id": f"{SYNTHETIC}/{backend}/{variant}/000000000000", "model": SYNTHETIC, "source": source,
            "backend": backend, "variant": variant, "quantization": variant, "buckets": [128], "chunks": 1,
            "max_seq_len": 512, "layout": "separate", "digest": "0" * 64, "fingerprint": "0" * 12,
            "produced": {"converter": "tools/convert_nli.py", "converter_commit": None, "coremltools": None,
                         "torch": None, "python": None, "os": None, "xcode": None, "chip": None, "date": None},
            "files": [{"sha256": "a" * 64, "size": 10, "paths": ["model_128.mlmodelc/weights/weight.bin"]}],
            "grades": grades, "published": [], "recorded": "2026-11-30", "evidence": "hashed", "note": None})
        inputs["results"]["rows"] = [r for r in inputs["results"]["rows"] if r["model"] != SYNTHETIC] + rows
        with mock.patch.object(model_card, "committed_manifest", return_value=(manifest, "")):
            return model_card.render(SYNTHETIC, backend=backend, ref="v9.9.9")[0]
    finally:
        model_card.INPUTS.clear()
        model_card.INPUTS.update(saved)


class UnservedAneTest(unittest.TestCase):
    """D56: a model served off the Neural Engine has its ANE path recorded
    as not graded, and every consumer says so rather than showing a grade."""

    WHY = "not graded: the model isn't served on the Neural Engine (D56)"

    def ungraded(self, b):
        """`b` as a build graded under D56: its ANE letter replaced by a
        not-graded record."""
        b["grades"] = [g for g in b["grades"] if g["path"] != "coreml-ane"] + [
            {"path": "coreml-ane", "chip": "Apple M1 Max", "os": "macOS 27.0 (26A428)", "grade": None,
             "not_graded": self.WHY, "report": "parity-d56.json"}]
        return b

    def test_runs_on_borrows_no_other_builds_grade(self):
        b = self.ungraded({"quantization": "fp16", "grades": [
            {"path": "coreml-gpu", "chip": "Apple M1 Max", "os": None, "grade": "A", "report": "r.json"}]})
        rows = [{"path": "coreml-ane", "grade": "F", "precision": "fp16", "chip": "Apple M1 Max"},
                {"path": "coreml-cpu", "grade": "C", "precision": "fp16", "chip": "Apple M1 Max"}]
        self.assertEqual(model_card.runs_on(b, rows, "coreml", "coreml-gpu"),
                         "GPU (default) A, CPU C, Neural Engine not graded")
        # without the record, the published ANE grade stands in, as before
        b["grades"] = b["grades"][:1]
        self.assertEqual(model_card.runs_on(b, rows, "coreml", "coreml-gpu"), "GPU (default) A, Neural Engine F, CPU C")

    def regraded_card(self, keep_letter=False, keep_row=False):
        """A GPU-served synthetic model's card (see synthetic_card), its
        build regraded under D56: the ANE path recorded as not graded (an
        ANE letter kept beside it with `keep_letter`, as when the older
        report stays in runs.toml), and models.json's ANE row gone unless
        `keep_row`."""
        grades = [GRADE("coreml-gpu", "A"), GRADE("coreml-cpu", "C"), {
            "path": "coreml-ane", "chip": "Apple M1 Max", "os": "macOS 27.0 (26A428)", "grade": None,
            "not_graded": self.WHY, "report": "parity-d56.json"}]
        if keep_letter:
            grades.append(GRADE("coreml-ane", "F", report="parity-old.json"))
        rows = [ROW("coreml-gpu", "A", served=True), ROW("coreml-cpu", "C")] + (
            [ROW("coreml-ane", "F", source="parity-old.json")] if keep_row else [])
        return synthetic_card("cpu_and_gpu", grades, rows)

    def test_a_card_says_not_graded_and_links_why(self):
        card = self.regraded_card()
        self.assertIn("converted to Core ML by [sidekick](https://github.com/ironblock/sidekick) for Apple "
                      "silicon's GPU and CPU. This repository holds one build, `fp16/`, graded against the original "
                      "model on every compute path it runs on; sidekick doesn't serve it on the Neural Engine, so it "
                      "isn't graded there.", card)
        self.assertIn("| GPU (default) A, CPU C, Neural Engine not graded |", card)
        self.assertIn("| Neural Engine | Apple M1 Max | macOS 27.0 | not graded | — | This build |", card)
        self.assertIn("- **Neural Engine:** not graded. sidekick serves this model on the GPU, and doesn't compile "
                      "or grade a model on the Neural Engine where it isn't served there ([why](https://github.com/"
                      "ironblock/sidekick/blob/v9.9.9/docs/DECISIONS.md#"
                      "d56--a-model-served-off-the-neural-engine-isnt-compiled-or-graded-there)).", card)
        self.assertNotIn("**None**", card)
        self.assertNotIn("Unconfirmed |", card.split("## Fidelity")[1].split("##")[0].replace(
            "*Unconfirmed*", ""))

    def test_a_letter_for_the_same_files_wins(self):
        # The older report still in runs.toml: its letter stands, named
        # neutrally in the summary (the letter itself is in Runs on), and
        # the card doesn't also say the path isn't graded.
        card = self.regraded_card(keep_letter=True, keep_row=True)
        self.assertIn("| GPU (default) A, Neural Engine F, CPU C |", card)
        self.assertIn("for Apple silicon's GPU and CPU. This repository holds one build, `fp16/`, graded against "
                      "the original model on every compute path it runs on, and on the Neural Engine too.", card)
        self.assertNotIn("operator", card)
        self.assertNotIn("not graded", card)
        # Another build's row in models.json is a letter on the card too: the
        # summary names the graded option, though this build's own row says
        # it isn't graded.
        card = self.regraded_card(keep_row=True)
        self.assertIn("every compute path it runs on, and on the Neural Engine too.", card)
        self.assertIn("| GPU (default) A, CPU C, Neural Engine not graded |", card)

    def test_a_build_graded_before_d56_keeps_its_letter(self):
        card = synthetic_card("cpu_and_gpu", [GRADE("coreml-gpu", "A"), GRADE("coreml-cpu", "C"),
                                              GRADE("coreml-ane", "F")],
                              [ROW("coreml-gpu", "A", served=True), ROW("coreml-cpu", "C"), ROW("coreml-ane", "F")])
        self.assertIn("| GPU (default) A, Neural Engine F, CPU C |", card)
        self.assertNotIn("not graded", card)

    def test_models_json_notes_the_missing_row(self):
        import models_table
        models = {"m": {"served": "coreml-gpu"}}
        rec = {"not_graded": [{"path": "ane", "reason": self.WHY}]}
        row = {"model": "m", "precision": "fp16", "chip": models_table.M1, "note": None}
        gpu, cpu = {**row, "path": "coreml-gpu"}, {**row, "path": "coreml-cpu"}
        note = "Not graded on the Neural Engine, where sidekick doesn't serve it (D56)"
        self.assertEqual(models_table.not_graded_note(rec, gpu, models), note)
        self.assertIsNone(models_table.not_graded_note(rec, cpu, models), "only on the served path's row")
        self.assertIsNone(models_table.not_graded_note({}, gpu, models))
        # attached once every row is known: not while an older report still
        # gives the path a row, whose letter stands
        rows = [gpu, cpu]
        models_table.attach_not_graded(rows, [(gpu, rec)], models)
        self.assertEqual(gpu["note"], note)
        gpu["note"] = None
        ane = {**row, "path": "coreml-ane"}
        models_table.attach_not_graded(rows + [ane], [(gpu, rec)], models)
        self.assertIsNone(gpu["note"])

    def test_a_hand_written_cell_may_say_not_graded_only_without_a_row(self):
        import models_table
        text = ("| model | task | converter | CPU | GPU | ANE |\n|---|---|---|---|---|---|\n"
                "| x as `m` | t | c | C 0.01 | **A** 0.002 | not graded (D56) |\n")
        rows = [{"model": "m", "path": p, "precision": "fp16", "chip": models_table.M1, "runtime": "r", "grade": g,
                 "error": e, "ratio": None} for p, g, e in (("coreml-cpu", "C", 0.01), ("coreml-gpu", "A", 0.002))]
        self.assertEqual(models_table.check_hand_written(text, rows), [])
        rows.append({**rows[0], "path": "coreml-ane", "grade": "F", "error": 0.03})
        self.assertEqual(models_table.check_hand_written(text, rows),
                         ["m ANE: the table says not graded, models.json F"])

    def test_the_release_gate_counts_what_d56_leaves_out(self):
        import argparse
        from unittest import mock
        import release_gate
        model = SYNTHETIC
        # served on the GPU, with an ANE grade in models.json from an earlier build
        models = {model: {"served": "coreml-gpu", "task": "classify"}}
        graded = [("coreml-ane", "fp16"), ("coreml-gpu", "fp16"), ("coreml-cpu", "fp16")]
        with tempfile.TemporaryDirectory() as empty, \
                mock.patch.object(release_gate, "models_toml", return_value=models), \
                mock.patch.object(release_gate, "graded_targets", return_value=graded):
            def plan(paths, override=False):
                args = argparse.Namespace(models_dir=[empty], refs=[], models=[model], paths=paths,
                                          grade_unserved_ane=override)
                with redirect_stdout(io.StringIO()) as out:
                    todo, dropped = release_gate.plan(args, "Apple M1 Max", {}, None)
                return [t.path for t in todo], dropped, out.getvalue()

            paths, dropped, out = plan(["all"])
            self.assertNotIn("coreml-ane", paths)
            self.assertIn("coreml-gpu", paths)
            self.assertEqual(dropped, [(model, "coreml-ane", "fp16")])
            self.assertIn("not run: served on coreml-gpu, not the Neural Engine (D56", out)
            paths, dropped, _ = plan(["coreml-ane"], override=True)
            self.assertEqual((paths, dropped), (["coreml-ane"], []))
            self.assertEqual(plan(["default"])[:2], (["coreml-gpu"], []))

    def test_the_release_gate_wont_baseline_an_unserved_ane(self):
        import contextlib
        import release_gate
        old = sys.argv
        sys.argv = ["release_gate.py", "--models-dir", ".", "--grade-unserved-ane", "--update-baseline"]
        try:
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
                release_gate.main()
        finally:
            sys.argv = old
        self.assertIn("--update-baseline can't be combined with --grade-unserved-ane", err.getvalue())

    def test_models_toml_serves_what_the_manifests_serve(self):
        import release_gate
        models = release_gate.models_toml()
        release_gate.check_served(models, list(models))     # the committed data agrees
        self.assertEqual(release_gate.manifest_served("deberta-v3-large-zeroshot-v2.0-c"), "coreml-gpu")
        self.assertEqual(release_gate.manifest_served("bge-small-en-v1.5"), "coreml-ane")
        self.assertEqual(release_gate.manifest_served("minicpm5-2b"), "coreml-ane")
        wrong = {**models, "bge-small-en-v1.5": {**models["bge-small-en-v1.5"], "served": "coreml-gpu"}}
        with self.assertRaises(SystemExit) as caught:
            release_gate.check_served(wrong, ["bge-small-en-v1.5"])
        self.assertIn("bge-small-en-v1.5: models.toml serves it on coreml-gpu, its manifest on coreml-ane",
                      str(caught.exception))

    def test_the_release_gate_leaves_out_an_unserved_ane(self):
        import release_gate
        self.assertTrue(release_gate.unserved_ane({"served": "coreml-gpu"}, False))
        self.assertFalse(release_gate.unserved_ane({"served": "coreml-gpu"}, True), "--grade-unserved-ane")
        self.assertFalse(release_gate.unserved_ane({"served": "coreml-ane"}, False))
        self.assertFalse(release_gate.unserved_ane({}, False), "unknown: served on the ANE, as before")


class CardWordingTest(unittest.TestCase):
    """The card's article and its Neural Engine claims follow how a name is
    said and where sidekick serves the model."""

    def test_article_follows_pronunciation(self):
        cases = {
            # read letter by letter
            "XLM-RoBERTa": "an", "LFM2 hybrid": "an", "MNLI": "an", "SNLI": "an", "MBPP": "an", "MLDR": "an",
            "HF": "an", "RoPE": "a", "GPT": "a", "MS MARCO": "an", "UL2": "a", "QQP": "a",
            # acronyms said as words
            "BERT": "a", "FEVER": "a", "MIRACL": "a", "MARCO": "a", "SPECTER": "a", "COCO": "a",
            # words
            "RoBERTa": "a", "DeBERTa-v3": "a", "ModernBERT": "a", "Llama (MiniCPM5)": "a", "Gemma 3": "a",
            "Nandi decoder": "a", "Qwen3 decoder": "a", "embedder": "an", "uniform": "a", "unique": "a",
            "user": "a", "one": "a", "hour": "an", "honest": "an", "umbrella": "an", "open": "an",
        }
        for word, art in cases.items():
            self.assertEqual(model_card.article(word), art, word)

    def test_every_family_in_the_registry_reads_right(self):
        expected = {"XLM-RoBERTa": "an", "LFM2 hybrid": "an"}
        import tomllib
        families = {m["family"] for m in tomllib.loads((model_card.DATA / "models.toml").read_text())["models"].values()}
        for f in families:
            self.assertEqual(model_card.article(f), expected.get(f, "a"), f)

    def test_neural_engine_tag_only_where_served(self):
        def tags(units, backend="coreml"):
            path = "onnx-cpu" if backend == "onnx" else "coreml-gpu"
            card = synthetic_card(units, [GRADE(path, "A")], [ROW(path, "A", served=True)], backend=backend)
            return card.split("---")[1]
        gpu, ane, onnx = tags("cpu_and_gpu"), tags(None), tags(None, backend="onnx")
        self.assertIn("- apple-silicon\n", gpu)
        self.assertNotIn("- neural-engine", gpu)
        self.assertIn("- apple-silicon\n- neural-engine\n", ane)
        self.assertNotIn("- neural-engine", onnx)
        self.assertNotIn("- apple-silicon", onnx)

    def test_summary_of_a_build_served_on_the_ane(self):
        card = synthetic_card(None, [GRADE("coreml-ane", "B"), GRADE("coreml-gpu", "A"), GRADE("coreml-cpu", "C")],
                              [ROW("coreml-ane", "B", served=True), ROW("coreml-gpu", "A"), ROW("coreml-cpu", "C")])
        self.assertIn(", a RoBERTa zero-shot classifier, converted to Core ML by [sidekick]"
                      "(https://github.com/ironblock/sidekick) for Apple silicon's Neural Engine, GPU and CPU. "
                      "This repository holds one build, `fp16/`, graded against the original model on every "
                      "compute path it runs on.", card)
        self.assertIn("| Neural Engine (default) B, GPU A, CPU C |", card)

    def test_summary_of_a_build_served_on_the_cpu(self):
        card = synthetic_card("cpu_only", [GRADE("coreml-cpu", "A"), GRADE("coreml-gpu", "A")],
                              [ROW("coreml-cpu", "A", served=True), ROW("coreml-gpu", "A")])
        self.assertIn("for Apple silicon's CPU and GPU. This repository holds", card)
        self.assertIn("| CPU (default) A, GPU A |", card)

    def test_the_article_reaches_the_summary(self):
        card = synthetic_card("cpu_and_gpu", [GRADE("coreml-gpu", "A")], [ROW("coreml-gpu", "A", served=True)],
                              family="XLM-RoBERTa")
        self.assertIn(", an XLM-RoBERTa zero-shot classifier, converted to Core ML", card)


if __name__ == "__main__":
    unittest.main()
