"""Offline checks for mixed PostgreSQL/Milvus report execution."""

import contextlib
import io
import tempfile
import unittest
from unittest.mock import patch

import benchmark_report as report
import chart_compare
import edb_vectorplus_suite
import milvus_suite
import pgvector_suite


MANIFEST = "report_manifest.pgvector-milvus.yaml"


class MixedReportTests(unittest.TestCase):
    def run_manifest(self, results=None, extra_args=()):
        with tempfile.TemporaryDirectory() as output, \
             patch("sys.argv", ["benchmark_report.py", "--manifest", MANIFEST,
                                "--output", output, *extra_args]), \
             patch.object(report, "run_config", side_effect=results, return_value=True) as run, \
             patch.object(report.chart_compare, "load_csv", return_value=[]), \
             contextlib.redirect_stdout(io.StringIO()):
            report.main()
        return [call.args for call in run.call_args_list]

    def test_manifest_coverage_and_storage_reuse(self):
        calls = self.run_manifest()
        self.assertEqual(len(calls), 20)
        datasets = set()
        for offset in range(0, len(calls), 5):
            block = calls[offset:offset + 5]
            self.assertEqual([c[-1] for c in block], [False, True, True, False, False])
            self.assertEqual([c[0] for c in block],
                             ["pgvector_suite.py"] * 2 + ["edb_vectorplus_suite.py"] +
                             ["milvus_suite.py"] * 2)
            self.assertEqual([c[2] for c in block],
                             ["postgresql://postgres@localhost:5432/postgres"] * 3 +
                             ["http://localhost:19530"] * 2)
            configs = [report.load_test_name_and_config(c[1])[1] for c in block]
            datasets.add(configs[0]["dataset"])
            self.assertEqual({c["dataset"] for c in configs}, {configs[0]["dataset"]})
            self.assertEqual(configs[0]["lists"], configs[2]["lists"])
            self.assertEqual(configs[0]["lists"], configs[3]["lists"])
            self.assertEqual(configs[2]["indexType"], "ivfplus")
            self.assertEqual((configs[1]["m"], configs[1]["efConstruction"]), (32, 256))
            self.assertEqual((configs[4]["m"], configs[4]["efConstruction"]), (32, 256))
            for call in block[:2]:
                pgvector_suite.TestSuite(suite_file=call[1], url="postgresql://remote.example/bench",
                                         devices=None, chunk_size=1000)
            edb_vectorplus_suite.TestSuite(suite_file=block[2][1],
                                           url="postgresql://remote.example/bench",
                                           devices=None, chunk_size=1000)
            for call in block[3:]:
                milvus_suite.TestSuite(call[1])  # validates all search/build parameters offline
        self.assertEqual(datasets, {"cohere-1m-cos", "cohere-2m-cos",
                                    "openai-5m-cos", "laion-20m-test-ip"})

    def test_failed_run_does_not_mark_data_loaded(self):
        calls = self.run_manifest(results=[False] + [True] * 19)
        self.assertFalse(calls[1][-1])
        self.assertTrue(calls[2][-1])

    def test_vectorplus_runner_inference(self):
        for name in ("edb_vectorplus-ivfplus-1k.yaml", "edb-vectorplus-ivfplus-1k.yaml"):
            self.assertEqual(report.infer_suite(name), "edb_vectorplus_suite.py")

    def test_skip_run_does_not_execute_suites(self):
        self.assertEqual(self.run_manifest(extra_args=["--skip-run"]), [])

    def test_endpoint_overrides_and_assume_loaded(self):
        calls = self.run_manifest(extra_args=["--url", "postgresql://pg/bench",
                                              "--milvus-url", "http://milvus:19530",
                                              "--assume-loaded"])
        for call in calls:
            self.assertTrue(call[-1])
            self.assertEqual(call[2], "http://milvus:19530" if call[0] == "milvus_suite.py"
                             else "postgresql://pg/bench")

    def test_explicit_shared_collection_and_vector_types(self):
        config = {"dataset": "cohere-1m-cos", "indexType": "ivfflat", "lists": 1000}
        hnsw = {**config, "indexType": "hnsw", "m": 32, "efConstruction": 256}
        self.assertNotEqual(report.storage_key("milvus_suite.py", config, "uri"),
                            report.storage_key("milvus_suite.py", hnsw, "uri"))
        config["collection"] = hnsw["collection"] = "shared"
        self.assertEqual(report.storage_key("milvus_suite.py", config, "uri"),
                         report.storage_key("milvus_suite.py", hnsw, "uri"))
        self.assertNotEqual(report.storage_key("pgvector_suite.py", config, "uri"),
                            report.storage_key("pgvector_suite.py", {**config, "vectorType": "halfvec"}, "uri"))

    def test_milvus_chart_labels_identify_index(self):
        self.assertEqual(chart_compare.make_series_label({"suite_type": "milvus", "lists": "1000"}),
                         "Milvus IVF_FLAT lists=1000")
        self.assertEqual(chart_compare.make_series_label({"suite_type": "milvus", "m": "32",
                                                          "ef_construction": "256"}),
                         "Milvus HNSW m=32 ef_c=256")


if __name__ == "__main__":
    unittest.main()
