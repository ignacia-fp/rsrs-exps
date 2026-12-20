"""Interrupt a sample extension before publication, then resume the same case."""
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import weakref


class SamplingRestartTest(unittest.TestCase):
    def test_resume_extension_before_hdf5_publication(self):
        import so_kernels
        from rsrs_experiments import runner

        factory = so_kernels.create_operator
        export = runner.export_hdf5_cache
        refs = []
        published = []

        def tracked_factory(spec):
            self.assertTrue(all(ref() is None for ref in refs))
            op = factory(spec)
            refs.append(weakref.ref(op))
            return op

        def interrupt_second_export(cache, **options):
            if published:
                raise InterruptedError("interrupted pending extension")
            published.append(export(cache, **options))
            return published[-1]

        with TemporaryDirectory() as tmp, patch.object(so_kernels, "create_operator", tracked_factory):
            root = Path(tmp)
            output, cache = root / "case", root / "samples"
            operator = {"operator_type": "biegrid_real_symmetric", "parameters": {"cells_per_axis": 8}}
            case = {
                "operator": operator,
                "sampling_operator": dict(operator, parameters={"cells_per_axis": 8, "perturbation_seed": 7}),
                "sample_cache": str(cache), "output": str(output), "catalog": str(root / "catalog.sqlite"),
                "sampling": {"target": 6, "auto_extend": True, "batch_size": 6, "workers": 1,
                             "symmetry": "symmetric", "validation": "sampled", "storage": "hdf5"},
                "rsrs": {"tol_id": 3, "oversampling": 16, "oversampling_diag_blocks": 16,
                         "leaf_size": 16, "max_tree_depth": 5, "symmetry": "Symmetric"},
                "execution": {"sample_handoff": "hdf5"},
                "diagnostics": {"error_probes": 1, "gmres": {"mode": "both", "rhs_count": 1, "log_every": 0}},
            }
            with patch.object(runner, "export_hdf5_cache", interrupt_second_export):
                with self.assertRaisesRegex(InterruptedError, "pending extension"):
                    runner.run_bundle([case], reports_only=True)
            pending = output / "pending_sampling_request.json"
            request = json.loads(pending.read_text())
            self.assertTrue(request["extension"])
            self.assertGreater(request["rows"], 6)
            batches = {p: p.stat().st_mtime_ns for p in (cache / "chunks").glob("*.npz")}
            gc.collect()
            reports = runner.run_bundle([case], reports_only=True)
            self.assertFalse(pending.exists())
            self.assertEqual(reports[0]["status"], "complete")
            self.assertEqual(reports[0]["gmres"]["solves"]["unpreconditioned"][0]["info"], 0)
            self.assertTrue(all(path.stat().st_mtime_ns == stamp for path, stamp in batches.items()))


if __name__ == "__main__":
    unittest.main()
