import unittest
from unittest.mock import patch
import os
import csv
import json
import tempfile
from pathlib import Path

from rsrs_experiments.runner import (_historical_time_stats, _native_checkpointing,
                                      _write_report_files, _without_workspace_settings,
                                      _native_rsrs_configuration, _finish_factorized_case)


class NativeLegacyTimingTests(unittest.TestCase):
    def test_factorization_only_returns_before_target_assembly(self):
        factors = object()
        report = {'execution': {}, 'status': 'factorization_complete'}
        case = {'execution': {'factorization_only': True}}
        result = _finish_factorized_case(factors, report, None, case, None)
        self.assertIs(result.factors, factors)
        self.assertEqual(result.report['status'], 'factorization_complete')
        self.assertTrue(result.report['execution']['factorization_only'])

    def test_ram_policy_is_a_public_performance_option(self):
        native, _ = _native_rsrs_configuration({'tol_id': .01, 'ram_workspace_policy': 'legacy'})
        self.assertEqual(native['sampling']['ram_workspace_policy'], 'legacy')
        a = {'rsrs': {'sampling': {'ram_workspace_policy': 'legacy'}, 'rank': {'type': 'fixed', 'rank': 4}}}
        b = {'rsrs': {'sampling': {'ram_workspace_policy': 'compact'}, 'rank': {'type': 'fixed', 'rank': 4}}}
        self.assertEqual(_without_workspace_settings(a), _without_workspace_settings(b))

    def test_level_exports_keep_io_memory_and_rss_separate(self):
        level = dict(level=3, boxes=2, batches=1, active_dofs_before=20, active_dofs_after=8,
                     elapsed_seconds=7., numerical_seconds=4., workspace_read_seconds=1.,
                     workspace_write_seconds=.5, ram_compaction_seconds=.5,
                     row_activation_seconds=1., row_replay_seconds=2.,
                     active_sample_rows=12, maximum_sample_rows_used=12,
                     resident_memory_before_bytes=1000, resident_memory_bytes=800,
                     peak_resident_memory_bytes=1200)
        report = dict(dimension=20, sample_count=16, timings_seconds={'factorization': 9.},
                      rsrs=dict(levels=[level], cycles=[], batches=[], ram_workspace_policy='Legacy'))
        with tempfile.TemporaryDirectory() as directory:
            _write_report_files(Path(directory), report)
            saved = json.loads((Path(directory)/'level_timing_report.json').read_text())
            self.assertEqual(saved['levels'][0], level)
            self.assertEqual(saved['native_summary']['ram_workspace_policy'], 'Legacy')
            with (Path(directory)/'level_timing.csv').open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(float(row['numerical_seconds']), 4.)
            self.assertEqual(float(row['row_replay_seconds']), 2.)
            self.assertEqual(int(row['peak_resident_memory_bytes']), 1200)
            focused = json.loads((Path(directory)/'factorization_report.json').read_text())
            self.assertEqual(focused['timings_seconds']['factorization'], 9.)

    def test_final_only_profiling_does_not_enable_native_checkpoint_writes(self):
        with patch.dict(os.environ, {'RSRS_CHECKPOINT_PATH': 'previous', 'RSRS_PROFILE_MEMORY': 'old'}):
            with _native_checkpointing(None, 'case', profile_memory=True):
                self.assertNotIn('RSRS_CHECKPOINT_PATH', os.environ)
                self.assertEqual(os.environ['RSRS_PROFILE_MEMORY'], '1')
            self.assertEqual(os.environ['RSRS_CHECKPOINT_PATH'], 'previous')
            self.assertEqual(os.environ['RSRS_PROFILE_MEMORY'], 'old')

    def test_native_levels_preserve_units_and_distinguish_worker_from_wall_time(self):
        report = dict(dimension=100, sample_count=40,
                      timings_seconds=dict(sample_cache_read=2, factor_snapshot_write=3),
                      rsrs=dict(active_samples=32, loading_seconds=.5, total_seconds=12,
                                factorization_seconds=10, checkpoint_seconds=0,
                                workspace_read_seconds=1, workspace_write_seconds=.5,
                                workspace_compaction_seconds=.5,
                                levels=[dict(level=3, boxes=8, batches=2,
                                             active_dofs_before=100, active_dofs_after=40,
                                             elapsed_seconds=1.25, maximum_sample_rows_used=32)],
                                batches=[dict(level=3, id_worker_seconds=2.,
                                              nullification_worker_seconds=3.,
                                              id_update_seconds=.25, lu_update_seconds=.5)]))
        result = _historical_time_stats(report)
        self.assertEqual(result['level_effort'][0]['time'], 1250)
        self.assertEqual(result['level_effort'][0]['residual_len'], 60)
        self.assertEqual(result['id_times'][0], dict(id=2000, nullification=3000))
        self.assertEqual(result['update_times'][0], dict(id=250, lu=500))
        self.assertEqual(result['sample_cache_read_time_seconds'], 2)
        self.assertEqual(result['numerical_factorization_time_seconds'], 10)
        self.assertEqual(result['final_factor_save_time_seconds'], 3)
        self.assertEqual(result['total_elapsed_time'], 12500)
        self.assertEqual(result['total_elapsed_time_wo_sampling'], 12000)
        self.assertEqual(result['sample_loading_time'], 500)
        self.assertIsNone(result['level_effort'][0]['sketch_len'])

    def test_existing_legacy_statistics_are_preserved(self):
        report = dict(dimension=100, sample_count=40,
                      rsrs=dict(active_samples=32, statistics=dict(
                          level_effort=[dict(time=777)], total_elapsed_time=888)))
        result = _historical_time_stats(report)
        self.assertEqual(result['level_effort'], [dict(time=777)])
        self.assertEqual(result['total_elapsed_time'], 888)
        self.assertEqual(result['report_completeness'], 'complete')


if __name__ == '__main__':
    unittest.main()
