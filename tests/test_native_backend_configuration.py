import pytest
from rsrs_experiments.configuration import compile_case
from rsrs_experiments.runner import _sampling_symmetry_for_rsrs


def test_backend_choice_survives_compile_and_can_differ_for_sampling():
    c=compile_case(dict(operator='regularized_helmholtz_fmm',
        operator_parameters=dict(points_path='sphere.npy',wavenumber=2.3),
        sample_cache='raw', fmm_backend='tetraleaf',sampling_operator_parameters=dict(fmm_backend='kifmm')))
    assert c['operator']['parameters']['fmm_backend']=='tetraleaf'
    assert c['sampling_operator']['parameters']['fmm_backend']=='kifmm'


def test_backend_choice_does_not_change_default_or_planner():
    c=compile_case(dict(operator='regularized_laplace_fmm',
        sample_cache='raw',operator_parameters=dict(points_path='sphere.npy')))
    assert 'fmm_backend' not in c['operator']['parameters']
    assert c['rsrs']['planner_backend']=='bempp'


def test_non_fmm_operator_rejects_backend_choice():
    with pytest.raises(ValueError,match='supported'):
        compile_case(dict(operator=0,fmm_backend='tetraleaf'))


@pytest.mark.parametrize('mode,expected', [('general','nonsymmetric'),
    ('symmetric','symmetric'),('hermitian','hermitian')])
def test_auto_sketch_families_follow_rsrs_algebra(mode,expected):
    assert _sampling_symmetry_for_rsrs('auto',mode)==expected
    assert _sampling_symmetry_for_rsrs('nonsymmetric',mode)=='nonsymmetric'


@pytest.mark.parametrize('storage', ['json', 'segments'])
def test_snapshot_storage_is_execution_only_and_resume_compatible(storage):
    from rsrs_experiments.runner import (
        _process_environment_for_rsrs, _without_workspace_settings)
    env = _process_environment_for_rsrs({}, {'factor_snapshot_format': storage})
    assert env['RSRS_CHECKPOINT_FORMAT'] == storage
    before = {'execution': {'factor_snapshot_format': 'json'}, 'rank': 16}
    after = {'execution': {'factor_snapshot_format': storage}, 'rank': 16}
    assert _without_workspace_settings(before) == _without_workspace_settings(after)


def test_snapshot_storage_rejects_unknown_format():
    from rsrs_experiments.runner import _process_environment_for_rsrs
    with pytest.raises(ValueError, match='factor_snapshot_format'):
        _process_environment_for_rsrs({}, {'factor_snapshot_format': 'other'})


@pytest.mark.parametrize('policy', ['serial', 'auto', 'planned'])
def test_apply_commit_policy_is_execution_only(policy):
    from rsrs_experiments.runner import (
        _process_environment_for_rsrs, _without_workspace_settings)
    assert _process_environment_for_rsrs({}, {'apply_commit_policy': policy})[
        'RSRS_EXPERIMENT_APPLY_COMMIT'] == policy
    before = {'execution': {'apply_commit_policy': 'serial'}, 'rank': 16}
    after = {'execution': {'apply_commit_policy': policy}, 'rank': 16}
    assert _without_workspace_settings(before) == _without_workspace_settings(after)


def test_apply_commit_policy_default_is_memory_conservative():
    from rsrs_experiments.runner import _process_environment_for_rsrs
    assert _process_environment_for_rsrs({}, {})['RSRS_EXPERIMENT_APPLY_COMMIT'] == 'serial'
    with pytest.raises(ValueError, match='apply_commit_policy'):
        _process_environment_for_rsrs({}, {'apply_commit_policy': 'other'})
