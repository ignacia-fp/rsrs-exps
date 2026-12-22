"""A cleaned temporary workspace must not trigger new old-prefix matvecs."""
from dataclasses import replace
import numpy as np
import pytest
from rsrs_experiments.sampling import ParallelSamplingConfig,sample_operator
from rsrs_experiments.cache import export_hdf5_cache


@pytest.mark.parametrize('variant',['real_nonsymmetric','complex_nonsymmetric'])
@pytest.mark.parametrize('hdf5_only',[False,True])
def test_cleaned_scratch_extension_reuses_committed_raw_prefix(tmp_path,variant,hdf5_only):
    config=ParallelSamplingConfig(operator=dict(operator_type='biegrid_'+variant,
        parameters=dict(cells_per_axis=4)),sample_count=11,output=tmp_path/'raw',
        workspace=tmp_path/'scratch',batch_size=6,workers=1,seed=31,
        symmetry='nonsymmetric',warmup=False,store_test_matrices=False)
    initial=sample_operator(config)
    old={k:np.array(v) for k,v in initial.cache.arrays(sketches_only=True).items()}
    if hdf5_only:export_hdf5_cache(initial.cache,remove_arrays=True)
    assert not (tmp_path/'scratch/chunks').exists()
    extended=sample_operator(replace(config,sample_count=18))
    assert extended.report['sampling_profile']['generated_rows']==7
    for name,value in old.items():np.testing.assert_array_equal(extended.cache.arrays(sketches_only=True)[name][:11],value)
    if hdf5_only:export_hdf5_cache(extended.cache,remove_arrays=True)
    again=sample_operator(replace(config,sample_count=24))
    assert again.report['sampling_profile']['generated_rows']==6
    for name,value in old.items():np.testing.assert_array_equal(again.cache.arrays(sketches_only=True)[name][:11],value)
