"""Protect cache immutability, scientific settings and explicit cleanup scope."""
import json
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from prepare_irene_refresh import prepare_sweep, prepare_f16, write, snapshot_cache
from irene_refresh_cleanup import relocate


def fixture_sweep(tmp_path):
    previous = tmp_path / 'previous'
    old = previous / 'experiments/planner-union64/sweep'
    paths = []
    for memory in ('legacy', 'full_width', 'compact'):
        for backend in ('blas1', 'mixed1', 'mixed_adaptive', 'mixed_level_schedule'):
            profile = old / 'profiles' / (backend + '.json')
            write(profile, {'backend': backend})
            for rep in (1, 2, 3):
                out = old / 'results' / (memory + '-' + backend) / ('rep-' + str(rep))
                path = out / 'input-case.json'
                write(path, dict(name=memory + '-' + backend, output=str(out),
                    environment={'RSRS_EXPERIMENT_SCHEDULING_PROFILE': str(profile)},
                    sampling=dict(target=0, sample_use='level_budget', load_count=1668),
                    rsrs=dict(rank={'type': 'tolerance_with_minimum_rank', 'tolerance': .01},
                        sampling=dict(sample_use='level_budget', ram_workspace_policy=memory),
                        threads=dict(rayon_threads=64), least_squares='lu'),
                    execution={'sample_handoff': 'sketches'}))
                paths.append(str(path))
    (old / 'cases.txt').write_text('\n'.join(paths) + '\n')
    return previous, paths


def test_sweep_preserves_36_scientific_anchors_and_separates_full_cache(tmp_path):
    previous, anchors = fixture_sweep(tmp_path)
    root = tmp_path / 'refresh'
    jobs = prepare_sweep(root, previous)
    assert len(jobs) == 44
    for old_path, new_path in zip(anchors, jobs[:36]):
        old, new = [json.loads(Path(p).read_text()) for p in (old_path, new_path)]
        assert old['rsrs'] == new['rsrs']
        assert old['sampling'] == {k: v for k, v in new['sampling'].items() if k != 'auto_extend'}
        assert new['sampling']['auto_extend'] is False
        assert new['execution']['checkpoint_directory'] is None
    for path in jobs[36:]:
        case = json.loads(Path(path).read_text())
        assert case['sampling']['sample_use'] == 'full_cache'
        assert case['rsrs']['sampling']['sample_use'] == 'full_cache'
        assert case['sampling']['load_count'] == 1668
    assert prepare_sweep(root, previous) == jobs
    manifest = json.loads((root / 'sweep/manifest.json').read_text())
    assert manifest['initial_case_count'] + manifest['planned_winner_repeats'] == 48


def test_configuration_overwrite_is_rejected(tmp_path):
    path = tmp_path / 'case.json'
    write(path, {'tolerance': 1e-2})
    with pytest.raises(ValueError, match='refusing to change'):
        write(path, {'tolerance': 1e-4})


def test_cleanup_keeps_scientific_data_and_runtime_paths(tmp_path):
    old, scratch = tmp_path / 'old', tmp_path / 'scratch'
    runtime = old / 'build/release/examples/solver'
    runtime.parent.mkdir(parents=True)
    runtime.write_bytes(b'preserved executable'); runtime.chmod(0o755)
    vendor = old / 'vendor/dependency/.cargo-checksum.json'
    vendor.parent.mkdir(parents=True); vendor.write_text('{}')
    scientific = old / 'experiments/cache.h5'
    scientific.parent.mkdir(); scientific.write_bytes(b'irreplaceable scientific data')
    assert all(r['status'] == 'audited' for r in relocate(old, scratch))
    assert not runtime.is_symlink()
    assert all(r['status'] == 'relocated_and_verified' for r in relocate(old, scratch, apply=True))
    assert (old / 'build').is_symlink() and (old / 'vendor').is_symlink()
    assert runtime.read_bytes() == b'preserved executable'
    assert scientific.read_bytes() == b'irreplaceable scientific data'
    assert all(r['status'] == 'already_linked' for r in relocate(old, scratch, apply=True))


def test_cleanup_rejects_unknown_directory(tmp_path):
    (tmp_path / 'old/build').mkdir(parents=True)
    with pytest.raises(ValueError, match='unrecognized'):
        relocate(tmp_path / 'old', tmp_path / 'scratch', apply=True)


def test_raw_cache_snapshot_is_independent_and_immutable(tmp_path):
    h5py = pytest.importorskip('h5py')
    source, target = tmp_path / 'source', tmp_path / 'scratch/frozen'
    source.mkdir(); target.parent.mkdir()
    manifest = dict(sample_count=6, dimension=4)
    (source / 'manifest.json').write_text(json.dumps(manifest))
    (source / 'points.npy').write_bytes(b'points')
    with h5py.File(source / 'samples.h5', 'w') as f:
        for family in ('y', 'z'):
            f.create_dataset('sketches/' + family + '/real', shape=(6, 4), dtype='f8')
    assert snapshot_cache(source, target) == manifest
    assert (source / 'samples.h5').stat().st_ino != (target / 'samples.h5').stat().st_ino
    assert snapshot_cache(source, target) == manifest
    (source / 'manifest.json').write_text(json.dumps(dict(sample_count=12, dimension=4)))
    with pytest.raises(ValueError, match='frozen cache already differs'):
        snapshot_cache(source, target)


def test_f16_historical_options_are_normalized_before_workspace_changes(tmp_path, monkeypatch):
    import prepare_irene_refresh as module
    from rsrs_experiments.runner import _native_rsrs_configuration
    previous, root = tmp_path/'old', tmp_path/'new'
    producer = previous/'experiments/f16wt-tolerances-depth7'
    cases=[]
    for tolerance in (1e-2,1e-4,1e-6):
        out=producer/str(tolerance)
        write(out/'rsrs_report.json', dict(status='complete'))
        cases.append(dict(name=str(tolerance),output=str(out),sampling={},environment={},
            rsrs=dict(tol_id=tolerance,tol_null=1e-12,tol_ext_near=1e-12,tol_diag_ext=1e-12,
                near_block_extraction_method='Cholesky',diag_block_extraction_method='Cholesky',
                reuse_worker_workspaces=False,tile_scheduling_policy='memory_first',
                maximum_batch_workspace_bytes=512*2**20,tree=dict(max_tree_depth=7),
                threads=dict(factorization_threads=64,apply_threads=64)),
            execution={},diagnostics=dict(gmres={})))
    write(producer/'bundle.json',dict(cases=cases))
    frozen=tmp_path/'scratch/f16wt-raw-frozen'
    write(frozen/'manifest.json',dict(sample_count=9060,dimension=78690))
    monkeypatch.setenv('RSRS_REFRESH_BUILD_ROOT',str(frozen.parent))
    monkeypatch.setattr(module,'snapshot_cache',lambda source,target:json.loads((target/'manifest.json').read_text()))
    chosen=root/'chosen.json'
    write(chosen,dict(environment=dict(RSRS_EXPERIMENT_SCHEDULING_PROFILE='profile.json'),
        rsrs=dict(threads=dict(rayon_threads_by_level=[64,64,32,16,8,4]))))
    write(root/'sweep/selected.json',dict(case=str(chosen)))
    jobs=prepare_f16(root,previous)
    for old,path in zip(cases,jobs):
        new=json.loads(Path(path).read_text());native,_=_native_rsrs_configuration(new['rsrs'])
        before,_=_native_rsrs_configuration(old['rsrs'])
        for name in ('rank','tree','null_space','near_extraction','diagonal_extraction','near_pivot','diagonal_pivot'):
            assert native[name]==before[name]
        assert native['sampling']['reuse_worker_workspaces'] is True
        assert native['sampling']['tile_scheduling_policy']=='parallelism_first'
        assert native['sampling']['maximum_batch_workspace_bytes']==4*2**30
        assert native['sampling']['ram_workspace_policy']=='compact'
        assert new['sampling']['load_count']==9060 and new['sampling']['auto_extend'] is False
        assert new['execution']['checkpoint_frequency']=='final'
        assert new['execution']['working_directory'] is None
        assert native['threads']['rayon_threads']==64


def test_sweep_selection_requires_repeated_valid_candidates(tmp_path):
    from run_irene_refresh_sweep import winners
    rows=[]
    for strategy,times in [('fast-once',[.1]),('repeated',[1.,1.1,1.2])]:
        rows.extend(dict(group='fullcache',strategy=strategy,eligible=True,
            native_peak_bytes=2**30,factor_seconds=t) for t in times)
    assert winners(tmp_path,rows,minimum_repetitions=3)[0]['strategy']=='repeated'
    rows[-1]['eligible']=False
    with pytest.raises(ValueError,match='passed numerical'):
        winners(tmp_path,rows,minimum_repetitions=3)


def test_double_frequency_mesh_refinement_preserves_oriented_surface(tmp_path):
    import numpy as np
    from rsrs_experiments.geometries import write_msh2
    from calibrate_irene_refresh_fmm import doubled_mesh
    vertices=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype=float)*.04
    triangles=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
    mesh=tmp_path/'source.msh'
    write_msh2(mesh,vertices,triangles,np.ones(4,dtype=int),np.ones(4,dtype=int))
    target,report=doubled_mesh(tmp_path/'calibration',dict(operator=dict(parameters=dict(grid=str(mesh),kappa=1.7391304347826089))))
    assert report['minimum_edge_ppwl']>=40*(1-1e-12)
    assert report['boundary_edges']==report['nonmanifold_edges']==0
    assert report['normal_convention']=='outward'
    assert report['signed_volume']==pytest.approx(.04**3/6)
    assert report['wavenumber']==pytest.approx(2*1.7391304347826089)
    assert doubled_mesh(tmp_path/'calibration',dict(operator=dict(parameters=dict(grid=str(mesh),kappa=1.7391304347826089))))[0]==target
