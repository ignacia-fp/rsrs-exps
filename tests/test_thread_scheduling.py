import json

from rsrs_experiments.thread_scheduling import LevelWork, plan_thread_schedule


def test_fixed_policy_is_legacy_choice(tmp_path):
    profile = {
        "thread_control_supported": True,
        "measurements": [
            {"kernel": "qr", "size": 128, "blas_threads": 1, "seconds": 1.0},
            {"kernel": "qr", "size": 128, "blas_threads": 2, "seconds": 0.6},
        ],
    }
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    choices = plan_thread_schedule(
        [LevelWork(1, 4, 128)],
        policy="fixed",
        available_cores=8,
        fixed_rayon_threads=4,
        fixed_blas_threads=1,
        profile_path=path,
    )
    assert (choices[0].rayon_threads, choices[0].blas_threads) == (4, 1)


def test_adaptive_policy_uses_idle_cores(tmp_path):
    profile = {
        "thread_control_supported": True,
        "measurements": [
            {"kernel": "qr", "size": 128, "blas_threads": 1, "seconds": 1.0},
            {"kernel": "qr", "size": 128, "blas_threads": 2, "seconds": 0.4},
            {"kernel": "qr", "size": 128, "blas_threads": 4, "seconds": 0.2},
        ],
    }
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    choices = plan_thread_schedule(
        [LevelWork(1, 1, 128)],
        policy="adaptive",
        available_cores=8,
        fixed_rayon_threads=8,
        fixed_blas_threads=1,
        profile_path=path,
    )
    assert choices[0].rayon_threads == 1
    assert choices[0].blas_threads == 4


def test_unverified_adaptive_falls_back_to_fixed(tmp_path):
    profile = {
        "thread_control_supported": False,
        "measurements": [
            {"kernel": "qr", "size": 128, "blas_threads": 4, "seconds": 0.1}
        ],
    }
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    choices = plan_thread_schedule(
        [LevelWork(1, 1, 128)],
        policy="adaptive",
        available_cores=8,
        fixed_rayon_threads=2,
        fixed_blas_threads=1,
        profile_path=path,
    )
    assert choices[0].policy == "fixed"
