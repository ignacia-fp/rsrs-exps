from pathlib import Path

from rsrs_experiments.calibration import calibrated_blas_threads, run_calibration


def test_calibration_writes_profile(tmp_path: Path):
    profile = run_calibration(
        tmp_path / "profile.json",
        sizes=(16,),
        max_threads=1,
        repeats=1,
    )
    assert profile["schema_version"] == 1
    assert profile["calibration"]["sizes"] == [16]
    assert len(profile["measurements"]) == 4
    assert (tmp_path / "profile.json").exists()
    threads, metadata = calibrated_blas_threads(
        tmp_path / "profile.json", kernel="qr", size=16, fallback=3
    )
    if profile["thread_control_supported"]:
        assert threads == 1
        assert metadata["applied"] is True
    else:
        assert threads == 3
        assert metadata["applied"] is False
    threads, metadata = calibrated_blas_threads(
        tmp_path / "profile.json",
        kernel="qr",
        size=16,
        fallback=3,
        allow_unverified_backend=True,
    )
    assert threads == 1
    expected_mode = "verified" if profile["thread_control_supported"] else "empirical"
    assert metadata["verification_mode"] == expected_mode
