"""Tier-1 guards for channel attachment: visibility, aggregation, failure modes.

Synthetic scene: camera at origin (+X forward, identity pose), 64x64, fx=fy=32,
cx=cy=32. Depth map reads 700 cm everywhere except the centre pixel (500 cm).
Gaussian A sits ON the 500 cm surface; B is BEHIND it (900); C floats in front
(300). Only A may receive samples.
"""
import numpy as np

from rsforge.splat import channels as ch

CAM = {"fx": 32.0, "fy": 32.0, "cx": 32.0, "cy": 32.0, "width": 64, "height": 64}
XYZ = np.array([[500.0, 0.0, 0.0],    # A: on-surface
                [900.0, 0.0, 0.0],    # B: occluded
                [300.0, 0.0, 0.0]])   # C: floater


def _depth():
    d = np.full((64, 64), 700.0, dtype=np.float32)
    d[32, 32] = 500.0
    return d


def test_visible_mask_occlusion_and_floaters():
    vis = ch.visible_mask(XYZ, _depth(), np.eye(4), CAM)
    assert vis.tolist() == [True, False, False]


def test_visible_mask_flipped_pose_can_fail():
    """The guard CAN fail on a pose bug (mind rule): flip the camera 180°."""
    flipped = np.diag([-1.0, -1.0, 1.0, 1.0])
    vis = ch.visible_mask(XYZ, _depth(), flipped, CAM)
    assert not vis.any()                       # everything behind the flipped camera


def test_visible_mask_stale_pose_depth_corrupts():
    """Why pairing never falls back to nearest-timestamp (spec §5): a depth map
    captured from a camera moved +50 cm in Y yields WRONG visibility for A."""
    moved = np.eye(4)
    moved[3, 1] = 50.0                          # UE row-vector: translation in row 3
    vis_stale = ch.visible_mask(XYZ, _depth(), moved, CAM)
    assert not vis_stale[0]                     # A wrongly judged invisible


def test_continuous_aggregate_mean_std_count():
    agg = ch.ContinuousAggregate(3, 1)
    agg.add(np.array([0, 0, 1]), np.array([40.0, 44.0, 10.0]))
    mean, std, count = agg.result()
    assert np.allclose(mean[:2, 0], [42.0, 10.0])
    assert np.allclose(std[0, 0], 2.0)
    assert count.tolist() == [2, 1, 0]


def test_continuous_aggregate_ignores_non_finite_samples():
    agg = ch.ContinuousAggregate(2, 1)
    agg.add(np.array([0, 0, 1]), np.array([40.0, np.nan, np.inf]))
    mean, std, count = agg.result()
    assert count.tolist() == [1, 0]          # NaN/inf samples never counted
    assert np.isfinite(mean).all()
    assert mean[0, 0] == 40.0


def test_categorical_aggregate_votes_and_argmax():
    agg = ch.CategoricalAggregate(2)
    agg.add(np.array([0, 0, 0, 1]), np.array([4, 4, 14, 1], dtype=np.uint8))
    out = agg.result()
    assert out["class_ids"].tolist() == [1, 4, 14]
    assert out["argmax_class"].tolist() == [4, 1]         # majority per gaussian
    assert out["count"].tolist() == [3, 1]
    assert np.allclose(out["confidence"], [2 / 3, 1.0])


def test_sample_frame_reads_the_projected_pixel():
    img = np.full((64, 64), 20.0, dtype=np.float32)
    img[32, 32] = 42.0
    vis = ch.visible_mask(XYZ, _depth(), np.eye(4), CAM)
    idx, vals = ch.sample_frame(XYZ, img, np.eye(4), CAM, vis)
    assert idx.tolist() == [0] and np.allclose(vals, [42.0])


from pathlib import Path

FIX = Path(__file__).resolve().parent / "fixtures" / "captures"


def test_run_channels_simplescene(tmp_path):
    from rsforge.splat import seed
    seed.run_seed(FIX / "SimpleScene", tmp_path / "s", voxel_cm=20.0, stride=4)
    rec = ch.run_channels(FIX / "SimpleScene", tmp_path / "s" / "seed.ply",
                          tmp_path / "c")
    # rgb pairs frames {1,2,3}; thermal pairs {2,3} and skips 4 (no partner);
    # class pairs nothing (seg frames 10-12 vs depth 1-3) -> skip report pins it
    chans = rec["channels"]
    assert chans["rgb"]["frames_paired"] == 3
    assert chans["thermal"]["frames_paired"] == 2
    assert chans["thermal"]["frames_skipped"] == 1
    assert chans["class"]["frames_paired"] == 0
    assert chans["class"]["frames_skipped"] == 3
    for name in ("rgb", "thermal"):
        assert (tmp_path / "c" / "channels" / f"{name}.npz").is_file()
        assert chans[name]["coverage"] > 0.0
    thermal = np.load(tmp_path / "c" / "channels" / "thermal.npz")
    sampled = thermal["count"] > 0
    assert np.isfinite(thermal["mean"][sampled]).all()
    assert rec["report"]["thermal"]["overall"] is not None
    assert np.isfinite(rec["report"]["thermal"]["overall"])
    assert (tmp_path / "c" / "channels_manifest.json").is_file()
    assert (tmp_path / "c" / "splat_channels_summary.json").is_file()
    assert (tmp_path / "c" / "channel_report.json").is_file()
    assert rec["geometry_fingerprint"]["count"] > 0


def test_run_channels_fingerprint_mismatch_fails_loud(tmp_path):
    import numpy as np
    import pytest
    from rsforge.splat.gaussians import write_gaussian_ply
    write_gaussian_ply(tmp_path / "other.ply", np.zeros((2, 3), dtype=np.float32))
    from rsforge.splat import seed
    seed.run_seed(FIX / "SimpleScene", tmp_path / "s", voxel_cm=20.0, stride=4)
    rec = ch.run_channels(FIX / "SimpleScene", tmp_path / "s" / "seed.ply", tmp_path / "c")
    # consuming the manifest against DIFFERENT geometry must raise
    from rsforge.splat.gaussians import check_fingerprint, read_gaussian_ply
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        check_fingerprint(read_gaussian_ply(tmp_path / "other.ply")["xyz"],
                          rec["geometry_fingerprint"])


def test_bake_and_extract(tmp_path):
    import numpy as np
    from rsforge.splat import seed
    from rsforge.splat.gaussians import read_gaussian_ply
    seed.run_seed(FIX / "SimpleScene", tmp_path / "s", voxel_cm=20.0, stride=4)
    ch.run_channels(FIX / "SimpleScene", tmp_path / "s" / "seed.ply", tmp_path / "c")
    baked = ch.bake_channel(tmp_path / "s" / "seed.ply", tmp_path / "c", "thermal",
                            tmp_path / "c" / "baked_thermal.ply")
    assert baked["baked"] == "thermal"
    out = read_gaussian_ply(tmp_path / "c" / "baked_thermal.ply")
    assert len(out["xyz"]) == baked["count"]

    # extraction: guaranteed-fail on a class the fixture pairing never assigned
    import pytest
    with pytest.raises(ValueError, match="no gaussians"):
        ch.extract_class(tmp_path / "s" / "seed.ply", tmp_path / "c", 250,
                         tmp_path / "c" / "class250.ply")


def test_bake_rejects_stale_sidecars(tmp_path):
    """Fingerprint guard end-to-end: bake against the WRONG geometry must raise."""
    import numpy as np
    import pytest
    from rsforge.splat import seed
    from rsforge.splat.gaussians import write_gaussian_ply
    seed.run_seed(FIX / "SimpleScene", tmp_path / "s", voxel_cm=20.0, stride=4)
    ch.run_channels(FIX / "SimpleScene", tmp_path / "s" / "seed.ply", tmp_path / "c")
    write_gaussian_ply(tmp_path / "other.ply", np.zeros((3, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        ch.bake_channel(tmp_path / "other.ply", tmp_path / "c", "thermal",
                        tmp_path / "x.ply")
