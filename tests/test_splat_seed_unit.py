"""Tier-1 guards for the seeder core: exact backprojection, masking, voxel mean."""
import numpy as np

from rsforge.splat import seed


def _cam():
    return {"fx": 2.0, "fy": 2.0, "cx": 2.0, "cy": 2.0, "width": 4, "height": 4}


def test_seed_points_exact_and_masked():
    depth = np.full((4, 4), 65504.0, dtype=np.float32)   # all sky...
    depth[2, 2] = 100.0                                   # ...except one hit
    pts = seed.seed_points_from_depth(depth, _cam(), np.eye(4))
    # pixel (u=2,v=2) at planar z=100 through identity pose:
    # optical (0,0,100) -> UE cam (100,0,0) -> world (100,0,0)
    assert pts.shape == (1, 3)
    assert np.allclose(pts[0], [100.0, 0.0, 0.0])


def test_seed_points_stride():
    depth = np.full((4, 4), 100.0, dtype=np.float32)
    assert len(seed.seed_points_from_depth(depth, _cam(), np.eye(4))) == 16
    assert len(seed.seed_points_from_depth(depth, _cam(), np.eye(4), stride=2)) == 4


def test_seed_points_flipped_pose_moves_points():
    """The guard CAN fail: a flipped pose must corrupt the output (G3 lesson)."""
    depth = np.full((4, 4), 100.0, dtype=np.float32)
    flipped = np.diag([-1.0, -1.0, 1.0, 1.0])            # 180° yaw, proper rotation
    a = seed.seed_points_from_depth(depth, _cam(), np.eye(4))
    b = seed.seed_points_from_depth(depth, _cam(), flipped)
    assert not np.allclose(a, b)


def test_voxel_accumulator_mean_and_order_independence():
    acc1, acc2 = seed.VoxelAccumulator(10.0), seed.VoxelAccumulator(10.0)
    a = np.array([[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]])     # same voxel -> mean (2,2,2)
    b = np.array([[55.0, 0.0, 0.0]])                     # its own voxel
    acc1.add(a); acc1.add(b)
    acc2.add(b); acc2.add(a)
    c1, c2 = acc1.centroids_cm(), acc2.centroids_cm()
    assert np.allclose(c1, c2)                           # insertion-order independent
    assert len(c1) == 2
    assert any(np.allclose(row, [2.0, 2.0, 2.0]) for row in c1)
    assert any(np.allclose(row, [55.0, 0.0, 0.0]) for row in c1)


from pathlib import Path

FIX = Path(__file__).resolve().parent / "fixtures" / "captures"


def test_run_seed_simplescene_deterministic(tmp_path):
    r1 = seed.run_seed(FIX / "SimpleScene", tmp_path / "a", voxel_cm=20.0, stride=4)
    r2 = seed.run_seed(FIX / "SimpleScene", tmp_path / "b", voxel_cm=20.0, stride=4)
    assert r1["geometry_fingerprint"] == r2["geometry_fingerprint"]   # determinism
    assert r1["counts"]["points"] > 0
    assert r1["counts"]["frames"] == 3                    # depth frames 1..3
    assert (tmp_path / "a" / "seed.ply").is_file()
    assert (tmp_path / "a" / "splat_seed_summary.json").is_file()
    # the PLY's parsed positions match the recorded fingerprint
    from rsforge.splat.gaussians import check_fingerprint, read_gaussian_ply
    check_fingerprint(read_gaussian_ply(tmp_path / "a" / "seed.ply")["xyz"],
                      r1["geometry_fingerprint"])


def test_run_seed_no_depth_fails_loud(tmp_path):
    import pytest
    empty = tmp_path / "session"
    empty.mkdir()
    with pytest.raises(ValueError, match="no depth sensor"):
        seed.run_seed(empty, tmp_path / "out")
