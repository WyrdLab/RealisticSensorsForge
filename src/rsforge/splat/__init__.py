"""Export a RealisticSensors capture into Gaussian-splat trainer inputs.

The capture already publishes everything 3D Gaussian Splatting needs as ground
truth (posed RGB + LiDAR cloud), so this lane skips Structure-from-Motion and
feeds known poses directly. It emits two interchange formats from one capture:

  * a **COLMAP** manual sparse model (``cameras.txt`` / ``images.txt`` /
    ``points3D.txt`` + images) — consumed by inria 3DGS, gsplat, and a
    RealityScan/PostShot path;
  * a **Nerfstudio** ``transforms.json`` — the pure gsplat/Nerfstudio path.

All coordinate math lives in ``geometry.py`` and composes on ``common.geometry``
(the validated UE↔optical chain). The world frame is right-handed metres.
"""
