# lidar/viewer.py
"""Interactive 3D LiDAR viewer. Reads processed data when available."""
import argparse
import os
import sys
import types
from collections.abc import Callable

import numpy as np

from rsforge.lidar.core.data import (
    OUTPUT_DIR, discover_frames, discover_processed_frames,
    load_frame, load_processed_frame, resolve_data_source,
)
from rsforge.lidar.core.transforms import (
    get_world_transform, transform_points, get_sensor_position,
)

try:
    import open3d as o3d
    HAS_O3D = True
except ImportError:
    HAS_O3D = False


# ============================================================================
# Color Mapping
# ============================================================================

CLASS_COLORS = np.array([
    [0.5, 0.5, 0.5],     # 0: unlabeled
    [0.12, 0.47, 0.71],  # 1
    [1.0, 0.5, 0.05],    # 2
    [0.17, 0.63, 0.17],  # 3
    [0.84, 0.15, 0.16],  # 4
    [0.58, 0.4, 0.74],   # 5
    [0.55, 0.34, 0.29],  # 6
    [0.89, 0.47, 0.76],  # 7
    [0.5, 0.5, 0.0],     # 8
    [0.09, 0.75, 0.81],  # 9
    [1.0, 0.73, 0.0],    # 10
    [0.0, 0.5, 0.0],     # 11
    [0.0, 0.0, 0.8],     # 12
    [0.8, 0.0, 0.0],     # 13
    [0.6, 0.6, 0.0],     # 14
    [0.0, 0.6, 0.6],     # 15
    [0.6, 0.0, 0.6],     # 16
    [1.0, 0.6, 0.6],     # 17
    [0.6, 1.0, 0.6],     # 18
    [0.6, 0.6, 1.0],     # 19
], dtype=np.float64)

COLOR_MODES = ['intensity', 'height', 'class', 'range', 'rgb']


def colorize(points_xyz: np.ndarray, intensity: np.ndarray,
             labels: np.ndarray | None, mode: str,
             colors_rgb: np.ndarray | None = None):
    """Colour points for display in one of :data:`COLOR_MODES`.

    ``intensity``: a blue-to-yellow ramp of intensity clipped to 0-1.
    ``height``: z scaled over this cloud, blue-green-red (grey when flat).
    ``range``: distance from the origin over its maximum, green to red (grey
    when all are at the origin). ``class``: :data:`CLASS_COLORS` by the
    lower 16 bits of the label, modulo 20. ``rgb``: ``colors_rgb`` / 255.
    ``class`` without labels, ``rgb`` without colours and any other mode
    fall back to ``intensity``.

    Parameters
    ----------
    points_xyz : np.ndarray
        (N, 3) points.
    intensity : np.ndarray
        (N,) intensities.
    labels : np.ndarray | None
        (N,) labels, or None.
    mode : str
        The colour mode.
    colors_rgb : np.ndarray | None
        (N, 3) uint8 colours, or None. Default None.

    Returns
    -------
    np.ndarray
        (N, 3) float64 RGB in [0, 1].
    """
    N = len(intensity)

    if mode == 'rgb' and colors_rgb is not None:
        return colors_rgb.astype(np.float64) / 255.0

    if mode == 'intensity':
        t = intensity.clip(0, 1)
        r = np.clip(1.5 * t - 0.5, 0, 1)
        g = np.clip(2.0 * t - 0.3, 0, 1) * 0.8
        b = np.clip(1.0 - 2.0 * t, 0, 1) * 0.8 + 0.2 * t
        return np.column_stack([r, g, b])

    elif mode == 'height':
        z = points_xyz[:, 2]
        zr = z.max() - z.min()
        if zr < 1e-6:
            return np.full((N, 3), 0.5)
        t = (z - z.min()) / zr
        r = np.clip(2.0 * t - 0.5, 0, 1)
        g = np.clip(1.0 - 2.0 * np.abs(t - 0.5), 0, 1)
        b = np.clip(1.5 - 2.0 * t, 0, 1)
        return np.column_stack([r, g, b])

    elif mode == 'range':
        rng = np.linalg.norm(points_xyz, axis=1)
        if rng.max() < 1e-6:
            return np.full((N, 3), 0.5)
        t = rng / rng.max()
        r = np.clip(2.0 * t, 0, 1)
        g = np.clip(2.0 - 2.0 * t, 0, 1)
        b = np.full(N, 0.1)
        return np.column_stack([r, g, b])

    elif mode == 'class':
        if labels is None:
            return colorize(points_xyz, intensity, None, 'intensity')
        ids = (labels & 0xFFFF).astype(int)
        return CLASS_COLORS[ids % len(CLASS_COLORS)]

    # Fallback (including 'rgb' without color data)
    return colorize(points_xyz, intensity, labels, 'intensity')


# ============================================================================
# Interactive Viewer
# ============================================================================

class LiDARViewer:
    """An Open3D window that steps through LiDAR frames.

    Constructing it loads the start frame and opens the window; :meth:`run`
    shows it. Keys: SPACE play or pause, Right / Left step, A accumulate, W
    world space, C next colour mode, T trajectory, R fit the camera, P
    screenshot (``<output_dir>/screenshots/lidar_NNNNNN_<mode>.png``), = and
    - point size. Needs Open3D.

    Parameters
    ----------
    base_path : str
        The LiDAR sensor folder: the window title, and the default output.
    frames : list[tuple[int, str | int]]
        ``(id, reference)`` per frame, handed to ``frame_loader``.
    frame_loader : Callable[[int, str | int], dict]
        Loads one frame in the shape
        :func:`~rsforge.lidar.core.data.load_frame` gives.
    start_idx : int
        The position in ``frames`` to start at. Default 0.
    color_mode : str
        One of :data:`COLOR_MODES` (:func:`colorize`). Default ``intensity``.
    accumulate : bool
        Keep the frames shown so far on screen. Default False.
    world_space : bool
        Place each frame by its metadata's transform (identity without
        metadata, as for processed frames). Default False.
    window_size : int
        With ``accumulate``, the most frames kept; 0 keeps all. Default 0.
    point_size : float
        Default 2.0.
    show_trajectory : bool
        Draw the sensor's path, which moves only in world space. Default True.
    output_dir : str | None
        Where screenshots go. Default None, ``<base_path>/analysis``.
    """

    def __init__(self, base_path: str, frames: list[tuple[int, str | int]],
                 frame_loader: Callable[[int, str | int], dict], start_idx: int = 0,
                 color_mode: str = 'intensity', accumulate: bool = False,
                 world_space: bool = False, window_size: int = 0,
                 point_size: float = 2.0, show_trajectory: bool = True,
                 output_dir: str | None = None):
        self.base_path = base_path
        self.output_dir = output_dir or os.path.join(base_path, OUTPUT_DIR)
        self.frames = frames          # list of (id, path_or_num)
        self.frame_loader = frame_loader  # callable(id, path) -> data dict
        self.frame_idx = start_idx
        self.color_mode = color_mode
        self.accumulate = accumulate
        self.world_space = world_space
        self.window_size = window_size
        self.point_size = point_size
        self.show_trajectory = show_trajectory
        self.playing = False
        self.play_fps = 10.0

        self.accum_xyz = []
        self.accum_intensity = []
        self.accum_labels = []
        self.accum_colors = []
        self.trajectory_positions = []

        self.vis = o3d.visualization.VisualizerWithKeyCallback()
        self.pcd = o3d.geometry.PointCloud()
        self.trajectory_line = o3d.geometry.LineSet()
        self.sensor_marker = o3d.geometry.TriangleMesh.create_sphere(radius=0.15)
        self.sensor_marker.paint_uniform_color([1.0, 0.3, 0.3])

        self._populate_pcd(self.frame_idx)
        self._setup()

    def _load_current(self):
        fid, fref = self.frames[self.frame_idx]
        return self.frame_loader(fid, fref)

    def _populate_pcd(self, frame_idx):
        data = self._load_current()
        if data.get('points') is None:
            return

        pts = data['points']
        xyz_local = pts[:, :3].astype(np.float64)
        intensity = pts[:, 3]
        labels = data.get('labels')
        colors_rgb = data.get('colors')  # (N,3) uint8 from processed
        meta = data.get('metadata')

        if self.world_space:
            T = get_world_transform(meta)
            xyz_display = transform_points(xyz_local, T)
            if not np.all(np.isfinite(xyz_display)):
                print("\n  WARNING: NaN/inf after transform, using local coords")
                xyz_display = xyz_local
        else:
            xyz_display = xyz_local

        if self.accumulate:
            self.accum_xyz.append(xyz_display)
            self.accum_intensity.append(intensity)
            self.accum_labels.append(labels)
            self.accum_colors.append(colors_rgb)

            if self.window_size > 0 and len(self.accum_xyz) > self.window_size:
                self.accum_xyz = self.accum_xyz[-self.window_size:]
                self.accum_intensity = self.accum_intensity[-self.window_size:]
                self.accum_labels = self.accum_labels[-self.window_size:]
                self.accum_colors = self.accum_colors[-self.window_size:]

            all_xyz = np.vstack(self.accum_xyz)
            all_int = np.concatenate(self.accum_intensity)
            all_lab = None
            if any(lab is not None for lab in self.accum_labels):
                all_lab = np.concatenate([
                    lab if lab is not None else np.zeros(x.shape[0], dtype=np.uint32)
                    for x, lab in zip(self.accum_xyz, self.accum_labels)
                ])
            all_col = None
            if any(c is not None for c in self.accum_colors):
                all_col = np.vstack([
                    c if c is not None else np.full((x.shape[0], 3), 128, dtype=np.uint8)
                    for x, c in zip(self.accum_xyz, self.accum_colors)
                ])

            vis_colors = colorize(all_xyz, all_int, all_lab, self.color_mode, all_col)
            self.pcd.points = o3d.utility.Vector3dVector(all_xyz)
            self.pcd.colors = o3d.utility.Vector3dVector(vis_colors)
        else:
            self.accum_xyz.clear()
            self.accum_intensity.clear()
            self.accum_labels.clear()
            self.accum_colors.clear()

            vis_colors = colorize(xyz_display, intensity, labels, self.color_mode, colors_rgb)
            self.pcd.points = o3d.utility.Vector3dVector(xyz_display)
            self.pcd.colors = o3d.utility.Vector3dVector(vis_colors)

        sensor_pos = get_sensor_position(meta) if self.world_space else np.zeros(3)
        if sensor_pos is not None:
            self.sensor_marker.translate(
                sensor_pos - np.asarray(self.sensor_marker.get_center()), relative=True)
            self.trajectory_positions.append(sensor_pos.copy())

        self._update_trajectory_line()
        self._print_status()

    def _update_trajectory_line(self):
        if self.show_trajectory and len(self.trajectory_positions) >= 2:
            traj = np.array(self.trajectory_positions)
            lines = [[i, i + 1] for i in range(len(traj) - 1)]
            n_lines = len(lines)
            line_colors = [[0.2 + 0.8 * i / max(n_lines - 1, 1),
                            0.6,
                            0.2 + 0.6 * (1.0 - i / max(n_lines - 1, 1))]
                           for i in range(n_lines)]
            self.trajectory_line.points = o3d.utility.Vector3dVector(traj)
            self.trajectory_line.lines = o3d.utility.Vector2iVector(lines)
            self.trajectory_line.colors = o3d.utility.Vector3dVector(line_colors)
        else:
            self.trajectory_line.points = o3d.utility.Vector3dVector(np.zeros((0, 3)))
            self.trajectory_line.lines = o3d.utility.Vector2iVector(np.zeros((0, 2), dtype=int))

    def _setup(self):
        self.vis.create_window(
            window_name=f"LiDAR \u2014 {os.path.basename(self.base_path)}",
            width=1400, height=800)

        self.vis.register_key_callback(ord(' '), self._on_space)
        self.vis.register_key_callback(262, self._on_right)
        self.vis.register_key_callback(263, self._on_left)
        self.vis.register_key_callback(ord('A'), self._on_toggle_accumulate)
        self.vis.register_key_callback(ord('W'), self._on_toggle_world)
        self.vis.register_key_callback(ord('C'), self._on_cycle_color)
        self.vis.register_key_callback(ord('T'), self._on_toggle_trajectory)
        self.vis.register_key_callback(ord('R'), self._on_fit)
        self.vis.register_key_callback(ord('P'), self._on_screenshot)
        self.vis.register_key_callback(ord('='), self._on_bigger)
        self.vis.register_key_callback(45, self._on_smaller)

        self.vis.add_geometry(self.pcd)
        self.vis.add_geometry(self.trajectory_line)
        self.vis.add_geometry(self.sensor_marker)

        opt = self.vis.get_render_option()
        opt.point_size = self.point_size
        opt.background_color = np.array([0.08, 0.08, 0.12])
        opt.line_width = 3.0

        self.vis.reset_view_point(True)
        self._fit_camera()

    def _update_frame(self):
        self._populate_pcd(self.frame_idx)
        self.vis.update_geometry(self.pcd)
        self.vis.update_geometry(self.trajectory_line)
        self.vis.update_geometry(self.sensor_marker)

    def _fit_camera(self):
        if len(self.pcd.points) == 0:
            return
        bbox = self.pcd.get_axis_aligned_bounding_box()
        ctr = self.vis.get_view_control()
        ctr.set_lookat(bbox.get_center())
        ctr.set_front([0.3, 0.0, -0.95])
        ctr.set_up([0.0, 0.0, 1.0])
        extent = np.asarray(bbox.get_max_bound()) - np.asarray(bbox.get_min_bound())
        max_ext = max(extent) if max(extent) > 0.1 else 10.0
        ctr.set_zoom(min(0.7, 5.0 / max_ext) if max_ext > 0 else 0.3)

    def _print_status(self, extra=""):
        fid, _ = self.frames[self.frame_idx]
        n_pts = len(self.pcd.points)
        n_frames = len(self.accum_xyz) if self.accumulate else 1
        mode = "\u25b6" if self.playing else "\u23f8"
        w = "world" if self.world_space else "local"
        acc = f" acc={n_frames}f" if self.accumulate else ""
        print(f"\r  {mode} {fid:06d} [{self.frame_idx+1}/{len(self.frames)}] "
              f"| {n_pts:,} pts | {self.color_mode} | {w}{acc} {extra}     ",
              end='', flush=True)

    # Key callbacks
    def _on_space(self, vis):
        self.playing = not self.playing
        self._print_status()
        return False

    def _on_right(self, vis):
        if self.frame_idx + 1 < len(self.frames):
            self.frame_idx += 1
            self._update_frame()
        return True

    def _on_left(self, vis):
        if self.frame_idx > 0:
            self.frame_idx -= 1
            self._update_frame()
        return True

    def _on_toggle_accumulate(self, vis):
        self.accumulate = not self.accumulate
        if not self.accumulate:
            self.accum_xyz.clear()
            self.accum_intensity.clear()
            self.accum_labels.clear()
            self.accum_colors.clear()
        print(f"\n  Accumulate: {'ON' if self.accumulate else 'OFF'}")
        self._update_frame()
        return True

    def _on_toggle_world(self, vis):
        self.world_space = not self.world_space
        self.accum_xyz.clear()
        self.accum_intensity.clear()
        self.accum_labels.clear()
        self.accum_colors.clear()
        self.trajectory_positions.clear()
        print(f"\n  World space: {'ON' if self.world_space else 'OFF'}")
        self._update_frame()
        self._fit_camera()
        return True

    def _on_toggle_trajectory(self, vis):
        self.show_trajectory = not self.show_trajectory
        print(f"\n  Trajectory: {'ON' if self.show_trajectory else 'OFF'}")
        self._update_trajectory_line()
        self.vis.update_geometry(self.trajectory_line)
        return True

    def _on_cycle_color(self, vis):
        i = COLOR_MODES.index(self.color_mode)
        self.color_mode = COLOR_MODES[(i + 1) % len(COLOR_MODES)]
        print(f"\n  Color: {self.color_mode}")
        self._update_frame()
        return True

    def _on_fit(self, vis):
        self._fit_camera()
        return True

    def _on_screenshot(self, vis):
        out_dir = os.path.join(self.output_dir, 'screenshots')
        os.makedirs(out_dir, exist_ok=True)
        fid, _ = self.frames[self.frame_idx]
        path = os.path.join(out_dir, f'lidar_{fid:06d}_{self.color_mode}.png')
        vis.capture_screen_image(path, do_render=True)
        print(f"\n  Screenshot: {path}")
        return False

    def _on_bigger(self, vis):
        self.point_size = min(15.0, self.point_size + 0.5)
        vis.get_render_option().point_size = self.point_size
        return True

    def _on_smaller(self, vis):
        self.point_size = max(0.5, self.point_size - 0.5)
        vis.get_render_option().point_size = self.point_size
        return True

    def run(self):
        """Show the window until it is closed.

        While playing it steps at ``play_fps`` and stops at the last frame.
        """
        import time

        print("\nControls:")
        print("  SPACE=play  \u2190\u2192=step  A=accumulate  W=world-space  "
              "C=color  T=trajectory  R=fit  P=screenshot")
        print()

        last_t = time.time()
        while True:
            if not self.vis.poll_events():
                break
            self.vis.update_renderer()

            if self.playing:
                now = time.time()
                if now - last_t >= 1.0 / self.play_fps:
                    if self.frame_idx < len(self.frames) - 1:
                        self._on_right(self.vis)
                    else:
                        self.playing = False
                    last_t = now

        self.vis.destroy_window()
        print()


# ============================================================================
# Offline Render
# ============================================================================

def render_frames_offline(frames: list[tuple[int, str | int]],
                          frame_loader: Callable[[int, str | int], dict],
                          out_dir: str, color_mode: str = 'intensity',
                          world_space: bool = False, accumulate: bool = False,
                          window_size: int = 0, width: int = 1400, height: int = 800):
    """Render each frame to a PNG in a hidden Open3D window.

    Writes ``<out_dir>/<id:06d>.png`` per frame that has points (others are
    skipped); the camera is set once, at the first such frame, and kept.
    ``world_space`` places each frame by its metadata's transform (identity
    without metadata). With ``accumulate`` every frame so far is drawn, but
    without labels (the FIXME below), so ``class`` falls back to intensity.

    Parameters
    ----------
    frames : list[tuple[int, str | int]]
        ``(id, reference)`` per frame, handed to ``frame_loader``.
    frame_loader : Callable[[int, str | int], dict]
        Loads one frame, as for :class:`LiDARViewer`.
    out_dir : str
        Where the PNGs go; created if absent.
    color_mode : str
        One of :data:`COLOR_MODES`. Default ``intensity``.
    world_space : bool
        Default False.
    accumulate : bool
        Default False.
    window_size : int
        With ``accumulate``, the most frames kept; 0 keeps all. Default 0.
    width : int
        Image width, px. Default 1400.
    height : int
        Image height, px. Default 800.

    Returns
    -------
    str
        ``out_dir``.
    """
    os.makedirs(out_dir, exist_ok=True)

    vis = o3d.visualization.Visualizer()
    vis.create_window(width=width, height=height, visible=False)

    pcd = o3d.geometry.PointCloud()
    vis.add_geometry(pcd)

    opt = vis.get_render_option()
    opt.point_size = 2.0
    opt.background_color = np.array([0.08, 0.08, 0.12])

    # FIXME: accum_lab is never filled or read. The accumulate branch below
    # colours with labels=None, so --render/--video --accumulate --color class
    # draws intensity colours (LiDARViewer._populate_pcd accumulates labels).
    accum_xyz, accum_int, accum_lab, accum_col = [], [], [], []  # noqa: F841
    camera_set = False

    for i, (fid, fref) in enumerate(frames):
        data = frame_loader(fid, fref)
        if data.get('points') is None:
            continue

        pts = data['points']
        xyz = pts[:, :3].astype(np.float64)
        intensity = pts[:, 3]
        labels = data.get('labels')
        colors_rgb = data.get('colors')

        if world_space:
            xyz = transform_points(xyz, get_world_transform(data.get('metadata')))

        if accumulate:
            accum_xyz.append(xyz)
            accum_int.append(intensity)
            accum_col.append(colors_rgb)
            if window_size > 0 and len(accum_xyz) > window_size:
                accum_xyz = accum_xyz[-window_size:]
                accum_int = accum_int[-window_size:]
                accum_col = accum_col[-window_size:]
            all_xyz = np.vstack(accum_xyz)
            all_int = np.concatenate(accum_int)
            all_col = None
            if any(c is not None for c in accum_col):
                all_col = np.vstack([
                    c if c is not None else np.full((x.shape[0], 3), 128, dtype=np.uint8)
                    for x, c in zip(accum_xyz, accum_col)
                ])
            vis_colors = colorize(all_xyz, all_int, None, color_mode, all_col)
            pcd.points = o3d.utility.Vector3dVector(all_xyz)
            pcd.colors = o3d.utility.Vector3dVector(vis_colors)
        else:
            vis_colors = colorize(xyz, intensity, labels, color_mode, colors_rgb)
            pcd.points = o3d.utility.Vector3dVector(xyz)
            pcd.colors = o3d.utility.Vector3dVector(vis_colors)

        vis.update_geometry(pcd)

        if not camera_set and len(pcd.points) > 0:
            vis.reset_view_point(True)
            ctr = vis.get_view_control()
            ctr.set_front([0.3, 0.0, -0.95])
            ctr.set_up([0.0, 0.0, 1.0])
            ctr.set_zoom(0.4)
            camera_set = True

        vis.poll_events()
        vis.update_renderer()

        path = os.path.join(out_dir, f'{fid:06d}.png')
        vis.capture_screen_image(path, do_render=True)
        print(f"\r  Rendered {i+1}/{len(frames)}: {path}     ", end='', flush=True)

    vis.destroy_window()
    print(f"\n  Done: {out_dir}")
    return out_dir


# ============================================================================
# Main Entry Point
# ============================================================================

def run_view(args: argparse.Namespace | types.SimpleNamespace):
    """Run the view sub-command: an interactive viewer, or PNG / MP4 renders.

    Shows processed frames when the process step's manifest and ``.npz``
    files exist (unless ``--raw``), else the raw frames. With processed,
    colorized data and ``--color`` left at ``intensity``, ``args.color`` is
    set to ``rgb``. ``--max-frames`` keeps the first N; ``--frame`` picks the
    interactive start (the first frame when it is not found). ``--render``
    writes PNGs to ``<output>/renders/`` (:func:`render_frames_offline`);
    ``--video`` also encodes them with ffmpeg to
    ``renders/lidar_playback.mp4`` and prints that path whether or not ffmpeg
    succeeded (the FIXME below). Exits 1 without Open3D, or when the path or
    the frames are missing.

    Parameters
    ----------
    args : argparse.Namespace | types.SimpleNamespace
        The sub-command's arguments: ``path``, ``output`` (default
        ``<path>/analysis``), ``raw``, ``color``, ``max_frames``, ``frame``,
        ``render``, ``video``, ``fps``, ``accumulate``, ``world``, ``window``,
        ``point_size`` and ``no_trajectory``.

    Returns
    -------
    None
        Nothing; the outcome is the window or the renders, and the exit
        status.
    """
    if not HAS_O3D:
        print("ERROR: Open3D required: pip install open3d")
        sys.exit(1)

    base_path = args.path
    if not os.path.isdir(base_path):
        print(f"ERROR: {base_path} not found")
        sys.exit(1)

    # Resolve output root (honors -o like the other subcommands; lidar#5)
    output_dir = getattr(args, 'output', None) or os.path.join(base_path, OUTPUT_DIR)

    # Resolve data source
    source_type, proc_info = resolve_data_source(
        base_path, output_dir=output_dir, prefer_raw=args.raw)

    if source_type == 'processed':
        proc_frames = discover_processed_frames(output_dir)
        if proc_frames:
            frames = proc_frames  # list of (id, filepath)

            def frame_loader(fid, fref):
                return load_processed_frame(fref)

            steps = [k for k, v in proc_info.items() if v is True]
            label = f"processed ({', '.join(steps)})"

            # Default to rgb color mode if colorized
            if proc_info.get('colorize') and args.color == 'intensity':
                args.color = 'rgb'
        else:
            source_type = 'raw'

    if source_type == 'raw':
        raw_frames = discover_frames(base_path)
        if not raw_frames:
            print(f"ERROR: No frames in {base_path}")
            sys.exit(1)
        frames = [(fn, fn) for fn in raw_frames]

        def frame_loader(fid, fref):
            return load_frame(base_path, fid)

        label = "raw"

    if args.max_frames:
        frames = frames[:args.max_frames]

    print(f"LiDAR Viewer \u2014 {len(frames)} frames ({label})")

    # Diagnostic: first frame
    fid, fref = frames[0]
    first = frame_loader(fid, fref)
    if first.get('points') is not None:
        pts = first['points']
        extra = ""
        if first.get('colors') is not None:
            extra = ", colorized"
        print(f"  First frame: {pts.shape[0]} points, "
              f"xyz range: [{pts[:,:3].min():.2f}, {pts[:,:3].max():.2f}]{extra}")

    start_idx = 0
    if args.frame is not None:
        for i, (fid, _) in enumerate(frames):
            if fid == args.frame:
                start_idx = i
                break

    # Render modes
    if args.video or args.render:
        out_dir = os.path.join(output_dir, 'renders')

        render_dir = render_frames_offline(
            frames, frame_loader, out_dir,
            color_mode=args.color, world_space=args.world,
            accumulate=args.accumulate, window_size=args.window)

        if args.video:
            import shutil
            import subprocess
            if not shutil.which('ffmpeg'):
                print("ERROR: ffmpeg not found. PNGs saved to renders/")
                return
            video_path = os.path.join(render_dir, 'lidar_playback.mp4')
            # FIXME: the return code is not checked and ffmpeg's output is
            # captured, so a failed encode still prints "Video:". It fails, for
            # one, when the first frame id is above 4: the image2 demuxer looks
            # for a start number in 0-4 only.
            subprocess.run([
                'ffmpeg', '-y', '-framerate', str(int(args.fps)),
                '-i', os.path.join(render_dir, '%06d.png'),
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
                video_path
            ], capture_output=True)
            print(f"  Video: {video_path}")
        return

    # Interactive viewer
    viewer = LiDARViewer(
        base_path=base_path,
        frames=frames,
        frame_loader=frame_loader,
        start_idx=start_idx,
        color_mode=args.color,
        accumulate=args.accumulate,
        world_space=args.world,
        window_size=args.window,
        point_size=args.point_size,
        show_trajectory=not args.no_trajectory,
        output_dir=output_dir,
    )
    viewer.play_fps = args.fps
    viewer.run()
