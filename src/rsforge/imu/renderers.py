# imu/renderers.py
"""Plot renderers for IMU analysis."""
import numpy as np
from pathlib import Path


def _theme(dark: bool = True):
    if dark:
        return dict(fig_fc='#1a1a1a', ax_fc='#1a1a1a', text='white',
                    label='gray', grid_alpha=0.2, panel_fc='#252525')
    return dict(fig_fc='#ffffff', ax_fc='#ffffff', text='black',
                label='#333333', grid_alpha=0.3, panel_fc='#f5f5f5')


def _style(ax, t):
    ax.spines['bottom'].set_color(t['label'])
    ax.spines['left'].set_color(t['label'])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=t['grid_alpha'], color=t['label'])


ACCEL_COLORS = ['#cc4444', '#44cc44', '#4488cc']  # X, Y, Z
GYRO_COLORS = ['#ff8844', '#44ccaa', '#8866cc']


def render_accel_timeseries(derived: dict, output_path: Path,
                            dark: bool = True, dpi: int = 150):
    """Plot the three accelerometer axes (m/s²) against time (s).

    Parameters
    ----------
    derived : dict
        As returned by :func:`~rsforge.imu.core.compute_derived`.
    output_path : Path
        The PNG to write.
    dark : bool
        Dark theme (the default) or light.
    dpi : int
        Plot resolution. Default 150.
    """
    import matplotlib.pyplot as plt

    t = _theme(dark)
    ts = derived["timestamp_s"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), facecolor=t['fig_fc'], sharex=True)
    fig.suptitle('Accelerometer', color=t['text'], fontsize=12, fontweight='bold')

    for i, (ax, axis_name) in enumerate(zip(axes, ['X', 'Y', 'Z'])):
        ax.set_facecolor(t['ax_fc'])
        ax.plot(ts, derived["accel"][:, i], color=ACCEL_COLORS[i], linewidth=0.8)
        ax.set_ylabel(f'{axis_name} (m/s²)', color=t['label'], fontsize=9)
        ax.tick_params(colors=t['label'])
        ax.axhline(0, color=t['label'], linewidth=0.3, alpha=0.5)
        _style(ax, t)

    axes[-1].set_xlabel('Time (s)', color=t['label'])
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


def render_gyro_timeseries(derived: dict, output_path: Path,
                           dark: bool = True, dpi: int = 150):
    """Plot the three gyroscope axes (rad/s) against time (s).

    Parameters
    ----------
    derived : dict
        As returned by :func:`~rsforge.imu.core.compute_derived`.
    output_path : Path
        The PNG to write.
    dark : bool
        Dark theme (the default) or light.
    dpi : int
        Plot resolution. Default 150.
    """
    import matplotlib.pyplot as plt

    t = _theme(dark)
    ts = derived["timestamp_s"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), facecolor=t['fig_fc'], sharex=True)
    fig.suptitle('Gyroscope', color=t['text'], fontsize=12, fontweight='bold')

    for i, (ax, axis_name) in enumerate(zip(axes, ['X', 'Y', 'Z'])):
        ax.set_facecolor(t['ax_fc'])
        ax.plot(ts, derived["gyro"][:, i], color=GYRO_COLORS[i], linewidth=0.8)
        ax.set_ylabel(f'{axis_name} (rad/s)', color=t['label'], fontsize=9)
        ax.tick_params(colors=t['label'])
        ax.axhline(0, color=t['label'], linewidth=0.3, alpha=0.5)
        _style(ax, t)

    axes[-1].set_xlabel('Time (s)', color=t['label'])
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


def render_magnitude_timeseries(derived: dict, output_path: Path,
                                dark: bool = True, dpi: int = 150):
    """Plot the acceleration and angular-velocity magnitudes against time.

    The acceleration panel shows the total magnitude and the dynamic one
    (gravity estimate removed), m/s²; the other, the gyroscope's, rad/s.

    Parameters
    ----------
    derived : dict
        As returned by :func:`~rsforge.imu.core.compute_derived`.
    output_path : Path
        The PNG to write.
    dark : bool
        Dark theme (the default) or light.
    dpi : int
        Plot resolution. Default 150.
    """
    import matplotlib.pyplot as plt

    t = _theme(dark)
    ts = derived["timestamp_s"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), facecolor=t['fig_fc'], sharex=True)

    ax1.set_facecolor(t['ax_fc'])
    ax1.plot(ts, derived["accel_mag"], color='#4488cc', linewidth=0.8, label='Total')
    ax1.plot(ts, derived["dynamic_mag"], color='#cc4444', linewidth=0.8,
             alpha=0.7, label='Dynamic')
    ax1.set_ylabel('Acceleration (m/s²)', color=t['label'])
    ax1.set_title('Acceleration Magnitude', color=t['text'], fontsize=11)
    ax1.tick_params(colors=t['label'])
    ax1.legend(fontsize=7, facecolor=t['ax_fc'], edgecolor=t['label'], labelcolor=t['text'])
    _style(ax1, t)

    ax2.set_facecolor(t['ax_fc'])
    ax2.plot(ts, derived["gyro_mag"], color='#8866cc', linewidth=0.8)
    ax2.set_ylabel('Angular velocity (rad/s)', color=t['label'])
    ax2.set_xlabel('Time (s)', color=t['label'])
    ax2.set_title('Angular Velocity Magnitude', color=t['text'], fontsize=11)
    ax2.tick_params(colors=t['label'])
    _style(ax2, t)

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


def render_frequency_spectrum(derived: dict, output_path: Path,
                              dark: bool = True, dpi: int = 150):
    """Plot the amplitude spectrum of each accelerometer and gyroscope axis.

    Per axis: ``|rfft(x - mean(x))| / n``, in the axis's unit (m/s² or
    rad/s), against frequency (Hz) from the median sample rate, on a log
    scale; the DC bin is left out. The rate is taken as uniform.

    Parameters
    ----------
    derived : dict
        As returned by :func:`~rsforge.imu.core.compute_derived`.
    output_path : Path
        The PNG to write.
    dark : bool
        Dark theme (the default) or light.
    dpi : int
        Plot resolution. Default 150.

    Returns
    -------
    bool
        False, and nothing written, with fewer than 16 samples or a
        sample rate that is not positive; True otherwise.
    """
    import matplotlib.pyplot as plt

    t = _theme(dark)
    n = derived["n_samples"]
    sr = derived["sample_rate"]
    if n < 16 or sr <= 0:
        # Caller logs the skip (imu#8): too few samples for a meaningful FFT,
        # or sample rate could not be derived.
        return False

    freqs = np.fft.rfftfreq(n, d=1.0 / sr)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), facecolor=t['fig_fc'], sharex=True)

    for ax, data_key, colors, title, ylabel in [
        (ax1, "accel", ACCEL_COLORS, 'Accelerometer Spectrum', 'm/s²'),
        (ax2, "gyro", GYRO_COLORS, 'Gyroscope Spectrum', 'rad/s'),
    ]:
        ax.set_facecolor(t['ax_fc'])
        arr = derived[data_key]
        for i, (axis, color) in enumerate(zip(['X', 'Y', 'Z'], colors)):
            signal = arr[:, i] - np.mean(arr[:, i])
            fft_mag = np.abs(np.fft.rfft(signal)) / n
            ax.plot(freqs[1:], fft_mag[1:], color=color, linewidth=0.8, alpha=0.8, label=axis)
        ax.set_ylabel(f'Amplitude ({ylabel})', color=t['label'])
        ax.set_title(title, color=t['text'], fontsize=11)
        ax.tick_params(colors=t['label'])
        ax.legend(fontsize=7, facecolor=t['ax_fc'], edgecolor=t['label'], labelcolor=t['text'])
        ax.set_yscale('log')
        _style(ax, t)

    ax2.set_xlabel('Frequency (Hz)', color=t['label'])
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    return True


def render_jerk(derived: dict, output_path: Path,
                dark: bool = True, dpi: int = 150):
    """Plot jerk, the rate of change of acceleration (m/s³), against time.

    One panel with the three axes, one with the magnitude.

    Parameters
    ----------
    derived : dict
        As returned by :func:`~rsforge.imu.core.compute_derived`.
    output_path : Path
        The PNG to write.
    dark : bool
        Dark theme (the default) or light.
    dpi : int
        Plot resolution. Default 150.
    """
    import matplotlib.pyplot as plt

    t = _theme(dark)
    ts = derived["timestamp_s"]
    jerk = derived["jerk"]
    jerk_mag = derived["jerk_mag"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), facecolor=t['fig_fc'], sharex=True)

    # 3-axis jerk
    ax1.set_facecolor(t['ax_fc'])
    for i, (axis, color) in enumerate(zip(['X', 'Y', 'Z'], ACCEL_COLORS)):
        ax1.plot(ts, jerk[:, i], color=color, linewidth=0.6, alpha=0.8, label=axis)
    ax1.axhline(0, color=t['label'], linewidth=0.3, alpha=0.5)
    ax1.set_ylabel('Jerk (m/s³)', color=t['label'])
    ax1.set_title('Jerk (dAccel/dt)', color=t['text'], fontsize=11)
    ax1.tick_params(colors=t['label'])
    ax1.legend(fontsize=7, facecolor=t['ax_fc'], edgecolor=t['label'], labelcolor=t['text'])
    _style(ax1, t)

    # Jerk magnitude
    ax2.set_facecolor(t['ax_fc'])
    ax2.plot(ts, jerk_mag, color='#cc6688', linewidth=0.7)
    ax2.fill_between(ts, jerk_mag, alpha=0.2, color='#cc6688')
    ax2.set_ylabel('|Jerk| (m/s³)', color=t['label'])
    ax2.set_xlabel('Time (s)', color=t['label'])
    ax2.set_title('Jerk Magnitude', color=t['text'], fontsize=11)
    ax2.tick_params(colors=t['label'])
    _style(ax2, t)

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


def render_trajectory_2d(derived: dict, output_path: Path,
                         dark: bool = True, dpi: int = 150):
    """Plot the dead-reckoned X / Y position (m), coloured by time.

    NOTE: Drifts heavily — useful for motion pattern visualization, not
    navigation. X and Y are BODY-frame axes: ``compute_derived`` integrates
    without rotating, so the path is meaningful only while the body does
    not rotate.

    Parameters
    ----------
    derived : dict
        As returned by :func:`~rsforge.imu.core.compute_derived`.
    output_path : Path
        The PNG to write.
    dark : bool
        Dark theme (the default) or light.
    dpi : int
        Plot resolution. Default 150.
    """
    import matplotlib.pyplot as plt

    t = _theme(dark)
    pos = derived["position"]

    # Use X and Y axes (body frame X=forward, Y=lateral for typical IMU)
    x = pos[:, 0]
    y = pos[:, 1]

    fig, ax = plt.subplots(figsize=(7, 7), facecolor=t['fig_fc'])
    ax.set_facecolor(t['ax_fc'])

    # Color by time
    ts = derived["timestamp_s"]
    colors = plt.cm.viridis(ts / max(ts[-1], 1e-9))
    for i in range(1, len(x)):
        ax.plot(x[i - 1:i + 1], y[i - 1:i + 1], color=colors[i], linewidth=1)

    # Mark start and end
    ax.plot(x[0], y[0], 'o', color='#44cc44', markersize=8, label='Start', zorder=5)
    ax.plot(x[-1], y[-1], 's', color='#cc4444', markersize=8, label='End', zorder=5)

    displacement = np.linalg.norm(pos[-1] - pos[0])
    ax.set_xlabel('X position (m)', color=t['label'])
    ax.set_ylabel('Y position (m)', color=t['label'])
    ax.set_title(f'Dead Reckoning Trajectory (displacement: {displacement:.3f} m)',
                 color=t['text'], fontsize=11)
    ax.tick_params(colors=t['label'])
    ax.set_aspect('equal', adjustable='datalim')
    ax.legend(fontsize=8, facecolor=t['ax_fc'], edgecolor=t['label'], labelcolor=t['text'])
    _style(ax, t)

    # Colorbar for time
    sm = plt.cm.ScalarMappable(cmap='viridis',
                                norm=plt.Normalize(vmin=ts[0], vmax=ts[-1]))
    cbar = plt.colorbar(sm, ax=ax, shrink=0.8, label='Time (s)')
    cbar.ax.yaxis.label.set_color(t['label'])
    cbar.ax.tick_params(colors=t['label'])

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


def render_summary_composite(derived: dict, stats: dict, output_path: Path,
                             dark: bool = True, dpi: int = 150):
    """Write the 2x3 ``_summary.png`` composite.

    Accelerometer, gyroscope, acceleration magnitudes, jerk magnitude, the
    dead-reckoned trajectory, and a text panel of the headline statistics.

    Parameters
    ----------
    derived : dict
        As returned by :func:`~rsforge.imu.core.compute_derived`.
    stats : dict
        As returned by :func:`~rsforge.imu.core.compute_stats`.
    output_path : Path
        The PNG to write.
    dark : bool
        Dark theme (the default) or light.
    dpi : int
        Plot resolution. Default 150.
    """
    import matplotlib.pyplot as plt

    t = _theme(dark)
    ts = derived["timestamp_s"]
    n = derived["n_samples"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), facecolor=t['fig_fc'])
    fig.suptitle(f'IMU Summary: {n} samples, {stats["duration_s"]:.2f}s',
                 fontsize=14, color=t['text'], fontweight='bold', y=0.98)

    # [0,0] Accel 3-axis
    ax = axes[0, 0]
    ax.set_facecolor(t['ax_fc'])
    for i, (axis, color) in enumerate(zip(['X', 'Y', 'Z'], ACCEL_COLORS)):
        ax.plot(ts, derived["accel"][:, i], color=color, linewidth=0.7, label=axis)
    ax.set_xlabel('Time (s)', color=t['label'])
    ax.set_ylabel('m/s²', color=t['label'])
    ax.set_title('Accelerometer', color=t['text'], fontsize=11)
    ax.tick_params(colors=t['label'])
    ax.legend(fontsize=6, facecolor=t['ax_fc'], edgecolor=t['label'], labelcolor=t['text'])
    _style(ax, t)

    # [0,1] Gyro 3-axis
    ax = axes[0, 1]
    ax.set_facecolor(t['ax_fc'])
    for i, (axis, color) in enumerate(zip(['X', 'Y', 'Z'], GYRO_COLORS)):
        ax.plot(ts, derived["gyro"][:, i], color=color, linewidth=0.7, label=axis)
    ax.set_xlabel('Time (s)', color=t['label'])
    ax.set_ylabel('rad/s', color=t['label'])
    ax.set_title('Gyroscope', color=t['text'], fontsize=11)
    ax.tick_params(colors=t['label'])
    ax.legend(fontsize=6, facecolor=t['ax_fc'], edgecolor=t['label'], labelcolor=t['text'])
    _style(ax, t)

    # [0,2] Magnitude
    ax = axes[0, 2]
    ax.set_facecolor(t['ax_fc'])
    ax.plot(ts, derived["accel_mag"], color='#4488cc', linewidth=0.7, label='Total')
    ax.plot(ts, derived["dynamic_mag"], color='#cc4444', linewidth=0.7, alpha=0.7, label='Dynamic')
    ax.set_xlabel('Time (s)', color=t['label'])
    ax.set_ylabel('m/s²', color=t['label'])
    ax.set_title('Accel Magnitude', color=t['text'], fontsize=11)
    ax.tick_params(colors=t['label'])
    ax.legend(fontsize=6, facecolor=t['ax_fc'], edgecolor=t['label'], labelcolor=t['text'])
    _style(ax, t)

    # [1,0] Jerk magnitude
    ax = axes[1, 0]
    ax.set_facecolor(t['ax_fc'])
    ax.plot(ts, derived["jerk_mag"], color='#cc6688', linewidth=0.7)
    ax.fill_between(ts, derived["jerk_mag"], alpha=0.2, color='#cc6688')
    ax.set_xlabel('Time (s)', color=t['label'])
    ax.set_ylabel('m/s³', color=t['label'])
    ax.set_title('Jerk Magnitude', color=t['text'], fontsize=11)
    ax.tick_params(colors=t['label'])
    _style(ax, t)

    # [1,1] Trajectory XY
    ax = axes[1, 1]
    ax.set_facecolor(t['ax_fc'])
    pos = derived["position"]
    colors_map = plt.cm.viridis(ts / max(ts[-1], 1e-9))
    for i in range(1, len(pos)):
        ax.plot(pos[i - 1:i + 1, 0], pos[i - 1:i + 1, 1], color=colors_map[i], linewidth=0.8)
    ax.plot(pos[0, 0], pos[0, 1], 'o', color='#44cc44', markersize=5)
    ax.plot(pos[-1, 0], pos[-1, 1], 's', color='#cc4444', markersize=5)
    ax.set_xlabel('X (m)', color=t['label'])
    ax.set_ylabel('Y (m)', color=t['label'])
    ax.set_title('Dead Reckoning', color=t['text'], fontsize=11)
    ax.tick_params(colors=t['label'])
    ax.set_aspect('equal', adjustable='datalim')
    _style(ax, t)

    # [1,2] Stats panel
    ax = axes[1, 2]
    ax.set_facecolor(t['panel_fc'])
    ax.axis('off')

    grav = stats["gravity_estimate"]
    stats_text = (
        f"IMU SUMMARY\n"
        f"{'—' * 30}\n\n"
        f"Samples:        {stats['n_samples']}\n"
        f"Sample rate:    {stats['sample_rate_hz']:.1f} Hz\n"
        f"Duration:       {stats['duration_s']:.3f} s\n\n"
        f"Gravity est:    ({grav[0]:.3f}, {grav[1]:.3f}, {grav[2]:.3f})\n"
        f"Gravity mag:    {stats['gravity_magnitude']:.4f} m/s²\n\n"
        f"Dyn accel avg:  {stats['dynamic_mag_mean']:.4f} m/s²\n"
        f"Dyn accel max:  {stats['dynamic_mag_max']:.4f} m/s²\n"
        f"Gyro avg:       {stats['gyro_mag_mean']:.6f} rad/s\n\n"
        f"Jerk avg:       {stats['jerk_mag_mean']:.4f} m/s³\n"
        f"Jerk max:       {stats['jerk_mag_max']:.4f} m/s³\n"
        f"DR displace:    {stats['dead_reckoning_displacement_m']:.4f} m\n"
    )
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            color=t['text'], linespacing=1.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
