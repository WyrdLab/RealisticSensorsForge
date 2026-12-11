"""Console mode prints the resolution RS writes: ``resolution: {width, height}``.

Until 2026-10-26 the scenecapture and depth consoles, and the lane template
create_analysis writes, read ``resolution_x``/``resolution_y`` -- keys no RS
writer has ever produced (capture-input contract §4a; ``git log -S`` over the
plugin's Source finds none) -- so the resolution line never printed.
"""
import pytest

from rsforge import create_analysis
from rsforge.depth import console as depth_console
from rsforge.scenecapture import console as sc_console

CFG = {"resolution": {"width": 1024, "height": 768}, "capture_source": 2,
       "depth_config": {"min_depth": 0, "max_depth": 500,
                        "scale_mode": "EDepthScaleMode::Linear"}}


@pytest.mark.parametrize("print_config", [sc_console.print_config,
                                          depth_console.print_config],
                         ids=["scenecapture", "depth"])
def test_print_config_prints_rs_resolution(print_config, capsys):
    print_config(CFG)
    assert "Resolution: 1024x768" in capsys.readouterr().out


@pytest.mark.parametrize("print_config", [sc_console.print_config,
                                          depth_console.print_config],
                         ids=["scenecapture", "depth"])
def test_print_config_without_resolution_prints_no_resolution_line(
        print_config, capsys):
    print_config({})
    assert "Resolution" not in capsys.readouterr().out


def test_lane_template_prints_rs_resolution(capsys):
    src = create_analysis._template_console("pkg", "demo", "Demo")
    ns: dict = {}
    exec(compile(src, "<template console>", "exec"), ns)
    ns["print_config"]({"sensor_name": "S", **CFG})
    assert "Resolution: 1024x768" in capsys.readouterr().out
