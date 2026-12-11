# rsforge

Toolkit that consumes Realistic Sensors C++ capture output through per-sensor
lanes and fuses their published results. This glossary holds the project's
agreed vocabulary; definitions of record for structures live in
`docs/contracts/capture-input.md`.

## Language

**Stream**:
A folder of per-frame files (one file per frame number) that the viewer can
display — e.g. `raw/`, `rgb_PosX/`, `raw_colorized/`. The unit the results
viewer loads, toggles, and syncs; it need not belong to a recognized sensor.
_Avoid_: channel (reserved for pixel channels), method subfolder

**Sensor folder**:
A directory containing `sensor_config.json` (capture-input contract §4a). To
the viewer it is an autoload convenience: point at one and its streams load
together with kind-specific display knowledge attached.
_Avoid_: scene_config folder, sensor dir (in prose)

**Viewer session**:
The set of streams currently loaded in the results viewer — their sync policy
and view state, held as one serializable descriptor. Not a capture Session
(a recording's folder, Lane Doctrine §0); always qualify which is meant.
_Avoid_: session (unqualified, near viewer topics), workspace

**Kind**:
The canonical sensor classification derived from `sensor_config.json`'s
`sensor_type` by `common.sensor_discovery` — dvs, depth, imu, lidar, flow,
segmentation, thermal, scenecapture, scenecapturecube. The raw value is a bare
name in new captures (`RGBCamera`, `RGBCubeCamera`, `DepthCamera`) and a
prefixed one in old captures (`ESensorType::RGBCamera` for both RGB and cube,
`ESensorType::RGBDepthCamera`); capture-input contract §4a lists both.
_Avoid_: sensor type (the raw `sensor_type` strings), modality

**Lane**:
One sensor kind's processing pipeline inside rsforge, conforming to the Lane
Doctrine; lanes import `common/` only.
_Avoid_: module, pipeline
