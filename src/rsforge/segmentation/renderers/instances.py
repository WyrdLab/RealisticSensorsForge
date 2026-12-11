"""Per-instance mask and crop renderers."""
import cv2
import numpy as np
from pathlib import Path

from rsforge.segmentation.core.data import load_frame, decode_semantic, decode_instance


def render_instance_mask(sensor_dir: str, iid: int, frame_number: int,
                         output_path: Path, instance_dir: str):
    """Write one instance's binary mask (white on black) for one frame.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    iid : int
        The instance id.
    frame_number : int
        The frame number.
    output_path : Path
        The PNG to write.
    instance_dir : str
        The instance subfolder.

    Returns
    -------
    None
        Nothing; writes nothing when the frame's PNG is absent.
    """
    img = load_frame(sensor_dir, frame_number, instance_dir)
    if img is None:
        return
    _, instance_ids = decode_instance(img)
    mask = (instance_ids == iid).astype(np.uint8) * 255
    cv2.imwrite(str(output_path), mask)


def render_instance_crop(sensor_dir: str, iid: int, frame_number: int,
                         output_path: Path, class_colors: dict,
                         semantic_dir: str, instance_dir: str, padding: int = 10):
    """Write a padded crop of the class-coloured frame around one instance.

    Draws a 1px white outer boundary around the instance mask.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    iid : int
        The instance id.
    frame_number : int
        The frame number.
    output_path : Path
        The PNG to write.
    class_colors : dict
        ``{class_id: (r, g, b)}``, 0-255.
    semantic_dir : str
        The class-id subfolder.
    instance_dir : str
        The instance subfolder.
    padding : int
        Pixels added on each side, clipped to the image. Default 10.

    Returns
    -------
    None
        Nothing; writes nothing when either PNG is absent or the instance is
        not in the frame.
    """
    sem_img = load_frame(sensor_dir, frame_number, semantic_dir)
    ins_img = load_frame(sensor_dir, frame_number, instance_dir)
    if sem_img is None or ins_img is None:
        return

    class_ids_map = decode_semantic(sem_img)
    _, instance_ids = decode_instance(ins_img)
    h, w = instance_ids.shape

    mask = instance_ids == iid
    if not np.any(mask):
        return

    # Colorize semantic image
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cid in np.unique(class_ids_map):
        cmask = class_ids_map == cid
        rgb[cmask] = class_colors.get(int(cid), (128, 128, 128))

    # 1px outer boundary: dilated mask minus original mask
    mask_u8 = mask.astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(mask_u8, kernel, iterations=1)
    boundary = dilated - mask_u8
    rgb[boundary > 0] = (255, 255, 255)

    # Tight crop with padding
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    # Expand for boundary + padding
    rmin = max(0, rmin - padding)
    rmax = min(h - 1, rmax + padding)
    cmin = max(0, cmin - padding)
    cmax = min(w - 1, cmax + padding)

    crop = rgb[rmin:rmax + 1, cmin:cmax + 1]
    cv2.imwrite(str(output_path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
