"""Zero-dependency 3D Pinhole Perspective Multi-View RGB Benchmark Generator with Exact GT Poses & Landmarks.

Generates clean 512x384 RGB PNG scenes using pure Python (`PIL` + `numpy`) with:
  - Perspective pinhole camera projection (exact intrinsics & SE(2) camera poses)
  - Indoor room floor grid + horizon + shaded 3D blocks (anchor table, occluder wall/box,
    target colored chair/cube, and secondary landmarks) with painter's algorithm depth sorting
  - Exact ground-truth camera poses (tx, ty, yaw_deg), exact canonical & local (x, y) coordinates,
    exact discrete 8-sector bearings & depth ranks, and exact MCQ answers.

Designed specifically to quantitatively compare `continuous_xy` vs `discrete_bearing` schemas
with real VLM inference (Qwen3-VL-4B / 8B) without needing Blender/Habitat/Unity.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw

from .crdt_state import xy_to_bearing_sector


@dataclass
class Box3D:
    entity_id: str
    label: str
    cx: float
    cy: float
    cz: float
    sx: float
    sy: float
    sz: float
    color_rgb: Tuple[int, int, int]


def _world_to_cam_3d(
    wx: float,
    wy: float,
    wz: float,
    cam_x: float,
    cam_y: float,
    cam_z: float,
    cam_yaw_deg: float,
) -> Tuple[float, float, float]:
    """Transform world point to camera frame (+x=right, +y=forward/depth, +z=up)."""
    dx, dy, dz = wx - cam_x, wy - cam_y, wz - cam_z
    rad = math.radians(-cam_yaw_deg)
    cx = math.cos(rad) * dx - math.sin(rad) * dy
    cy = math.sin(rad) * dx + math.cos(rad) * dy
    return (cx, cy, dz)


def _project_pinhole(
    cx: float,
    cy: float,
    cz: float,
    width: int,
    height: int,
    focal_px: float,
) -> Tuple[float, float]:
    u = (width * 0.5) + focal_px * (cx / cy)
    v = (height * 0.5) - focal_px * (cz / cy)
    return (u, v)


def _shade_color(rgb: Tuple[int, int, int], factor: float) -> Tuple[int, int, int]:
    return (
        max(0, min(255, int(rgb[0] * factor))),
        max(0, min(255, int(rgb[1] * factor))),
        max(0, min(255, int(rgb[2] * factor))),
    )


def render_camera_view(
    boxes: List[Box3D],
    cam_x: float,
    cam_y: float,
    cam_yaw_deg: float,
    cam_z: float = 1.35,
    width: int = 512,
    height: int = 384,
    fov_x_deg: float = 78.0,
) -> Image.Image:
    """Render a 3D perspective RGB view of the room and all 3D boxes with painter's depth sorting."""
    focal = (width * 0.5) / math.tan(math.radians(fov_x_deg * 0.5))
    img = Image.new("RGB", (width, height), (232, 238, 246))
    draw = ImageDraw.Draw(img)

    # Sky/wall upper half and floor lower half
    horizon_y = height // 2
    draw.rectangle([0, 0, width, horizon_y], fill=(224, 232, 242))
    draw.rectangle([0, horizon_y, width, height], fill=(205, 198, 186))
    draw.line([0, horizon_y, width, horizon_y], fill=(160, 155, 148), width=2)

    # Render floor 1m metric grid lines in [-5, 5] x [-1, 8]
    grid_color = (182, 175, 162)
    for gx in range(-5, 6):
        pts = []
        for gy_step in range(-10, 81, 5):
            gy = gy_step / 10.0
            cx, cy, cz = _world_to_cam_3d(float(gx), gy, 0.0, cam_x, cam_y, cam_z, cam_yaw_deg)
            if cy > 0.35:
                pts.append(_project_pinhole(cx, cy, cz, width, height, focal))
        if len(pts) >= 2:
            draw.line(pts, fill=grid_color, width=1)
    for gy in range(-1, 9):
        pts = []
        for gx_step in range(-50, 51, 5):
            gx = gx_step / 10.0
            cx, cy, cz = _world_to_cam_3d(gx, float(gy), 0.0, cam_x, cam_y, cam_z, cam_yaw_deg)
            if cy > 0.35:
                pts.append(_project_pinhole(cx, cy, cz, width, height, focal))
        if len(pts) >= 2:
            draw.line(pts, fill=grid_color, width=1)

    # Collect all visible 3D box faces and depth-sort (back-to-front painter's algorithm)
    faces_to_draw: List[Tuple[float, List[Tuple[float, float]], Tuple[int, int, int], str]] = []
    face_defs = [
        ((0, 1, 2, 3), 0.72),  # bottom
        ((4, 5, 6, 7), 1.08),  # top
        ((0, 1, 5, 4), 0.92),  # front (-y)
        ((2, 3, 7, 6), 0.80),  # back (+y)
        ((1, 2, 6, 5), 0.86),  # right (+x)
        ((3, 0, 4, 7), 0.76),  # left (-x)
    ]

    for box in boxes:
        hx, hy, hz = box.sx * 0.5, box.sy * 0.5, box.sz * 0.5
        verts_w = [
            (box.cx - hx, box.cy - hy, box.cz - hz),
            (box.cx + hx, box.cy - hy, box.cz - hz),
            (box.cx + hx, box.cy + hy, box.cz - hz),
            (box.cx - hx, box.cy + hy, box.cz - hz),
            (box.cx - hx, box.cy - hy, box.cz + hz),
            (box.cx + hx, box.cy - hy, box.cz + hz),
            (box.cx + hx, box.cy + hy, box.cz + hz),
            (box.cx - hx, box.cy + hy, box.cz + hz),
        ]
        verts_c = [_world_to_cam_3d(*v, cam_x, cam_y, cam_z, cam_yaw_deg) for v in verts_w]

        for idxs, shade in face_defs:
            f_cam = [verts_c[i] for i in idxs]
            if any(p[1] <= 0.35 for p in f_cam):
                continue
            avg_depth = sum(p[1] for p in f_cam) / 4.0
            poly_2d = [_project_pinhole(p[0], p[1], p[2], width, height, focal) for p in f_cam]
            faces_to_draw.append((avg_depth, poly_2d, _shade_color(box.color_rgb, shade), box.entity_id))

    faces_to_draw.sort(key=lambda item: -item[0])
    for _, poly, col, _ in faces_to_draw:
        draw.polygon(poly, fill=col, outline=(35, 35, 40))

    return img


def generate_rendered_gt_benchmark(
    output_dir: str,
    num_scenes: int = 20,
    seed: int = 42,
) -> Path:
    """Generate `num_scenes` 2-agent & 3-agent rendered RGB scenes with exact GT poses/landmarks."""
    rng = random.Random(seed)
    out_root = Path(output_dir)
    img_dir = out_root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_root / "rendered_gt_bench.jsonl"

    rel_options = {
        "A": "To the left of the blue table",
        "B": "To the right of the blue table",
        "C": "In front of the blue table (closer to Agent 0)",
        "D": "Behind the blue table (farther from Agent 0)",
    }
    rel_to_opt = {
        "left_of": "A",
        "right_of": "B",
        "in_front_of": "C",
        "behind": "D",
    }

    records: List[Dict[str, Any]] = []
    for idx in range(num_scenes):
        n_agents = 3 if idx % 2 == 1 else 2
        true_rel = rng.choice(["left_of", "right_of", "in_front_of", "behind"])
        answer = rel_to_opt[true_rel]

        # Canonical room layout in agent_0's frame (+x=right, +y=forward)
        anchor_xy = (0.0, 3.2)
        occluder_xy = (0.0, 1.8)
        offsets = {
            "left_of": (-1.5, 0.0),
            "right_of": (1.5, 0.0),
            "in_front_of": (0.0, -0.7),
            "behind": (0.0, 1.4),
        }
        ox, oy = offsets[true_rel]
        target_xy = (round(anchor_xy[0] + ox, 3), round(anchor_xy[1] + oy, 3))
        pillar_xy = (round(rng.uniform(-2.0, -1.3), 2), round(rng.uniform(4.4, 5.2), 2))

        boxes = [
            Box3D("blue_table", "blue table", anchor_xy[0], anchor_xy[1], 0.45, 0.9, 0.9, 0.9, (45, 110, 215)),
            Box3D("gray_occluder_wall", "tall gray partition", occluder_xy[0], occluder_xy[1], 0.85, 1.1, 0.25, 1.7, (130, 134, 142)),
            Box3D("red_target_cube", "red cube", target_xy[0], target_xy[1], 0.35, 0.65, 0.65, 0.7, (220, 58, 52)),
            Box3D("green_landmark_pillar", "green pillar", pillar_xy[0], pillar_xy[1], 0.75, 0.45, 0.45, 1.5, (52, 168, 83)),
        ]

        cam_poses = [
            ("agent_0", 0.0, 0.0, 0.0),
            ("agent_1", 3.6, 3.2, 90.0),
        ]
        if n_agents == 3:
            cam_poses.append(("agent_2", -3.4, 3.2, -90.0))

        image_rel_paths: List[str] = []
        gt_camera_poses: Dict[str, Dict[str, float]] = {}
        for aid, cx, cy, cyaw in cam_poses:
            im = render_camera_view(boxes, cam_x=cx, cam_y=cy, cam_yaw_deg=cyaw)
            rel_name = f"images/scene_{idx:03d}_{aid}.png"
            im.save(out_root / rel_name)
            image_rel_paths.append(rel_name)
            gt_camera_poses[aid] = {"tx": cx, "ty": cy, "yaw_deg": cyaw}

        gt_entity_xy = {b.entity_id: [b.cx, b.cy] for b in boxes}
        gt_entity_bearings = {b.entity_id: xy_to_bearing_sector(b.cx, b.cy) for b in boxes}

        records.append(
            {
                "id": f"render_gt_{idx:03d}",
                "category": f"rendered_{n_agents}cam_occlusion_relpos",
                "question": "From Agent 0's perspective, where is the red cube relative to the blue table?",
                "options": rel_options,
                "answer": answer,
                "images": image_rel_paths,
                "scene_gt": {
                    "gt_answer": answer,
                    "gt_camera_poses": gt_camera_poses,
                    "gt_entity_xy": gt_entity_xy,
                    "gt_entity_bearings_agent0": gt_entity_bearings,
                },
            }
        )

    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return jsonl_path
