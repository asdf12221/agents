"""Loader for COSMIC (mair-lab/Cosmic) parquet files with deterministic stratified sampling."""

from __future__ import annotations

import base64
import io
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

COSMIC_TASKS = [
    "anchor_recognition",
    "global_counting",
    "relative_distance",
    "relative_direction",
    "cognitive_mapping",
]


@dataclass
class CosmicSample:
    sample_id: str
    task: str
    question: str
    answer: str
    options: Dict[str, str] = field(default_factory=dict)
    answerer_image_b64: str = ""  # data:image/jpeg;base64,... or file path
    helper_image_b64: str = ""
    map_image_b64: str = ""
    scene_id: str = ""
    answerer_role: int = 0
    row_index: int = -1
    question_type: str = ""
    answerer_goal: str = ""
    helper_goal: str = ""

    def images(self, agent):
        images = ((self.answerer_image_b64, self.map_image_b64) if agent == "answerer"
                  else (self.helper_image_b64,))
        return [image for image in images if image]


def _image_obj_to_data_url(img_obj: Any) -> str:
    """Convert HF Parquet image dict/bytes/PIL/path into a data URL."""
    if img_obj is None:
        return ""
    if isinstance(img_obj, str):
        if img_obj.startswith("data:image/"):
            return img_obj
        p = Path(img_obj)
        if p.exists():
            raw = p.read_bytes()
            ext = "png" if p.suffix.lower() == ".png" else "jpeg"
            return f"data:image/{ext};base64,{base64.b64encode(raw).decode('ascii')}"
        return img_obj
    if isinstance(img_obj, dict) and img_obj.get("bytes"):
        raw = img_obj["bytes"]
        mime = "png" if raw.startswith(b"\x89PNG\r\n\x1a\n") else "jpeg"
        return f"data:image/{mime};base64,{base64.b64encode(raw).decode('ascii')}"
    if isinstance(img_obj, (bytes, bytearray)):
        return f"data:image/jpeg;base64,{base64.b64encode(bytes(img_obj)).decode('ascii')}"
    # PIL Image fallback
    if hasattr(img_obj, "save"):
        buf = io.BytesIO()
        img_obj.convert("RGB").save(buf, format="JPEG", quality=90)
        return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"
    return ""


def _extract_options(row: Dict[str, Any]) -> Dict[str, str]:
    raw_opts = row.get("options") or row.get("choices") or {}
    if isinstance(raw_opts, dict):
        return {str(k).strip().upper(): str(v) for k, v in raw_opts.items()}
    if isinstance(raw_opts, (list, tuple)):
        letters = ["A", "B", "C", "D", "E", "F"]
        return {letters[i]: str(v) for i, v in enumerate(raw_opts) if i < len(letters)}
    return {}


def _extract_views(row: Dict[str, Any]) -> tuple[str, str]:
    for k1, k2 in [
        ("answerer_image", "helper_image"),
        ("image_1", "image_2"),
        ("view_1", "view_2"),
        ("img_a", "img_b"),
    ]:
        if k1 in row and k2 in row:
            return _image_obj_to_data_url(row[k1]), _image_obj_to_data_url(row[k2])
    imgs = row.get("images") or row.get("views") or []
    if isinstance(imgs, (list, tuple)) and len(imgs) >= 2:
        return _image_obj_to_data_url(imgs[0]), _image_obj_to_data_url(imgs[1])
    return "", ""


def official_sample(row, task, i):
    from string import ascii_uppercase
    if bool(row["user_1_question"]) == bool(row["user_2_question"]):
        raise ValueError(f"Expected exactly one answerer in {task}:{i}")
    a = 1 if row["user_1_question"] else 2
    h = 3 - a
    choices = row[f"options_user_{a}"]
    idx = row[f"user_{a}_gt_answer_idx"]
    expected = 2 if task == "cognitive_mapping" else 4
    if (not isinstance(choices, list) or len(choices) != expected
            or idx is None or int(idx) != idx or not 0 <= idx < len(choices)):
        raise ValueError(f"Invalid official options or answer index in {task}:{i}")
    answerer = _image_obj_to_data_url(row[f"user_{a}_image"])
    helper = _image_obj_to_data_url(row[f"user_{h}_image"])
    map_image = _image_obj_to_data_url(row.get("global_map_image")) if task == "cognitive_mapping" else ""
    if not answerer or not helper or (task == "cognitive_mapping" and not map_image):
        raise ValueError(f"Missing private view or candidate map in {task}:{i}")
    if not row["sample_id"] or not row["scene_id"]:
        raise ValueError(f"Missing ID in {task}:{i}")
    return CosmicSample(sample_id=row["sample_id"], task=task, question=row[f"user_{a}_question"],
                        answer=ascii_uppercase[int(idx)], options=dict(zip(ascii_uppercase, choices)),
                        answerer_image_b64=answerer, helper_image_b64=helper, map_image_b64=map_image,
                        scene_id=row["scene_id"], answerer_role=a, row_index=i,
                        question_type=row.get("question_type", ""),
                        answerer_goal=row.get(f"user_{a}_goal", ""),
                        helper_goal=row.get(f"user_{h}_goal", ""))


def sample_plan(data_dir, per_task=40, seed=42, tasks=None):
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    for task in tasks or COSMIC_TASKS:
        file = Path(data_dir) / task / "test-00000.parquet"
        n = pq.ParquetFile(file).metadata.num_rows
        if per_task > n:
            raise ValueError(f"{task} has only {n} rows")
        indices = list(range(n))
        rng.shuffle(indices)
        for i in sorted(indices[:per_task] if per_task > 0 else indices):
            yield task, i


def load_official_subset(data_dir, plan):
    import pyarrow.parquet as pq

    task_rows = {}
    for task, idx in plan:
        task_rows.setdefault(task, set()).add(idx)
    out = {}
    for task, indices in task_rows.items():
        file = pq.ParquetFile(Path(data_dir) / task / "test-00000.parquet")
        columns = ["sample_id", "scene_id", "user_1_image", "user_2_image",
                   "question_type", "user_1_goal", "user_2_goal", "user_1_question", "user_2_question",
                   "options_user_1", "options_user_2",
                   "user_1_gt_answer_idx", "user_2_gt_answer_idx"]
        if task == "cognitive_mapping":
            columns.append("global_map_image")
        offset = 0
        for batch in file.iter_batches(batch_size=8, columns=columns):
            for j in range(batch.num_rows):
                if offset + j in indices:
                    r = batch.slice(j, 1).to_pylist()[0]
                    out[(task, offset+j)] = official_sample(r, task, offset+j)
            offset += batch.num_rows
    return [out[key] for key in plan]


def load_cosmic_pilot(
    data_dir: str,
    per_task: int = 20,
    seed: int = 42,
    tasks: Optional[List[str]] = None,
) -> List[CosmicSample]:
    """Load deterministic stratified pilot subset from downloaded mair-lab/Cosmic parquet files."""
    return load_official_subset(data_dir, list(sample_plan(data_dir, per_task, seed, tasks)))


def build_mock_cosmic_samples() -> List[CosmicSample]:
    """Built-in synthetic 5-task mock set for zero-data CPU verification."""
    return [
        CosmicSample(
            sample_id="mock_count_01",
            task="global_counting",
            question="How many chairs are in the room in total?",
            options={"A": "1", "B": "2", "C": "3", "D": "4"},
            answer="B",
        ),
        CosmicSample(
            sample_id="mock_anchor_01",
            task="anchor_recognition",
            question="Which object is visible to both agents?",
            options={"A": "brown desk", "B": "black chair", "C": "green plant", "D": "red mug"},
            answer="A",
        ),
    ]
