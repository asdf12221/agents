import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import yaml
from alfworld.agents.environment import get_environment

out = Path(sys.argv[1])
cfg = yaml.safe_load(Path(sys.argv[2]).read_text())
dataset_path = Path(os.path.expandvars(cfg["dataset"]["eval_ood_data_path"]))
env = get_environment(cfg["env"]["type"])(cfg, train_eval="eval_out_of_distribution")
games = list(env.game_files)
np.random.RandomState(1234).shuffle(games)
assert len(games) == 134
entries = []
for index, path in enumerate(map(Path, games)):
    meta = json.loads((path.parent / "traj_data.json").read_text())
    scene = int(meta["scene"]["scene_num"])
    entries.append({"episode_id": index, "game_file": str(path.relative_to(dataset_path)),
                    "floorplan_id": scene, "task_type": meta["task_type"],
                    "game_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
exploration_floorplans = {item["floorplan_id"] for item in entries[:60]}
remaining = entries[60:]
eligible = [item for item in remaining if item["floorplan_id"] not in exploration_floorplans]
manifest = {"seed": 1234, "total_ood": len(entries), "exploratory": entries[:60],
            "reserved_ood": remaining, "floorplan_disjoint_candidates": eligible}
(out / "ood_partition.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"exploratory_floorplans": len(exploration_floorplans),
                  "reserved_games": len(remaining), "disjoint_games": len(eligible),
                  "disjoint_floorplans": len({item["floorplan_id"] for item in eligible})}))
