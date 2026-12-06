import json
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
records, metadata = [], []
arrays = {}
for shard in map(Path, sys.argv[2:]):
    rows = [json.loads(line) for line in (shard / "trajectories.jsonl").read_text().splitlines()]
    meta = json.loads((shard / "collection_meta.json").read_text())
    assert len(rows) == meta["total_steps"] and rows
    records.extend(rows)
    metadata.append(meta)
    with np.load(shard / "hidden_states.npz") as states:
        assert set(states.files) == {f"layer_{layer}" for layer in meta["layers"]}
        for name in states.files:
            values = states[name]
            assert values.shape[0] == len(rows) and np.isfinite(values).all(), name
            arrays.setdefault(name, []).append(values)
games, steps = {}, {}
for row in records:
    episode = row["episode_id"]
    game = row["game_file"]
    assert game and games.setdefault(episode, game) == game
    assert row["step"] == steps.setdefault(episode, 0)
    steps[episode] += 1
assert set(games) == set(range(60)) and len(set(games.values())) == 60, games
common = {key: metadata[0][key] for key in ("model", "split", "layers", "max_steps")}
assert all(all(m[k] == v for k, v in common.items()) for m in metadata)
with (out / "trajectories.jsonl").open("w", encoding="utf-8") as f:
    for row in records:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
np.savez_compressed(out / "hidden_states.npz", **{key: np.concatenate(blocks) for key, blocks in arrays.items()})
(out / "collection_meta.json").write_text(json.dumps({
    **common, "start_episode": 0, "num_episodes": len(games), "total_steps": len(records),
    "textworld_seed": 1234, "shards": metadata,
}, indent=2) + "\n")
print(f"Verified {len(games)} distinct ALFWorld games and {len(records)} aligned hidden-state rows.")
