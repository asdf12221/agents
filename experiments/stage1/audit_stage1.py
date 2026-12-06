import collections
import itertools
import json
import sys
from pathlib import Path

import yaml
from alfworld.agents.environment import get_environment

out = Path(sys.argv[1])
config = yaml.safe_load(Path(sys.argv[2]).read_text())
env = get_environment(config["env"]["type"])(config, train_eval="eval_out_of_distribution").init_env(batch_size=1)
counts = collections.Counter()
by_step = collections.defaultdict(collections.Counter)
early_invalid = collections.Counter()
examples = []
floorplans = set()
records = map(json.loads, (out / "trajectories.jsonl").read_text().splitlines())
try:
    for episode, episode_rows in itertools.groupby(records, lambda row: row["episode_id"]):
        rows = list(episode_rows)
        obs, info = env.reset()
        game_file = info["extra.gamefile"][0]
        assert game_file == rows[0]["game_file"], (episode, game_file, rows[0]["game_file"])
        floorplans.add(Path(game_file).parent.parent.name.split("-")[-1])
        counts["episodes"] += 1
        consecutive_valid = best_streak = 0
        for row in rows:
            step, action = row["step"], row["action"]
            admissible = action in info["admissible_commands"][0]
            obs, _, _, info = env.step([action])
            counts["steps"] += 1
            counts["outside_admissible"] += not admissible
            counts["recorded_invalid"] += row["is_invalid"]
            counts["observation_mismatches"] += obs[0] != row["obs_after"]
            counts["won_flag_mismatches"] += bool(info["won"][0]) != row["won_at_step"]
            counts["admissible_invalid_disagreement"] += admissible == row["is_invalid"]
            by_step[step]["steps"] += 1
            by_step[step]["outside_admissible"] += not admissible
            consecutive_valid = consecutive_valid + 1 if admissible else 0
            best_streak = max(best_streak, consecutive_valid)
            if step < 5 and not admissible:
                early_invalid[action] += 1
                if len(examples) < 4:
                    examples.append({"episode": episode, "step": step, "action": action, "observation": obs[0]})
        counts["episodes_with_5_consecutive_admissible"] += best_streak >= 5
        counts["episodes_solved"] += bool(info["won"][0])
finally:
    env.close()
summary = {"counts": dict(counts), "distinct_floorplans": len(floorplans),
           "by_step": dict(by_step), "top_early_invalid_actions": early_invalid.most_common(12),
           "example_early_invalid_actions": examples}
(out / "interface_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({**counts, "distinct_floorplans": len(floorplans), "first_step": by_step[0],
                  "first_five": dict(sum((by_step[step] for step in range(5)), collections.Counter()))}))
