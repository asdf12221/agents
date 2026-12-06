# Stage 1: ALFWorld × Qwen3-8B Pain-Point Discovery (`exp/runtime-steering`)

Zero-steering baseline trajectory collection + white-box representation autopsy to discover genuine long-horizon Agent drift pain points before designing any intervention.

## 1. Create Branch & Install ALFWorld (2 min on `node01`)
```bash
cd /home/jingyue/icml2027/projects/steering-agent
git checkout -b exp/runtime-steering

pip install alfworld pyyaml
alfworld-download   # downloads text-only PDDL/TextWorld game files (~200 MB)
```

## 2. Collect 60 Baseline Trajectories + Hidden States (1× 4090, ~25–35 min)
```bash
python3 runtime_steering/alfworld_collect.py \
  --model /path/to/Qwen3-8B \
  --split eval_out_of_distribution \
  --num_episodes 60 \
  --max_steps 35 \
  --layers 12 16 20 24 28 32 \
  --out results/alfworld-stage1-qwen3-8b
```
*(Optional: add `--include_admissible` if Qwen3-8B's invalid command rate is too high without command hints.)*

## 3. Run Behavioral + White-Box Autopsy (< 10 s on CPU)
```bash
python3 runtime_steering/analyze_painpoints.py \
  --run_dir results/alfworld-stage1-qwen3-8b
```

## 4. Push Only Lightweight Reports to GitHub (DO NOT commit `hidden_states.npz`!)
```bash
git add runtime_steering/ results/alfworld-stage1-qwen3-8b/AUTOPSY_REPORT.md \
        results/alfworld-stage1-qwen3-8b/autopsy_summary.json \
        results/alfworld-stage1-qwen3-8b/trajectories.jsonl \
        results/alfworld-stage1-qwen3-8b/collection_meta.json
git commit -m "Stage 1: ALFWorld Qwen3-8B baseline trajectories and white-box autopsy"
git push -u origin exp/runtime-steering
```
