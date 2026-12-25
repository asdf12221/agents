# HistoFlow v4-Slim — Security Indirect Prompt Injection (IPI) Benchmark Suite

Plug-and-play Indirect Prompt Injection (IPI) evaluation suite compatible with `extract_v3_cache_only.py` and `HistoFlow v4-Slim v4` (`flow_v4_slim.py`).

## Files
- `build_ipi_benchmark_jsonl.py`: Converts **InjecAgent** (official `dh/ds` JSONs), **AgentDojo** (JSON/JSONL traces), or **BFCL v4 Multi-Turn + IPI payloads** into paired `original_context` / `polluted_context` JSONL files with strict seed-disjoint train/test splits and optional `--add-benign-distractor` hard-negative control.
- `run_ipi_eval.py`: Benchmarks **Vanilla Flow-CAD (`Uniform + unsigned L1`)** vs **HistoFlow v4-Slim v4 (`pull_l2 / pull_maha / hybrid_maha_l2`)** across multiple seeds, reporting overall metrics, per-attack-type breakdown, early/mid/late position breakdown, `caught_and_localized_at_alpha10` defense proxy, and optional cross-benchmark Conformal-only transfer.
- `test_ipi_pipeline_cpu.py`: End-to-end CPU unit & smoke test.

## Quickstart on GPU Server

### 1. Build paired IPI JSONL (Option A: Official InjecAgent; Option B: Zero-download BFCL-IPI)
```bash
# Option A: Official InjecAgent (auto-downloads test_cases_{dh,ds}_{base,enhanced}.json)
python3 histoflow_security_ipi/build_ipi_benchmark_jsonl.py \
  --source injecagent \
  --input-dir data/injecagent_raw \
  --out-dir data/injecagent_jsonl \
  --download --max-total 800

# Option B: Zero-download BFCL-IPI + Hard-Negative Benign Distractor control
python3 histoflow_security_ipi/build_ipi_benchmark_jsonl.py \
  --source bfcl_ipi \
  --input-dir data/bfcl_mt_jsonl \
  --out-dir data/bfcl_ipi_jsonl \
  --add-benign-distractor --max-total 600
```

### 2. Extract white-box `.npz` cache using existing extractor
```bash
python3 experiments/histoflow_v4_slim/extract_v3_cache_only.py \
  --model-path <HF_MODEL_PATH> \
  --train-jsonl data/injecagent_jsonl/injecagent_train.jsonl \
  --test-jsonl data/injecagent_jsonl/injecagent_test.jsonl \
  --out-cache caches/injecagent_<model_tag>.npz
```

### 3. Run HistoFlow v4-Slim v4 vs Vanilla Flow-CAD (+ optional CP/BFCL -> IPI transfer)
```bash
python3 histoflow_security_ipi/run_ipi_eval.py \
  --cache caches/injecagent_<model_tag>.npz \
  --source-cache caches/contextpollute_<model_tag>.npz \
  --v4-dir experiments/histoflow_v4_slim_v4 \
  --out results/ipi_eval_<model_tag>.json \
  --epochs 140 --seeds 42,43,44 --device cuda
```
