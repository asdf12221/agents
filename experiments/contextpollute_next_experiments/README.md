# Next-Stage ICML 2027 Experiments Kit

Completes the remaining three puzzle pieces after v3:
1. **Phase A (~10 min)**: Re-run `Qwen3-4B OOD600` with `--receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 1` to recover the `-9` FP losses.
2. **Phase B (~10 min)**: Measure real GPU **TTFT (ms)**, **Gate Overhead (ms)**, **Prefix Cache Hit Rate (%)**, and **VRAM** comparing text-deletion re-prefill vs `decode_only` KV-Mask & Soft-V (`benchmark_prefix_cache_ttft.py`).
3. **Phase C (~35 min)**: Cross-family generalization on `Llama-3.1-8B-Instruct` or `Llama-3.2-3B-Instruct`.

## Run on `node01` (from repo root)

```bash
# Run Phase A + B right now (~20 min total):
bash launch_next_experiments_4gpu.sh ab

# Run Phase C (cross-family Llama):
LLAMA_MODEL=/path/to/Llama-3.1-8B-Instruct LLAMA_TAG=llama31_8b \
  bash launch_next_experiments_4gpu.sh c
```
