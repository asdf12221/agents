# part2_exps7_10 · Qwen3-8B
逐条核对 OOD-600 前 120 个 ID，各分片 30 题，四个分片顺序拼接与服务器合并文件一致。以 id 关联，sample_idx 为分片内序号。原始合并文件 SHA-256 为 `f6a0141a2c63c8391ba62f167e59d0a27a8d9c7fc5894ec859a92c7353efa2c9`。
Exp 8 的 Delete-and-Shift 缩短了序列。原实现对 sink、clean、recent 的新质量及差值未计算，逐条转为标准 JSON null，不按零统计。其余字段均保留。
