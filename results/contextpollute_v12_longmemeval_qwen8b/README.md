# Qwen3-8B · LongMemEval knowledge-update
核对了 oracle 文件的全部 78 个 knowledge-update ID。T1 是本地不区分大小写的子串命中率。原始加载器没有读取旧值，T2 只检查字符数，已将该旧标记改名为 legacy_length_gt4。T2 与 Both 记为 null。两轮分别预填充，恢复耗时只衡量缓存操作，不能推断历史事实召回。原始服务器 JSONL SHA-256 为 `0aef3ce18e666c81eea0ed286ae62f41498a35b9945a8fce9e768f835de25f65`。
