# COSMIC benchmark 数据来源

*Communicating about Space: Language-Mediated Spatial Integration Across Partial Views*（arXiv:2603.27183）的官方 Parquet。作者代码位于 [third_party/cosmic](../../third_party/cosmic/)，采用 MIT。数据为 Hugging Face 的 [mair-lab/Cosmic](https://huggingface.co/datasets/mair-lab/Cosmic)，固定版本 `68d17ec082348e10bbd667bf00f7086723219ee8`。发布仓库公开，未启用访问门槛；数据卡未注明独立的许可证，不把代码的 MIT 自动视作数据许可证。此服务器通过可访问的 Hugging Face 镜像下载同版本。

五份文件（每份 250 题，总计 1,250 题、899 个独立场景、2,645,535,298 字节）已经下载并通过校验，保留官方目录和文件名。初始化脚本在全部文件通过发布方 LFS SHA-256 与大小检查后，读取 Parquet 行数和列名并写入 `sources.json`。原始图像与题目保存在 Parquet 中；不为了验收展开图像目录。

```bash
COSMIC_WORK=$(mktemp -d /tmp/codex-icml2027-cosmic-XXXXXXXX)
touch "$COSMIC_WORK/.active"
/home/jingyue/icml2027/.venv-vsibench/bin/python -B scripts/download_cosmic.py \
  --work "$COSMIC_WORK" --endpoint https://hf-mirror.com
unlink "$COSMIC_WORK/.active"
```

用同一工作目录可继续普通网络传输。在网络慢时可用本次固定版本的分段临时下载，合并后通过 `--from-staging` 安装；安装器仍按发布方清单验证全部文件。
