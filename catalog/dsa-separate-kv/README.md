# DSASeparateKVFwdOp 的 GBSA baseline 草稿

对应 [TileOPs PR #152](https://github.com/yyttt6/TileOPs/pull/152)。用例从其 `0bbdc4fc6dc6ee21300fe862ec050d247c58ba75` 的 manifest 枚举。`cases.json` 保存 6 个 case 的完整参数和 seed。先测 `partial-index-tile`，再测剩余用例。

目前交付适配器、测量入口和回放命令。二号机的正式原始记录、完整输出校验和实际 GBSA 库版本仍待采集。

## 测量与回放

使用站点认可的二号机 32 Cube / 64 Vector 配置，并明确实际加载的 GBSA 版本。用之前测过的 B076 版本复现前，需要确认它属于该站点允许的环境组合。脚本检查硬件与 Git SHA，canonical 工具链由站点锁定流程校验。

```bash
CORE=/path/to/TileOPs
BASE=/path/to/tileops-ascend-baselines
REV=$(git -C "$CORE" rev-parse HEAD)
GBSA_RELEASE='填入实际且经认可的 GBSA 发行版本或构建提交'
export PYTHONPATH="$CORE/src:$CORE:$CORE/scripts/ci:$CORE/scripts/ci/nightly_support"
DRIVER="$BASE/catalog/dsa-separate-kv"
OP=DSASeparateKVFwdOp
CASE_ID=partial-index-tile
RUN=$(mktemp -d)

npu-guard run --owner "baseline/$OP/$CASE_ID" --wait 3600 --timeout 3600 \
  --receipt "$RUN/guard.json" -- \
  python "$DRIVER/measure_release_case.py" "$OP" "$RUN/evidence" \
    --case-id "$CASE_ID" --core "$CORE" --revision "$REV" --gbsa-release "$GBSA_RELEASE"

TORCH_DEVICE_BACKEND_AUTOLOAD=0 python "$DRIVER/replay_case.py" "$RUN" "$CASE_ID"
```

首个 case 通过后，按 `cases.json` 的其余 ID 各开一个新的 `RUN`，使用同一命令。driver 通过官方测量器采集 **3 次预热、15 个原始设备窗口和 1 GiB flush**，校验最后一次计时的完整输出和输入保持性。

计时中的 GBSA 路径包含索引与 keep mask 折叠、稀疏索引打包、Metadata、主算子、输出物化为连续 BSHD，以及全屏蔽行清零。Q/K/V 保持原始 BNSD 张量。固定形状的实际序列长度描述符在计时前准备。GBSA 与 TileOPs 同用 BF16、独立逐头 K/V 和 0.0625 缩放。

## 交付证据

每个 case 保留 `guard.json`、`evidence/` 和回放生成的 `SHA256SUMS`。优先在采集机器回放，原始 profiler 绝对路径要保留到复核结束。给维护者提供可访问的原始归档位置，标明实际 GBSA 库版本、二进制哈希、受测 SHA、case 和测量单位。若 canonical 环境没有支持 BNSD 的 GBSA 绑定，先记录失败和版本信息，待维护者确认可用库。正式提交时让 baseline PR 与 TileOPs PR #152 互链。
