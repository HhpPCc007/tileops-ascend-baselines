# DSASeparateKVFwdOp 的 CANN 原生 FA baseline

对应 [TileOPs PR #152](https://github.com/yyttt6/TileOPs/pull/152)。`cases.json` 与候选 TileOPs manifest 一致，包含 4 个低 Sq、长 KV 性能用例及各用例 seed，覆盖非对齐 KV 和双 batch。短尾和长 prefill 规格保留在 TileOPs 精度回归。

对照使用 CANN 9.1 原生 SDPA，脚本也支持显式选择 FIA 或 FAS。一次调用内包含将 indices 与布尔 keep mask 合成稠密 mask、注意力计算、连续 BSHD 输出物化和全屏蔽行清零。输入保持独立逐头 K/V 和 0.0625 缩放。

## 正式测量和回放

在二号机使用标准 CANN 9.1 runtime/OPP、SDK 9.2 和 32 Cube / 64 Vector 配置。TileOPs checkout 应指向待复核的干净提交。

```bash
CORE=/path/to/TileOPs
BASE=/path/to/tileops-ascend-baselines
OP=DSASeparateKVFwdOp
CASE_ID=long-mask-cache
PROVIDER=cann-sdpa
RUN=$(mktemp -d)
REV=$(git -C "$CORE" rev-parse HEAD)
export PYTHONPATH="$CORE/src:$CORE:$CORE/scripts/ci:$CORE/scripts/ci/nightly_support"
DRIVER="$BASE/catalog/dsa-separate-kv"

npu-guard run --owner "baseline/$OP/$CASE_ID" --wait 3600 --timeout 3600 \
  --receipt "$RUN/guard.json" -- \
  python "$DRIVER/measure_cann91_case.py" "$OP" "$RUN/evidence" \
    --provider "$PROVIDER" --case-id "$CASE_ID" --core "$CORE" --revision "$REV" \
    --cann-release 'runtime/OPP 9.1.0; SDK 9.2.0'

TORCH_DEVICE_BACKEND_AUTOLOAD=0 python "$DRIVER/replay_case.py" "$RUN" "$CASE_ID"
```

先以 `long-mask-cache` 验证链路。正式测量时，对 `cases.json` 的每个用例分别运行 `tileops`、`cann-sdpa`、`cann-fia` 和 `cann-fas`，每次使用新的 `RUN` 目录，并分别回放。核对同一用例的输入指纹，再用通过校验的最快稠密 provider 的 15 窗口中位数除以 TileOPs 的中位数。记录失败或不可用的 provider。正式性能结果应附相同输入指纹、完整输出校验、15 个原始设备计时窗口、1 GiB flush、设备预约回执、实际库版本和已加载二进制哈希。在原始 profiler 路径仍可读时回放。

二号机已对上一版六个用例完成配对测量和窗口回放。本次矩阵保留其中四个达标用例，更新后的版本待复测。本目录的 GBSA 驱动保留用于历史对照。
