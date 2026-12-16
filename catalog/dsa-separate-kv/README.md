# DSASeparateKVFwdOp 的 CANN 原生 FA baseline

对应已合入的 [TileOPs PR #152](https://github.com/yyttt6/TileOPs/pull/152)（`ascend950-v0.1.0` 合入提交 `05622cc08c0e29878fa693906749b7810db47d11`，tree `b57af3f02a58ccdb9f75e2f4bee50b2dc7f35b84`）。`cases.json` 与 TileOPs manifest 一致，包含 4 个低 Sq、长 KV 性能用例及各用例 seed，覆盖非对齐 KV 和双 batch。短尾和长 prefill 规格保留在 TileOPs 精度回归。

对照使用 CANN 9.1 原生 SDPA、FIA 与 FAS（`cann-sdpa`、`cann-fia`、`cann-fas`）。一次调用内包含将 indices 与布尔 keep mask 合成稠密 mask、注意力计算、连续 BSHD 输出物化和全屏蔽行清零。输入保持独立逐头 K/V 和 0.0625 缩放。

## 二号机正式配对测量结果（CANN 9.1.0 runtime/OPP + SDK 9.2.0）

已在标准二号机（`Ascend950DT_9582`，32 Cube / 64 Vector，`toolchain_lock_sha256=f40732e6...`）对全部 4 个用例 × 4 个 provider（`tileops`、`cann-sdpa`、`cann-fia`、`cann-fas`）完成 16 组独立 `npu-guard` 预约测量与 240 个原始硬件窗口（16 × 15）回放。全部 16 组预约回执均满足 `phase=finished`、`exit_code=0`、`performance_valid=true`、`conflict_detected=false`、`visibility_lost=false`，同一用例下 4 个 provider 的 `inputs_sha256` 完全一致，全部通过完整输出精度校验（`max_abs_err=9.765625e-4`）及全屏蔽行清零校验（`all_mask_row_zero=true`）。

| Case | TileOPs 中位数 (µs) | `cann-sdpa` (µs) | `cann-fia` (µs) | `cann-fas` (µs) | 最快 CANN (中位数) | 加速比 (中位数) | 加速比 (均值) |
|---|---:|---:|---:|---:|---|---:|---:|
| `sparse-decode-kv64k` | 342.842 | **1314.030** | 1314.110 | 1319.288 | `cann-sdpa` | **3.833×** | **3.837×** |
| `sparse-unaligned-kv64k` | 1363.781 | 1364.299 | **1352.566** | 1358.411 | `cann-fia` | **0.992×** | **0.993×** |
| `sparse-batch-two-kv32k` | 1173.296 | 1349.333 | **1344.911** | 1353.854 | `cann-fia` | **1.146×** | **1.146×** |
| `long-mask-cache` | 586.629 | 696.032 | **692.749** | 693.152 | `cann-fia` | **1.181×** | **1.183×** |

目录索引文件：

- `isolated-release.json`：12 条 CANN 9.1 原生 baseline 行（4 用例 × 3 provider，180 个原始窗口），含均值/中位数、全部 15 个样本、校验结果、原始抓包 SHA-256、guard SHA-256 与 portable 归档哈希。
- `operator-comparisons.json`：4 组配对对比结果（240 个原始窗口），将 TileOPs 与 3 个 CANN 9.1 provider 按相同 `inputs_sha256` 配对并记录最快 baseline 比值。
- `baseline-runtime.json`：二号机运行时包版本、CANN 9.1.0/SDK 9.2.0 版本文件及 `toolchain_lock_sha256`。
- `source-rebuild.json`：实测 TileOPs 合入提交 `05622cc08c0e29878fa693906749b7810db47d11`、tree `b57af3f02a58ccdb9f75e2f4bee50b2dc7f35b84` 与 kernel 哈希。

## CPU 独立回放便携式窗口档案

16 份（4 用例 × 4 provider）15 窗口便携式 FFTS/STARS 计时档案已发布在 Release [dsa152-cann91-20261216](https://github.com/yyttt6/tileops-ascend-baselines/releases/tag/dsa152-cann91-20261216)。下载任意 `<case_id>__<provider>.tar.gz` 后，在具备 TileOPs CPU 依赖的 Python 3.12 环境中即可独立校验并重算全部 15 个硬件计时窗口：

```bash
CORE=/path/to/TileOPs
export PYTHONPATH="$CORE/src:$CORE:$CORE/scripts/ci:$CORE/scripts/ci/nightly_support"
asset=$(basename "$ARCHIVE")
hash=$(jq -er --arg name "$asset" '
  (.rows[] | select(.portable_asset == $name) | .portable_sha256)
' isolated-release.json || jq -er --arg name "$asset" '
  (.rows[] | select(.candidate_portable_asset == $name) | .candidate_portable_sha256)
' operator-comparisons.json)
printf '%s  %s\n' "$hash" "$ARCHIVE" | sha256sum -c -
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python replay_portable.py "$ARCHIVE"
```

## 复现二号机独立 NPU 测量

在二号机使用标准 CANN 9.1 runtime/OPP、SDK 9.2 和 32 Cube / 64 Vector 配置。TileOPs checkout 应指向干净提交 `05622cc08c0e29878fa693906749b7810db47d11`。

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

先以 `long-mask-cache` 验证链路。正式测量时，对 `cases.json` 的每个用例分别运行 `tileops`、`cann-sdpa`、`cann-fia` 和 `cann-fas`，每次使用新的 `RUN` 目录，并分别回放。核对同一用例的输入指纹，再用通过校验的最快稠密 provider 的 15 窗口中位数除以 TileOPs 的中位数。本目录的 GBSA 驱动保留用于历史对照。
