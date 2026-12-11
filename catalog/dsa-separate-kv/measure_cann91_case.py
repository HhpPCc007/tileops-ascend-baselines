"""Run one manifest case with the official isolated baseline timer."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import traceback
from pathlib import Path

from benchmarks.ascend.guard import require_reservation

from dense_fa_adapter import PROVIDERS, dense_fa_entry

OP = "DSASeparateKVFwdOp"
KERNEL = "src/tileops/_kernels/ascend/attention/dsa_separate_kv.py"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def provenance(torch, torch_npu):
    roots = {
        key: os.environ[key]
        for key in (
            "ASCEND_HOME_PATH",
            "ASCEND_RUNTIME_ROOT",
            "ASCEND_TOOLKIT_HOME",
            "ASCEND_OPP_PATH",
        )
        if os.environ.get(key)
    }
    version_files = {}
    for root in {Path(value).resolve() for value in roots.values()}:
        candidates = list(root.glob("*-linux/ascend_*_install.info"))
        candidates += list(root.glob("share/info/runtime/version.info"))
        candidates += list(root.glob("share/info/ops_transformer/version.info"))
        for path in sorted(candidates):
            version_files[str(path)] = path.read_text(errors="replace").strip()
    paths = {
        Path(columns[-1])
        for line in Path("/proc/self/maps").read_text().splitlines()
        if len(columns := line.split(maxsplit=5)) == 6 and columns[-1].startswith("/")
    }
    libs = {}
    for path in sorted(paths):
        name = path.name.lower()
        if path.is_file() and (
            "libtorch_npu" in name
            or name.startswith(
                (
                    "libopapi",
                    "libcust_opapi",
                    "libnnopbase",
                    "libascendcl",
                    "libascend_ops",
                )
            )
        ):
            libs[str(path)] = sha256(path)
    source = Path(torch_npu.__file__).resolve()
    return dict(
        python=sys.version.split()[0],
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        device=torch.npu.get_device_name(0),
        cann_roots=roots,
        version_files=version_files,
        binding=str(source),
        binding_sha256=sha256(source),
        loaded_binary_sha256=libs,
        custom_opp=os.environ.get("ASCEND_CUSTOM_OPP_PATH"),
    )


def run(args):
    require_reservation()
    import tilelang
    import tileops
    import torch
    import torch_npu
    from benchmarks.api import Implementation, cases
    from measured_correctness import measure_profile_and_verify
    from workloads.device import set_run_device

    from tileops.attention import DSASeparateKVFwdOp

    torch.npu.set_device(0)
    props = torch.npu.get_device_properties(0)
    device = torch.npu.get_device_name(0)
    if "Ascend950" not in device or (props.cube_core_num, props.vector_core_num) != (
        32,
        64,
    ):
        raise RuntimeError(
            f"Expected canonical 32 Cube / 64 Vector Ascend 950, found {device}"
        )
    set_run_device("npu:0")
    core = args.core.resolve()
    if not Path(tileops.__file__).resolve().is_relative_to(core / "src"):
        raise RuntimeError(
            f"TileOPs imported outside the measured checkout: {tileops.__file__}"
        )
    revision = subprocess.check_output(
        ["git", "-C", str(core), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != args.revision:
        raise RuntimeError(
            f"Expected TileOPs revision {args.revision}, found {revision}"
        )
    kernel_sha = sha256(core / KERNEL)
    changed = subprocess.check_output(
        ["git", "-C", str(core), "diff", "HEAD", "--name-only"], text=True
    ).splitlines()
    if args.candidate_kernel_sha:
        candidate_files = {
            KERNEL,
            "src/tileops/manifest/spec/attention.yaml",
            "tests/ops/test_dsa_separate_kv_ascend.py",
        }
        if set(changed) - candidate_files or kernel_sha != args.candidate_kernel_sha:
            raise RuntimeError(f"Unexpected candidate kernel or changes: {changed}")
    elif changed:
        raise RuntimeError(
            f"The measured TileOPs checkout has tracked changes: {changed}"
        )
    selected = [case for case in cases(OP) if case.id == args.case_id]
    if len(selected) != 1:
        raise ValueError(f"Expected one manifest case named {args.case_id!r}")
    (case,) = selected
    seed = int.from_bytes(
        hashlib.sha256(f"{OP}::{case.id}".encode()).digest()[:4], "little"
    )
    manifest = json.loads(Path(__file__).with_name("cases.json").read_text())
    packaged = [item for item in manifest if item["case_id"] == case.id]
    if packaged != [
        dict(
            op=OP,
            case_id=case.id,
            params=json.loads(json.dumps(case.params)),
            seed=seed,
        )
    ]:
        raise RuntimeError(f"Manifest parameters or seed drifted for {case.id}")
    torch.manual_seed(seed)
    args.output.mkdir(parents=True, exist_ok=False)
    row = dict(
        op=OP,
        case_id=case.id,
        params=case.params,
        seed=seed,
        provider=args.provider,
        tileops_revision=revision,
        kernel_sha256=kernel_sha,
        worktree_patch=bool(changed),
        cann_release=args.cann_release,
        warmup=3,
        repeats=15,
        flush_bytes=1 << 30,
    )
    try:
        inputs = case.inputs
        fingerprint = hashlib.sha256()
        for tensor in inputs:
            fingerprint.update(f"{tuple(tensor.shape)}:{tensor.dtype}\n".encode())
            fingerprint.update(
                memoryview(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())
            )
        row["inputs_sha256"] = fingerprint.hexdigest()
        entry = (
            DSASeparateKVFwdOp(**case.arguments)
            if args.provider == "tileops"
            else dense_fa_entry(args.provider, torch_npu)
        )
        implementation = Implementation(run=entry)
        evidence, measurement = measure_profile_and_verify(
            case,
            implementation,
            torch,
            torch_npu,
            inputs,
            args.output / "profiles" / OP / case.id,
            mode="isolated",
        )
        if evidence["checked_outputs"] != evidence["total_outputs"] or evidence.get(
            "unchecked_reason"
        ):
            raise AssertionError(f"Incomplete output validation: {evidence}")
        samples = measurement["latency_samples_ms"]
        if len(samples) != 15:
            raise AssertionError("Expected 15 raw profiling windows")
        measurement["latency_median_ms"] = statistics.median(samples)
        empty_row_mask = inputs[-1].clone()
        empty_row_mask[:, :, 0] = False
        forced_empty = entry(*inputs[:-1], empty_row_mask)
        if not torch.isfinite(forced_empty).all().item():
            raise AssertionError("Non-finite result in the forced all-mask-row probe")
        if torch.count_nonzero(forced_empty[:, 0]).item():
            raise AssertionError("A fully masked query must produce exact zeros")
        row.update(
            status="passed",
            correctness=evidence,
            measurement=measurement,
            all_mask_row_zero=True,
        )
    except Exception:
        row.update(status="failed", error=traceback.format_exc())
    finally:
        try:
            row["provenance"] = provenance(torch, torch_npu)
            row["provenance"].update(
                tilelang=tilelang.__version__,
                cube_cores=props.cube_core_num,
                vector_cores=props.vector_core_num,
            )
        except Exception:
            row["status"] = "failed"
            row["error"] = row.get("error", "") + traceback.format_exc()
        (args.output / f"{OP}.jsonl").write_text(json.dumps(row, default=str) + "\n")
        print(case.id, row["status"], flush=True)
        if row["status"] != "passed":
            print(row["error"], flush=True)
        case._release()
    return int(row["status"] != "passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=(OP,))
    parser.add_argument("output", type=Path)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--core", required=True, type=Path)
    parser.add_argument(
        "--revision", required=True, help="Full SHA of the measured TileOPs commit"
    )
    parser.add_argument("--provider", required=True, choices=(*PROVIDERS, "tileops"))
    parser.add_argument(
        "--cann-release", required=True, help="Actual CANN runtime/SDK release"
    )
    parser.add_argument(
        "--candidate-kernel-sha", help="Expected kernel hash for diagnostic patch runs"
    )
    raise SystemExit(run(parser.parse_args()))
