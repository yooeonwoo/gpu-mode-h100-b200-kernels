import ast
import importlib.util
import inspect
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
PROBLEMS = ROOT / "reference-kernels" / "problems"
META = yaml.safe_load((PROBLEMS / "pmpp_v2.yaml").read_text())["problems"]
TARGETS = {"histogram_v2": "H100", "prefixsum_v2": "H100", "grayscale_v2": "B200"}
BOARDS = {p["name"]: p for p in META if p["name"] in TARGETS}
SPECS = {
    name: yaml.safe_load((PROBLEMS / board["directory"] / "task.yml").read_text())
    for name, board in BOARDS.items()
}
INTERPRET = os.getenv("TRITON_INTERPRET") == "1"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def modules(monkeypatch):
    def load(name):
        task_dir = PROBLEMS / BOARDS[name]["directory"]
        # Upstream uses absolute imports of 'task' and 'utils' in each job.
        for key, path in [("task", task_dir / "task.py"), ("utils", task_dir.parent / "utils.py")]:
            monkeypatch.setitem(sys.modules, key, load_module(key, path))
        reference = load_module(name + "_ref", task_dir / "reference.py")
        submission = load_module(name + "_submission", ROOT / "submissions" / name / "submission.py")
        return submission, reference

    return load


@pytest.mark.parametrize("name", TARGETS)
def test_contract(name, modules):
    source = (ROOT / "submissions" / name / "submission.py").read_text()
    tree = ast.parse(source)
    entry = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "custom_kernel"]
    assert len(entry) == 1
    assert source.splitlines()[:2] == ["#!POPCORN leaderboard " + name, "#!POPCORN gpu " + TARGETS[name]]
    assert TARGETS[name] in BOARDS[name]["gpus"]
    spec = SPECS[name]
    assert spec["config"]["main"] == "eval.py"
    assert any(f["source"] == "@SUBMISSION@" and f["name"] == "submission.py" for f in spec["files"])
    for file in spec["files"]:
        if file["source"] != "@SUBMISSION@":
            assert (PROBLEMS / BOARDS[name]["directory"] / file["source"]).is_file()
    submission, reference = modules(name)
    assert inspect.signature(submission.custom_kernel) == inspect.signature(reference.ref_kernel)


def make_data(name, case, reference, device):
    if device == "cuda":
        return reference.generate_input(**case)
    if name == "prefixsum_v2":
        return reference.generate_input(**case, device="cpu")
    # These two upstream generators hard-code CUDA. Match their distributions
    # locally and use the original ref_kernel/check_implementation unchanged.
    gen = torch.Generator().manual_seed(case["seed"])
    n = case["size"]
    if name == "grayscale_v2":
        return torch.rand((n, n, 3), generator=gen), torch.empty(n, n)
    x = torch.randint(256, (n,), generator=gen, dtype=torch.uint8)
    hot = torch.randint(256, (), generator=gen, dtype=torch.uint8)
    x[torch.rand(n, generator=gen) < case["contention"] / 100] = hot
    return x, torch.empty(256, dtype=torch.int64)


CASES = [(name, case) for name in TARGETS for case in SPECS[name]["tests"]]
CASES += [
    ("prefixsum_v2", {"size": 262144, "seed": 4713}),
    ("prefixsum_v2", {"size": 8199, "seed": 4714, "distribution": "alternating"}),
    ("grayscale_v2", {"size": 37, "seed": 4715}),
    ("grayscale_v2", {"size": 1024, "seed": 4716}),
    ("histogram_v2", {"size": 10485760, "seed": 4717, "contention": 90}),
]
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() and not INTERPRET else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name,case", CASES, ids=[f"{n}-{c['size']}-{c['seed']}" for n, c in CASES])
def test_against_upstream(name, case, device, modules):
    submission, reference = modules(name)
    data = make_data(name, case, reference, device)
    x, output = data
    original = x.clone()
    output.fill_(-7)
    # A separate destination for the oracle prevents a reference writing the
    # expected result over an incorrect submission output before comparison.
    ref_data = original, torch.empty_like(output)
    kernel = submission._launch if INTERPRET else submission.custom_kernel
    actual = kernel(data)
    assert actual is output
    assert torch.equal(x, original)
    ok, reason = reference.check_implementation(ref_data, actual)
    assert ok, reason


def test_runner(tmp_path):
    script = ROOT / "submit_all.sh"
    cli = tmp_path / "popcorn"
    log = tmp_path / "calls"
    cli.write_text('#!/bin/sh\necho "$*" >> "$CALL_LOG"\n[ "$*" != "${FAIL_ON:-}" ]\n')
    cli.chmod(0o755)
    env = dict(os.environ, POPCORN_CLI=str(cli), CALL_LOG=str(log))
    dry_run = subprocess.check_output([script, "--dry-run"], env=env, text=True)
    assert not log.exists()
    expected = [
        f"submit --no-tui --mode {mode} submissions/{board}/submission.py"
        for mode in ["test", "benchmark", "leaderboard"] for board in TARGETS
    ]
    assert [shlex.split(line)[1:] for line in dry_run.splitlines()] == [s.split() for s in expected]
    subprocess.run([script], env=env, check=True)
    assert log.read_text().splitlines() == expected
    log.unlink()
    failed = subprocess.run([script], env=dict(env, FAIL_ON=expected[4]), check=False)
    assert failed.returncode != 0
    assert log.read_text().splitlines() == expected[:5]


# No GPU/driver is needed for AOT code generation on a Linux Triton host.
# Include both output types and every distinct dispatch branch at target size.
if os.getenv("TRITON_AOT") == "1":
    AOT_CASES = [
        ("histogram_v2", "_count_tiles", ["*u8", "*i64"], (5120, 8192), 8),
        ("histogram_v2", "_count_tiles", ["*u8", "*i32"], (10485760, 8192), 8),
        ("histogram_v2", "_merge_bins", ["*i32", "*i64"], (1280, 2048), 4),
        ("prefixsum_v2", "_tile_totals", ["*fp32", "*fp64"], (268435456, 2048), 4),
        ("prefixsum_v2", "_inclusive", ["*fp32", "*fp32", "*fp32"], (1023, 1024, False), 4),
        ("prefixsum_v2", "_inclusive", ["*fp32", "*fp32", "*fp64"], (268435456, 2048, True), 4),
        ("grayscale_v2", "_rgb_to_gray", ["*fp32", "*fp32"], (128 * 128, 256), 4),
        ("grayscale_v2", "_rgb_to_gray", ["*fp32", "*fp32"], (16384 * 16384, 512), 4),
    ]

    @pytest.mark.parametrize("name,func,ptrs,constants,warps", AOT_CASES)
    def test_aot(name, func, ptrs, constants, warps, modules):
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        module, _ = modules(name)
        kernel = getattr(module, func)
        signature = dict(zip(kernel.arg_names, ptrs + ["constexpr"] * len(constants), strict=True))
        constexprs = dict(zip(kernel.arg_names[len(ptrs):], constants, strict=True))
        target = GPUTarget("cuda", {"H100": 90, "B200": 100}[TARGETS[name]], 32)
        binary = triton.compile(ASTSource(kernel, signature, constexprs), target, options={"num_warps": warps})
        assert binary.asm["cubin"][:4] == b"\x7fELF"
