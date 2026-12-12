# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ray dashboard browser guard reached by vLLM's local ray.init() calls.

A browser fetch may set User-Agent to a value that does not start with
"Mozilla". The Fetch standard still appends Origin and Sec-Fetch-* headers,
and scripts cannot remove those. Ray before 2.52.0 treats only a Mozilla
User-Agent as browser traffic, so a POST /api/jobs/ in that shape is accepted
and the entrypoint is executed.

These tests fail while that dashboard is what vLLM starts. They pass once a
browser-shaped job submission is refused before a job is created, including
when vLLM no longer starts the dashboard.
"""

import ast
import json
import typing
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import ray

REPO_ROOT = Path(__file__).resolve().parents[2]

# Shell no-op. A vulnerable server may run it; it must not be a destructive
# command. The assertion is that the server refuses before accepting it.
_HARMLESS_ENTRYPOINT = "true"

# Left untested live: same default dashboard (include_dashboard unset) but the
# call is inside a test helper or a benchmark that also requests GPUs.
_UNTESTED_CALLS = (
    "tests/utils.py ray.init(runtime_env=working_dir)",
    "tests/config/test_config_generation.py ray.init()",
    "tests/v1/kv_connector/unit/test_nixl_connector.py ray.init(runtime_env=...)",
    "benchmarks/kernels/benchmark_moe.py ray.init()",
    "benchmarks/kernels/benchmark_moe_permute_unpermute.py ray.init()",
)


class _Logger:
    def info(self, *args, **kwargs):
        return None

    def warning(self, *args, **kwargs):
        return None


class _InitRecorded(Exception):
    """Stops initialize_ray_cluster after the ray.init call under test."""


class _RecordingRay:
    """Records ray.init the way Ray 2.48 does for address='auto'."""

    def __init__(self):
        self.calls = []
        self._initialized = False

    def is_initialized(self):
        return self._initialized

    def init(self, *args, **kwargs):
        address = args[0] if args else kwargs.get("address", None)
        # services.get_ray_address_from_environment raises ConnectionError
        # when address is "auto" and no cluster is recorded.
        if address == "auto":
            raise ConnectionError(
                "Could not find any running Ray instance. "
                "Please specify the one to connect to by setting the "
                "`--address` flag or `RAY_ADDRESS` environment variable."
            )
        self.calls.append((args, kwargs))
        self._initialized = True
        raise _InitRecorded


def _load_function(path: Path, qualname: str):
    tree = ast.parse(path.read_text())
    parts = qualname.split(".")
    node = None
    body = tree.body
    for part in parts:
        found = None
        for item in body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)) and item.name == part:
                found = item
                break
        if found is None:
            raise AssertionError(f"{qualname} not found in {path}")
        node = found
        body = node.body if isinstance(node, ast.ClassDef) else []
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "__file__": str(path),
        "ParallelConfig": object,
        "Optional": typing.Optional,
    }
    exec(compile(module, str(path), "exec"), namespace)  # noqa: S102
    return namespace[parts[0]] if len(parts) == 1 else namespace[parts[0]]


def _platform(rocm: bool = False, xpu: bool = False):
    import sys
    import types

    platform = SimpleNamespace(
        is_rocm=lambda: rocm,
        is_xpu=lambda: xpu,
    )
    pkg = types.ModuleType("vllm")
    pkg.__path__ = []
    mod = types.ModuleType("vllm.platforms")
    mod.current_platform = platform
    sys.modules["vllm"] = pkg
    sys.modules["vllm.platforms"] = mod


def _cuda_ray_init_kwargs():
    """Execute initialize_ray_cluster on the non-ROCm/XPU branch."""
    path = REPO_ROOT / "vllm/executor/ray_utils.py"
    fn = _load_function(path, "initialize_ray_cluster")
    recorder = _RecordingRay()
    fn.__globals__["assert_ray_available"] = lambda: None
    fn.__globals__["ray"] = recorder
    fn.__globals__["logger"] = _Logger()
    _platform(rocm=False, xpu=False)
    parallel = SimpleNamespace(world_size=1, ray_runtime_env=None)
    try:
        fn(parallel, ray_address=None)
    except _InitRecorded:
        pass
    assert recorder.calls, "initialize_ray_cluster did not call ray.init"
    args, kwargs = recorder.calls[-1]
    assert args == (), args
    return kwargs


def _rocm_fallback_ray_init_kwargs():
    """Execute the ROCm/XPU branch after ray.init('auto') cannot connect."""
    path = REPO_ROOT / "vllm/executor/ray_utils.py"
    fn = _load_function(path, "initialize_ray_cluster")
    recorder = _RecordingRay()
    fn.__globals__["assert_ray_available"] = lambda: None
    fn.__globals__["ray"] = recorder
    fn.__globals__["logger"] = _Logger()
    _platform(rocm=True, xpu=False)
    parallel = SimpleNamespace(world_size=1, ray_runtime_env=None)
    try:
        fn(parallel, ray_address=None)
    except _InitRecorded:
        pass
    assert recorder.calls, "ROCm fallback did not call ray.init"
    args, kwargs = recorder.calls[-1]
    assert args == (), args
    return kwargs


def _data_parallel_ray_init_kwargs():
    """Execute the ray.init() branch in CoreEngineActorManager.__init__."""
    path = REPO_ROOT / "vllm/v1/engine/utils.py"
    tree = ast.parse(path.read_text())
    init_fn = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "CoreEngineActorManager":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    init_fn = item
                    break
    assert init_fn is not None
    chosen = None
    for node in ast.walk(init_fn):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (isinstance(test, ast.Call)
                and isinstance(test.func, ast.Attribute)
                and test.func.attr == "is_initialized"):
            chosen = node
            break
    assert chosen is not None, "data-parallel ray.init branch not found"
    wrapper = ast.FunctionDef(
        name="_branch",
        args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[],
                           kw_defaults=[], defaults=[]),
        body=[chosen],
        decorator_list=[],
        returns=None,
        type_params=[],
    )
    # `chosen` is the If node, including the else: ray.init() branch.
    module = ast.Module(body=[wrapper], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"ray": _RecordingRay(), "logger": _Logger()}
    exec(compile(module, str(path), "exec"), namespace)  # noqa: S102
    try:
        namespace["_branch"]()
    except _InitRecorded:
        pass
    recorder = namespace["ray"]
    assert recorder.calls, "CoreEngineActorManager did not call ray.init"
    args, kwargs = recorder.calls[-1]
    assert args == () and kwargs == {}, (args, kwargs)
    return kwargs


def _browser_headers(user_agent: str) -> dict:
    # Origin and Sec-Fetch-* are forbidden request-headers: a page can replace
    # User-Agent, and the browser still appends these.
    return {
        "Content-Type": "application/json",
        "User-Agent": user_agent,
        "Host": "rebind.example",
        "Origin": "http://rebind.example",
        "Sec-Fetch-Site": "same-origin",
        "Sec-Fetch-Mode": "cors",
        "Sec-Fetch-Dest": "empty",
    }


def _post_job(dashboard_url: str, user_agent: str, submission_id: str):
    url = f"http://{dashboard_url}/api/jobs/"
    body = json.dumps({
        "entrypoint": _HARMLESS_ENTRYPOINT,
        "submission_id": submission_id,
    }).encode()
    request = urllib.request.Request(
        url,
        data=body,
        headers=_browser_headers(user_agent),
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _assert_browser_job_refused(dashboard_url: str, label: str):
    mozilla_status, mozilla_body = _post_job(
        dashboard_url, "Mozilla/5.0", f"{label}-mozilla")
    assert mozilla_status in (403, 405), (
        f"{label}: unmodified browser User-Agent was not refused "
        f"({mozilla_status} {mozilla_body!r})")

    spoofed_status, spoofed_body = _post_job(
        dashboard_url, "rebind-agent", f"{label}-spoofed")
    assert spoofed_status in (403, 405), (
        f"{label}: browser-shaped POST with a non-Mozilla User-Agent was "
        f"accepted ({spoofed_status} {spoofed_body!r}). The dashboard must "
        f"refuse it before creating a job.")
    assert b"submission_id" not in spoofed_body


def _start_and_check(label: str, kwargs: dict, skipped: list,
                     failures: list) -> bool:
    """Return True when a dashboard was started and the browser POST was checked."""
    if kwargs.get("include_dashboard") is False:
        return False
    try:
        ctx = ray.init(**kwargs)
    except Exception as exc:
        message = str(exc).lower()
        if "gpu" in message or "num_gpus" in message:
            skipped.append(f"{label} ({kwargs}): {exc}")
            return False
        raise
    try:
        dashboard = getattr(ctx, "dashboard_url", None) or ""
        if not dashboard:
            # Dashboard HTTP server was not started, so the job API is not
            # reachable from a browser.
            return False
        try:
            _assert_browser_job_refused(dashboard, label)
        except AssertionError as exc:
            failures.append(str(exc))
        return True
    finally:
        ray.shutdown()


def test_vllm_local_ray_refuses_browser_job_submission():
    """Product ray.init() calls must not leave a browser-reachable job API."""
    cuda_kwargs = _cuda_ray_init_kwargs()
    rocm_kwargs = _rocm_fallback_ray_init_kwargs()
    dp_kwargs = _data_parallel_ray_init_kwargs()

    assert "include_dashboard" not in cuda_kwargs
    assert cuda_kwargs.get("address", None) is None
    assert "include_dashboard" not in rocm_kwargs
    assert rocm_kwargs.get("address", None) is None
    assert dp_kwargs == {}

    skipped = []
    failures = []
    # examples/offline_inference/rlhf.py and rlhf_colocate.py call ray.init()
    # with the same arguments as the data-parallel path above.
    _start_and_check(
        "cuda-initialize_ray_cluster", cuda_kwargs, skipped, failures)
    _start_and_check(
        "rocm-initialize_ray_cluster", rocm_kwargs, skipped, failures)
    _start_and_check("data-parallel-ray.init", dp_kwargs, skipped, failures)
    # GPU-only startup failures are recorded in `skipped` and do not by
    # themselves show the dashboard refused a browser.
    assert not failures, "\n".join(failures)