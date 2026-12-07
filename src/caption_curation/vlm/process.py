"""The worker process of the vLLM engine: its environment and command, the process group that is
torn down with it and the output files it writes."""

from __future__ import annotations

import contextlib
import json
import os
import select
import signal
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..utils.io import read_jsonl
from .options import EngineOptions, expected_runtime_flags

WORKER_MODULE = "caption_curation.vlm.worker"
SOURCE_DIRECTORY = Path(__file__).resolve().parents[2]

# Machine facts of the worker environment: the WSL CUDA driver library, the RTX 5090
# architecture, two parallel JIT jobs (unbounded FlashInfer/CUTLASS builds exhausted WSL) and the
# worker's thread count.
WSL_DRIVER_LIBRARY = "/usr/lib/wsl/lib"
CUDA_ARCH, FLASHINFER_ARCH = "12.0", "12.0a"
JIT_JOBS = "2"
WORKER_THREADS = "4"

MAX_RPC_BASE_LENGTH = 64  # 107-byte Unix socket path minus "/" and a 36-character uuid, spare


def worker_environment(
    python: Path, options: EngineOptions, base: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Environment of the worker: the vLLM environment's CUDA toolkit and compilers, bounded JIT.

    FlashInfer/CUTLASS JIT builds can need several GiB per nvcc; unbounded ninja parallelism has
    exhausted WSL memory and killed the VM, so builds run with two jobs. FlashInfer's warm-up
    autotuning of ``fp4_gemm`` looked like a stall of tens of minutes on this GPU and stays skipped
    (``autotune_skip_ops``).
    """
    base = os.environ if base is None else base
    prefix = python.resolve().parent.parent
    targets = prefix / "targets" / "x86_64-linux"
    env = {key: value for key, value in base.items() if not key.startswith("CAPTION_CURATION_")}
    library_path = [
        WSL_DRIVER_LIBRARY,
        str(targets / "lib"),
        *([base["LIBRARY_PATH"]] if base.get("LIBRARY_PATH") else []),
    ]
    env.update(
        CUDA_HOME=str(prefix),
        PATH=str(prefix / "bin") + os.pathsep + base.get("PATH", ""),
        NVCC_PREPEND_FLAGS=f"-I{targets / 'include'} -L{targets / 'lib'}",
        LIBRARY_PATH=os.pathsep.join(library_path),
        TORCH_CUDA_ARCH_LIST=CUDA_ARCH,
        FLASHINFER_CUDA_ARCH_LIST=FLASHINFER_ARCH,
        MAX_JOBS=JIT_JOBS,
        NINJAFLAGS=f"-j{JIT_JOBS}",
        FLASHINFER_NINJA_JOBS=JIT_JOBS,
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS=WORKER_THREADS,
        PYTHONPATH=os.pathsep.join(
            [str(SOURCE_DIRECTORY), *([base["PYTHONPATH"]] if base.get("PYTHONPATH") else [])]
        ),
    )
    for name, compiler in (
        ("CC", "x86_64-conda-linux-gnu-cc"),
        ("CXX", "x86_64-conda-linux-gnu-c++"),
    ):
        if (prefix / "bin" / compiler).is_file():
            env[name] = str(prefix / "bin" / compiler)
    env.update(expected_runtime_flags(options))
    # vLLM binds its ZeroMQ IPC sockets as <VLLM_RPC_BASE_PATH>/<uuid> (default: the temporary
    # directory), and a Unix socket path holds at most 107 bytes; the project's TMPDIR under a
    # long checkout path exceeds that, so the sockets go to /tmp then (they are a few bytes).
    rpc = base.get("VLLM_RPC_BASE_PATH") or base.get("TMPDIR") or "/tmp"
    env["VLLM_RPC_BASE_PATH"] = rpc if len(rpc) <= MAX_RPC_BASE_LENGTH else "/tmp"
    return env


def worker_command(
    python: Path,
    root: Path,
    engine_config: Path,
    response_fd: int,
    module: str = WORKER_MODULE,
) -> list[str]:
    return [
        str(python),
        "-m",
        module,
        "--root",
        str(root),
        "--engine-config",
        str(engine_config),
        "--response-fd",
        str(response_fd),
    ]


def gpu_memory_used_bytes() -> int | None:
    """Memory in use on GPU 0 according to ``nvidia-smi`` (None when it cannot be read)."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        ).stdout.split()
        return int(output[0]) * 1024**2 if output else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def stop_process_group(process: subprocess.Popen | None, *, grace_seconds: float = 15.0) -> None:
    """Terminate the worker's process group, including orphaned vLLM engine-core processes."""
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait(timeout=grace_seconds)
        return
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=grace_seconds)
    # The worker can exit before its grandchildren; never leave the group resident.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)


def read_output(path: Path, keys: Sequence[str]) -> list[dict]:
    """Rows of a worker output in the order of ``keys``; every key exactly once, nothing else."""
    produced: dict[str, dict] = {}
    for record in read_jsonl(path):
        if record["key"] in produced:
            raise RuntimeError(f"{path} returns key {record['key']!r} twice")
        produced[record["key"]] = record
    if set(produced) != set(keys) or len(produced) != len(keys):
        missing = sorted(set(keys) - set(produced))[:5]
        extra = sorted(set(produced) - set(keys))[:5]
        raise RuntimeError(
            f"{path} returned {len(produced)} rows for {len(keys)} requests "
            f"(missing e.g. {missing}, unexpected e.g. {extra})"
        )
    return [produced[key] for key in keys]


class WorkerProcess:
    """One worker in its own process group: command pipe in, response pipe out, log file."""

    def __init__(
        self,
        command: list[str],
        *,
        env: dict[str, str],
        cwd: Path,
        log_path: Path,
        read_fd: int,
        write_fd: int,
    ) -> None:
        self._log = log_path.open("ab")
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                pass_fds=(write_fd,),
                env=env,
                cwd=cwd,
                start_new_session=True,
            )
        except BaseException:
            os.close(read_fd)
            self._log.close()
            raise
        finally:
            os.close(write_fd)
        self._reader = read_fd
        self._buffer = bytearray()
        self.log_path = log_path

    @property
    def pid(self) -> int:
        return self.process.pid

    def send(self, message: dict) -> None:
        self.process.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
        self.process.stdin.flush()

    def receive(self, timeout: float) -> dict:
        """One response line within ``timeout``; a dead worker is detected while waiting."""
        hint = f"see {self.log_path}"
        deadline = time.monotonic() + timeout
        while b"\n" not in self._buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"The vLLM worker exceeded {timeout:.0f} s; {hint}")
            ready, _, _ = select.select([self._reader], [], [], min(remaining, 5.0))
            if ready:
                chunk = os.read(self._reader, 65536)
                if not chunk:
                    raise RuntimeError(f"The vLLM worker exited unexpectedly; {hint}")
                self._buffer += chunk
            elif self.process.poll() is not None:
                raise RuntimeError(
                    f"The vLLM worker exited with code {self.process.returncode}; {hint}"
                )
        line, _, rest = bytes(self._buffer).partition(b"\n")
        self._buffer = bytearray(rest)
        response = json.loads(line)
        if response.get("error"):
            raise RuntimeError(f"vLLM worker error: {response['error']}; {hint}")
        return response

    def close(self, *, graceful: bool) -> None:
        """A shutdown request first when ``graceful``, then the process-group kill.

        After an error, a timeout or an interrupt the worker may be hung inside vLLM, so the
        shutdown request is skipped (``graceful=False``).
        """
        if graceful and self.process.poll() is None:
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                self.send({"shutdown": True})
                self.process.wait(timeout=30)
        stop_process_group(self.process)
        if self.process.stdin is not None:
            with contextlib.suppress(OSError):
                self.process.stdin.close()
        os.close(self._reader)
        self._log.close()
