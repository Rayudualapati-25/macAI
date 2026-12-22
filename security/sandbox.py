"""Runs untrusted Python, and outside programs that handle untrusted files, in a macOS sandbox.

Python code can compute and use its own temporary folder. It cannot reach the network, read other
files, start programs or signal other processes. Memory use is not capped, only time and output.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

SANDBOX_EXEC = Path("/usr/bin/sandbox-exec")
MAX_OUTPUT_CHARS = 12_000
MAX_FILE_BLOCKS = 65_536  # `ulimit -f` units: 32 or 64 MB depending on the shell
SYSTEM_READ_PATHS = (
    "/usr/lib",
    "/usr/share",
    "/System/Library",
    "/System/Volumes/Preboot/Cryptexes",
    "/private/var/db/timezone",
)
SOFTWARE_READ_PATHS = (
    "/Library/Fonts",
    "/private/etc/ssl",
    "/opt/homebrew/Cellar",
    "/opt/homebrew/opt",
    "/usr/local/Cellar",
    "/usr/local/opt",
)
DEVICES = ("/dev/null", "/dev/random", "/dev/urandom", "/private/etc/localtime")


@dataclass(frozen=True)
class SandboxResult:
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    seconds: float
    timed_out: bool = False


def _quote(path: Path | str) -> str:
    return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _rules(kind: str, paths: tuple[Path | str, ...]) -> str:
    return " ".join(f"({kind} {_quote(p)})" for p in paths)


def confine(command: list[str], *rules: str) -> list[str]:
    """The same command, held to these sandbox rules. Refuses if the sandbox is missing."""
    if not SANDBOX_EXEC.is_file():
        raise RuntimeError("Not run: the macOS sandbox (sandbox-exec) is not available.")
    return [str(SANDBOX_EXEC), "-p", "\n".join(("(version 1)", *rules)), *command]


# For a program that only has to look at files. It cannot start others, whatever a file tells it to do.
READ_ONLY = (
    "(allow default)",
    "(deny process-fork)",
    "(deny network*)",
    "(deny file-write*)",
    '(allow file-write-data (literal "/dev/null"))',
)


def own_folders_only(writable: tuple[Path, ...], readable: tuple[Path, ...] = ()) -> tuple[str, ...]:
    """For a program that may use these folders, system files and installed software, and nothing else."""
    read: tuple[Path | str, ...] = (*SYSTEM_READ_PATHS, *SOFTWARE_READ_PATHS, *writable, *readable)
    return (
        "(allow default)",
        "(deny process-fork)",
        "(deny file-read-data)",
        "(deny file-write*)",
        f'(allow file-read-data (literal "/") {_rules("literal", DEVICES)} {_rules("subpath", read)})',
        f'(allow file-write* {_rules("subpath", writable)} (literal "/dev/null"))',
    )


def python_rules(work_dir: Path) -> tuple[str, ...]:
    """Deny everything, then allow only what the Python interpreter needs."""
    python_home, environment = Path(sys.base_prefix).resolve(), Path(sys.prefix).resolve()
    executable = Path(sys.executable)
    roots = (work_dir, python_home, environment, executable)
    parents = tuple(sorted({str(a) for root in roots for a in root.parents} | {"/tmp", "/var", "/etc", "/private/etc"}))
    return (
        "(deny default)",
        f"(allow process-exec {_rules('subpath', (python_home, environment / 'bin'))})",
        "(allow sysctl-read)",
        f"(allow file-read-metadata {_rules('literal', parents)})",
        f"(allow file-read* (literal \"/\") {_rules('literal', DEVICES)}"
        f" {_rules('subpath', (*SYSTEM_READ_PATHS, python_home, environment, work_dir))})",
        f"(allow file-write* {_rules('subpath', (work_dir,))})",
        '(allow file-write-data (literal "/dev/null"))',
        "(allow signal (target self))",
    )


def _read_output(handle) -> str:
    handle.seek(0)
    return handle.read(MAX_OUTPUT_CHARS * 4).decode("utf-8", errors="replace")[:MAX_OUTPUT_CHARS]


def run_python(code: str, *, work_root: Path, timeout_seconds: int = 10) -> SandboxResult:
    """Run code in a throwaway folder under work_root. Refuses to run if the sandbox is missing."""
    work_root.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=work_root, prefix="run-") as folder,
        tempfile.TemporaryFile() as out,
        tempfile.TemporaryFile() as err,
    ):
        work_dir = Path(folder).resolve()
        script = work_dir / "experiment.py"
        script.write_text(code, encoding="utf-8")
        # The limits also cover printed output, because it goes to a file.
        limits = f'ulimit -c 0; ulimit -f {MAX_FILE_BLOCKS}; ulimit -t {timeout_seconds + 1}; exec "$@"'
        command = confine([sys.executable, "-I", str(script)], *python_rules(work_dir))
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(work_dir),
            "TMPDIR": str(work_dir),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        start = time.perf_counter()
        try:
            code_returned = subprocess.run(
                ["/bin/sh", "-c", limits, "sh", *command],
                cwd=work_dir, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                timeout=timeout_seconds, check=False,
            ).returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            code_returned, timed_out = -1, True
        seconds = round(time.perf_counter() - start, 3)
        stderr = f"Stopped after {timeout_seconds}s." if timed_out else _read_output(err)
        return SandboxResult(code_returned == 0, code_returned, _read_output(out), stderr, seconds, timed_out)
