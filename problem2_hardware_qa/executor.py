"""Safe, allow-listed, read-only system inspection backend.

Safety guarantees:
- No shell execution (`shell=False` always).
- Commands are referenced by immutable IDs mapped to fixed `argv` tuples.
- `/proc` and `/sys` reads are restricted to an explicit allow-list with `realpath` checks.
- Every execution enforces a timeout and output byte limit.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import posixpath
import re
import shutil
import subprocess
from typing import Protocol


MAX_OUTPUT_BYTES = 128 * 1024
DEFAULT_TIMEOUT_SEC = 5.0

# Immutable allow-list of read-only commands. Neither the user nor the LLM can alter flags.
ALLOWED_COMMANDS: dict[str, tuple[str, ...]] = {
    "lscpu_json": ("lscpu", "-J"),
    "lsblk_json": ("lsblk", "-J", "-b", "-o", "NAME,MODEL,SIZE,ROTA,TRAN,TYPE,MOUNTPOINT"),
    "free_bytes": ("free", "-b"),
    "lspci_nn": ("lspci", "-nn"),
    "dmidecode_memory": ("dmidecode", "-t", "memory"),
    "uname_m": ("uname", "-m"),
}

ALLOWED_SYSFS_EXACT: frozenset[str] = frozenset(
    {
        "/proc/cpuinfo",
        "/proc/meminfo",
        "/sys/class/dmi/id/product_name",
        "/sys/class/dmi/id/sys_vendor",
    }
)

ALLOWED_SYSFS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^/sys/block/[a-zA-Z0-9_-]+/queue/rotational$"),
    re.compile(r"^/sys/block/[a-zA-Z0-9_-]+/size$"),
    re.compile(r"^/sys/class/drm/card[0-9]+/device/vendor$"),
    re.compile(r"^/sys/class/drm/card[0-9]+/device/device$"),
)


@dataclass(frozen=True)
class CommandResult:
    command_id: str
    ok: bool
    stdout: str
    stderr: str
    exit_code: int
    permission_denied: bool = False
    missing_binary: bool = False


class SystemBackend(Protocol):
    def run_allowed(self, command_id: str) -> CommandResult: ...

    def read_allowed_file(self, path: str) -> str | None: ...


def is_allowed_sysfs_path(path: str) -> bool:
    if ".." in path or "\x00" in path:
        return False
    normalized = posixpath.normpath(path)
    if normalized in ALLOWED_SYSFS_EXACT:
        return True
    return any(p.match(normalized) for p in ALLOWED_SYSFS_PATTERNS)


class LocalLinuxBackend:
    """Executes allow-listed read-only commands on the local Linux host."""

    def run_allowed(self, command_id: str) -> CommandResult:
        if command_id not in ALLOWED_COMMANDS:
            raise ValueError(f"Command '{command_id}' is not in the allow-list.")

        argv = ALLOWED_COMMANDS[command_id]
        binary = argv[0]
        if shutil.which(binary) is None:
            return CommandResult(
                command_id=command_id,
                ok=False,
                stdout="",
                stderr=f"Binary '{binary}' not found.",
                exit_code=127,
                missing_binary=True,
            )

        try:
            proc = subprocess.run(
                list(argv),
                shell=False,  # CRITICAL: never invoke a shell
                capture_output=True,
                text=True,
                timeout=DEFAULT_TIMEOUT_SEC,
                check=False,
            )
            stdout = proc.stdout[:MAX_OUTPUT_BYTES]
            stderr = proc.stderr[:4096]
            perm_denied = proc.returncode != 0 and (
                "permission denied" in stderr.lower()
                or "/dev/mem" in stderr.lower()
                or "operation not permitted" in stderr.lower()
            )
            return CommandResult(
                command_id=command_id,
                ok=proc.returncode == 0,
                stdout=stdout,
                stderr=stderr,
                exit_code=proc.returncode,
                permission_denied=perm_denied,
            )
        except subprocess.TimeoutExpired:
            return CommandResult(
                command_id=command_id,
                ok=False,
                stdout="",
                stderr=f"Command '{command_id}' timed out.",
                exit_code=124,
            )
        except PermissionError as exc:
            return CommandResult(
                command_id=command_id,
                ok=False,
                stdout="",
                stderr=str(exc),
                exit_code=13,
                permission_denied=True,
            )

    def read_allowed_file(self, path: str) -> str | None:
        if not is_allowed_sysfs_path(path):
            raise ValueError(f"Path '{path}' is not in the read-only allow-list.")
        real = os.path.realpath(path)
        if not (real.startswith("/proc/") or real.startswith("/sys/")):
            raise ValueError(f"Resolved path '{real}' escapes /proc or /sys.")
        try:
            with open(real, "r", encoding="utf-8", errors="replace") as f:
                return f.read(MAX_OUTPUT_BYTES)
        except (FileNotFoundError, PermissionError, OSError):
            return None


class MockLinuxBackend:
    """Deterministic Linux laptop fixture for cross-platform testing and demos."""

    def __init__(
        self,
        commands: dict[str, CommandResult] | None = None,
        files: dict[str, str] | None = None,
    ) -> None:
        self.commands = commands if commands is not None else default_mock_commands()
        self.files = files if files is not None else default_mock_files()

    def run_allowed(self, command_id: str) -> CommandResult:
        if command_id not in ALLOWED_COMMANDS:
            raise ValueError(f"Command '{command_id}' is not in the allow-list.")
        if command_id in self.commands:
            return self.commands[command_id]
        return CommandResult(
            command_id=command_id,
            ok=False,
            stdout="",
            stderr="Mock binary missing.",
            exit_code=127,
            missing_binary=True,
        )

    def read_allowed_file(self, path: str) -> str | None:
        if not is_allowed_sysfs_path(path):
            raise ValueError(f"Path '{path}' is not in the read-only allow-list.")
        return self.files.get(path)


def default_mock_commands() -> dict[str, CommandResult]:
    return {
        "lscpu_json": CommandResult(
            command_id="lscpu_json",
            ok=True,
            exit_code=0,
            stderr="",
            stdout="""{
  "lscpu": [
    {"field": "Architecture:", "data": "x86_64"},
    {"field": "Model name:", "data": "13th Gen Intel(R) Core(TM) i7-1360P"},
    {"field": "CPU(s):", "data": "16"},
    {"field": "Core(s) per socket:", "data": "12"},
    {"field": "Thread(s) per core:", "data": "2"}
  ]
}""",
        ),
        "free_bytes": CommandResult(
            command_id="free_bytes",
            ok=True,
            exit_code=0,
            stderr="",
            stdout=(
                "               total        used        free      shared  buff/cache   available\n"
                "Mem:     17179869184  6442450944  4294967296   536870912  6442450944 10200547328\n"
                "Swap:     8589934592           0  8589934592\n"
            ),
        ),
        "dmidecode_memory": CommandResult(
            command_id="dmidecode_memory",
            ok=True,
            exit_code=0,
            stderr="",
            stdout="""# dmidecode 3.5
Handle 0x0010, DMI type 16, 23 bytes
Physical Memory Array
\tLocation: System Board Or Motherboard
\tUse: System Memory
\tMaximum Capacity: 64 GB
\tNumber Of Devices: 2

Handle 0x0011, DMI type 17, 92 bytes
Memory Device
\tSize: 16 GB
\tLocator: DIMM 0
\tType: DDR5
\tSpeed: 5200 MT/s

Handle 0x0012, DMI type 17, 92 bytes
Memory Device
\tSize: No Module Installed
\tLocator: DIMM 1
\tType: Unknown
\tSpeed: Unknown
""",
        ),
        "lsblk_json": CommandResult(
            command_id="lsblk_json",
            ok=True,
            exit_code=0,
            stderr="",
            stdout="""{
  "blockdevices": [
    {
      "name": "nvme0n1",
      "model": "Samsung SSD 980 PRO 1TB",
      "size": 1000204886016,
      "rota": false,
      "tran": "nvme",
      "type": "disk",
      "mountpoint": null
    }
  ]
}""",
        ),
        "lspci_nn": CommandResult(
            command_id="lspci_nn",
            ok=True,
            exit_code=0,
            stderr="",
            stdout=(
                "00:02.0 VGA compatible controller [0300]: Intel Corporation Raptor Lake-P [Iris Xe Graphics] [8086:a7a0] (rev 04)\n"
                "00:14.3 Network controller [0280]: Intel Corporation Raptor Lake PCH CNVi WiFi [8086:51f1] (rev 01)\n"
                "01:00.0 3D controller [0302]: NVIDIA Corporation AD107M [GeForce RTX 4060 Max-Q / Mobile] [10de:28e0] (rev a1)\n"
            ),
        ),
    }


def default_mock_files() -> dict[str, str]:
    return {
        "/proc/meminfo": "MemTotal:       16777216 kB\nMemAvailable:    9961472 kB\n",
        "/proc/cpuinfo": "model name\t: 13th Gen Intel(R) Core(TM) i7-1360P\n",
        "/sys/class/dmi/id/sys_vendor": "LENOVO\n",
        "/sys/class/dmi/id/product_name": "ThinkPad X1 Carbon Gen 11\n",
    }
