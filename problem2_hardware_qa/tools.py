"""Semantic, read-only, schema-validated tool registry for the Hardware Q&A Assistant."""

from __future__ import annotations

from dataclasses import asdict
import time
from typing import Any, Callable

from .executor import SystemBackend
from .parsers import (
    parse_cpu_info,
    parse_gpu_info,
    parse_memory_info,
    parse_storage_info,
)


class HardwareToolRegistry:
    """Exposes typed, read-only hardware inspection tools (never arbitrary shell commands)."""

    TOOL_SCHEMAS: list[dict[str, Any]] = [
        {
            "name": "get_cpu_info",
            "description": "Inspect CPU model, architecture, physical cores, and logical threads.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "get_memory_info",
            "description": (
                "Inspect installed RAM, available RAM, DIMM slots used/free, "
                "maximum supported capacity, and whether root is needed for slot details."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "get_storage_info",
            "description": "Inspect physical disks, capacity, SSD vs HDD, and NVMe/SATA transport.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "get_gpu_info",
            "description": "Inspect integrated and discrete GPUs via PCI device classes.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "get_system_summary",
            "description": "Inspect laptop vendor/model and all core subsystems (CPU, RAM, Storage, GPU).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    ]

    def __init__(self, backend: SystemBackend) -> None:
        self._backend = backend
        self._cache: dict[str, dict[str, Any]] = {}
        self.audit_log: list[dict[str, Any]] = []
        self._handlers: dict[str, Callable[[], dict[str, Any]]] = {
            "get_cpu_info": self.get_cpu_info,
            "get_memory_info": self.get_memory_info,
            "get_storage_info": self.get_storage_info,
            "get_gpu_info": self.get_gpu_info,
            "get_system_summary": self.get_system_summary,
        }

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Dispatch a strictly allow-listed semantic tool call."""
        if name not in self._handlers:
            raise ValueError(f"Unknown or disallowed tool: '{name}'")
        # Reject unexpected arguments so no injection can sneak in
        if arguments:
            raise ValueError(f"Tool '{name}' takes no arguments, got {list(arguments.keys())}")

        started = time.monotonic()
        result = self._handlers[name]()
        elapsed_ms = round((time.monotonic() - started) * 1000, 2)
        self.audit_log.append(
            {
                "tool": name,
                "elapsed_ms": elapsed_ms,
                "data_gaps": result.get("data_gaps", []),
            }
        )
        return result

    def get_cpu_info(self) -> dict[str, Any]:
        if "cpu" not in self._cache:
            res = self._backend.run_allowed("lscpu_json")
            proc_cpu = self._backend.read_allowed_file("/proc/cpuinfo") if not res.ok else None
            parsed = parse_cpu_info(res.stdout if res.ok else None, proc_cpu)
            self._cache["cpu"] = asdict(parsed)
        return self._cache["cpu"]

    def get_memory_info(self) -> dict[str, Any]:
        if "memory" not in self._cache:
            free_res = self._backend.run_allowed("free_bytes")
            meminfo = self._backend.read_allowed_file("/proc/meminfo") if not free_res.ok else None
            dmi_res = self._backend.run_allowed("dmidecode_memory")
            parsed = parse_memory_info(
                free_stdout=free_res.stdout if free_res.ok else None,
                proc_meminfo=meminfo,
                dmidecode_stdout=dmi_res.stdout if dmi_res.ok else None,
                dmidecode_permission_denied=dmi_res.permission_denied,
            )
            self._cache["memory"] = asdict(parsed)
        return self._cache["memory"]

    def get_storage_info(self) -> dict[str, Any]:
        if "storage" not in self._cache:
            res = self._backend.run_allowed("lsblk_json")
            parsed = parse_storage_info(res.stdout if res.ok else None)
            self._cache["storage"] = asdict(parsed)
        return self._cache["storage"]

    def get_gpu_info(self) -> dict[str, Any]:
        if "gpu" not in self._cache:
            res = self._backend.run_allowed("lspci_nn")
            parsed = parse_gpu_info(res.stdout if res.ok else None)
            self._cache["gpu"] = asdict(parsed)
        return self._cache["gpu"]

    def get_system_summary(self) -> dict[str, Any]:
        vendor = self._backend.read_allowed_file("/sys/class/dmi/id/sys_vendor")
        product = self._backend.read_allowed_file("/sys/class/dmi/id/product_name")
        return {
            "vendor": vendor.strip() if vendor else None,
            "product_name": product.strip() if product else None,
            "cpu": self.get_cpu_info(),
            "memory": self.get_memory_info(),
            "storage": self.get_storage_info(),
            "gpu": self.get_gpu_info(),
        }
