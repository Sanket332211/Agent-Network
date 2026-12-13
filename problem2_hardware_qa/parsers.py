"""Parsers and normalizers turning raw Linux outputs into structured hardware schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re


def _parse_size_to_gb(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(TB|GB|MB|GiB|MiB)", text, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).upper()
    if unit == "TB":
        return round(val * 1024, 2)
    if unit in ("GB", "GIB"):
        return round(val, 2)
    if unit in ("MB", "MIB"):
        return round(val / 1024.0, 2)
    return None


@dataclass
class CpuInfo:
    architecture: str | None = None
    model_name: str | None = None
    logical_cpus: int | None = None
    cores: int | None = None
    data_gaps: list[str] = field(default_factory=list)


@dataclass
class DimmSlot:
    locator: str
    size_gb: float | None
    mem_type: str | None = None
    speed: str | None = None


@dataclass
class MemoryInfo:
    total_gb: float | None = None
    available_gb: float | None = None
    max_capacity_gb: float | None = None
    total_slots: int | None = None
    used_slots: int | None = None
    free_slots: int | None = None
    max_single_stick_gb: float | None = None
    dimms: list[DimmSlot] = field(default_factory=list)
    requires_root_for_slots: bool = False
    data_gaps: list[str] = field(default_factory=list)


@dataclass
class StorageDevice:
    name: str
    model: str | None
    size_gb: float | None
    is_nvme: bool
    is_ssd: bool
    transport: str | None


@dataclass
class StorageInfo:
    devices: list[StorageDevice] = field(default_factory=list)
    data_gaps: list[str] = field(default_factory=list)


@dataclass
class GpuDevice:
    pci_slot: str
    kind: str
    description: str
    pci_id: str | None


@dataclass
class GpuInfo:
    gpus: list[GpuDevice] = field(default_factory=list)
    data_gaps: list[str] = field(default_factory=list)


def parse_cpu_info(lscpu_stdout: str | None, proc_cpuinfo: str | None = None) -> CpuInfo:
    info = CpuInfo()
    if lscpu_stdout:
        try:
            data = json.loads(lscpu_stdout)
            fields = {
                item.get("field", "").rstrip(":").strip().lower(): item.get("data", "").strip()
                for item in data.get("lscpu", [])
            }
            info.architecture = fields.get("architecture")
            info.model_name = fields.get("model name")
            if "cpu(s)" in fields and fields["cpu(s)"].isdigit():
                info.logical_cpus = int(fields["cpu(s)"])
            if "core(s) per socket" in fields and fields["core(s) per socket"].isdigit():
                info.cores = int(fields["core(s) per socket"])
            return info
        except (json.JSONDecodeError, TypeError):
            info.data_gaps.append("Failed to parse lscpu JSON output.")

    if proc_cpuinfo:
        m = re.search(r"^model name\s*:\s*(.+)$", proc_cpuinfo, re.MULTILINE)
        if m:
            info.model_name = m.group(1).strip()
        procs = re.findall(r"^processor\s*:\s*\d+", proc_cpuinfo, re.MULTILINE)
        if procs:
            info.logical_cpus = len(procs)
    else:
        info.data_gaps.append("CPU info unavailable (lscpu and /proc/cpuinfo missing).")
    return info


def parse_memory_info(
    free_stdout: str | None,
    proc_meminfo: str | None,
    dmidecode_stdout: str | None,
    dmidecode_permission_denied: bool = False,
) -> MemoryInfo:
    info = MemoryInfo()

    if free_stdout:
        for line in free_stdout.splitlines():
            if line.startswith("Mem:"):
                parts = line.split()
                if len(parts) >= 7 and parts[1].isdigit():
                    info.total_gb = round(int(parts[1]) / (1024 ** 3), 2)
                    info.available_gb = round(int(parts[6]) / (1024 ** 3), 2)
    elif proc_meminfo:
        m_tot = re.search(r"^MemTotal:\s*(\d+)\s*kB", proc_meminfo, re.MULTILINE)
        m_avail = re.search(r"^MemAvailable:\s*(\d+)\s*kB", proc_meminfo, re.MULTILINE)
        if m_tot:
            info.total_gb = round(int(m_tot.group(1)) / (1024 ** 2), 2)
        if m_avail:
            info.available_gb = round(int(m_avail.group(1)) / (1024 ** 2), 2)
    else:
        info.data_gaps.append("OS RAM totals unavailable (free and /proc/meminfo failed).")

    if dmidecode_stdout:
        max_cap = re.search(r"Maximum Capacity:\s*(.+)", dmidecode_stdout)
        if max_cap:
            info.max_capacity_gb = _parse_size_to_gb(max_cap.group(1))
        num_dev = re.search(r"Number Of Devices:\s*(\d+)", dmidecode_stdout)
        if num_dev:
            info.total_slots = int(num_dev.group(1))

        # Parse individual Memory Device blocks
        blocks = dmidecode_stdout.split("Memory Device")
        for blk in blocks[1:]:
            loc_m = re.search(r"Locator:\s*(.+)", blk)
            size_m = re.search(r"Size:\s*(.+)", blk)
            type_m = re.search(r"Type:\s*(.+)", blk)
            speed_m = re.search(r"Speed:\s*(.+)", blk)
            if not loc_m or not size_m:
                continue
            size_str = size_m.group(1).strip()
            size_gb = None if "no module" in size_str.lower() else _parse_size_to_gb(size_str)
            info.dimms.append(
                DimmSlot(
                    locator=loc_m.group(1).strip(),
                    size_gb=size_gb,
                    mem_type=type_m.group(1).strip() if type_m else None,
                    speed=speed_m.group(1).strip() if speed_m else None,
                )
            )

        if info.dimms:
            if info.total_slots is None:
                info.total_slots = len(info.dimms)
            info.used_slots = sum(1 for d in info.dimms if d.size_gb is not None)
            info.free_slots = max(0, info.total_slots - info.used_slots)
            if info.total_gb is None:
                info.total_gb = round(sum(d.size_gb or 0.0 for d in info.dimms), 2)
            if info.max_capacity_gb is not None and info.total_slots > 0:
                per_slot_max = round(info.max_capacity_gb / info.total_slots, 2)
                remaining_cap = max(0.0, round(info.max_capacity_gb - (info.total_gb or 0.0), 2))
                info.max_single_stick_gb = min(per_slot_max, remaining_cap) if info.free_slots > 0 else 0.0
    else:
        info.requires_root_for_slots = dmidecode_permission_denied
        if dmidecode_permission_denied:
            info.data_gaps.append(
                "DIMM slot count and maximum board capacity require root privileges (dmidecode -t memory)."
            )
        else:
            info.data_gaps.append(
                "DIMM slot count and maximum board capacity unavailable (dmidecode missing or failed)."
            )

    return info


def parse_storage_info(lsblk_stdout: str | None) -> StorageInfo:
    info = StorageInfo()
    if not lsblk_stdout:
        info.data_gaps.append("Storage info unavailable (lsblk failed or missing).")
        return info

    try:
        data = json.loads(lsblk_stdout)
    except json.JSONDecodeError:
        info.data_gaps.append("Failed to parse lsblk JSON output.")
        return info

    for dev in data.get("blockdevices", []):
        if dev.get("type") != "disk":
            continue
        name = str(dev.get("name", ""))
        tran = (dev.get("tran") or "").lower() or None
        is_nvme = tran == "nvme" or name.startswith("nvme")
        rota = dev.get("rota")
        is_ssd = (not bool(rota)) if rota is not None else is_nvme
        size_raw = dev.get("size")
        size_gb = round(int(size_raw) / (1000 ** 3), 2) if isinstance(size_raw, (int, float)) else None
        info.devices.append(
            StorageDevice(
                name=name,
                model=dev.get("model"),
                size_gb=size_gb,
                is_nvme=is_nvme,
                is_ssd=is_ssd,
                transport=tran,
            )
        )
    return info


def parse_gpu_info(lspci_stdout: str | None) -> GpuInfo:
    info = GpuInfo()
    if not lspci_stdout:
        info.data_gaps.append("GPU info unavailable (lspci failed or missing).")
        return info

    pattern = re.compile(
        r"^([0-9a-fA-F:.]+)\s+(VGA compatible controller|3D controller|Display controller)\s+\[[0-9a-fA-F]+\]:\s+(.+?)(?:\s+\[([0-9a-fA-F:]+)\])?(?:\s+\(rev.*\))?$"
    )
    for line in lspci_stdout.splitlines():
        m = pattern.match(line.strip())
        if m:
            info.gpus.append(
                GpuDevice(
                    pci_slot=m.group(1),
                    kind=m.group(2),
                    description=m.group(3).strip(),
                    pci_id=m.group(4),
                )
            )
    if not info.gpus:
        info.data_gaps.append("No VGA/3D/Display controller found in lspci output.")
    return info
