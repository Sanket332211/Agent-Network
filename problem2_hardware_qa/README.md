# Problem 2: A Hardware Q&A Assistant for Your Linux Laptop

A local, safety-first hardware Q&A assistant that inspects a Linux laptop via strictly allow-listed, read-only tools, normalizes raw system outputs into structured schemas, and answers multi-turn questions without hallucinating.

## Architecture

```mermaid
flowchart LR
    U["User (CLI Chat)"] --> A["HardwareQAAssistant (Context + Planner / Local LLM)"]
    A -->|Typed Tool Call| R["HardwareToolRegistry"]
    R -->|Fixed Command ID| E["Allow-Listed Executor (shell=False)"]
    E -->|lscpu, lsblk, free, lspci, dmidecode, /proc, /sys| OS["Linux Host / MockBackend"]
    OS -->|Raw Output / EACCES| P["Structured Parsers + data_gaps"]
    P -->|Normalized JSON| A
    A -->|Grounded Answer| U
```

## Tool-Calling & Safety Design

1. **Semantic Tools Only (No `run_shell`)**:
   - The assistant exposes 5 zero-argument, read-only tools in [`tools.py`](tools.py): `get_cpu_info`, `get_memory_info`, `get_storage_info`, `get_gpu_info`, `get_system_summary`.
   - Neither the user nor the LLM can pass shell strings, flags, or arbitrary file paths.
2. **Immutable Command Allow-List & `shell=False`**:
   - [`executor.py`](executor.py) maps fixed command IDs (`lscpu_json`, `lsblk_json`, `free_bytes`, `lspci_nn`, `dmidecode_memory`) to immutable `argv` tuples executed via `subprocess.run(..., shell=False, timeout=5.0)`.
   - `/proc` and `/sys` reads are restricted to `ALLOWED_SYSFS_EXACT` and `ALLOWED_SYSFS_PATTERNS` with `os.path.realpath` traversal checks.
3. **Permissions (`dmidecode` / Root)**:
   - `free -b` and `/proc/meminfo` work without root; `dmidecode -t memory` (needed for DIMM slots and max board capacity) often requires root.
   - On `PermissionError` / `EACCES`, [`parsers.py`](parsers.py) sets `requires_root_for_slots=True` and populates `data_gaps`, so the assistant reports what it knows (installed RAM) and explicitly says *"I don't know"* for slot count / max capacity.
   - Production option: ship a tiny Polkit/sudoers-scoped helper (`NOPASSWD: /usr/sbin/dmidecode -t memory`) rather than running the LLM/CLI as root.
4. **Accuracy & Anti-Hallucination**:
   - Every parser emits explicit `data_gaps` for missing/unparsed fields; the synthesizer checks for `None` before answering.
5. **Portability**:
   - `shutil.which` checks for missing binaries and falls back to `/proc/cpuinfo` and `/proc/meminfo`.
   - `SystemBackend` protocol allows `LocalLinuxBackend` in production and `MockLinuxBackend` for cross-platform testing.
6. **Privacy**:
   - 100% local by default (deterministic grounded synthesizer + optional local Ollama `--local-llm`). Hardware serial numbers and UUIDs are never queried or sent off-machine.

## Running
```bash
python -m problem2_hardware_qa.cli --demo --mock
python -m unittest discover -s problem2_hardware_qa/tests -v
```
