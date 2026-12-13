"""Conversational Hardware Q&A Assistant with tool-calling, follow-ups, and strict grounding."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any

from .executor import SystemBackend
from .tools import HardwareToolRegistry


class HardwareQAAssistant:
    """Answers natural-language questions about a Linux laptop's hardware."""

    def __init__(
        self,
        backend: SystemBackend,
        use_local_ollama: bool = False,
        ollama_model: str | None = None,
    ) -> None:
        self.registry = HardwareToolRegistry(backend)
        self.use_local_ollama = use_local_ollama
        self.ollama_model = ollama_model or os.environ.get("OLLAMA_MODEL", "llama3.1")
        self.history: list[dict[str, str]] = []
        self.last_topic: str | None = None

    def ask(self, question: str) -> str:
        """Process a user question, invoke only needed tools, and return a grounded answer."""
        q = question.strip()
        if not q:
            return "Please ask a question about your laptop's hardware (CPU, RAM, storage, or GPU)."

        if self.use_local_ollama:
            ollama_ans = self._ask_via_local_ollama(q)
            if ollama_ans is not None:
                self.history.append({"role": "user", "content": q})
                self.history.append({"role": "assistant", "content": ollama_ans})
                return ollama_ans

        tools_to_call, topic = self._plan_tools(q)
        if topic:
            self.last_topic = topic

        tool_outputs: dict[str, Any] = {}
        for tool_name in tools_to_call:
            tool_outputs[tool_name] = self.registry.call_tool(tool_name)

        answer = self._synthesize_grounded_answer(q, topic, tool_outputs)
        self.history.append({"role": "user", "content": q})
        self.history.append({"role": "assistant", "content": answer})
        return answer

    def _plan_tools(self, question: str) -> tuple[list[str], str | None]:
        ql = question.lower()
        tools: list[str] = []
        topic: str | None = None

        if any(w in ql for w in ("ram", "memory", "dimm", "slot", "upgrade")):
            tools.append("get_memory_info")
            topic = "memory"
        if any(w in ql for w in ("ssd", "nvme", "hdd", "disk", "storage", "drive")):
            tools.append("get_storage_info")
            topic = topic or "storage"
        if any(w in ql for w in ("cpu", "processor", "core", "thread", "intel", "amd", "arm")):
            tools.append("get_cpu_info")
            topic = topic or "cpu"
        if any(w in ql for w in ("gpu", "graphics", "nvidia", "radeon", "video", "display")):
            tools.append("get_gpu_info")
            topic = topic or "gpu"
        if any(w in ql for w in ("summary", "specs", "overview", "laptop", "what machine", "all hardware")):
            tools = ["get_system_summary"]
            topic = "summary"

        # Handle follow-ups like "can I add more?" or "how fast is it?"
        if not tools and self.last_topic is not None:
            topic = self.last_topic
            topic_to_tool = {
                "memory": "get_memory_info",
                "storage": "get_storage_info",
                "cpu": "get_cpu_info",
                "gpu": "get_gpu_info",
                "summary": "get_system_summary",
            }
            if topic in topic_to_tool:
                tools.append(topic_to_tool[topic])

        return tools, topic

    def _synthesize_grounded_answer(
        self, question: str, topic: str | None, outputs: dict[str, Any]
    ) -> str:
        if not outputs:
            return (
                "I don't have a hardware inspection tool for that question. "
                "I can inspect your CPU, RAM/upgradeability, storage (SSD/NVMe), and GPU."
            )

        ql = question.lower()
        parts: list[str] = []

        if "get_system_summary" in outputs:
            s = outputs["get_system_summary"]
            model_line = " ".join(x for x in [s.get("vendor"), s.get("product_name")] if x)
            if model_line:
                parts.append(f"System: {model_line}")
            outputs = {
                "get_cpu_info": s["cpu"],
                "get_memory_info": s["memory"],
                "get_storage_info": s["storage"],
                "get_gpu_info": s["gpu"],
            }

        if "get_memory_info" in outputs:
            parts.append(self._format_memory_answer(ql, outputs["get_memory_info"]))

        if "get_storage_info" in outputs:
            parts.append(self._format_storage_answer(ql, outputs["get_storage_info"]))

        if "get_cpu_info" in outputs:
            parts.append(self._format_cpu_answer(outputs["get_cpu_info"]))

        if "get_gpu_info" in outputs:
            parts.append(self._format_gpu_answer(outputs["get_gpu_info"]))

        return "\n".join(p for p in parts if p)

    @staticmethod
    def _format_memory_answer(ql: str, mem: dict[str, Any]) -> str:
        total = mem.get("total_gb")
        used_slots = mem.get("used_slots")
        total_slots = mem.get("total_slots")
        free_slots = mem.get("free_slots")
        max_cap = mem.get("max_capacity_gb")
        max_stick = mem.get("max_single_stick_gb")

        asks_upgrade = any(w in ql for w in ("add", "more", "upgrade", "slot", "max"))

        if asks_upgrade:
            if used_slots is None or total_slots is None or max_cap is None:
                base = (
                    f"You have {total} GB of RAM installed. "
                    if total is not None
                    else "I could not determine your installed RAM. "
                )
                if mem.get("requires_root_for_slots"):
                    return (
                        base
                        + "I don't know if you can add more RAM or how many slots are free because "
                        "`dmidecode -t memory` requires root privileges (try running with `sudo` or "
                        "configuring a read-only `dmidecode` helper)."
                    )
                return base + "I don't know the slot count or max board capacity (" + "; ".join(mem.get("data_gaps", [])) + ")."

            if free_slots == 0:
                return (
                    f"You have {total} GB across {used_slots} of {total_slots} slots (no free slots). "
                    f"The board supports up to {max_cap} GB total, so upgrading would require replacing an existing stick."
                )
            return (
                f"You have {total} GB in {used_slots} of {total_slots} slots. "
                f"The board supports up to {max_cap} GB, so you can add a stick of up to {max_stick} GB."
            )

        if total is None:
            return "I don't know how much RAM you have (" + "; ".join(mem.get("data_gaps", [])) + ")."
        avail = mem.get("available_gb")
        avail_txt = f" ({avail} GB currently available)" if avail is not None else ""
        return f"You have {total} GB of RAM installed{avail_txt}."

    @staticmethod
    def _format_storage_answer(ql: str, storage: dict[str, Any]) -> str:
        devices = storage.get("devices", [])
        if not devices:
            return "I don't know what storage drives you have (" + "; ".join(storage.get("data_gaps", [])) + ")."

        lines = []
        for d in devices:
            kind = "NVMe SSD" if d["is_nvme"] else ("SSD" if d["is_ssd"] else "HDD")
            model = d.get("model") or d["name"]
            size = f"{d['size_gb']} GB" if d.get("size_gb") is not None else "unknown size"
            lines.append(f"{model} ({d['name']}, {size}, {kind})")

        if "nvme" in ql:
            nvme_devs = [d for d in devices if d["is_nvme"]]
            if nvme_devs:
                return "Yes, you have an NVMe SSD: " + "; ".join(lines) + "."
            return "No NVMe SSD detected. Drives found: " + "; ".join(lines) + "."
        return "Storage drives: " + "; ".join(lines) + "."

    @staticmethod
    def _format_cpu_answer(cpu: dict[str, Any]) -> str:
        if not cpu.get("model_name") and not cpu.get("logical_cpus"):
            return "I don't know your CPU specs (" + "; ".join(cpu.get("data_gaps", [])) + ")."
        model = cpu.get("model_name") or "Unknown CPU"
        arch = cpu.get("architecture") or "unknown arch"
        cores = cpu.get("cores")
        threads = cpu.get("logical_cpus")
        detail = []
        if cores is not None:
            detail.append(f"{cores} cores")
        if threads is not None:
            detail.append(f"{threads} threads")
        detail_str = ", ".join(detail) if detail else "core count unknown"
        return f"CPU: {model} ({arch}, {detail_str})."

    @staticmethod
    def _format_gpu_answer(gpu: dict[str, Any]) -> str:
        gpus = gpu.get("gpus", [])
        if not gpus:
            return "I don't know what GPU you have (" + "; ".join(gpu.get("data_gaps", [])) + ")."
        desc = "; ".join(f"{g['description']} [{g['kind']}]" for g in gpus)
        return f"GPU(s): {desc}."

    def _ask_via_local_ollama(self, question: str) -> str | None:
        """100% local LLM tool-calling loop via Ollama `/api/chat`."""
        system_prompt = (
            "You are a local Linux hardware assistant. Never guess hardware specs. "
            "If you need facts, respond ONLY with JSON: {\"tool\": \"<tool_name>\"} using one of: "
            + ", ".join(t["name"] for t in HardwareToolRegistry.TOOL_SCHEMAS)
            + ". Once you have tool results, answer concisely and say 'I don't know' for any field in data_gaps."
        )
        messages = [{"role": "system", "content": system_prompt}] + self.history[-6:] + [
            {"role": "user", "content": question}
        ]
        url = os.environ.get("OLLAMA_CHAT_URL", "http://localhost:11434/api/chat")

        for _ in range(3):
            req = urllib.request.Request(
                url,
                data=json.dumps({"model": self.ollama_model, "messages": messages, "stream": False}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    reply = json.loads(resp.read().decode("utf-8")).get("message", {}).get("content", "").strip()
            except Exception:
                return None

            m = re.search(r'\{\s*"tool"\s*:\s*"([^"]+)"\s*\}', reply)
            if m:
                tool_name = m.group(1)
                try:
                    tool_out = self.registry.call_tool(tool_name)
                except ValueError as exc:
                    tool_out = {"error": str(exc)}
                messages.append({"role": "assistant", "content": reply})
                messages.append({"role": "user", "content": f"TOOL_RESULT ({tool_name}): {json.dumps(tool_out)}"})
                continue
            return reply or None
        return None
