"""Tests for the Linux Hardware Q&A Assistant (Problem 2)."""

from __future__ import annotations

import unittest

from problem2_hardware_qa.assistant import HardwareQAAssistant
from problem2_hardware_qa.executor import (
    CommandResult,
    MockLinuxBackend,
    default_mock_commands,
    is_allowed_sysfs_path,
)
from problem2_hardware_qa.tools import HardwareToolRegistry


class TestHardwareQAAssistant(unittest.TestCase):
    def test_ram_upgrade_example_and_followups(self) -> None:
        assistant = HardwareQAAssistant(backend=MockLinuxBackend())

        ans_ram = assistant.ask("How much RAM do I have?")
        self.assertIn("16.0 GB", ans_ram)

        ans_upgrade = assistant.ask("Can I add more RAM, and how much?")
        self.assertIn("1 of 2 slots", ans_upgrade)
        self.assertIn("64.0 GB", ans_upgrade)
        self.assertIn("32.0 GB", ans_upgrade)

        ans_ssd = assistant.ask("Is my SSD NVMe?")
        self.assertIn("Yes", ans_ssd)
        self.assertIn("NVMe SSD", ans_ssd)

        ans_gpu = assistant.ask("and what about the GPU?")
        self.assertIn("RTX 4060", ans_gpu)

    def test_followup_context_preserved(self) -> None:
        assistant = HardwareQAAssistant(backend=MockLinuxBackend())
        assistant.ask("How much RAM do I have?")
        # Ambiguous follow-up without mentioning RAM
        ans = assistant.ask("Can I add more?")
        self.assertIn("1 of 2 slots", ans)

    def test_dmidecode_permission_denied_says_i_dont_know(self) -> None:
        cmds = default_mock_commands()
        cmds["dmidecode_memory"] = CommandResult(
            command_id="dmidecode_memory",
            ok=False,
            stdout="",
            stderr="/dev/mem: Permission denied",
            exit_code=1,
            permission_denied=True,
        )
        assistant = HardwareQAAssistant(backend=MockLinuxBackend(commands=cmds))
        ans = assistant.ask("Can I add more RAM, and how much?")
        self.assertIn("16.0 GB", ans)
        self.assertIn("I don't know", ans)
        self.assertIn("root privileges", ans)

    def test_missing_lscpu_falls_back_to_proc_cpuinfo(self) -> None:
        cmds = default_mock_commands()
        cmds["lscpu_json"] = CommandResult(
            command_id="lscpu_json",
            ok=False,
            stdout="",
            stderr="lscpu not found",
            exit_code=127,
            missing_binary=True,
        )
        assistant = HardwareQAAssistant(backend=MockLinuxBackend(commands=cmds))
        ans = assistant.ask("What CPU do I have?")
        self.assertIn("i7-1360P", ans)

    def test_safety_allowlist_blocks_arbitrary_commands_and_paths(self) -> None:
        backend = MockLinuxBackend()
        registry = HardwareToolRegistry(backend)

        with self.assertRaises(ValueError):
            backend.run_allowed("rm -rf /")

        with self.assertRaises(ValueError):
            registry.call_tool("run_shell", {"cmd": "cat /etc/shadow"})

        with self.assertRaises(ValueError):
            registry.call_tool("get_cpu_info", {"unexpected": "arg"})

        self.assertFalse(is_allowed_sysfs_path("/etc/shadow"))
        self.assertFalse(is_allowed_sysfs_path("/proc/../etc/passwd"))
        self.assertTrue(is_allowed_sysfs_path("/proc/meminfo"))
        self.assertTrue(is_allowed_sysfs_path("/sys/block/nvme0n1/queue/rotational"))


if __name__ == "__main__":
    unittest.main()
