"""Interactive CLI chat interface for the Linux Hardware Q&A Assistant."""

from __future__ import annotations

import argparse
import sys

from .assistant import HardwareQAAssistant
from .executor import LocalLinuxBackend, MockLinuxBackend


def run_demo(use_mock: bool = True) -> None:
    backend = MockLinuxBackend() if use_mock else LocalLinuxBackend()
    assistant = HardwareQAAssistant(backend=backend)
    sample_questions = [
        "How much RAM do I have?",
        "Can I add more RAM, and how much?",
        "Is my SSD NVMe?",
        "and what about the GPU?",
    ]
    print("=== Linux Hardware Q&A Assistant (Demo) ===")
    for q in sample_questions:
        print(f"\nUser: {q}")
        print(f"Assistant: {assistant.ask(q)}")
    print("\nTool Audit Log:", assistant.registry.audit_log)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Linux Hardware Q&A Assistant")
    parser.add_argument("--mock", action="store_true", help="Use mock Linux laptop hardware fixture")
    parser.add_argument("--demo", action="store_true", help="Run scripted multi-turn demo")
    parser.add_argument("--local-llm", action="store_true", help="Use local Ollama model for tool-calling")
    args = parser.parse_args(argv)

    if args.demo:
        run_demo(use_mock=args.mock or sys.platform != "linux")
        return 0

    backend = MockLinuxBackend() if (args.mock or sys.platform != "linux") else LocalLinuxBackend()
    assistant = HardwareQAAssistant(backend=backend, use_local_ollama=args.local_llm)
    print("Linux Hardware Q&A Assistant (type 'exit' to quit)")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"exit", "quit"}:
            break
        print(f"Assistant: {assistant.ask(q)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
