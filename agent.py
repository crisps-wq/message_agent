from __future__ import annotations

import json
import os
import re
import signal
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class AgentResponse:
    text: str
    intent: str = "unknown"
    confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


Preprocessor = Callable[[str], str]
Postprocessor = Callable[[AgentResponse], AgentResponse]
Predicate = Callable[[str, Dict[str, Any]], bool]
Handler = Callable[[str, Dict[str, Any]], AgentResponse]


class MessageAgent:
    """
    A lightweight, extensible agent for handling user messages.

    Features:
    - Rule-based handler registry with predicates
    - Simple persistent memory (JSON file)
    - Pluggable pre/post-processors
    - Sensible built-in intents (greet, help, farewell, echo, fallback)
    """

    def __init__(
        self,
        memory_path: str = ".agent_memory.json",
        preprocessors: Optional[List[Preprocessor]] = None,
        postprocessors: Optional[List[Postprocessor]] = None,
    ) -> None:
        self.memory_path = memory_path
        self._memory: Dict[str, Any] = {}
        self._handlers: List[Tuple[Predicate, Handler]] = []
        self._preprocessors: List[Preprocessor] = preprocessors or []
        self._postprocessors: List[Postprocessor] = postprocessors or []

        self._install_default_handlers()
        self._load_memory()

    # ------------------------ Public API ------------------------
    def register_handler(self, predicate: Predicate, handler: Handler) -> None:
        self._handlers.append((predicate, handler))

    def add_preprocessor(self, preprocessor: Preprocessor) -> None:
        self._preprocessors.append(preprocessor)

    def add_postprocessor(self, postprocessor: Postprocessor) -> None:
        self._postprocessors.append(postprocessor)

    def process(self, message: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        if context is None:
            context = {}

        original_message = message
        for preprocessor in self._preprocessors:
            try:
                message = preprocessor(message)
            except Exception as preprocessor_error:
                return AgentResponse(
                    text=f"Preprocessor error: {preprocessor_error}",
                    intent="error",
                    confidence=1.0,
                    metadata={"stage": "preprocessor"},
                )

        for predicate, handler in self._handlers:
            try:
                if predicate(message, context):
                    response = handler(message, context)
                    response.metadata.setdefault("received_at", datetime.utcnow().isoformat() + "Z")
                    response.metadata.setdefault("original_message", original_message)
                    break
            except Exception as handler_error:
                response = AgentResponse(
                    text=f"Handler error: {handler_error}",
                    intent="error",
                    confidence=1.0,
                    metadata={"stage": "handler"},
                )
                break
        else:
            response = self._fallback_handler(message, context)

        for postprocessor in self._postprocessors:
            try:
                response = postprocessor(response)
            except Exception as postprocessor_error:
                return AgentResponse(
                    text=f"Postprocessor error: {postprocessor_error}",
                    intent="error",
                    confidence=1.0,
                    metadata={"stage": "postprocessor"},
                )

        self._save_memory()
        return response

    def reset_memory(self) -> None:
        self._memory = {}
        self._save_memory()

    def str():
        pass
    # ------------------------ Defaults ------------------------
    def _install_default_handlers(self) -> None:
        self.add_preprocessor(lambda m: m.strip())
        self.add_preprocessor(lambda m: re.sub(r"\s+", " ", m))

        def is_greeting(message: str, _: Dict[str, Any]) -> bool:
            return bool(re.match(r"^(hi|hello|hey)\b", message, re.IGNORECASE))

        def handle_greeting(message: str, context: Dict[str, Any]) -> AgentResponse:
            user_name = context.get("user_name") or self._memory.get("user_name")
            if not user_name:
                # best-effort extraction from message like "hi, I'm Alice"
                name_match = re.search(r"i\s*'?m\s+(?P<name>[A-Za-z][A-Za-z\-']{1,29})", message, re.IGNORECASE)
                if name_match:
                    user_name = name_match.group("name")
                    self._memory["user_name"] = user_name
            greeting_name = f", {user_name}" if user_name else ""
            return AgentResponse(text=f"Hello{greeting_name}! How can I help you today?", intent="greet", confidence=0.95)

        self.register_handler(is_greeting, handle_greeting)

        def is_help(message: str, _: Dict[str, Any]) -> bool:
            return any(keyword in message.lower() for keyword in ["help", "what can you do", "commands", "?help"])

        def handle_help(_: str, __: Dict[str, Any]) -> AgentResponse:
            help_text = (
                "I can respond to greetings, simple echoes, and goodbyes. "
                "Type anything, use '/echo your text', or '/reset' to clear memory."
            )
            return AgentResponse(text=help_text, intent="help", confidence=0.9)

        self.register_handler(is_help, handle_help)

        def is_farewell(message: str, _: Dict[str, Any]) -> bool:
            return bool(re.search(r"\b(bye|goodbye|see ya|ttyl)\b", message, re.IGNORECASE))

        def handle_farewell(_: str, __: Dict[str, Any]) -> AgentResponse:
            return AgentResponse(text="Goodbye! 👋", intent="farewell", confidence=0.9)

        self.register_handler(is_farewell, handle_farewell)

        def is_echo(message: str, _: Dict[str, Any]) -> bool:
            return message.lower().startswith("/echo ") or message.lower() == "/echo"

        def handle_echo(message: str, _: Dict[str, Any]) -> AgentResponse:
            parts = message.split(" ", 1)
            text_to_echo = parts[1] if len(parts) > 1 else ""
            return AgentResponse(text=text_to_echo, intent="echo", confidence=0.99)

        self.register_handler(is_echo, handle_echo)

    def _fallback_handler(self, message: str, _: Dict[str, Any]) -> AgentResponse:
        recent_messages: List[str] = self._memory.setdefault("recent_messages", [])
        recent_messages.append(message)
        if len(recent_messages) > 20:
            recent_messages.pop(0)
        return AgentResponse(
            text="I am not sure how to handle that yet. Try 'help' to see options.",
            intent="fallback",
            confidence=0.2,
            metadata={"recent_messages_count": len(recent_messages)},
        )

    # ------------------------ Memory ------------------------
    def _load_memory(self) -> None:
        if not self.memory_path:
            self._memory = {}
            return
        if not os.path.exists(self.memory_path):
            self._memory = {}
            return
        try:
            with open(self.memory_path, "r", encoding="utf-8") as file:
                self._memory = json.load(file)
        except Exception:
            self._memory = {}

    def _save_memory(self) -> None:
        if not self.memory_path:
            return
        try:
            with open(self.memory_path, "w", encoding="utf-8") as file:
                json.dump(self._memory, file, indent=2, ensure_ascii=False)
        except Exception:
            pass


def _install_signal_handlers(on_interrupt: Callable[[], None]) -> None:
    def _handler(signum: int, _: Any) -> None:
        on_interrupt()
        sys.exit(0)

    try:
        signal.signal(signal.SIGINT, _handler)
        signal.signal(signal.SIGTERM, _handler)
    except Exception:
        pass


def _print_cli_help() -> None:
    print(
        "\nCommands:\n"
        "  /help           Show help\n"
        "  /echo TEXT      Echo back TEXT\n"
        "  /reset          Clear agent memory\n"
        "  /whoami NAME    Set your name in memory\n"
        "  /quit           Exit the chat\n"
    )


def _run_repl() -> int:
    agent = MessageAgent()

    def _on_interrupt() -> None:
        print("\nExiting... Bye!")

    _install_signal_handlers(_on_interrupt)
    print("Message Agent ready. Type '/help' for options.\n")
    while True:
        try:
            user_input = input("> ").strip()
        except EOFError:
            print()
            break

        if not user_input:
            continue

        if user_input.lower() in {"/quit", ":q", "exit"}:
            print("Bye!")
            break

        if user_input.lower() in {"/help", "help", "?", "-h", "--help"}:
            _print_cli_help()
            continue

        if user_input.lower().startswith("/reset"):
            agent.reset_memory()
            print("Memory cleared.")
            continue

        if user_input.lower().startswith("/whoami"):
            parts = user_input.split(" ", 1)
            if len(parts) == 2 and parts[1].strip():
                agent._memory["user_name"] = parts[1].strip()
                agent._save_memory()
                print(f"Okay, I'll call you {parts[1].strip()}.")
            else:
                print("Usage: /whoami NAME")
            continue

        response = agent.process(user_input)
        print(response.text)

    return 0


def _run_one_shot(message: str) -> int:
    agent = MessageAgent()
    response = agent.process(message)
    print(response.text)
    return 0


def main(argv: List[str]) -> int:
    if len(argv) == 0:
        return _run_repl()
    if argv[0] in {"-h", "--help"}:
        _print_cli_help()
        return 0
    return _run_one_shot(" ".join(argv))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

