# message_agent

Lightweight Python agent for handling your messages with simple intents, memory, and a CLI.

## Quick start

Run an interactive REPL:

```bash
python3 /workspace/agent.py
```

Run one-shot processing:

```bash
python3 /workspace/agent.py "hello, I'm Alex"
```

## Features

- Greeting, help, echo, and farewell intents
- Pluggable pre/post processors
- Simple JSON memory persisted to `.agent_memory.json`
- CLI commands: `/help`, `/echo TEXT`, `/reset`, `/whoami NAME`, `/quit`

## Extend

Open `agent.py` and register your own predicate/handler pair:

```python
def is_thanks(message: str, _ctx: dict) -> bool:
    return "thanks" in message.lower()

def handle_thanks(_message: str, _ctx: dict) -> AgentResponse:
    return AgentResponse(text="You're welcome!", intent="gratitude", confidence=0.9)

agent = MessageAgent()
agent.register_handler(is_thanks, handle_thanks)
```
