Supervisor Agent (LangGraph + LangChain)
=====================================

This repository contains a small example project that demonstrates a supervisor-managed multi-agent system built with LangGraph and LangChain. The system shows how to coordinate specialized agents (workers) using a supervisor agent that routes tasks, collects results, and decides when the conversation is finished.

Key components
 - `main.py`: Entrypoint that builds the workflow and invokes the graph with an initial user message and state.
 - `src/graph/workflow.py`: Constructs the state graph (supervisor and worker nodes) and compiles it.
 - `src/agents/supervisor_agent.py`: The supervisor agent that routes incoming messages to workers and decides when to finish.
 - `src/agents/multi_agents.py`: Worker agents (`information_node`, `booking_node`) and helper functions to create agent instances.
 - `src/tools/booking_tools.py`: Tool implementations used by the booking agent (check availability, set/cancel/reschedule appointments).
 - `src/models/tooling_models.py`: Pydantic models used by tools for input validation.
 - `src/states/agent_state.py`: TypedDict for the graph state, including `messages`, `id_number`, and `dialog_state`.

Why this repo
 - Demonstrates: supervisor routing, tool integration, and stateful multi-agent coordination.
 - Shows practical fixes: message-role handling, Pydantic schema fixes, injecting shared context (e.g. `id_number`) into worker nodes, and loop-detection to avoid recursive routing.

How to run
1. Create and activate your virtual environment and install dependencies from `pyproject.toml` (or the tools you use for LangChain / LangGraph).
2. Set your OpenAI (or other LLM) credentials in environment variables or a `.env` file.
3. Run:

```powershell
& ".venv/Scripts/python.exe" "main.py"
```

Notes & troubleshooting
- If you see a Pydantic error about `pattern` applied to an `int`, check `src/models/tooling_models.py` — ID fields should be strings when using regex `pattern` constraints.
- If the graph reaches recursion limits, verify the supervisor routing logic and add loop-detection or better finish conditions (see `src/agents/supervisor_agent.py`).

Further reading
- Medium article used as a reference / walkthrough: https://medium.com/@anuragmishra_27746/building-multi-agents-supervisor-system-from-scratch-with-langgraph-langsmith-b602e8c2c95d

License
---
This example is provided as-is for educational purposes.

