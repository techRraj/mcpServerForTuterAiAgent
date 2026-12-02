"""Agent creation and execution (used by server.py)."""
import os
from typing import Optional

from db import create_session, get_history, save_message
from llm_client import chat_completion


def create_and_run_agent(
    agent_name: str,
    system_prompt: str,
    task: str,
    session_id: Optional[str] = None,
    model: Optional[str] = None,
) -> dict:
    """Create an agent with optional conversation memory."""
    sid = create_session(session_id)
    history = get_history(sid)  # fixed: latest 20, chronological

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": task})

    save_message(sid, "user", task)

    try:
        result = chat_completion(messages, temperature=0.7)
        save_message(sid, "assistant", result)
        return {
            "agent_name": agent_name,
            "session_id": sid,
            "status": "success",
            "result": result,
            "history_length": len(history),
            "model_used": model or os.getenv("OPENROUTER_MODEL"),
        }
    except Exception as e:
        return {
            "agent_name": agent_name,
            "session_id": sid,
            "status": "error",
            "error": str(e),
        }