"""Connect LangChain to Ollama on this computer only."""

import logging

from langchain.agents import create_agent
from langchain.agents.middleware import AgentState, after_model
from langchain.messages import SystemMessage, ToolMessage
from langsmith import tracing_context
from typing_extensions import NotRequired
from .prompts import EVIDENCE_REMINDER, SYSTEM

MODEL = "qwen3:4b"
HOST = "http://127.0.0.1:11434"
MAX_OUTPUT_TOKENS = 2048
logger = logging.getLogger("swimai.agent")


class EvidenceState(AgentState):
    evidence_retries: NotRequired[int]


@after_model(state_schema=EvidenceState, can_jump_to=["model"])
def require_evidence(state: EvidenceState, runtime):
    """Give Qwen one chance to repair a skipped tool call inside LangChain."""
    messages = state["messages"]
    last = messages[-1]
    if (
        last.type != "ai"
        or getattr(last, "tool_calls", [])
        or last.response_metadata.get("done_reason") == "length"
        or state.get("evidence_retries", 0) >= 1
        or any(isinstance(m, ToolMessage) and m.status == "success" for m in messages)
    ):
        return None
    logger.info("Retrying Qwen once because it skipped required tool evidence.")
    return {
        "messages": [SystemMessage(content=EVIDENCE_REMINDER)],
        "evidence_retries": 1,
        "jump_to": "model",
    }


def local_model():
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=MODEL,
        base_url=HOST,
        temperature=0,
        # This Qwen template still reasons when think=False. Preserve its
        # separate reasoning field in LangChain's tool-call message history,
        # and budget for reasoning plus the final answer (not just prose).
        reasoning=True,
        num_ctx=4096,
        num_predict=MAX_OUTPUT_TOKENS,
        client_kwargs={"timeout": 120.0, "trust_env": False},
    )


def check_tools(tools):
    with tracing_context(enabled=False):
        return [{"name": tool.name, "result": tool.invoke({})} for tool in tools]


def answer(question, tools, model=None, history=None):
    with tracing_context(enabled=False):
        agent = create_agent(
            model if model is not None else local_model(),
            tools=tools,
            system_prompt=SYSTEM,
            middleware=[require_evidence],
        )
        state = agent.invoke(
            {"messages": [*(history or []), {"role": "user", "content": question}]},
            config={"recursion_limit": 12},
        )
    messages = state["messages"]
    evidence = [
        {"name": m.name, "result": m.content}
        for m in messages
        if isinstance(m, ToolMessage)
        and m.status == "success"
        and m.name in {t.name for t in tools}
    ]
    last = messages[-1]
    text = last.text.strip()
    reason = None
    if last.response_metadata.get("done_reason") == "length":
        reason = "Model reached its token limit before completing an answer."
    elif last.type != "ai" or getattr(last, "tool_calls", []):
        reason = "Model did not finish its tool-call workflow."
    elif not evidence:
        reason = "Model did not return a successful tool call."
    elif not text:
        reason = "Model returned no answer text after reading the tools."
    if reason:
        # Log protocol metadata only, never questions, measurements or reasoning.
        logger.warning(
            "%s History: %s",
            reason,
            [
                {
                    "type": m.type,
                    "tool": m.name,
                    "tool_calls": [c["name"] for c in getattr(m, "tool_calls", [])],
                    "done_reason": m.response_metadata.get("done_reason"),
                    "eval_count": m.response_metadata.get("eval_count"),
                }
                for m in messages
            ],
        )
        return {
            "source": "tools",
            "answer": reason + " Showing direct tool results.",
            "evidence": check_tools(tools),
        }
    return {"source": MODEL, "answer": text, "evidence": evidence}
