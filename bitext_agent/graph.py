"""LangGraph ReAct agent with router, persistent memory and user profile.

Graph topology::

       ┌────────┐    out_of_scope    ┌──────────┐
       │ router │ ─────────────────▶ │ decline  │ ──▶ END
       └────┬───┘                    └──────────┘
            │ structured / unstructured
            ▼
        ┌───────┐    tool_calls    ┌───────┐
        │ agent │ ───────────────▶ │ tools │ ──┐
        └───┬───┘ ◀────────────────└───────┘   │
            │ final answer                     │
            ▼                                  │
          END  ◀────── max-iterations fallback ┘
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .config import settings
from .llm import build_llm
from .profile import load_profile, update_profile
from .tools import get_tools

QueryKind = Literal["structured", "unstructured", "out_of_scope"]


class AgentState(TypedDict, total=False):
    messages: Annotated[List[AnyMessage], add_messages]
    query_kind: QueryKind
    iterations: int
    user_id: str


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

_ROUTER_SYSTEM = """You are a query router for a data analyst agent that
answers questions about the *Bitext customer-service dataset* (categories
like REFUND, SHIPPING, ACCOUNT; intents like get_refund, cancel_order;
columns: instruction, response).

Classify the LATEST user message into exactly one of:
- "structured":   a concrete data question (counts, lists, filters,
                  distributions, examples).
- "unstructured": an open-ended question that requires summarising or
                  characterising data from the dataset.
- "out_of_scope": anything that cannot be answered from this dataset
                  (general knowledge, creative writing, unrelated topics).

Reply with ONLY a JSON object: {"kind": "...", "reason": "..."}.
"""


def _route(state: AgentState) -> Dict[str, Any]:
    last_user = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    if last_user is None:
        return {"query_kind": "out_of_scope"}

    llm = build_llm(role="router")
    resp = llm.invoke(
        [SystemMessage(content=_ROUTER_SYSTEM), HumanMessage(content=last_user.content)]
    )
    text = getattr(resp, "content", str(resp))
    kind: QueryKind = "structured"
    try:
        start, end = text.find("{"), text.rfind("}")
        data = json.loads(text[start : end + 1])
        k = str(data.get("kind", "")).lower()
        if k in ("structured", "unstructured", "out_of_scope"):
            kind = k  # type: ignore[assignment]
    except Exception:
        pass
    return {"query_kind": kind, "iterations": 0}


def _route_branch(state: AgentState) -> str:
    return state.get("query_kind", "structured")


# ---------------------------------------------------------------------------
# Decline node (out-of-scope)
# ---------------------------------------------------------------------------

_DECLINE_TEXT = (
    "I can only answer questions about the Bitext customer-service dataset "
    "(categories, intents, example messages, agent responses, distributions, "
    "summaries, etc.). That question looks out-of-scope, so I'd rather not "
    "answer it from general knowledge. Try asking, for example, "
    "\"What categories exist in the dataset?\" or "
    "\"Summarize the FEEDBACK category.\""
)


def _decline(state: AgentState) -> Dict[str, Any]:
    return {"messages": [AIMessage(content=_DECLINE_TEXT)]}


# ---------------------------------------------------------------------------
# Agent (ReAct) node
# ---------------------------------------------------------------------------

_AGENT_SYSTEM = """You are a data-analyst assistant for the Bitext
customer-service dataset. Always answer using the tools provided — never
invent counts, categories or examples.

Guidelines:
* For structured questions, chain tools as needed
  (e.g. list_categories → filter_by_category → count_rows).
* For open-ended questions, prefer the `summarize_subset` tool.
* When the user phrases things informally (e.g. "people wanting their
  money back"), use `search_instructions` or first discover the right
  intent via `list_intents`.
* Be concise. After you have enough information, produce the final
  natural-language answer WITHOUT calling more tools.
* If the user asks for a query suggestion ("what should I ask next?"),
  propose ONE concrete follow-up query based on the conversation so far
  and ask for confirmation before executing anything.

User profile (persistent facts the user shared earlier):
{profile}
"""


def _make_agent_node(tools_list):
    llm = build_llm(role="agent").bind_tools(tools_list)

    def agent_node(state: AgentState) -> Dict[str, Any]:
        iterations = int(state.get("iterations", 0)) + 1
        user_id = state.get("user_id", "default")
        profile_text = json.dumps(load_profile(user_id), ensure_ascii=False)
        sys = SystemMessage(content=_AGENT_SYSTEM.format(profile=profile_text))
        resp = llm.invoke([sys, *state["messages"]])
        return {"messages": [resp], "iterations": iterations}

    return agent_node


def _agent_branch(state: AgentState) -> str:
    if state.get("iterations", 0) >= settings.max_iterations:
        return "fallback"
    last = state["messages"][-1] if state["messages"] else None
    tool_calls = getattr(last, "tool_calls", None) if last else None
    if tool_calls:
        return "tools"
    return "end"


def _fallback(state: AgentState) -> Dict[str, Any]:
    msg = (
        "I wasn't able to converge on a final answer within "
        f"{settings.max_iterations} reasoning steps. Could you rephrase or "
        "narrow the question? (e.g. specify a category like REFUND or an "
        "intent like get_refund)."
    )
    return {"messages": [AIMessage(content=msg)]}


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


@dataclass
class CompiledAgent:
    graph: Any  # langgraph CompiledGraph
    checkpointer: SqliteSaver
    _conn: sqlite3.Connection

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass


def build_agent() -> CompiledAgent:
    """Compile the LangGraph agent with a persistent SQLite checkpointer."""
    tools_list = get_tools()
    tool_node = ToolNode(tools_list)
    agent_node = _make_agent_node(tools_list)

    builder = StateGraph(AgentState)
    builder.add_node("router", _route)
    builder.add_node("decline", _decline)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)
    builder.add_node("fallback", _fallback)

    builder.set_entry_point("router")
    builder.add_conditional_edges(
        "router",
        _route_branch,
        {
            "structured": "agent",
            "unstructured": "agent",
            "out_of_scope": "decline",
        },
    )
    builder.add_conditional_edges(
        "agent",
        _agent_branch,
        {"tools": "tools", "end": END, "fallback": "fallback"},
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("decline", END)
    builder.add_edge("fallback", END)

    conn = sqlite3.connect(str(settings.checkpoint_db), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    graph = builder.compile(checkpointer=checkpointer)
    return CompiledAgent(graph=graph, checkpointer=checkpointer, _conn=conn)


# ---------------------------------------------------------------------------
# High-level run helper used by CLI / Streamlit
# ---------------------------------------------------------------------------


def run_turn(
    compiled: CompiledAgent,
    user_message: str,
    session_id: str,
    user_id: str = "default",
    verbose: bool = True,
) -> str:
    """Run one conversational turn and return the assistant's final reply."""
    config = {"configurable": {"thread_id": session_id}}
    initial = {
        "messages": [HumanMessage(content=user_message)],
        "user_id": user_id,
        "iterations": 0,
    }
    # Skip messages that were already in the persisted thread BEFORE this turn,
    # so verbose tracing only shows what the agent does in *this* turn.
    try:
        prior = compiled.graph.get_state(config).values.get("messages", [])
        seen = len(prior)
    except Exception:
        seen = 0
    final_state: Optional[Dict[str, Any]] = None
    for event in compiled.graph.stream(initial, config=config, stream_mode="values"):
        final_state = event
        if verbose:
            msgs = event.get("messages", [])
            for m in msgs[seen:]:
                _trace(m)
            seen = len(msgs)

    assert final_state is not None
    last_ai = next(
        (m for m in reversed(final_state["messages"]) if isinstance(m, AIMessage)),
        None,
    )
    reply = last_ai.content if last_ai else ""
    try:
        update_profile(user_id, user_message, reply)
    except Exception:
        pass
    return reply


def _trace(message: AnyMessage) -> None:
    if isinstance(message, HumanMessage):
        return  # user input already visible
    if isinstance(message, AIMessage):
        tool_calls = getattr(message, "tool_calls", None) or []
        for tc in tool_calls:
            print(f"  ↳ tool_call: {tc['name']}({json.dumps(tc.get('args', {}))})")
        if message.content:
            print(f"[assistant] {message.content}")
    elif isinstance(message, ToolMessage):
        content = str(message.content)
        if len(content) > 400:
            content = content[:400] + "... (truncated)"
        print(f"  ↳ observation [{message.name}]: {content}")
