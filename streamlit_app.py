"""Streamlit chat UI wrapping the LangGraph agent (Bonus A).

Run with::

    streamlit run streamlit_app.py
"""
from __future__ import annotations

import json

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from bitext_agent.config import settings
from bitext_agent.graph import build_agent
from bitext_agent.profile import load_profile
from langchain_core.messages import SystemMessage

st.set_page_config(page_title="Bitext Data Analyst Agent", page_icon="🛠️")


@st.cache_resource
def _agent():
    return build_agent()


compiled = _agent()

st.sidebar.title("Session")
session_id = st.sidebar.text_input("Session ID", value="streamlit-default")
user_id = st.sidebar.text_input("User ID", value="default")
if st.sidebar.button("Show profile"):
    st.sidebar.code(json.dumps(load_profile(user_id), indent=2))

st.title("🛠️ Bitext Customer-Service Data Agent")
st.caption(
    f"Model: `{settings.agent_model}` · Router: `{settings.router_model}` · "
    f"Max iterations: {settings.max_iterations}"
)

config = {"configurable": {"thread_id": session_id}}

# Replay prior turns from the checkpointer so the UI is restart-safe.
prior = compiled.graph.get_state(config)
prior_msgs = prior.values.get("messages", []) if prior and prior.values else []
for m in prior_msgs:
    if isinstance(m, HumanMessage):
        with st.chat_message("user"):
            st.markdown(m.content)
    elif isinstance(m, AIMessage) and m.content:
        with st.chat_message("assistant"):
            st.markdown(m.content)

prompt = st.chat_input("Ask a question about the Bitext dataset…")
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        steps = st.expander("🧠 Reasoning steps", expanded=False)
        placeholder = st.empty()
        seen = 0
        final_answer = ""
        initial = {
            "messages": [HumanMessage(content=prompt)],
            "user_id": user_id,
            "iterations": 0,
        }
        for event in compiled.graph.stream(
            initial, config=config, stream_mode="values"
        ):
            msgs = event.get("messages", [])
            for m in msgs[seen:]:
                if isinstance(m, AIMessage):
                    for tc in getattr(m, "tool_calls", None) or []:
                        steps.markdown(
                            f"**tool_call** `{tc['name']}` — `{json.dumps(tc.get('args', {}))}`"
                        )
                    if m.content:
                        final_answer = m.content
                        placeholder.markdown(final_answer)
                elif isinstance(m, ToolMessage):
                    content = str(m.content)
                    if len(content) > 600:
                        content = content[:600] + "…"
                    steps.markdown(f"**observation** `{m.name}` → `{content}`")
            seen = len(msgs)

    # Update profile asynchronously after the turn.
    try:
        from bitext_agent.profile import update_profile

        update_profile(user_id, prompt, final_answer)
    except Exception:
        pass
