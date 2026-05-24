# Bitext Customer-Service Data Analyst Agent

A LangGraph **ReAct** agent that answers questions about the
[Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).
It supports structured queries, open-ended summarisation, persistent
conversation memory, a per-user profile, and exposes its tools over an
**MCP** server via FastMCP. A Streamlit UI and an interactive query
recommender are included as bonuses.

---

## 1. Setup (≤ 5 minutes)

```bash
git clone <this-repo>
cd <this-repo>

python -m venv .venv
. .venv/Scripts/activate           # Windows PowerShell
# or: source .venv/bin/activate    # macOS / Linux

pip install -r requirements.txt
```

Create a `.env` file (or export the variable) with your Nebius Token
Factory key:

```env
NEBIUS_API_KEY=your-nebius-key
# Optional overrides (defaults shown):
# NEBIUS_BASE_URL=https://api.tokenfactory.nebius.com/v1/
# AGENT_MODEL=openai/gpt-oss-120b
# ROUTER_MODEL=google/gemma-3-27b-it
```

The first run will fetch the Bitext dataset from Hugging Face and cache
it under `data/bitext_customer_support.csv`.

## 2. Run the CLI

```bash
python main.py --session my_session --user alice
```

* `--session` selects the LangGraph thread; reuse the same value to
  resume the conversation after a restart.
* `--user` selects the persistent user profile file
  (`state/profiles/<user>.json`).
* Type `profile` at the prompt to inspect what the agent remembers
  about you, `exit` to quit.

Example session:

```
you> What categories exist in the dataset?
  ↳ tool_call: list_categories({})
  ↳ observation [list_categories]: {"categories": ["ACCOUNT", ...]}
agent> The dataset contains 11 categories: ACCOUNT, CANCELLATION_FEE, ...

you> How many refund requests did we get?
  ↳ tool_call: filter_by_intent({"intent": "get_refund"})
  ↳ tool_call: count_rows({"intent": "get_refund"})
agent> There are 1,076 refund requests (intent=get_refund).
```

## 3. Run the MCP server

```bash
# stdio transport (default — used by most MCP clients)
python mcp_server.py

# or HTTP transport
python mcp_server.py --http --host 127.0.0.1 --port 8765
```

### Calling a tool from a client

A self-contained demo client is provided:

```bash
python mcp_client_demo.py mcp_list_categories
python mcp_client_demo.py mcp_count_rows '{"intent": "get_refund"}'
python mcp_client_demo.py mcp_show_examples '{"category": "SHIPPING", "n": 3}'
```

It spawns `mcp_server.py` over stdio, lists the tools, then calls the
requested one. Any FastMCP-compatible client (Claude Desktop, MCP
Inspector, etc.) can point at `mcp_server.py` in the same way.

## 4. Streamlit UI (Bonus A)

```bash
streamlit run streamlit_app.py
```

The sidebar lets you pick a **session ID** and **user ID**. Reasoning
steps (tool calls + observations) are shown in an expander above each
answer.

## 5. Notebook

The same end-to-end walkthrough — data exploration, tool definitions,
graph construction, demo queries, MCP server, and the query
recommender — is collected in [`assignment3.ipynb`](assignment3.ipynb).

---

## Architecture overview

```
       ┌────────┐   out_of_scope    ┌─────────┐
       │ router │ ────────────────▶ │ decline │ ─▶ END
       └────┬───┘                   └─────────┘
            │ structured / unstructured
            ▼
        ┌───────┐   tool_calls    ┌───────┐
        │ agent │ ──────────────▶ │ tools │ ─┐
        └───┬───┘ ◀───────────────└───────┘  │
            │ final answer                   │
            ▼                                │
          END  ◀──── max-iterations fallback ┘
```

* **Router node** classifies each turn as `structured`, `unstructured`,
  or `out_of_scope`. Out-of-scope queries are politely declined; the
  LLM is not allowed to answer them from general knowledge.
* **Agent node** is a ReAct loop using `bind_tools` on the main LLM.
* **Tool node** is LangGraph's `ToolNode` driving the structured tools
  in [`bitext_agent/tools.py`](bitext_agent/tools.py) — each tool has a
  Pydantic schema and a clear docstring that tells the LLM *when* to
  use it.
* **Max-iterations fallback** (default 12) returns a graceful message
  if the agent has not converged.
* **Episodic memory** uses a `SqliteSaver` checkpointer
  (`state/checkpoints.sqlite`) keyed by `session_id`, so conversations
  survive process restarts.
* **User profile** is a small JSON file per user
  (`state/profiles/<user>.json`) updated after every turn by a
  cheap LLM call that distils stable facts (name, interests,
  preferences) — *not* raw conversation.

### Model choice

All calls go through one wrapper ([`bitext_agent/llm.py`](bitext_agent/llm.py))
that targets the Nebius Token Factory OpenAI-compatible endpoint
(`https://api.tokenfactory.nebius.com/v1/`). Two roles are configured:

| Role | Model (Nebius Token Factory) | Catalog price | Speed | Why this model |
|------|------------------------------|---------------|-------|----------------|
| **Main agent** (ReAct loop, tool calling) | `openai/gpt-oss-120b` | $0.15 / $0.60 per 1M | 40 Tok/s | Open-weight **agentic** model with configurable reasoning, full CoT visibility, strong tool use, and fine-tuning support. It is the best price-for-tool-calling option on the Nebius catalog: ~2x faster than `Llama-3.3-70B-Instruct` (25 Tok/s) for only ~$0.02 more per 1M input tokens, and its tool-use reliability is materially higher — which matters because every agent turn issues function calls into the Bitext tools. Pure “thinking” models (e.g. DeepSeek-R1, `*-Thinking` variants) were avoided because their `<think>` blocks can break LangGraph’s tool-call parsing. |
| **Router, summariser, profile-updater** | `google/gemma-3-27b-it` | $0.10 / $0.30 per 1M | 20 Tok/s | Google’s mid-size model optimised for high-quality instruction following, coding, and multilingual performance. The previous pick (`gemma-2-2b-it`) was retired from the Nebius catalog, so we moved up to the next Gemma generation. At $0.10 in / $0.30 out per 1M tokens it is still in the cheap tier, and its stronger instruction-following gives more reliable one-shot JSON for the router and tighter profile / summary outputs — worth the speed trade-off given how short these prompts are. |

Both can be overridden via the `AGENT_MODEL` / `ROUTER_MODEL`
environment variables, and the endpoint via `NEBIUS_BASE_URL`.

### Tools exposed to the agent

| Tool | Purpose |
|------|---------|
| `list_categories` | List the distinct categories. |
| `list_intents` | List intents (optionally inside a category). |
| `filter_by_category` | Row count + intents for one category. |
| `filter_by_intent` | Row count + categories for one intent. |
| `search_instructions` | Free-text search inside customer messages. |
| `show_examples` | Return N example rows (instruction + response). |
| `count_rows` | Count rows by category/intent/text query. |
| `intent_distribution` | Distribution of intents (optionally per category). |
| `summarize_subset` | LLM-powered summary of a slice of the data. |

Seven of these are re-exposed over MCP in `mcp_server.py`.

### Bonus B – Query recommender

When the user says *"what should I query next?"* (or similar), the
agent uses the system prompt to suggest **one** concrete follow-up
query — grounded in the conversation history and user profile — and
**waits for confirmation** before executing it. See the demo cell in
[`assignment3.ipynb`](assignment3.ipynb).
