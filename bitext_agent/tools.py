"""LangChain tools that expose the Bitext dataset to the agent.

Each tool has:
* A clear name and docstring describing *when* to use it.
* A Pydantic ``args_schema`` describing every parameter.
* A typed return value (always a string the LLM can reason over).
"""
from __future__ import annotations

import json
from typing import List, Optional

import pandas as pd
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from .config import settings
from .dataset import load_dataset_df
from .llm import build_llm

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class _Empty(BaseModel):
    """No arguments."""


class ListIntentsInput(BaseModel):
    category: Optional[str] = Field(
        None, description="Optional category to restrict the intents."
    )


class FilterByCategoryInput(BaseModel):
    category: str = Field(
        ...,
        description=(
            "Category name (e.g. 'REFUND', 'SHIPPING', 'ACCOUNT'). "
            "Case-insensitive. Use list_categories first if unsure."
        ),
    )


class FilterByIntentInput(BaseModel):
    intent: str = Field(
        ...,
        description=(
            "Intent label such as 'get_refund', 'cancel_order'. "
            "Case-insensitive. Use list_intents to discover valid values."
        ),
    )


class SearchInstructionsInput(BaseModel):
    query: str = Field(
        ...,
        description=(
            "Free-text phrase to search inside customer instructions. "
            "Use this when the user describes a topic in their own words "
            "(e.g. 'wants money back') rather than naming a category/intent."
        ),
    )
    max_results: int = Field(
        10, ge=1, le=50, description="Maximum number of matching rows to return."
    )


class ShowExamplesInput(BaseModel):
    category: Optional[str] = Field(
        None, description="Optional category filter (case-insensitive)."
    )
    intent: Optional[str] = Field(
        None, description="Optional intent filter (case-insensitive)."
    )
    n: int = Field(3, ge=1, le=20, description="Number of example rows to return.")


class CountRowsInput(BaseModel):
    category: Optional[str] = Field(None, description="Optional category filter.")
    intent: Optional[str] = Field(None, description="Optional intent filter.")
    query: Optional[str] = Field(
        None,
        description="Optional substring searched inside the 'instruction' column.",
    )


class IntentDistributionInput(BaseModel):
    category: Optional[str] = Field(
        None,
        description=(
            "If provided, return the intent distribution restricted to this "
            "category. Otherwise return the global intent distribution."
        ),
    )


class SummarizeInput(BaseModel):
    category: Optional[str] = Field(None, description="Category to summarize.")
    intent: Optional[str] = Field(None, description="Intent to summarize.")
    focus: str = Field(
        "instruction",
        description=(
            "Which column to summarize: 'instruction' for customer messages "
            "or 'response' for agent replies."
        ),
    )
    sample_size: int = Field(
        25, ge=5, le=100, description="How many rows to sample for the summary."
    )


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def _df() -> pd.DataFrame:
    return load_dataset_df()


def _format_rows(rows: pd.DataFrame, max_chars: int = 1800) -> str:
    records: List[dict] = []
    for _, row in rows.iterrows():
        records.append(
            {
                "category": row.get("category"),
                "intent": row.get("intent"),
                "instruction": str(row.get("instruction", ""))[:280],
                "response": str(row.get("response", ""))[:280],
            }
        )
    text = json.dumps(records, ensure_ascii=False, indent=2)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n... (truncated)"
    return text


def list_categories() -> str:
    """Return the sorted list of distinct categories in the dataset."""
    cats = sorted(_df()["category"].dropna().unique().tolist())
    return json.dumps({"categories": cats, "count": len(cats)})


def list_intents(category: Optional[str] = None) -> str:
    """Return the sorted list of distinct intents, optionally inside a category."""
    df = _df()
    if category:
        df = df[df["category"].str.upper() == category.upper()]
    intents = sorted(df["intent"].dropna().unique().tolist())
    return json.dumps({"intents": intents, "count": len(intents)})


def filter_by_category(category: str) -> str:
    """Return summary stats for rows whose category equals ``category``."""
    df = _df()
    subset = df[df["category"].str.upper() == category.upper()]
    return json.dumps(
        {
            "category": category.upper(),
            "row_count": int(len(subset)),
            "intents": sorted(subset["intent"].dropna().unique().tolist()),
        }
    )


def filter_by_intent(intent: str) -> str:
    """Return summary stats for rows whose intent equals ``intent``."""
    df = _df()
    subset = df[df["intent"].str.lower() == intent.lower()]
    return json.dumps(
        {
            "intent": intent.lower(),
            "row_count": int(len(subset)),
            "categories": sorted(subset["category"].dropna().unique().tolist()),
        }
    )


def search_instructions(query: str, max_results: int = 10) -> str:
    """Return rows whose 'instruction' contains ``query`` (case-insensitive)."""
    df = _df()
    mask = df["instruction"].astype(str).str.contains(query, case=False, na=False)
    subset = df[mask].head(max_results)
    return json.dumps(
        {
            "query": query,
            "match_count": int(mask.sum()),
            "returned": int(len(subset)),
            "rows": json.loads(_format_rows(subset)),
        },
        ensure_ascii=False,
    )


def show_examples(
    category: Optional[str] = None,
    intent: Optional[str] = None,
    n: int = 3,
) -> str:
    """Return ``n`` example rows, optionally filtered by category/intent."""
    df = _df()
    if category:
        df = df[df["category"].str.upper() == category.upper()]
    if intent:
        df = df[df["intent"].str.lower() == intent.lower()]
    if df.empty:
        return json.dumps({"rows": [], "note": "no rows matched the filter"})
    sample = df.sample(n=min(n, len(df)), random_state=None)
    return _format_rows(sample)


def count_rows(
    category: Optional[str] = None,
    intent: Optional[str] = None,
    query: Optional[str] = None,
) -> str:
    """Count rows matching any combination of category/intent/text query."""
    df = _df()
    if category:
        df = df[df["category"].str.upper() == category.upper()]
    if intent:
        df = df[df["intent"].str.lower() == intent.lower()]
    if query:
        df = df[df["instruction"].astype(str).str.contains(query, case=False, na=False)]
    return json.dumps(
        {
            "category": category,
            "intent": intent,
            "query": query,
            "count": int(len(df)),
        }
    )


def intent_distribution(category: Optional[str] = None) -> str:
    """Return the intent value counts, optionally restricted to one category."""
    df = _df()
    if category:
        df = df[df["category"].str.upper() == category.upper()]
    counts = (
        df["intent"].value_counts().head(50).to_dict() if not df.empty else {}
    )
    return json.dumps(
        {
            "category": category,
            "total": int(len(df)),
            "distribution": {k: int(v) for k, v in counts.items()},
        }
    )


def summarize_subset(
    category: Optional[str] = None,
    intent: Optional[str] = None,
    focus: str = "instruction",
    sample_size: int = 25,
) -> str:
    """LLM-powered summary of customer instructions or agent responses.

    Use this for *open-ended* questions like
    "summarize the FEEDBACK category" or
    "how do agents respond to cancellation requests?".
    """
    df = _df()
    if category:
        df = df[df["category"].str.upper() == category.upper()]
    if intent:
        df = df[df["intent"].str.lower() == intent.lower()]
    if df.empty:
        return json.dumps({"summary": "No rows matched the requested filter."})

    column = "response" if focus == "response" else "instruction"
    sample = df.sample(n=min(sample_size, len(df)), random_state=42)
    texts = sample[column].astype(str).str.slice(0, 350).tolist()
    bullet_block = "\n".join(f"- {t}" for t in texts)

    llm = build_llm(role="router")  # smaller model is enough for summarisation
    prompt = (
        "You are summarising a sample of customer-service "
        f"{'agent replies' if column == 'response' else 'customer messages'} "
        f"from the Bitext dataset (category={category!r}, intent={intent!r}).\n"
        "Produce a concise 4-6 bullet summary covering: common themes, typical "
        "tone, recurring requests/resolutions, and any notable patterns. "
        "Do NOT invent facts that are not present in the samples.\n\n"
        f"Samples:\n{bullet_block}"
    )
    result = llm.invoke(prompt)
    return json.dumps(
        {
            "category": category,
            "intent": intent,
            "focus": column,
            "sampled": int(len(sample)),
            "summary": getattr(result, "content", str(result)),
        },
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------------
# StructuredTool registry
# ---------------------------------------------------------------------------

TOOLS: List[StructuredTool] = [
    StructuredTool.from_function(
        func=list_categories,
        name="list_categories",
        description=(
            "List every distinct category in the dataset. Use this first when "
            "the user asks 'what categories exist?' or before filtering."
        ),
        args_schema=_Empty,
    ),
    StructuredTool.from_function(
        func=list_intents,
        name="list_intents",
        description=(
            "List every distinct intent. Pass an optional category to scope "
            "the list. Useful before filtering by intent."
        ),
        args_schema=ListIntentsInput,
    ),
    StructuredTool.from_function(
        func=filter_by_category,
        name="filter_by_category",
        description=(
            "Get a quick summary (row count + intents) for a given category. "
            "Use it as a first step before counting or sampling."
        ),
        args_schema=FilterByCategoryInput,
    ),
    StructuredTool.from_function(
        func=filter_by_intent,
        name="filter_by_intent",
        description=(
            "Get a quick summary (row count + categories) for a given intent "
            "such as 'get_refund' or 'cancel_order'."
        ),
        args_schema=FilterByIntentInput,
    ),
    StructuredTool.from_function(
        func=search_instructions,
        name="search_instructions",
        description=(
            "Full-text search across customer 'instruction' messages. Use it "
            "when the user describes a topic in plain language (e.g. 'people "
            "wanting their money back') instead of naming a category/intent."
        ),
        args_schema=SearchInstructionsInput,
    ),
    StructuredTool.from_function(
        func=show_examples,
        name="show_examples",
        description=(
            "Return N sample rows (instruction + agent response) from the "
            "dataset, optionally filtered by category and/or intent."
        ),
        args_schema=ShowExamplesInput,
    ),
    StructuredTool.from_function(
        func=count_rows,
        name="count_rows",
        description=(
            "Count rows matching any combination of category, intent and a "
            "free-text query. Use this for 'how many ...?' questions."
        ),
        args_schema=CountRowsInput,
    ),
    StructuredTool.from_function(
        func=intent_distribution,
        name="intent_distribution",
        description=(
            "Return the distribution (counts) of intents, optionally inside "
            "one category. Use for 'distribution of intents in X' questions."
        ),
        args_schema=IntentDistributionInput,
    ),
    StructuredTool.from_function(
        func=summarize_subset,
        name="summarize_subset",
        description=(
            "Produce a short natural-language summary of customer messages "
            "or agent responses for a given category/intent. Use this for "
            "open-ended questions like 'summarize the FEEDBACK category' or "
            "'how do agents typically respond to cancellation requests?'."
        ),
        args_schema=SummarizeInput,
    ),
]


def get_tools() -> List[StructuredTool]:
    """Return the list of tools exposed to the agent."""
    return TOOLS
