"""Interactive CLI entry point.

Usage::

    python main.py --session my_session --user alice
"""
from __future__ import annotations

import argparse
import sys

from bitext_agent.graph import build_agent, run_turn
from bitext_agent.profile import render_profile


def main() -> int:
    parser = argparse.ArgumentParser(description="Bitext data analyst agent")
    parser.add_argument(
        "--session",
        default="default",
        help="Session ID used by the LangGraph checkpointer (persists across restarts).",
    )
    parser.add_argument(
        "--user",
        default="default",
        help="User ID used to load/store the persistent user profile.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Hide intermediate tool calls / observations.",
    )
    args = parser.parse_args()

    print(f"Bitext agent ready. session={args.session!r} user={args.user!r}")
    print("Type your question (or 'exit', 'profile', 'reset').\n")

    compiled = build_agent()
    try:
        while True:
            try:
                user_input = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                break
            if user_input.lower() == "profile":
                print(render_profile(args.user))
                continue
            try:
                reply = run_turn(
                    compiled,
                    user_message=user_input,
                    session_id=args.session,
                    user_id=args.user,
                    verbose=not args.quiet,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[error] {exc}")
                continue
            print(f"agent> {reply}\n")
    finally:
        compiled.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
