#!/usr/bin/env python3
"""Manage alternating Gemini <-> Claude turns for ICT optimization."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

STATE_FILE = Path(__file__).resolve().parent / ".iteration_state.json"


def load_state() -> dict:
    if not STATE_FILE.exists():
        raise FileNotFoundError(f"State file not found: {STATE_FILE}")
    with STATE_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_state(state: dict) -> None:
    with STATE_FILE.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(state, f, indent=2)
        f.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect or advance the Gemini/Claude ICT optimization rotation."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--status",
        action="store_true",
        help="Print the current iteration number and active model.",
    )
    group.add_argument(
        "--advance",
        action="store_true",
        help="Increment iteration, flip next_model, and update last_run_at.",
    )
    args = parser.parse_args()

    state = load_state()
    rotation = state.get("rotation", ["gemini", "claude"])
    model_ids = state.get("model_ids", {})

    if args.status:
        active_model = state.get("next_model", rotation[0])
        print(
            json.dumps(
                {
                    "iteration": state.get("iteration", 1),
                    "next_model": active_model,
                    "active_model_id": model_ids.get(active_model, active_model),
                    "rotation": rotation,
                    "model_ids": model_ids,
                    "focus": state.get("focus"),
                    "package_dir": state.get("package_dir"),
                    "operators": state.get("operators", []),
                    "last_run_at": state.get("last_run_at"),
                },
                indent=2,
            )
        )
        return 0

    if args.advance:
        current_model = state.get("next_model", rotation[0])
        try:
            idx = rotation.index(current_model)
            next_model = rotation[(idx + 1) % len(rotation)]
        except ValueError:
            next_model = rotation[0]
        previous_iteration = state.get("iteration", 1)
        state["iteration"] = previous_iteration + 1
        state["next_model"] = next_model
        state["last_run_at"] = datetime.now(timezone.utc).isoformat()
        save_state(state)
        print(
            json.dumps(
                {
                    "completed_iteration": previous_iteration,
                    "completed_model": current_model,
                    "completed_model_id": model_ids.get(current_model, current_model),
                    "next_iteration": state["iteration"],
                    "next_model": state["next_model"],
                    "next_model_id": model_ids.get(state["next_model"], state["next_model"]),
                    "last_run_at": state["last_run_at"],
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
