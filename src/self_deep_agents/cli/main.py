"""CLI entry point for selfDeepAgents (sda command)."""

from __future__ import annotations

import typer

from self_deep_agents.cli.commands.run import run_command

app = typer.Typer(
    name="sda",
    help="SelfDeepAgents: LangGraph agent + DSPy optimization framework.",
    no_args_is_help=True,
)

app.command("run", help="Run the agent on a query")(run_command)


if __name__ == "__main__":
    app()
