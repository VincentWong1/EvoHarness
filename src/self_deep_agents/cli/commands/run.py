"""CLI command: sda run -- run the agent on a user query."""

from __future__ import annotations

import asyncio
import logging

import typer
from rich.console import Console
from rich.markdown import Markdown

from self_deep_agents.config import load_config
from self_deep_agents.harness.agent import DeepAgent

console = Console()


def run_command(
    query: str = typer.Argument(..., help="The user query to send to the agent"),
    env: str = typer.Option("dev", "--env", "-e", help="Config environment (dev/prod)"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging"),
) -> None:
    """Run the DeepAgent on a single query."""
    if verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(name)s %(levelname)s: %(message)s")
    else:
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        config = load_config(env=env)
    except Exception as e:
        console.print(f"[red]Failed to load config: {e}[/red]")
        raise typer.Exit(1)

    agent = DeepAgent(config)

    console.print(f"[dim]Running agent (model={config.llm.model})...[/dim]\n")

    try:
        response = asyncio.run(agent.run(query))
    except Exception as e:
        console.print(f"[red]Agent error: {e}[/red]")
        raise typer.Exit(1)

    console.print(Markdown(response))
