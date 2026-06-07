"""Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import typer
from rich.console import Console

from ccu.runner import run

app = typer.Typer(no_args_is_help=True, help="Customer-churn uplift modeler.")
console = Console()


@app.command()
def info() -> None:
    console.print("customer-churn-uplift-modeler: see `ccu bench --help`.")


@app.command()
def bench(
    out_dir: Path = typer.Option(Path("runs/latest")),
    n_customers: int = typer.Option(600_000),
    n_features: int = typer.Option(14),
    skip_xlearner: bool = typer.Option(False),
    seed: int = typer.Option(41),
) -> None:
    res = run(
        out_dir,
        n_customers=n_customers,
        n_features=n_features,
        skip_xlearner=skip_xlearner,
        seed=seed,
    )
    rows = cast(list[dict[str, Any]], res["results"])
    n_learners = len({str(r["learner"]) for r in rows})
    console.print_json(
        json.dumps({"n_customers": res["n_customers"], "n_learners": n_learners}, default=str)
    )


if __name__ == "__main__":
    app()
