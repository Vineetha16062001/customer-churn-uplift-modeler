from __future__ import annotations

from pathlib import Path

from ccu.runner import run


def test_runner_smoke_lite(tmp_path: Path) -> None:
    s = run(tmp_path / "out", n_customers=1500, n_features=10, skip_xlearner=True, seed=2)
    assert s["n_customers"] > 0
    assert (tmp_path / "out" / "summary.json").exists()
