import numpy as np

from sac_her.config import Config
from sac_her.train import train


def test_reach_sac_her_smoke(tmp_path):
    """A handful of epochs on the easiest task should run end-to-end without
    crashing and should show some learning signal (SAC+HER solves Reach almost
    immediately in practice)."""
    cfg = Config(
        exp_name="smoke", seed=0, out_dir=str(tmp_path),
        env_id="FetchReach-v4", reward_mode="sparse",
        use_her=True, her_k=4, n_epochs=3, n_cycles=5,
        n_episodes_per_cycle=2, n_updates_per_cycle=40, n_eval_episodes=5,
    )
    run_dir = train(cfg)
    import csv
    with open(f"{run_dir}/progress.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert float(rows[-1]["eval_success"]) > 0.0


def test_plain_sac_runs_without_her(tmp_path):
    cfg = Config(
        exp_name="smoke_nohrer", seed=0, out_dir=str(tmp_path),
        env_id="FetchReach-v4", reward_mode="sparse",
        use_her=False, her_k=0, n_epochs=2, n_cycles=3,
        n_episodes_per_cycle=2, n_updates_per_cycle=10, n_eval_episodes=5,
    )
    run_dir = train(cfg)
    import csv
    with open(f"{run_dir}/progress.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
