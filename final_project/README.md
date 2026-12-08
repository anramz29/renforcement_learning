# Sparse-Reward Robotic Manipulation with SAC and Hindsight Experience Replay

CS 4180/5180 final project. Does Soft Actor-Critic's entropy-driven exploration solve
sparse-reward FetchPush on its own, or is Hindsight Experience Replay (HER) still needed?
Everything runs on a single worker.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
pytest            # 8 tests, ~10 s
```

> **MuJoCo version:** keep `mujoco<3.4`. With MuJoCo 3.4+/4.x, gymnasium-robotics 1.4
> fails on `env.reset()` with an `AssertionError` in `mujoco_utils.set_joint_qpos`
> (confirmed directly -- this is a real, reproducible bug, not a stale warning).
> Tested with Python 3.12.2, mujoco 3.3.7, gymnasium 1.4.0, gymnasium-robotics 1.4.2, torch 2.15.0.

## Layout

```
src/sac_her/
  config.py         all hyperparameters (one dataclass), YAML + CLI overrides
  envs.py           Fetch env creation, sparse / dense reward functions
  normalizer.py     running mean/std for observations and goals
  replay_buffer.py  episode buffer with HER relabelling ("future" / "final", ratio k)
  sac.py            goal-conditioned SAC: twin critics, tanh-Gaussian actor, auto entropy
  train.py          training loop, evaluation, CSV logging
configs/            one YAML per experiment
scripts/
  run_main.sh       all main runs x seeds (in parallel)
  run_ablations.sh  k in {0,2,4,6,8}, future vs final
  plot_results.py   success-rate curves (mean ± std over seeds) + summary table
  sb3_reference.py  Stable-Baselines3 SAC+HER on the same task, same CSV format
tests/              HER relabelling unit tests + end-to-end smoke test
paper/outline.md    report skeleton
PLAN.md             schedule and experiment checklist
```

## Running

```bash
# one run
python -m sac_her.train --config configs/push_sac_her.yaml --seed 0

# override anything from the command line
python -m sac_her.train --config configs/push_sac_her.yaml --her-k 8 --exp-name push_her_k8

# everything
scripts/run_main.sh 0 1 2
scripts/run_ablations.sh 0 1 2          # EPOCHS=100 for a 500k-step budget
python scripts/sb3_reference.py --env FetchPush-v4 --seed 0

# figures
python scripts/plot_results.py \
  --group reach:reach_sac,reach_sac_her \
  --group push:push_sac,push_sac_her,push_sac_dense,sb3_push \
  --group ablation_k:push_her_k0,push_her_k2,push_sac_her,push_her_k6,push_her_k8 \
  --group ablation_strategy:push_sac_her,push_her_final
```

Each run writes `runs/<exp_name>/seed<N>/{config.yaml, progress.csv, model.pt}`.
`progress.csv` has one row per epoch: `env_steps`, `eval_success` (deterministic policy,
10 episodes), `train_success`, losses, `alpha`, mean Q, entropy.

## Implementation notes

- **HER**: relabelling happens at sample time. Each transition gets a new goal with
  probability k/(k+1) (k=4 → 80%). "future" picks an achieved goal from a uniformly random
  later step in the same episode; "final" uses the episode's last achieved goal. Rewards
  are recomputed with the environment's own `compute_reward`. `use_her: false` or `k=0`
  gives plain SAC on the same code path.
- **No terminal masking**: Fetch episodes only end at the 50-step limit, so every
  transition bootstraps (standard with HER).
- **Q-target clipping** to [−1/(1−γ), 0] for sparse rewards (`clip_target_q`), as in the
  HER baselines code.
- **Schedule** follows the HER paper's single-worker setup: per epoch, 50 cycles of
  (2 episodes, 40 gradient steps) = 5,000 env steps. 200 epochs = 1M steps on FetchPush.
- **Speed**: about 60 s per FetchPush epoch on one CPU core (4 runs in parallel on 4 cores),
  so one 1M-step run takes about 3.5 h. `torch_threads` defaults to 1 so seeds run in parallel.
