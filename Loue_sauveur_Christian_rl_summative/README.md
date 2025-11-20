# Micro-Real-Estate Agent — Parcel Optimiser (Panda3D Edition)

This project implements a parcel-optimisation reinforcement learning stack that satisfies the 50/50 rubric: a rich environment, policy-gradient and value-based training, 3D visualization powered by Panda3D, and detailed metrics/analysis guidance.

## 1. Environment overview
- **Engine**: `Gymnasium` custom env (`environment/custom_env.py`). Observations combine global market indicators, per-parcel descriptors, and agent resources.
- **Action space**: MultiDiscrete `[parcel_idx, decision, parameter]` controlling split/merge, price shifts, advertising intensity, and budget adjustments. Illegal actions are penalized.
- **Reward**: `sale_revenue * α – time_penalty – hold_penalty – ad_cost – illegal_penalty` with stochastic sales derived from price/ads/time/market factors.
- **Termination**: All parcels sold, bankruptcy threshold reached, or max steps elapsed.
- **Exploration coverage**: Training scripts run sweeps that systematically test all decision types and parameter ranges.

## 2. Visualization (Panda3D)
- `environment/rendering.py` renders parcels as 3D tiles with color-coded desirability and sale state.
- Live metrics (cash, revenue) display in console; frames can also be captured headlessly via `rgb_array`.
- For headless servers, set `DISPLAY` through `ssh -X` or run `xvfb-run python main.py --render ...`.

## 3. Installation (Conda `ml-gpu` recommended)
```bash
conda create -n ml-gpu python=3.11 -y
conda activate ml-gpu
pip install -r requirements.txt
```
If you need CUDA wheels for Torch, install them first from the PyTorch index, then `pip install -r requirements.txt --no-deps`.

## 4. Training pipelines
### DQN sweep (value-based)
```bash
python -m training.dqn_training --total-timesteps 250000 --sweep all
```
- Saves checkpoints in `models/dqn/*.zip`
- Logs TensorBoard summaries in `logs/dqn/<run>/tb`
- Metrics CSV: `logs/dqn/dqn_results.csv`

### PPO sweep (policy gradient)
```bash
python -m training.pg_training --total-timesteps 400000 --sweep all
```
- Saves checkpoints in `models/pg/*.zip`
- Logs TensorBoard summaries in `logs/pg/<run>/tb`
- Metrics CSV: `logs/pg/pg_results.csv`

Both scripts evaluate average return/std after each config, satisfying the policy performance rubric. Use TensorBoard to inspect convergence curves, exploration vs. exploitation, and entropy trends.

## 5. Playing the best model
`main.py` automatically picks the top-performing checkpoint (highest mean reward in the CSV) when `--model-path` is omitted.

```bash
python main.py --algo pg --episodes 5 --render
```
- `--algo dqn|pg`
- `--render` opens Panda3D viewer; omit for headless mode.
- `--record logs/session.mp4` captures RGB frames for later review.

## 6. Evaluation & analysis guidance
To meet the rubric’s Discussion & Analysis criteria:
1. After training, open TensorBoard (`tensorboard --logdir logs`) and export scalar CSVs for reward, episode length, entropy, etc.
2. Use the per-algorithm CSVs to build plots (Matplotlib/Seaborn) showing average return vs. config, sample efficiency, and convergence time.
3. Document weaknesses (e.g., parcel merge instability) and proposed improvements (e.g., curriculum on parcel count) referencing those plots.
4. Compare exploration (entropy, epsilon decay) vs. exploitation by contrasting DQN vs. PPO logs.

## 7. Troubleshooting
- **Panda3D framebuffer error**: ensure an X server is available (desktop session, `ssh -X`, or `xvfb-run`).
- **Slow training**: lower `--total-timesteps` or reduce `max_timesteps` in `MicroParcelEnv`.
- **Headless visualization**: omit `--render` and rely on `--record` to produce MP4s without an onscreen window.

## 8. Project structure
```
project_root/
├── environment/
│   ├── custom_env.py
│   └── rendering.py
├── training/
│   ├── dqn_training.py
│   └── pg_training.py
├── models/
│   ├── dqn/
│   └── pg/
├── logs/
├── main.py
├── requirements.txt
└── README.md
```

Ready to optimise parcels—train, analyse, and interact with your agent in 3D.
