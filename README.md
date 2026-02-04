# Reinforcement Learning for Autonomous Racing

A reinforcement learning project implementing PPO (Proximal Policy Optimization) agents for autonomous vehicle racing in simulated environments. The agents learn to navigate tracks, avoid obstacles, and compete against bot vehicles.

## Features

- **PPO Implementation**: Custom PPO agent with CNN-based visual encoder for processing camera observations
- **Multiple Racing Modes**:
  - Time Trial: Complete laps as fast as possible
  - Object Avoidance: Navigate around static obstacles
  - Head-to-Bot: Race against moving bot vehicles
- **Transfer Learning**: Warm-start training across different tracks for improved generalization
- **Custom Reward Shaping**: Configurable reward functions for different racing scenarios

## Tech Stack

- Python 3.10+
- PyTorch (Deep Learning)
- Gymnasium (RL Environment Interface)
- Docker/Apptainer (Containerization)
- NumPy, Matplotlib

## Project Structure

```
├── src/                    # Core source code
│   ├── agents.py           # PPO agent implementation
│   ├── utils.py            # Training and evaluation utilities
│   ├── transforms.py       # CNN encoder for observations
│   └── run.py              # Training framework
├── scripts/                # Training and evaluation scripts
├── configs/                # Hyperparameters and environment configs
├── logs/                   # Trained models and training logs
└── evaluations/            # Evaluation metrics and results
```

## Quick Start

### Prerequisites
- Docker or Apptainer
- Conda (recommended) or Python 3.10+
- Linux or Windows (WSL) with Intel CPU

### Installation

```bash
# Create conda environment
conda env create -f environment.yaml
conda activate racing

# Or use pip
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ./packages/
```

### Training

```bash
# Start the simulation environment
source scripts/start_deepracer.sh

# Train Time Trial agent
python -m scripts.train_time_trial_single \
    --total-timesteps 100000 \
    --rollout-steps 2048 \
    --device cpu \
    --model-path logs/agent.pt \
    --log-dir logs/training

# Train Object Avoidance agent
python -m scripts.train_object_avoidance \
    --total-timesteps 100000 \
    --model-path logs/oa_agent.pt

# Train Head-to-Bot agent
python -m scripts.train_head_to_bot \
    --total-timesteps 100000 \
    --model-path logs/hb_agent.pt
```

### Evaluation

```bash
python -m scripts.evaluate_time_trial_single \
    --model-path logs/agent.pt \
    --episodes 20 \
    --out-json evaluations/results.json
```

## Results

The trained agents demonstrate:
- Successful lap completion on multiple track layouts
- Effective obstacle avoidance behavior
- Competitive performance against bot vehicles

Training curves and evaluation metrics are available in the `figures/` and `evaluations/` directories.

## Key Implementation Details

### PPO Agent
- Actor-Critic architecture with shared CNN backbone
- Continuous action space: steering angle and throttle
- GAE (Generalized Advantage Estimation) for variance reduction

### Observation Processing
- Camera image input (RGB)
- CNN encoder for feature extraction
- Frame stacking for temporal information

### Reward Function
- Progress-based rewards
- Collision penalties
- Speed bonuses
- Configurable shaping terms for different scenarios

## License

MIT License
