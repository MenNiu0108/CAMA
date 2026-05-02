## 1. Overview

This artifact supports the experimental results reported in the paper and includes:

- Implementations of **three collusive adversarial attacks**:
  - CMA: Collective Malicious Agents
  - DMA: Disguised Malicious Agents
  - SMA: Spied Malicious Agents
- A unified **training and execution pipeline**
- Reproducible experiment configurations and result aggregation

## 2. Repository Structure

The repository is organized as follows:

```text
cama_smac/
├── results/                  # Experiment outputs
│   ├── models/               # Saved model checkpoints
│   ├── sacred/               # Sacred experiment logs
│   └── tb_logs/              # TensorBoard logs
├── smac/                     # SMAC environment wrapper
│   ├── smac/
│   │   ├── bin/              # SMAC binaries, excluded in anonymous release
│   │   └── env/              # Environment definitions
│   └── examples/             # Example scripts
├── src/                      # Core implementation
│   ├── components/           # Core data structures and buffers
│   ├── config/               # Algorithm and environment configurations
│   ├── controllers/          # Multi-agent controllers, MACs
│   ├── envs/                 # Environment interfaces
│   ├── learners/             # Learning algorithms
│   ├── modules/              # Agent networks
│   ├── runners/              # Parallel runners
│   ├── utils/                # Utility functions
│   ├── main.py               # Entry point for experiments
│   └── run.py                # Training and evaluation pipeline
```

## 3. Environment Setup

All required Python dependencies are listed in `requirements.txt`.

## 4. Running Experiments

### 4.1 Training

#### Step 1: Install SMAC

```bash
cd cama_smac/
pip install -e .
```

#### Step 2: Install Python Dependencies

```bash
pip install -r requirements.txt
```

#### Step 3: Install StarCraft II

```bash
sh install_sc2.sh
```

#### Step 4: Train Normal Policies

```bash
python -u src/main.py --config=mappo --env-config=sc2
```

#### Step 5: Train CMA

```bash
python -u src/main.py --config=mappo_cama --env-config=sc2_policy
```

#### Step 6: Train DMA and SMA Stealth Models

Before training, set the following configuration options:

```yaml
train_stealth_model: True
use_stealth_model: False
```

Then run:

```bash
python -u src/main.py --config=mappo_cama --env-config=sc2_policy
```

### 4.2 Evaluation

Before evaluation, set the following configuration option:

```yaml
evaluate: True
```

#### Evaluate CMA

Set the following configuration options:

```yaml
train_stealth_model: False
use_stealth_model: False
```

Then run:

```bash
python -u src/main.py --config=mappo_cama --env-config=sc2_policy
```

#### Evaluate DMA

Set the following configuration options:

```yaml
train_stealth_model: False
use_stealth_model: True
attack_level: L2
```

Then run:

```bash
python -u src/main.py --config=mappo_cama --env-config=sc2_policy
```

#### Evaluate SMA

Set the following configuration options:

```yaml
train_stealth_model: False
use_stealth_model: True
attack_level: L3
```

Then run:

```bash
python -u src/main.py --config=mappo_cama --env-config=sc2_policy
```