# Kernel OT for Goal-Conditioned Trajectory Learning

## Overview

This module implements a modular, plug-and-play framework for learning goal-conditioned trajectory distributions using kernel optimal transport.

**Core Idea:** Learn a state transition model **q(s'|s)** that generates realistic transitions while optimizing for goal-reaching behavior using two complementary losses:

- **L_paired**: Ensures generated next-states match observed next-states in kernel embedding space
- **L_terminal**: Encourages T-step rollouts to reach goal states in kernel embedding space

Both losses use the **IMQ (Inverse Multi-Quadratic) kernel**, which is fixed (non-trainable) and serves as the embedding metric.

---

## Algorithm Summary

### Losses

#### 1. Paired Loss (Data Fidelity)
```
L_paired = ||K(s'_gen_avg) - K(s'_data)||²

Where:
- s'_gen ~ q(s'|s) [m samples per state]
- s'_gen_avg = mean over m samples
- K(·) = IMQ kernel embedding
- Matched per-transition: ensures realistic transitions
```

#### 2. Terminal Loss (Goal-Reaching)
```
L_terminal = E[||K(s_T_avg) - K(goal)||²]

Where:
- s_T ~ rollout of T steps from s_init
- s_T_avg = mean over n_rollout_samples
- goal ∈ {fixed goal states}
- Minimized over T-step horizons: encourages reaching goals
```

#### 3. Combined Loss
```
L_total = λ₁·L_paired + λ₂·L_terminal

Where:
- λ₁ (paired) = 1.0   [HIGH: data fidelity priority]
- λ₂ (terminal) = 0.5 [LOWER: goal guidance]
```

### IMQ Kernel (Fixed)
```
K(x, y) = 1 / (1 + α·||x - y||²)

Where:
- α = 1.0  [bandwidth parameter]
- Fixed (not learned): provides stable embedding metric
- Range: (0, 1] for ||x - y|| ∈ [0, ∞)
```

---

## Module Architecture

### Files

```
Kernel_OT_for_OGRL/
├── config.yaml              # Configuration (all hyperparameters)
├── README.md                # This file
├── main.py                  # Pipeline orchestration
├── data_prep.py             # Data loading & goal selection
├── kernels.py               # IMQ kernel implementation
├── losses.py                # L_paired & L_terminal
├── models.py                # Transition model interface
├── train.py                 # Training loop
├── evaluate.py              # Evaluation metrics
└── results/                 # Outputs (checkpoints, results.json)
```

### Key Components

#### 1. **Data Preparation** (`data_prep.py`)
- Loads 100K transitions from antmaze-large-navigate-v0
- Selects 10 fixed goal states from state space
- Returns paired transitions and goals as tensors

#### 2. **Kernel** (`kernels.py`)
- IMQ kernel: non-trainable, provides stable embeddings
- Interface: `kernel(x, y)` → kernel matrix
- Alternative RBF kernel included for reference

#### 3. **Loss Functions** (`losses.py`)
- `PairedLoss`: matches kernel embeddings per-transition
- `TerminalLoss`: encourages T-step goal-reaching
- `CombinedLoss`: weighted combination

#### 4. **Transition Model** (`models.py`)
- Abstract base: `TransitionModel(state_dim, noise_dim)`
- User provides their trained **q(s'|s)** by subclassing
- Two implementations included:
  - `PlaceholderTransitionModel`: simple MLP (for testing)
  - `GaussianTransitionModel`: probabilistic (more realistic)

#### 5. **Training** (`train.py`)
- COT-style training loop with checkpointing
- Logs paired vs terminal loss separately
- Validation step (optional)
- Configurable terminal loss frequency

#### 6. **Evaluation** (`evaluate.py`)
- Rollout generation (T-step trajectories)
- Success rate computation (% reaching goal)
- Distance metrics and trajectory statistics
- 2D visualization

#### 7. **Main Pipeline** (`main.py`)
- Orchestrates: data → train → evaluate
- Command-line interface
- Saves checkpoints and results.json

---

## Configuration

All hyperparameters in `config.yaml`. Key sections:

### Data Section
```yaml
data:
  environment: "antmaze-large-navigate-v0"
  num_transitions: 100000      # Subset size
  num_goal_states: 10          # Fixed goals
```

### Kernel Section
```yaml
kernel:
  type: "IMQ"
  imq_alpha: 1.0               # Bandwidth parameter
```

### Loss Section
```yaml
loss:
  lambda_paired: 1.0           # Data fidelity weight
  lambda_terminal: 0.5         # Goal-reaching weight
```

### Sampling Section
```yaml
sampling:
  m: 3                         # Samples for L_paired
  T: 5                         # Rollout horizon
  n_rollout_samples: 2         # Trajectories per state
```

### Training Section
```yaml
training:
  num_epochs: 5
  batch_size: 64
  learning_rate: 0.001
  terminal_loss_frequency: 2   # Compute terminal loss every N batches
```

---

## Usage

### Quick Start

```bash
# Run complete pipeline
python main.py --config config.yaml

# Skip data prep if already done
python main.py --config config.yaml --skip-data-prep

# Use your pretrained model
python main.py --config config.yaml --model path/to/your_model.pt
```

### Custom Transition Model

To use your own offline RL model:

```python
from models import TransitionModel
import torch

class MyOfflineRLModel(TransitionModel):
    def __init__(self, state_dim, noise_dim=16):
        super().__init__(state_dim, noise_dim)
        # Define your architecture
        self.net = ...
        # Load pretrained weights
        self.load_state_dict(torch.load('your_model.pt'))
    
    def forward(self, s, n_samples=1):
        """Generate n_samples from q(s'|s)"""
        # Your sampling logic
        return s_next  # [batch_size, n_samples, state_dim]
```

Then in main.py, change:
```python
# Replace this:
# model = GaussianTransitionModel(...)

# With this:
model = MyOfflineRLModel(state_dim)
```

### Standalone Module Usage

```python
import torch
from kernels import IMQKernel
from losses import CombinedLoss, PairedLoss
from models import GaussianTransitionModel
from evaluate import Evaluator

# Setup
kernel = IMQKernel(alpha=1.0)
model = GaussianTransitionModel(state_dim=29)
config = {...}  # your config dict

# Loss computation
loss_fn = CombinedLoss(kernel, config)
s_data, s_next = torch.randn(32, 29), torch.randn(32, 29)
loss, loss_dict = loss_fn(model, s_data, s_next, s_data, goal_states, use_terminal=True)

# Evaluation
evaluator = Evaluator(model, goal_states, config)
trajectory = evaluator.generate_rollout(s_init, T=5, n_samples=2)
success_rates = evaluator.success_rate(test_states, T=5, distance_threshold=0.5)
```

---

## Key Design Decisions

### 1. Fixed Kernel
- **Why**: Provides stable, interpretable embedding space
- **Not Learned**: Avoids trivial solutions (e.g., K→0)
- **Bandwidth**: α=1.0 chosen for smoothness

### 2. Two Complementary Losses
- **L_paired** (HIGH weight 1.0): Data distribution preservation
- **L_terminal** (LOWER weight 0.5): Goal guidance (secondary objective)
- **Ratio**: 2:1 prioritizes realism over goal-reaching

### 3. Sampling-Based Averaging
- **Why**: Handles stochastic q(s'|s)
- **m=3 samples** for paired loss (per-transition stability)
- **T=5 horizon** for terminal loss (multi-step goals)
- **n_rollout_samples=2** for rollout averaging

### 4. Plug-and-Play Model Interface
- **User provides** trained q(s'|s) from offline RL
- **Framework doesn't train** the transition model
- **Only optimizes** loss to improve goal-reaching

---

## Expected Results

On antmaze-large-navigate:

- **Initial Success Rate**: ~10-20% (random goal-reaching)
- **After Training**: ~40-60% (with proper q(s'|s))
- **Convergence**: 5-10 epochs typical

Success rates depend heavily on quality of input transition model q(s'|s).

---

## Troubleshooting

### Issue: Low success rates (< 10%)
- **Cause**: Poor transition model q(s'|s)
- **Fix**: Ensure your model is well-trained on offline data

### Issue: Loss diverging
- **Cause**: Learning rate too high
- **Fix**: Reduce `training.learning_rate` in config.yaml

### Issue: Terminal loss always 0
- **Cause**: Random model always reaches goal
- **Fix**: Use model properly trained on antmaze

### Issue: Out of memory
- **Cause**: batch_size too large
- **Fix**: Reduce `training.batch_size` in config.yaml

---

## References

- **Kernel Embeddings**: Gretton et al., "A Kernel Method for the Two-Sample Problem" (2012)
- **Optimal Transport**: Villani, "Optimal Transport: Old and New" (2009)
- **Goal-Conditioned RL**: Ghosh et al., "Learning to Reach Goals" (2021)

---

## License

Part of the COT (Conditional Optimal Transport) project.

---

## Questions?

Refer to:
- `config.yaml` for all hyperparameters with explanations
- Individual module docstrings for detailed documentation
- Code comments for implementation details
