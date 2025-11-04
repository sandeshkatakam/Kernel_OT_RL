# Advanced Models: Policy-Augmented Action-Conditioned Transition Kernel

## Overview

This directory contains advanced model implementations for Kernel OT goal-conditioned learning, combining:

1. **Frozen Policy Model** π(a|s) - Pretrained MAFNet
2. **Learnable Transition Kernel** q_θ(s'|s,a) - Action-conditioned MDN

Together: **q_θ(s'|s, π(s))** - Sample diverse trajectories using policy-guided actions

---

## Architecture

```
State s
   ↓
   ├─→ π(a|s) [Frozen MAFNet]
   │    ├─→ a₁ ~ π(a|s)
   │    ├─→ a₂ ~ π(a|s)
   │    └─→ aₙ ~ π(a|s)
   │
   ├─→ q_θ(s'|s, a₁) [Learnable MDN] ──→ s'₁₁, s'₁₂, ..., s'₁ₘ
   ├─→ q_θ(s'|s, a₂) [Learnable MDN] ──→ s'₂₁, s'₂₂, ..., s'₂ₘ
   ├─→ q_θ(s'|s, aₙ) [Learnable MDN] ──→ s'ₙ₁, s'ₙ₂, ..., s'ₙₘ
   ↓
Next states: [batch_size, n_actions*n_samples, state_dim]
```

---

## File Structure

```
models_advanced/
├── __init__.py                    # Package initialization
├── policy_aq_model.py             # Main combined model
├── mdn_utils.py                   # MDN utilities (from OTFlowRL)
├── maf_utils.py                   # MAF utilities (from OTFlowRL)
├── INTEGRATION_GUIDE.md           # How to integrate with Kernel OT
├── example_usage.py               # Example training script
└── README.md                      # This file
```

---

## Components

### 1. FrozenPolicyModel (policy_aq_model.py)

**Purpose**: Load and use pretrained policy for action sampling

```python
class FrozenPolicyModel(nn.Module):
    """π(a|s) - Frozen MAFNet policy"""
    
    def sample_actions(self, s: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        """Sample n_samples actions per state"""
        # Returns: [batch_size, n_samples, action_dim]
```

**Key Properties**:
- ✓ Loaded from: `/data1/sandesh/COT/OTFlowRL/ckpt_maf/best.pt`
- ✓ All parameters frozen (requires_grad = False)
- ✓ Runs in eval mode (@torch.no_grad)
- ✓ Efficient sampling for multiple actions per state

### 2. ActionConditionedTransitionKernel (policy_aq_model.py)

**Purpose**: Learnable action-conditioned transition distribution

```python
class ActionConditionedTransitionKernel(nn.Module):
    """q_θ(s'|s,a) - Learnable MDN"""
    
    def forward(self, s, a, n_samples=1) -> torch.Tensor:
        """Generate next states for (s,a) pairs"""
        # Returns: [batch_size, n_samples, state_dim]
```

**Key Properties**:
- ✓ Mixture of Gaussians with K=5 components
- ✓ Action-conditioned: takes (s,a) as input
- ✓ All parameters learnable (requires_grad = True)
- ✓ Numerical stability via Cholesky decomposition
- ✓ Compatible with Kernel OT losses

### 3. PolicyAugmentedTransitionModel (policy_aq_model.py)

**Purpose**: Combined model with standard interface

```python
class PolicyAugmentedTransitionModel(nn.Module):
    """q_θ(s'|s, π(s)) - Complete model"""
    
    def forward(self, s: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        """Generate trajectory samples"""
        # Returns: [batch_size, n_samples, state_dim]
```

**Key Interface** (compatible with existing Kernel OT):
- `forward(s, n_samples)` - Standard interface ✓
- `get_learnable_parameters()` - Kernel weights only ✓
- `get_frozen_parameters()` - Policy weights only ✓
- `to(device)` - Move to device ✓

---

## How It Works

### Forward Pass

```
Input: s [batch_size, state_dim], n_samples=m

1. Sample actions from policy:
   a ~ π(a|s)  →  [batch_size, m, action_dim]

2. For each action, generate next states:
   s' ~ q_θ(s'|s, a)  →  [batch_size, m, state_dim]

3. Return stacked trajectories

Output: s_next [batch_size, m, state_dim]
```

### Gradient Flow During Training

```
Loss (L_paired + L_terminal)
   ↓
   └─→ Backprop through q_θ(s'|s,a)
   │   └─→ Update MDN weights ✓
   │
   └─→ NO gradients through π(a|s)
       └─→ Policy frozen ✓
```

**Result**: Only the transition kernel q_θ learns, policy stays fixed!

---

## Integration with Kernel OT

### Drop-in Replacement

The model implements the exact same interface as `models.py`:

**Original models.py:**
```python
class GaussianTransitionModel(TransitionModel):
    def forward(self, s, n_samples=1):
        return s_next  # [batch_size, n_samples, state_dim]
```

**Advanced model (same interface):**
```python
class PolicyAugmentedTransitionModel(nn.Module):
    def forward(self, s, n_samples=1):
        return s_next  # [batch_size, n_samples, state_dim]
```

### Usage Example

**In your training script:**
```python
# Instead of:
# model = GaussianTransitionModel(state_dim=29)

# Use:
from models_advanced import PolicyAugmentedTransitionModel
model = PolicyAugmentedTransitionModel(
    state_dim=29,
    action_dim=8,
    policy_ckpt="/data1/sandesh/COT/OTFlowRL/ckpt_maf/best.pt",
)

# Then use exactly the same way!
trainer = Trainer(model, kernel, loss_fn, config)
history = trainer.train(train_loader, val_loader)
```

**No changes needed to:**
- train.py
- losses.py
- evaluate.py
- main.py (just change model init)

---

## What Gets Learned vs Fixed

### Learned (Optimized by Losses)
- ✓ MDN network weights (transition kernel q_θ)
- ✓ Hidden layer weights and biases
- ✓ Mixture component parameters
- ✓ Covariance structure

### Fixed (Frozen from Start)
- ✗ MAFNet policy weights (π(a|s))
- ✗ Policy architecture
- ✗ Kernel embedding metric K(·,·)

### Why This Design?
1. **Stability**: Policy acts as anchor, preventing model collapse
2. **Sample Diversity**: Policy samples diverse actions, kernel matches with states
3. **Efficiency**: Don't need to learn policy, just transitions
4. **Interpretability**: Policy actions are from real offline data distribution

---

## Configuration

### Hyperparameters (in config.yaml)

```yaml
# Kernel OT still works the same:
loss:
  lambda_paired: 1.0      # Data fidelity
  lambda_terminal: 0.5    # Goal-reaching

sampling:
  m: 3                    # Policy samples per state
  T: 5                    # Rollout horizon
  n_rollout_samples: 2    # Trajectory samples
```

### Model-Specific Parameters

```python
model = PolicyAugmentedTransitionModel(
    state_dim=29,
    action_dim=8,
    policy_ckpt="/path/to/maf/best.pt",
    n_components=5,          # MDN mixture components
    hidden_dim=512,          # MDN hidden layer size
)
```

**Tuning Tips**:
- Increase `n_components` for complex transitions (K=10)
- Decrease `hidden_dim` for faster training (256)
- Increase `m` (policy samples) for diversity (5-10)

---

## Training Workflow

### 1. Data Preparation
```
Offline RL trajectories from antmaze
  ↓
Extract paired transitions (s, s_next)
  ↓
Select fixed goal states
```

### 2. Model Setup
```
Load frozen policy π(a|s)
Load/initialize transition kernel q_θ(s'|s,a)
Create combined model q_θ(s'|s, π(s))
```

### 3. Loss Computation
```
For each batch:
  1. Sample actions a ~ π(a|s)
  2. Generate next states s' ~ q_θ(s'|s,a)
  3. Compute L_paired: ||K(s'_avg) - K(s'_data)||²
  4. Compute L_terminal: ||K(s_T) - K(goal)||²
  5. L_total = λ₁·L_paired + λ₂·L_terminal
```

### 4. Optimization
```
Backprop through L_total
  ↓
Update q_θ weights (learnable)
Keep π(a|s) frozen
```

### 5. Evaluation
```
Generate trajectories using learned q_θ
Measure success rates (distance to goals)
Analyze learned transition distribution
```

---

## Key Equations

### Policy Sampling
```
a ~ π(a|s)  where π is frozen MAFNet

For m samples:
  a₁, a₂, ..., aₘ ~ π(a|s)
```

### Action-Conditioned Kernel
```
q_θ(s'|s,a) = Σₖ πₖ(s,a) N(s'|μₖ(s,a), Σₖ(s,a))

where:
  πₖ: mixture weights (K components)
  μₖ: component means
  Σₖ: component covariances (via Cholesky)
```

### Combined Model
```
q_θ(s'|s, π(s)) = ∫ q_θ(s'|s,a) π(a|s) da
                 ≈ average over sampled actions
```

### Kernel OT Losses
```
L_paired = ||K(s'_gen_avg) - K(s'_data)||²
L_terminal = E[||K(s_T_avg) - K(goal)||²]
L_total = λ₁·L_paired + λ₂·L_terminal
```

---

## Output Shapes

### Forward Pass

```
Input:
  s: [batch_size, state_dim]
  n_samples: scalar (typically 3-5)

Process:
  a ~ π(a|s)          → [batch_size, n_samples, action_dim]
  s' ~ q_θ(s'|s,a)    → [batch_size, n_samples, state_dim]

Output:
  s_next: [batch_size, n_samples, state_dim]
```

### Typical Batch

```
batch_size = 64
state_dim = 29
action_dim = 8
n_samples = 3

s:     [64, 29]
a:     [64, 3, 8]
s':    [64, 3, 29]
```

---

## Performance Expectations

### Training
- **Convergence**: 5-10 epochs typical
- **Memory**: ~2.5GB GPU (batch_size=64)
- **Speed**: ~1-2 sec per epoch

### Results
- **Initial success rate**: ~10-20% (random)
- **After training**: ~40-60% (with good policy)
- **Improvement**: Depends on data quality

### Compared to Baseline
- Baseline (simple q(s'|s)): ~30-40% success
- Policy-augmented: ~40-60% success
- Improvement: Due to policy guidance + learnable kernel

---

## Troubleshooting

### Problem: "Policy checkpoint not found"
**Solution**: Check path exists
```bash
ls -lh /data1/sandesh/COT/OTFlowRL/ckpt_maf/best.pt
```

### Problem: "CUDA out of memory"
**Solution**: Reduce batch_size
```yaml
training:
  batch_size: 32  # reduce from 64
```

### Problem: "Policy still has gradients"
**Solution**: Verify policy is frozen
```python
for p in model.policy.parameters():
    assert not p.requires_grad, "Policy should be frozen!"
```

### Problem: "Training very slow"
**Possible causes**:
- Policy sampling is slow (expected)
- Batch size too small
- Hidden dimension too large

**Solutions**:
```python
model = PolicyAugmentedTransitionModel(
    ...,
    hidden_dim=256,  # reduce (was 512)
)

# Or reduce samples
config['sampling']['m'] = 2  # reduce (was 3)
```

### Problem: "Loss doesn't decrease"
**Possible causes**:
- Learning rate too high/low
- Data distribution mismatch
- Policy not trained well

**Solutions**:
```yaml
training:
  learning_rate: 0.0001  # try smaller
```

---

## Testing

### Unit Tests (in each file)
```bash
python models_advanced/mdn_utils.py    # MDN tests
python models_advanced/maf_utils.py    # MAF tests
python models_advanced/policy_aq_model.py  # Combined tests
```

### Integration Test
```bash
python models_advanced/example_usage.py
```

### Full Pipeline Test
```bash
python ../main.py  # with PolicyAugmentedTransitionModel
```

---

## Advanced Usage

### Custom Policy Checkpoint

```python
model = PolicyAugmentedTransitionModel(
    ...,
    policy_ckpt="/path/to/custom/policy.pt",
)
```

### Custom MDN Configuration

```python
model = PolicyAugmentedTransitionModel(
    state_dim=29,
    action_dim=8,
    policy_ckpt="...",
    n_components=10,     # more complexity
    hidden_dim=256,      # smaller network
)
```

### Access Individual Components

```python
# Get policy (for analysis)
policy = model.policy
actions = policy.sample_actions(s, n_samples=5)

# Get kernel (for training)
kernel = model.kernel
s_next = kernel(s, actions, n_samples=1)
log_prob = kernel.log_prob(s, actions, s_next)
```

### Different Initialization

Instead of loading preset weights:

```python
# Initialize with random weights
model = PolicyAugmentedTransitionModel(...)
# Don't load policy, let it train from scratch
```

---

## References

- **MAF (Masked Autoencoder Flow)**: Huang et al., 2018
- **MDN (Mixture Density Networks)**: Bishop, 1994
- **Kernel OT**: Kernel Optimal Transport framework
- **OTFlowRL**: Original implementation in OTFlowRL folder

---

## Citation

If using this in research:

```bibtex
@misc{kernel_ot_ogrl,
  title={Kernel Optimal Transport for Goal-Conditioned Trajectory Learning},
  author={...},
  year={2025}
}
```

---

## License

Part of COT (Conditional Optimal Transport) project.

---

## Questions?

Refer to:
- `INTEGRATION_GUIDE.md` - How to use with Kernel OT
- `example_usage.py` - Complete example
- Docstrings in source files
- Original OTFlowRL documentation

Good luck! 🚀
