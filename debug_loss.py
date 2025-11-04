"""
Debug script to check zero loss issue
"""
import torch
import sys
import os
sys.path.insert(0, '/data1/sandesh/COT/Kernel_OT_for_OGRL')

from kernels import IMQKernel
from losses import PairedLoss, TerminalLoss
from models_advanced.policy_aq_model import PolicyAugmentedTransitionModel

print("=" * 80)
print("DEBUG: Loss Computation Analysis")
print("=" * 80)

# Setup
STATE_DIM = 29
ACTION_DIM = 8
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"\n[1] Device: {DEVICE}")

# Initialize kernel
kernel = IMQKernel(alpha=1.0)
print(f"[2] Kernel initialized: {kernel}")

# Initialize model
maf_ckpt_path = "/data1/sandesh/COT/OTFlowRL/ckpt_maf/best.pt"
transition_model = PolicyAugmentedTransitionModel(
    state_dim=STATE_DIM,
    action_dim=ACTION_DIM,
    policy_ckpt=maf_ckpt_path,
    n_components=5,
    hidden_dim=256,
    device=DEVICE
)
transition_model = transition_model.to(DEVICE)
transition_model.eval()
print(f"[3] Model initialized and moved to {DEVICE}")

# Create dummy data
batch_size = 4
s_data = torch.randn(batch_size, STATE_DIM, device=DEVICE)
s_next_data = torch.randn(batch_size, STATE_DIM, device=DEVICE)
goal_states = torch.randn(2, STATE_DIM, device=DEVICE)

print(f"\n[4] Dummy data created:")
print(f"    s_data shape: {s_data.shape}")
print(f"    s_next_data shape: {s_next_data.shape}")
print(f"    goal_states shape: {goal_states.shape}")

# ========== TEST PAIRED LOSS ==========
print("\n" + "=" * 80)
print("TEST 1: PAIRED LOSS")
print("=" * 80)

paired_loss_fn = PairedLoss(kernel, m=3)

print("\n[Step 1.1] Model forward pass")
s_next_gen = transition_model.forward(s_data, n_samples=3)
print(f"  s_next_gen shape: {s_next_gen.shape}")
print(f"  s_next_gen mean: {s_next_gen.mean():.6f}")
print(f"  s_next_gen std: {s_next_gen.std():.6f}")
print(f"  s_next_gen has NaN: {torch.isnan(s_next_gen).any()}")
print(f"  s_next_gen has Inf: {torch.isinf(s_next_gen).any()}")

print("\n[Step 1.2] Average kernel embeddings")
s_next_gen_avg = s_next_gen.mean(dim=1)
print(f"  s_next_gen_avg shape: {s_next_gen_avg.shape}")
print(f"  s_next_gen_avg mean: {s_next_gen_avg.mean():.6f}")
print(f"  s_next_gen_avg std: {s_next_gen_avg.std():.6f}")

print("\n[Step 1.3] Compute kernel embeddings")
K_gen = kernel(s_next_gen_avg)
K_data = kernel(s_next_data)
print(f"  K_gen shape: {K_gen.shape}")
print(f"  K_gen mean: {K_gen.mean():.6f}, std: {K_gen.std():.6f}")
print(f"  K_gen min: {K_gen.min():.6f}, max: {K_gen.max():.6f}")
print(f"  K_data shape: {K_data.shape}")
print(f"  K_data mean: {K_data.mean():.6f}, std: {K_data.std():.6f}")
print(f"  K_data min: {K_data.min():.6f}, max: {K_data.max():.6f}")

print("\n[Step 1.4] Extract diagonal elements")
diag_indices = torch.arange(K_gen.shape[0], device=K_gen.device)
k_gen_diag = K_gen[diag_indices, diag_indices]
k_data_diag = K_data[diag_indices, diag_indices]
print(f"  k_gen_diag: {k_gen_diag}")
print(f"  k_data_diag: {k_data_diag}")

print("\n[Step 1.5] Compute MSE loss")
loss_paired = torch.nn.functional.mse_loss(k_gen_diag, k_data_diag)
print(f"  Paired Loss: {loss_paired:.6f}")
print(f"  Loss is zero: {loss_paired.item() == 0.0}")
print(f"  Loss is NaN: {torch.isnan(loss_paired)}")

# ========== TEST TERMINAL LOSS ==========
print("\n" + "=" * 80)
print("TEST 2: TERMINAL LOSS")
print("=" * 80)

terminal_loss_fn = TerminalLoss(kernel, T=3, n_rollout_samples=2)

print("\n[Step 2.1] Rollout trajectory")
s_current = s_data.clone()
for t in range(3):
    print(f"  Step {t}: s_current shape: {s_current.shape}")
    s_next_samples = transition_model.forward(s_current, n_samples=2)
    print(f"    s_next_samples shape: {s_next_samples.shape}")
    print(f"    s_next_samples mean: {s_next_samples.mean():.6f}, std: {s_next_samples.std():.6f}")
    s_current = s_next_samples.mean(dim=1)

print(f"\n  Final s_current: {s_current.shape}")

print("\n[Step 2.2] Compute kernel embeddings (terminal)")
K_terminal = kernel(s_current)
K_goal = kernel(goal_states)
print(f"  K_terminal shape: {K_terminal.shape}")
print(f"  K_terminal mean: {K_terminal.mean():.6f}, std: {K_terminal.std():.6f}")
print(f"  K_goal shape: {K_goal.shape}")
print(f"  K_goal mean: {K_goal.mean():.6f}, std: {K_goal.std():.6f}")

print("\n[Step 2.3] Compute terminal loss")
diag_terminal = torch.diag(K_terminal)
diag_goal = torch.diag(K_goal)
print(f"  diag_terminal: {diag_terminal}")
print(f"  diag_goal: {diag_goal}")

loss_per_state = []
for i in range(batch_size):
    k_term_i = diag_terminal[i]
    min_loss = float('inf')
    for j in range(goal_states.shape[0]):
        k_goal_j = diag_goal[j]
        loss_ij = (k_term_i - k_goal_j) ** 2
        min_loss = min(min_loss, loss_ij.item())
    loss_per_state.append(min_loss)
    print(f"  State {i}: min_loss = {min_loss:.6f}")

loss_terminal = torch.tensor(loss_per_state, device=DEVICE).mean()
print(f"\n  Terminal Loss: {loss_terminal:.6f}")

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"Paired Loss: {loss_paired:.6f} (should be non-zero)")
print(f"Terminal Loss: {loss_terminal:.6f} (should be non-zero)")
print(f"Combined Loss: {(1.0 * loss_paired + 0.3 * loss_terminal):.6f}")
