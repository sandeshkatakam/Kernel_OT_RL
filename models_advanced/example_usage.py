"""
Example: Using Policy-Augmented Model with Kernel OT

This script shows how to:
1. Load the advanced PolicyAugmentedTransitionModel
2. Integrate with existing Kernel OT training
3. Train and evaluate
"""

import torch
import yaml
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models_advanced import PolicyAugmentedTransitionModel
from kernels import IMQKernel
from losses import CombinedLoss
from train import Trainer, TransitionDataset
from evaluate import Evaluator


def load_config(config_path='config.yaml'):
    """Load configuration"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main_policy_augmented():
    """
    Example pipeline using PolicyAugmentedTransitionModel
    
    This is almost identical to main.py, but uses the advanced model
    """
    
    print("\n" + "=" * 80)
    print("KERNEL OT WITH POLICY-AUGMENTED ACTION-CONDITIONED TRANSITION MODEL")
    print("=" * 80 + "\n")
    
    # Setup
    config = load_config('../config.yaml')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    
    # ========================================================================
    # STEP 1: Create Model (Advanced!)
    # ========================================================================
    
    print("[STEP 1] Creating Policy-Augmented Transition Model...")
    
    # Paths to checkpoints
    maf_ckpt = "/data1/sandesh/COT/OTFlowRL/ckpt_maf/best.pt"
    
    # Create model with frozen policy + learnable kernel
    model = PolicyAugmentedTransitionModel(
        state_dim=29,                      # Ant-maze
        action_dim=8,                      # Ant-maze
        policy_ckpt=maf_ckpt,              # Frozen policy
        n_components=5,                    # MDN mixture components
        hidden_dim=512,                    # Hidden dimension
        device=device,
    ).to(device)
    
    print(f"✓ Model created")
    print(f"  - Frozen policy: π(a|s) from {maf_ckpt}")
    print(f"  - Learnable kernel: q_θ(s'|s,a) with MDN")
    print(f"  - Output: q_θ(s'|s, π(s))\n")
    
    # ========================================================================
    # STEP 2: Create Kernel
    # ========================================================================
    
    print("[STEP 2] Creating kernel...")
    kernel = IMQKernel(alpha=1.0)
    print(f"✓ IMQ kernel created (alpha=1.0)\n")
    
    # ========================================================================
    # STEP 3: Create Loss Functions
    # ========================================================================
    
    print("[STEP 3] Creating loss functions...")
    loss_fn = CombinedLoss(kernel, config)
    
    print(f"✓ Loss functions created")
    print(f"  - L_paired (data fidelity): λ={config['loss']['lambda_paired']}")
    print(f"  - L_terminal (goal-reaching): λ={config['loss']['lambda_terminal']}\n")
    
    # ========================================================================
    # STEP 4: Create Data
    # ========================================================================
    
    print("[STEP 4] Loading data...")
    
    # Load or prepare data (from existing pipeline)
    save_dir = config['output']['save_dir']
    os.makedirs(save_dir, exist_ok=True)
    
    # For now, create dummy data
    # In practice, load from prepared dataset
    n_samples = 1000
    state_dim = 29
    
    transition_data = {
        's': torch.randn(n_samples, state_dim),
        's_next': torch.randn(n_samples, state_dim),
    }
    goal_states = torch.randn(10, state_dim)
    
    print(f"✓ Data created: {n_samples} transitions\n")
    
    # ========================================================================
    # STEP 5: Setup Training
    # ========================================================================
    
    print("[STEP 5] Setting up training...")
    
    # Create dataset
    dataset = TransitionDataset(transition_data, goal_states)
    
    # Split train/val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    train_dataset.goal_states = dataset.goal_states
    val_dataset.goal_states = dataset.goal_states
    
    # Data loaders
    batch_size = config['training']['batch_size']
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False
    )
    
    print(f"✓ Data loaders created")
    print(f"  - Train: {len(train_dataset)} samples")
    print(f"  - Val: {len(val_dataset)} samples\n")
    
    # ========================================================================
    # STEP 6: Create Trainer
    # ========================================================================
    
    print("[STEP 6] Creating trainer...")
    trainer = Trainer(model, kernel, loss_fn, config, device=device)
    print(f"✓ Trainer created\n")
    
    # ========================================================================
    # STEP 7: Train
    # ========================================================================
    
    print("[STEP 7] Training...")
    print("-" * 80)
    history = trainer.train(train_loader, val_loader)
    print("-" * 80)
    print()
    
    # ========================================================================
    # STEP 8: Evaluate
    # ========================================================================
    
    print("[STEP 8] Evaluating...")
    evaluator = Evaluator(model, goal_states, config, device=device)
    
    eval_results = evaluator.evaluate_dataset(
        transition_data['s'],
        T=config['sampling']['T'],
        n_goals=10,
        n_samples=2,
        distance_threshold=0.5
    )
    
    # ========================================================================
    # STEP 9: Save Results
    # ========================================================================
    
    print("\n[STEP 9] Saving results...")
    
    import json
    from datetime import datetime
    
    results = {
        'model': 'PolicyAugmentedTransitionModel',
        'policy': 'MAFNet (frozen)',
        'kernel': 'MDN (learnable)',
        'config': config,
        'training_history': history,
        'eval_results': {
            'mean_success': float(eval_results['mean_success']),
            'std_success': float(eval_results['std_success']),
            'success_rates': eval_results['success_rates'].tolist(),
        },
        'timestamp': datetime.now().isoformat(),
    }
    
    results_path = os.path.join(save_dir, 'results_policy_augmented.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✓ Results saved to {results_path}")
    
    # ========================================================================
    # COMPLETE
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE!")
    print("=" * 80)
    print(f"\nModel: Policy-Augmented Transition Model")
    print(f"  - Policy: π(a|s) - Frozen MAFNet")
    print(f"  - Kernel: q_θ(s'|s,a) - Learnable MDN")
    print(f"\nResults:")
    print(f"  - Mean Success Rate: {eval_results['mean_success']:.4f}")
    print(f"  - Saved to: {save_dir}")
    print()
    
    return {
        'model': model,
        'kernel': kernel,
        'trainer': trainer,
        'evaluator': evaluator,
        'results': results,
    }


if __name__ == "__main__":
    print("\n" + "#" * 80)
    print("# POLICY-AUGMENTED MODEL EXAMPLE")
    print("#" * 80)
    
    try:
        output = main_policy_augmented()
        print("\n✓ Example completed successfully!")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
