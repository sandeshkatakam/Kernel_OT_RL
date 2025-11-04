"""
Main Script
Orchestrates complete pipeline: data prep → training → evaluation
"""

import yaml
import torch
import argparse
import os
from datetime import datetime

# Import modules
from data_prep import DataPreparator, TransitionDataset
from kernels import get_kernel
from losses import CombinedLoss
from models import PlaceholderTransitionModel, GaussianTransitionModel
from train import Trainer, TransitionDataset
from evaluate import Evaluator


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main(config_path='config.yaml', model_path=None, skip_data_prep=False):
    """
    Main pipeline
    
    Args:
        config_path: path to config.yaml
        model_path: path to pretrained transition model (optional)
        skip_data_prep: skip data preparation if already done
    """
    
    print("\n" + "=" * 80)
    print("KERNEL OT FOR GOAL-CONDITIONED TRAJECTORY LEARNING")
    print("=" * 80 + "\n")
    
    # Load config
    print(f"Loading config from {config_path}...")
    config = load_config(config_path)
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    
    # ========================================================================
    # STEP 1: Data Preparation
    # ========================================================================
    
    save_dir = config['output']['save_dir']
    os.makedirs(save_dir, exist_ok=True)
    
    if skip_data_prep and os.path.exists(
        os.path.join(save_dir, config['data']['transition_data_save_path'])
    ):
        print("[SKIPPING] Data preparation (already done)")
        print(f"Loading saved data from {save_dir}...\n")
        
        transition_data = torch.load(
            os.path.join(save_dir, config['data']['transition_data_save_path'])
        )
        goal_states = torch.load(
            os.path.join(save_dir, config['data']['goal_state_save_path'])
        )
    
    else:
        print("[STEP 1] Preparing data...")
        preparator = DataPreparator(config['data'])
        transition_data, goal_states = preparator.prepare_data()
        preparator.save_data(transition_data, goal_states, save_dir)
        print()
    
    # ========================================================================
    # STEP 2: Create Kernel
    # ========================================================================
    
    print("[STEP 2] Creating kernel...")
    kernel_config = config['kernel']
    kernel = get_kernel(
        kernel_type=kernel_config['type'],
        alpha=kernel_config['imq_alpha']
    )
    print(f"✓ {kernel_config['type']} kernel created (alpha={kernel_config['imq_alpha']})\n")
    
    # ========================================================================
    # STEP 3: Create Transition Model
    # ========================================================================
    
    print("[STEP 3] Creating transition model...")
    
    if model_path is not None:
        print(f"Loading pretrained model from {model_path}...")
        # User should subclass TransitionModel and load their model
        raise NotImplementedError(
            "Please provide your trained q(s'|s) model by:\n"
            "  1. Subclassing TransitionModel\n"
            "  2. Loading your pretrained weights\n"
            "  3. Passing to main(model_path=...)"
        )
    else:
        # Use placeholder model for demonstration
        print("Using placeholder Gaussian model (replace with your trained q(s'|s))")
        state_dim = transition_data['s'].shape[1]
        model = GaussianTransitionModel(
            state_dim=state_dim,
            hidden_dim=config['model'].get('hidden_dim', 64)
        )
    
    print(f"✓ Model created\n")
    
    # ========================================================================
    # STEP 4: Create Loss Function
    # ========================================================================
    
    print("[STEP 4] Creating loss functions...")
    loss_fn = CombinedLoss(kernel, config)
    
    print(f"✓ Loss functions created")
    print(f"  Lambda_paired: {config['loss']['lambda_paired']}")
    print(f"  Lambda_terminal: {config['loss']['lambda_terminal']}\n")
    
    # ========================================================================
    # STEP 5: Create Data Loaders
    # ========================================================================
    
    print("[STEP 5] Creating data loaders...")
    
    dataset = TransitionDataset(transition_data, goal_states)
    
    # Split into train/val (80/20)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    # Restore goal_states to both
    train_dataset.goal_states = dataset.goal_states
    val_dataset.goal_states = dataset.goal_states
    
    batch_size = config['training']['batch_size']
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False
    )
    
    print(f"✓ Data loaders created")
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Val: {len(val_dataset)} samples\n")
    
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
    history = trainer.train(train_loader, val_loader)
    
    # Save final model
    trainer.save_checkpoint(config['training']['num_epochs'] - 1)
    print()
    
    # ========================================================================
    # STEP 8: Evaluation
    # ========================================================================
    
    print("[STEP 8] Evaluating...")
    evaluator = Evaluator(model, goal_states, config, device=device)
    
    eval_results = evaluator.evaluate_dataset(
        transition_data['s'],
        T=config['sampling']['T'],
        n_goals=config['data']['num_goal_states'],
        n_samples=config['sampling']['n_rollout_samples'],
        distance_threshold=config['output'].get('distance_threshold', 0.5)
    )
    
    # ========================================================================
    # STEP 9: Save Results
    # ========================================================================
    
    print("\n[STEP 9] Saving results...")
    
    results = {
        'config': config,
        'training_history': history,
        'eval_results': {
            'mean_success': float(eval_results['mean_success']),
            'std_success': float(eval_results['std_success']),
            'success_rates': eval_results['success_rates'].tolist(),
        },
        'timestamp': datetime.now().isoformat(),
    }
    
    import json
    results_path = os.path.join(save_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✓ Results saved to {results_path}")
    
    # ========================================================================
    # COMPLETE
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE!")
    print("=" * 80)
    print(f"\nSummary:")
    print(f"  Data: {len(train_dataset) + len(val_dataset)} transitions")
    print(f"  Goals: {config['data']['num_goal_states']}")
    print(f"  Mean Success Rate: {eval_results['mean_success']:.4f}")
    print(f"  Results saved to: {save_dir}")
    print()
    
    return {
        'model': model,
        'kernel': kernel,
        'trainer': trainer,
        'evaluator': evaluator,
        'results': results,
    }


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(
        description='Kernel OT for Goal-Conditioned Trajectory Learning'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to config file'
    )
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='Path to pretrained transition model'
    )
    parser.add_argument(
        '--skip-data-prep',
        action='store_true',
        help='Skip data preparation if already done'
    )
    
    args = parser.parse_args()
    
    main(
        config_path=args.config,
        model_path=args.model,
        skip_data_prep=args.skip_data_prep
    )
