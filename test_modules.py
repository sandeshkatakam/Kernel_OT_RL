#!/usr/bin/env python
"""
Test Script - Validates all modules work correctly
Run this to verify the complete implementation before running full pipeline
"""

import sys
import torch
import yaml
import os

def test_imports():
    """Test that all modules can be imported"""
    print("\n" + "="*80)
    print("TESTING IMPORTS")
    print("="*80)
    
    try:
        import data_prep
        print("✓ data_prep imported")
    except Exception as e:
        print(f"✗ data_prep failed: {e}")
        return False
    
    try:
        import kernels
        print("✓ kernels imported")
    except Exception as e:
        print(f"✗ kernels failed: {e}")
        return False
    
    try:
        import losses
        print("✓ losses imported")
    except Exception as e:
        print(f"✗ losses failed: {e}")
        return False
    
    try:
        import models
        print("✓ models imported")
    except Exception as e:
        print(f"✗ models failed: {e}")
        return False
    
    try:
        import train
        print("✓ train imported")
    except Exception as e:
        print(f"✗ train failed: {e}")
        return False
    
    try:
        import evaluate
        print("✓ evaluate imported")
    except Exception as e:
        print(f"✗ evaluate failed: {e}")
        return False
    
    return True


def test_kernel():
    """Test kernel implementation"""
    print("\n" + "="*80)
    print("TESTING KERNEL")
    print("="*80)
    
    try:
        from kernels import IMQKernel
        
        kernel = IMQKernel(alpha=1.0)
        x = torch.randn(5, 10)
        y = torch.randn(3, 10)
        
        K_xy = kernel(x, y)
        assert K_xy.shape == (5, 3), f"Wrong shape: {K_xy.shape}"
        assert K_xy.min() > 0 and K_xy.max() <= 1, f"Out of range: [{K_xy.min()}, {K_xy.max()}]"
        
        print(f"✓ IMQ kernel works")
        print(f"  Shape test: {x.shape} x {y.shape} → {K_xy.shape}")
        print(f"  Range test: [{K_xy.min():.4f}, {K_xy.max():.4f}] (expected (0, 1])")
        
        return True
    except Exception as e:
        print(f"✗ Kernel test failed: {e}")
        return False


def test_models():
    """Test model implementations"""
    print("\n" + "="*80)
    print("TESTING MODELS")
    print("="*80)
    
    try:
        from models import PlaceholderTransitionModel, GaussianTransitionModel
        
        state_dim = 10
        batch_size = 5
        n_samples = 3
        
        # Test placeholder
        model1 = PlaceholderTransitionModel(state_dim)
        s = torch.randn(batch_size, state_dim)
        s_next = model1(s, n_samples=n_samples)
        assert s_next.shape == (batch_size, n_samples, state_dim), f"Wrong shape: {s_next.shape}"
        print(f"✓ PlaceholderTransitionModel works: {s.shape} → {s_next.shape}")
        
        # Test Gaussian
        model2 = GaussianTransitionModel(state_dim)
        s_next = model2(s, n_samples=n_samples)
        assert s_next.shape == (batch_size, n_samples, state_dim), f"Wrong shape: {s_next.shape}"
        print(f"✓ GaussianTransitionModel works: {s.shape} → {s_next.shape}")
        
        return True
    except Exception as e:
        print(f"✗ Model test failed: {e}")
        return False


def test_losses():
    """Test loss implementations"""
    print("\n" + "="*80)
    print("TESTING LOSSES")
    print("="*80)
    
    try:
        from kernels import IMQKernel
        from losses import PairedLoss, TerminalLoss
        from models import GaussianTransitionModel
        
        state_dim = 10
        batch_size = 4
        
        kernel = IMQKernel(alpha=1.0)
        model = GaussianTransitionModel(state_dim)
        
        s_data = torch.randn(batch_size, state_dim)
        s_next_data = torch.randn(batch_size, state_dim)
        goal_states = torch.randn(2, state_dim)
        
        # Test paired loss
        paired_loss_fn = PairedLoss(kernel, m=2)
        loss_paired = paired_loss_fn(model, s_data, s_next_data)
        assert loss_paired.item() > 0, f"Invalid loss: {loss_paired.item()}"
        print(f"✓ PairedLoss works: {loss_paired.item():.6f}")
        
        # Test terminal loss
        terminal_loss_fn = TerminalLoss(kernel, T=3, n_rollout_samples=2)
        loss_terminal = terminal_loss_fn(model, s_data, goal_states)
        assert loss_terminal.item() >= 0, f"Invalid loss: {loss_terminal.item()}"
        print(f"✓ TerminalLoss works: {loss_terminal.item():.6f}")
        
        return True
    except Exception as e:
        print(f"✗ Loss test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_config():
    """Test configuration file"""
    print("\n" + "="*80)
    print("TESTING CONFIGURATION")
    print("="*80)
    
    try:
        if not os.path.exists('config.yaml'):
            print(f"✗ config.yaml not found")
            return False
        
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        # Check required sections
        required = ['data', 'kernel', 'loss', 'sampling', 'training', 'output']
        for section in required:
            assert section in config, f"Missing section: {section}"
        
        print(f"✓ config.yaml loaded successfully")
        print(f"  Sections: {', '.join(required)}")
        print(f"  Experiment: {config.get('experiment_name', 'unnamed')}")
        
        return True
    except Exception as e:
        print(f"✗ Config test failed: {e}")
        return False


def test_evaluator():
    """Test evaluation functionality"""
    print("\n" + "="*80)
    print("TESTING EVALUATOR")
    print("="*80)
    
    try:
        from evaluate import Evaluator
        from models import GaussianTransitionModel
        
        state_dim = 10
        batch_size = 4
        T = 3
        
        model = GaussianTransitionModel(state_dim)
        goal_states = torch.randn(2, state_dim)
        config = {}
        
        evaluator = Evaluator(model, goal_states, config)
        
        # Test rollout generation
        s_init = torch.randn(batch_size, state_dim)
        trajectory = evaluator.generate_rollout(s_init, T, n_samples=2)
        expected_shape = (batch_size, 2, T, state_dim)
        # Note: trajectory has T+1 timesteps (0 to T inclusive)
        assert trajectory.shape[2] == T + 1, f"Wrong horizon: {trajectory.shape}"
        print(f"✓ Rollout generation works: {trajectory.shape} (batch, samples, timesteps, dims)")
        
        # Test distance computation
        distances = evaluator.goal_reaching_distance(trajectory, goal_states[0])
        assert distances.shape == (batch_size, 2), f"Wrong shape: {distances.shape}"
        print(f"✓ Distance computation works: {distances.shape}")
        
        return True
    except Exception as e:
        print(f"✗ Evaluator test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all tests"""
    print("\n" + "#"*80)
    print("# KERNEL OT MODULE TEST SUITE")
    print("#"*80)
    
    results = {
        'imports': test_imports(),
        'config': test_config(),
        'kernel': test_kernel(),
        'models': test_models(),
        'losses': test_losses(),
        'evaluator': test_evaluator(),
    }
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name:20s}: {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "="*80)
    if all_passed:
        print("✓ ALL TESTS PASSED!")
        print("="*80)
        print("\nYou're ready to run the full pipeline:")
        print("  python main.py --config config.yaml")
        print("\nOr test modules individually:")
        print("  python kernels.py")
        print("  python losses.py")
        print("  python models.py")
        print("  python evaluate.py")
    else:
        print("✗ SOME TESTS FAILED")
        print("="*80)
        print("\nPlease fix the issues above before running the pipeline.")
    
    print()
    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
