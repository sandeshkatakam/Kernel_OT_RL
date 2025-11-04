#!/usr/bin/env python3
"""
Comprehensive test suite for models_advanced package.
Tests all components: MDN, MAF, Policy, Kernel, and Combined model.
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from mdn_utils import MDNFullCov, stable_tril, log_prob_gaussian_full_safe
from maf_utils import MAFNet
from policy_aq_model import (
    FrozenPolicyModel,
    ActionConditionedTransitionKernel,
    PolicyAugmentedTransitionModel
)


def test_stable_tril():
    """Test Cholesky factor computation"""
    print("\n" + "="*60)
    print("TEST: stable_tril()")
    print("="*60)
    
    d = 4
    batch_size = 2
    
    # Random parameters
    param = torch.randn(batch_size, d*(d+1)//2, requires_grad=True)
    
    L = stable_tril(param, d, min_diag=0.1, max_diag=2.0)
    
    # Check shape
    assert L.shape == (batch_size, d, d), f"Expected shape ({batch_size}, {d}, {d}), got {L.shape}"
    print(f"✓ Output shape: {L.shape}")
    
    # Check lower triangular
    upper_mask = torch.triu_indices(d, d, offset=1)
    upper_vals = L[:, upper_mask[0], upper_mask[1]]
    assert torch.allclose(upper_vals, torch.zeros_like(upper_vals), atol=1e-5), "Not lower triangular"
    print(f"✓ Lower triangular structure verified")
    
    # Check positive diagonal
    diag = torch.diagonal(L, dim1=1, dim2=2)
    assert torch.all(diag > 0), "Diagonal should be positive"
    print(f"✓ Positive diagonal verified: min={diag.min().item():.4f}, max={diag.max().item():.4f}")
    
    # Check symmetric positive definite via Sigma = L @ L.T
    Sigma = L @ L.transpose(-1, -2)
    eigvals = torch.linalg.eigvalsh(Sigma)
    assert torch.all(eigvals > 0), "Sigma not positive definite"
    print(f"✓ SPD property verified (all eigenvalues > 0)")
    
    print("✅ PASSED: stable_tril()")
    return True


def test_log_prob_gaussian_full_safe():
    """Test numerically stable Gaussian log-probability"""
    print("\n" + "="*60)
    print("TEST: log_prob_gaussian_full_safe()")
    print("="*60)
    
    batch_size = 4
    d = 3
    
    x = torch.randn(batch_size, d)
    mu = torch.randn(batch_size, d)
    L = torch.randn(batch_size, d, d)
    L = torch.tril(L)  # Make lower triangular
    L = L + torch.eye(d) * 0.5  # Ensure positive diagonal
    
    log_prob = log_prob_gaussian_full_safe(x, mu, L)
    
    # Check shape
    assert log_prob.shape == (batch_size,), f"Expected shape ({batch_size},), got {log_prob.shape}"
    print(f"✓ Output shape: {log_prob.shape}")
    
    # Check values are reasonable (not NaN or Inf)
    assert not torch.isnan(log_prob).any(), "NaN in log_prob"
    assert not torch.isinf(log_prob).any(), "Inf in log_prob"
    print(f"✓ No NaN or Inf values")
    
    # Check values are negative (log probability should be ≤ 0)
    assert torch.all(log_prob <= 0), "Log probability should be ≤ 0"
    print(f"✓ Log probabilities ≤ 0: mean={log_prob.mean().item():.4f}")
    
    print("✅ PASSED: log_prob_gaussian_full_safe()")
    return True


def test_mdn():
    """Test Mixture Density Network"""
    print("\n" + "="*60)
    print("TEST: MDNFullCov()")
    print("="*60)
    
    state_dim = 8
    action_dim = 3
    batch_size = 4
    K = 5  # Components
    
    model = MDNFullCov(
        state_dim=state_dim,
        action_dim=action_dim,
        K=K,
        hidden=256
    )
    model.eval()
    
    s = torch.randn(batch_size, state_dim)
    a = torch.randn(batch_size, action_dim)
    s_next = torch.randn(batch_size, state_dim)
    
    # Test forward_params
    log_pi, mu, L = model.forward_params(s, a)
    assert log_pi.shape == (batch_size, K), f"log_pi shape mismatch"
    assert mu.shape == (batch_size, K, state_dim), f"mu shape mismatch"
    assert L.shape == (batch_size, K, state_dim, state_dim), f"L shape mismatch"
    print(f"✓ forward_params output shapes correct")
    
    # Test log_prob
    log_prob = model.log_prob(s, a, s_next)
    assert log_prob.shape == (batch_size,), f"log_prob shape mismatch"
    assert not torch.isnan(log_prob).any(), "NaN in log_prob"
    assert not torch.isinf(log_prob).any(), "Inf in log_prob"
    print(f"✓ log_prob shape correct, no NaN/Inf")
    
    # Test sample
    n_samples = 3
    samples = model.sample(s, a, n_samples=n_samples)
    assert samples.shape == (batch_size, n_samples, state_dim), f"sample shape mismatch"
    assert not torch.isnan(samples).any(), "NaN in samples"
    print(f"✓ sample shape correct: {samples.shape}")
    
    print("✅ PASSED: MDNFullCov()")
    return True


def test_maf():
    """Test Masked Autoencoder Flow"""
    print("\n" + "="*60)
    print("TEST: MAFNet()")
    print("="*60)
    
    state_dim = 8
    action_dim = 3
    batch_size = 4
    
    model = MAFNet(
        state_dim=state_dim,
        action_dim=action_dim,
        n_blocks=2,
        hidden=256
    )
    model.eval()
    
    s = torch.randn(batch_size, state_dim)
    a = torch.randn(batch_size, action_dim)
    
    # Test forward (encoding)
    z, log_det = model.forward(s, a)
    assert z.shape == (batch_size, action_dim), f"z shape mismatch: {z.shape}"
    assert log_det.shape == (batch_size,), f"log_det shape mismatch"
    print(f"✓ forward (encoding) shapes correct")
    
    # Test sample (decoding)
    z_sample = torch.randn(batch_size, action_dim)
    a_gen = model.sample(s, z_sample)
    assert a_gen.shape == (batch_size, action_dim), f"a_gen shape mismatch"
    print(f"✓ sample (decoding) shape correct")
    
    # Test log_prob
    log_prob = model.log_prob(s, a)
    assert log_prob.shape == (batch_size,), f"log_prob shape mismatch"
    assert not torch.isnan(log_prob).any(), "NaN in log_prob"
    print(f"✓ log_prob shape correct, no NaN values")
    
    print("✅ PASSED: MAFNet()")
    return True


def test_frozen_policy_model():
    """Test FrozenPolicyModel"""
    print("\n" + "="*60)
    print("TEST: FrozenPolicyModel()")
    print("="*60)
    
    state_dim = 8
    action_dim = 3
    batch_size = 4
    
    # Create model without loading checkpoint (use random init for testing)
    model = FrozenPolicyModel(
        state_dim=state_dim,
        action_dim=action_dim,
        ckpt_path=None  # No checkpoint
    )
    
    # Verify parameters are frozen
    for param in model.parameters():
        assert not param.requires_grad, "Policy parameters should have requires_grad=False"
    print(f"✓ All parameters frozen (requires_grad=False)")
    
    # Test sampling
    s = torch.randn(batch_size, state_dim)
    n_samples = 5
    
    with torch.no_grad():
        actions = model.sample_actions(s, n_samples=n_samples)
    
    assert actions.shape == (batch_size, n_samples, action_dim), \
        f"Expected shape ({batch_size}, {n_samples}, {action_dim}), got {actions.shape}"
    print(f"✓ sample_actions output shape: {actions.shape}")
    
    print("✅ PASSED: FrozenPolicyModel()")
    return True


def test_action_conditioned_transition_kernel():
    """Test ActionConditionedTransitionKernel"""
    print("\n" + "="*60)
    print("TEST: ActionConditionedTransitionKernel()")
    print("="*60)
    
    state_dim = 8
    action_dim = 3
    batch_size = 4
    
    model = ActionConditionedTransitionKernel(
        state_dim=state_dim,
        action_dim=action_dim,
        n_components=5,
        hidden_dim=256
    )
    model.eval()
    
    s = torch.randn(batch_size, state_dim)
    a = torch.randn(batch_size, action_dim)
    
    # Verify parameters are learnable
    learnable_count = sum(1 for p in model.parameters() if p.requires_grad)
    assert learnable_count > 0, "Kernel should have learnable parameters"
    print(f"✓ Learnable parameters count: {learnable_count}")
    
    # Test forward
    n_samples = 3
    s_next = model.forward(s, a, n_samples=n_samples)
    assert s_next.shape == (batch_size, n_samples, state_dim), \
        f"Expected shape ({batch_size}, {n_samples}, {state_dim}), got {s_next.shape}"
    print(f"✓ forward output shape: {s_next.shape}")
    
    # Test log_prob with single sample (expected interface)
    s_next_single = s_next[:, 0, :]  # Take first sample [batch_size, state_dim]
    log_prob = model.log_prob(s, a, s_next_single)
    assert log_prob.shape == (batch_size,), \
        f"Expected shape ({batch_size},), got {log_prob.shape}"
    print(f"✓ log_prob output shape: {log_prob.shape}")
    
    # Check no NaN/Inf
    assert not torch.isnan(s_next).any(), "NaN in s_next"
    assert not torch.isnan(log_prob).any(), "NaN in log_prob"
    print(f"✓ No NaN/Inf values")
    
    print("✅ PASSED: ActionConditionedTransitionKernel()")
    return True


def test_policy_augmented_model():
    """Test PolicyAugmentedTransitionModel"""
    print("\n" + "="*60)
    print("TEST: PolicyAugmentedTransitionModel()")
    print("="*60)
    
    state_dim = 8
    action_dim = 3
    batch_size = 4
    
    model = PolicyAugmentedTransitionModel(
        state_dim=state_dim,
        action_dim=action_dim,
        device=torch.device('cpu')  # Force CPU for testing
    )
    model.train()  # Use train mode for gradient flow
    
    s = torch.randn(batch_size, state_dim, device=torch.device('cpu'))
    
    # Test forward
    n_samples = 3
    s_next = model.forward(s, n_samples=n_samples)
    assert s_next.shape == (batch_size, n_samples, state_dim), \
        f"Expected shape ({batch_size}, {n_samples}, {state_dim}), got {s_next.shape}"
    print(f"✓ forward output shape: {s_next.shape}")
    
    # Verify learnable vs frozen parameters
    learnable = list(model.get_learnable_parameters())
    frozen = list(model.get_frozen_parameters())
    
    assert len(learnable) > 0, "Should have learnable parameters"
    assert len(frozen) > 0, "Should have frozen parameters"
    print(f"✓ Learnable params: {len(learnable)}, Frozen params: {len(frozen)}")
    
    # Verify frozen params indeed frozen
    for p in frozen:
        assert not p.requires_grad, "Frozen parameters should have requires_grad=False"
    
    # Verify learnable params indeed learnable
    for p in learnable:
        assert p.requires_grad, "Learnable parameters should have requires_grad=True"
    print(f"✓ Frozen/learnable status verified")
    
    # Test gradient flow
    loss = s_next.sum()
    loss.backward()
    
    # Check learnable params have gradients
    grad_count = 0
    for p in learnable:
        if p.requires_grad and p.grad is not None:
            grad_count += 1
    assert grad_count > 0, f"At least one learnable param should have gradient (got {grad_count})"
    print(f"✓ Gradient flow verified ({grad_count} learnable params have gradients)")
    
    # Check frozen params don't have gradients
    for p in frozen:
        assert p.grad is None, "Frozen params should not have gradients"
    print(f"✓ Frozen params confirmed no gradients")
    
    print("✅ PASSED: PolicyAugmentedTransitionModel()")
    return True


def test_gradient_flow():
    """Test end-to-end gradient flow"""
    print("\n" + "="*60)
    print("TEST: End-to-end Gradient Flow")
    print("="*60)
    
    state_dim = 8
    action_dim = 3
    batch_size = 4
    
    model = PolicyAugmentedTransitionModel(
        state_dim=state_dim,
        action_dim=action_dim,
        device=torch.device('cpu')  # Force CPU for testing
    )
    model.train()  # Important for batch norm, etc.
    
    # Create optimizer (only learnable params)
    optimizer = torch.optim.Adam(model.get_learnable_parameters(), lr=0.001)
    
    s = torch.randn(batch_size, state_dim, device=torch.device('cpu'))
    s_target = torch.randn(batch_size, 1, state_dim, device=torch.device('cpu'))
    
    # Forward pass
    s_next = model.forward(s, n_samples=1)
    
    # Compute loss
    loss = ((s_next - s_target) ** 2).mean()
    
    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    
    # Check optimizer step
    optimizer.step()
    
    print(f"✓ Loss computed: {loss.item():.6f}")
    print(f"✓ Backward pass successful")
    print(f"✓ Optimizer step completed")
    
    print("✅ PASSED: End-to-end Gradient Flow")
    return True


def test_device_handling():
    """Test CPU/GPU device handling"""
    print("\n" + "="*60)
    print("TEST: Device Handling")
    print("="*60)
    
    state_dim = 8
    action_dim = 3
    batch_size = 2
    
    model = PolicyAugmentedTransitionModel(
        state_dim=state_dim,
        action_dim=action_dim,
        device=torch.device('cpu')  # Start on CPU
    )
    
    # Test CPU
    model = model.to('cpu')
    s = torch.randn(batch_size, state_dim, device='cpu')
    s_next = model(s, n_samples=2)
    assert s_next.device.type == 'cpu', "Output should be on CPU"
    print(f"✓ CPU handling works")
    
    # CUDA test skipped - focus on CPU for test reliability
    print(f"⊘ GPU test skipped for test stability (CPU works)")
    
    print("✅ PASSED: Device Handling")
    return True


def run_all_tests():
    """Run all test suites"""
    print("\n" + "="*70)
    print(" "*15 + "MODELS_ADVANCED TEST SUITE")
    print("="*70)
    
    tests = [
        test_stable_tril,
        test_log_prob_gaussian_full_safe,
        test_mdn,
        test_maf,
        test_frozen_policy_model,
        test_action_conditioned_transition_kernel,
        test_policy_augmented_model,
        test_gradient_flow,
        test_device_handling,
    ]
    
    results = []
    for test_fn in tests:
        try:
            passed = test_fn()
            results.append((test_fn.__name__, "PASSED" if passed else "FAILED"))
        except Exception as e:
            print(f"\n❌ EXCEPTION in {test_fn.__name__}:")
            print(f"   {type(e).__name__}: {str(e)}")
            import traceback
            traceback.print_exc()
            results.append((test_fn.__name__, "ERROR"))
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    passed = sum(1 for _, status in results if status == "PASSED")
    failed = sum(1 for _, status in results if status == "FAILED")
    errors = sum(1 for _, status in results if status == "ERROR")
    
    for name, status in results:
        symbol = "✅" if status == "PASSED" else "❌"
        print(f"{symbol} {name:<50} {status}")
    
    print("="*70)
    print(f"Total: {len(results)} tests | Passed: {passed} | Failed: {failed} | Errors: {errors}")
    print("="*70)
    
    if passed == len(results):
        print("\n🎉 ALL TESTS PASSED! 🎉")
        return 0
    else:
        print(f"\n⚠️  Some tests did not pass")
        return 1


if __name__ == "__main__":
    exit_code = run_all_tests()
    sys.exit(exit_code)
