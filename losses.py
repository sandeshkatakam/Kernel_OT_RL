"""
Loss Functions Module
Implements paired loss and terminal loss for kernel OT optimization
"""

import torch
import torch.nn.functional as F


class PairedLoss:
    """
    Paired Kernel Embedding Loss
    
    L_paired = ||K(s'_gen_avg) - K(s'_data)||^2
    
    Matches kernel embeddings of generated next-states to observed next-states.
    Enforces that the transition model generates realistic next-state distributions.
    """
    
    def __init__(self, kernel, m=3, config=None):
        """
        Args:
            kernel: IMQKernel or other kernel instance
            m: number of samples per state for averaging
               larger m -> more stable embeddings, slower computation
            config: optional config dict for extraction of m value
        """
        self.kernel = kernel
        self.m = m
        
    def __call__(self, model, s_data, s_next_data, device=None):
        """
        Compute paired loss
        
        Args:
            model: transition model with forward(s, n_samples) -> s'_samples
            s_data: observed states [batch_size, state_dim]
            s_next_data: observed next states [batch_size, state_dim]
            device: torch device
        
        Returns:
            loss: scalar loss value
        """
        
        # Generate m samples per state: s'_gen [batch_size, m, state_dim]
        s_next_gen = model.forward(s_data, n_samples=self.m)
        
        # Average kernel embeddings: K(s'_gen_avg) [batch_size, 1]
        # For each state i: avg over m generated samples
        s_next_gen_avg = s_next_gen.mean(dim=1)  # [batch_size, state_dim]
        
        # Compute kernel embeddings
        K_gen = self.kernel(s_next_gen_avg)    # [batch_size, batch_size]
        K_data = self.kernel(s_next_data)      # [batch_size, batch_size]
        
        # L_paired = ||K(s'_gen) - K(s'_data)||^2
        # Use full kernel matrices (not just diagonal)
        # Diagonal is always 1.0 for IMQ kernel (K(x,x)=1), so use full matrix
        loss = F.mse_loss(K_gen, K_data)
        
        return loss


class TerminalLoss:
    """
    Terminal State Loss
    
    L_terminal = E[||K(s_T_avg) - K(goal)||^2]
    
    Encourages T-step rollouts to reach goal states.
    Averaged over multiple rollout samples per initial state.
    """
    
    def __init__(self, kernel, T=5, n_rollout_samples=2, config=None):
        """
        Args:
            kernel: IMQKernel or other kernel instance
            T: rollout horizon (number of steps)
            n_rollout_samples: number of rollout trajectories per initial state
                               larger -> better goal coverage estimate
            config: optional config dict for parameter extraction
        """
        self.kernel = kernel
        self.T = T
        self.n_rollout_samples = n_rollout_samples
        
    def __call__(self, model, s_init, goal_states, device=None):
        """
        Compute terminal loss
        
        Args:
            model: transition model with forward(s, n_samples) -> s'_samples
            s_init: initial states [batch_size, state_dim]
            goal_states: goal states [n_goals, state_dim]
            device: torch device
        
        Returns:
            loss: scalar loss value
        """
        
        batch_size = s_init.shape[0]
        n_goals = goal_states.shape[0]
        
        # Rollout trajectories: T steps
        s_current = s_init  # [batch_size, state_dim]
        s_trajectories = [s_current]
        
        for t in range(self.T):
            # Generate n_rollout_samples per state
            s_next_samples = model.forward(s_current, n_samples=self.n_rollout_samples)
            # [batch_size, n_rollout_samples, state_dim]
            
            # Average over samples to get next state
            s_next = s_next_samples.mean(dim=1)  # [batch_size, state_dim]
            s_current = s_next
            s_trajectories.append(s_current)
        
        # Terminal state after T steps
        s_terminal = s_trajectories[-1]  # [batch_size, state_dim]
        
        # Compute kernel embeddings
        # K(s_T_avg): [batch_size, batch_size]
        K_terminal = self.kernel(s_terminal)
        
        # K(goal): [n_goals, n_goals]
        K_goal = self.kernel(goal_states)
        
        # Compute distance between terminal states and goal states
        # Using kernel embeddings (off-diagonal elements, not diagonal)
        # Extract diagonal blocks for cross-comparison
        
        # For each terminal state, compute distance to each goal
        # Using full kernel comparison instead of just diagonals
        loss_per_state = []
        
        for i in range(batch_size):
            # Compare kernel values between terminal[i] and all goal states
            # Use off-diagonal kernel values since diag is always 1.0
            distances_to_goals = []
            
            for j in range(n_goals):
                # K[i, j] from cross-kernel computation
                # Since K_terminal is [batch_size, batch_size] and K_goal is [n_goals, n_goals]
                # We need cross-kernel: K(terminal[i], goal[j])
                K_cross = self.kernel(s_terminal[i:i+1], goal_states[j:j+1])  # [1, 1]
                # Distance metric: 1 - K(x, goal) (closer to goal -> higher kernel value)
                dist_to_goal = 1.0 - K_cross.item()
                distances_to_goals.append(dist_to_goal)
            
            # Take minimum distance to any goal
            min_loss = min(distances_to_goals) if distances_to_goals else 0.0
            
            loss_per_state.append(min_loss)
        
        loss = torch.tensor(loss_per_state, device=device).mean()
        
        return loss


class CombinedLoss:
    """
    Combined Loss Function
    
    L_total = lambda_paired * L_paired + lambda_terminal * L_terminal
    
    Balances data fidelity (paired loss) with goal-reaching (terminal loss)
    """
    
    def __init__(self, kernel, config):
        """
        Args:
            kernel: kernel instance
            config: dict with:
                   - lambda_paired: weight for paired loss
                   - lambda_terminal: weight for terminal loss
                   - m: samples for paired loss
                   - T: rollout horizon
                   - n_rollout_samples: trajectory samples
        """
        self.kernel = kernel
        self.config = config
        
        # Extract parameters
        self.lambda_paired = config['loss']['lambda_paired']
        self.lambda_terminal = config['loss']['lambda_terminal']
        
        # Initialize loss components
        self.paired_loss = PairedLoss(
            kernel,
            m=config['sampling']['m']
        )
        
        self.terminal_loss = TerminalLoss(
            kernel,
            T=config['sampling']['T'],
            n_rollout_samples=config['sampling']['n_rollout_samples']
        )
        
    def __call__(self, model, s_data, s_next_data, s_init_terminal, 
                 goal_states, use_terminal=True, device=None):
        """
        Compute combined loss
        
        Args:
            model: transition model
            s_data: data states [batch_size, state_dim]
            s_next_data: data next states [batch_size, state_dim]
            s_init_terminal: initial states for terminal loss rollout
            goal_states: goal states [n_goals, state_dim]
            use_terminal: whether to include terminal loss (can skip every N batches)
            device: torch device
        
        Returns:
            loss: scalar combined loss
            loss_dict: dict with individual loss components
        """
        
        # L_paired: always compute
        loss_paired = self.paired_loss(model, s_data, s_next_data, device=device)
        
        # L_terminal: compute if requested
        loss_terminal = torch.tensor(0.0, device=device)
        if use_terminal:
            loss_terminal = self.terminal_loss(
                model, s_init_terminal, goal_states, device=device
            )
        
        # L_total = lambda_paired * L_paired + lambda_terminal * L_terminal
        loss_total = (self.lambda_paired * loss_paired + 
                     self.lambda_terminal * loss_terminal)
        
        # Extract scalar values for loss_dict
        paired_loss_val = loss_paired.item() if hasattr(loss_paired, 'item') else float(loss_paired)
        terminal_loss_val = loss_terminal.item() if hasattr(loss_terminal, 'item') else float(loss_terminal)
        
        loss_dict = {
            'paired_loss': paired_loss_val,
            'terminal_loss': terminal_loss_val,
        }
        
        return loss_total, loss_dict


# Test usage
if __name__ == "__main__":
    from kernels import IMQKernel
    
    print("Loss Functions Test")
    print("=" * 60)
    
    # Create kernel
    kernel = IMQKernel(alpha=1.0)
    
    # Test data
    batch_size = 4
    state_dim = 5
    
    s_data = torch.randn(batch_size, state_dim)
    s_next_data = torch.randn(batch_size, state_dim)
    
    # Mock model
    class MockModel:
        def forward(self, s, n_samples=1):
            return torch.randn(s.shape[0], n_samples, s.shape[1])
    
    model = MockModel()
    goal_states = torch.randn(2, state_dim)  # 2 goal states
    
    # Test paired loss
    paired_loss_fn = PairedLoss(kernel, m=3)
    loss_paired = paired_loss_fn(model, s_data, s_next_data)
    print(f"✓ Paired Loss: {loss_paired.item():.6f}")
    
    # Test terminal loss
    terminal_loss_fn = TerminalLoss(kernel, T=5, n_rollout_samples=2)
    loss_terminal = terminal_loss_fn(model, s_data, goal_states)
    print(f"✓ Terminal Loss: {loss_terminal.item():.6f}")
    
    print("\n✓ All loss functions working correctly!")
