# resource: https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from model import QNetwork, NoisyQNetwork, C51DuelingQNetwork
from replay_buffer import StandardReplay, PrioritizedReplay


class DQNAgent:
    def __init__(
        self, state_dim, action_dim,
        learning_rate=1e-4,
        gamma=0.99,
        tau=0.005,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01,
        buffer_capacity=100_000,
        batch_size=64,
        replay_type="standard",
        per_alpha=0.6,
        per_beta=0.4,
        per_beta_increment=1e-3,
        n_step=1,
        noisy_nets=False,
        noisy_std_init=0.5,
        use_double_dqn=True,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.tau = tau
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.buffer_capacity = buffer_capacity
        self.batch_size = batch_size
        self.n_step = n_step
        self.noisy_nets = noisy_nets
        self.noisy_std_init = noisy_std_init
        self.use_double_dqn = use_double_dqn

        self.replay_type = replay_type
        self.per_alpha = per_alpha
        self.per_beta = per_beta
        self.per_beta_increment = per_beta_increment

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        network_cls = NoisyQNetwork if self.noisy_nets else QNetwork

        if self.noisy_nets:
            self.policy_net = network_cls(state_dim, action_dim, noisy_std_init=self.noisy_std_init).to(self.device)
            self.target_net = network_cls(state_dim, action_dim, noisy_std_init=self.noisy_std_init).to(self.device)
        else:
            self.policy_net = network_cls(state_dim, action_dim).to(self.device)
            self.target_net = network_cls(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.optimizer = optim.AdamW(
            self.policy_net.parameters(),
            lr=self.learning_rate,
            amsgrad=True,
        )

        replay_type = self.replay_type.lower()

        if replay_type == "prioritized":
            self.replay_buffer = PrioritizedReplay(
                self.buffer_capacity,
                self.per_alpha,
                self.per_beta,
                self.per_beta_increment,
                self.n_step,
                self.gamma,
            )
        elif replay_type == "standard":
            self.replay_buffer = StandardReplay(
                self.buffer_capacity,
                self.n_step,
                self.gamma,
            )
        elif replay_type == "no_replay":
            self.replay_buffer = StandardReplay(
                1,
                self.n_step,
                self.gamma,
            )
            self.buffer_capacity = 1
            self.batch_size = 1
        else:
            raise ValueError("Invalid replay, not one of: standard, prioritized, no_replay")

    def select_action(self, state):
        if self.noisy_nets:
            with torch.no_grad():
                state = torch.tensor(state, dtype=torch.float32).to(self.device)
                q_values = self.policy_net(state)
                return q_values.argmax().item()
        
        if np.random.random() < self.epsilon:
            with torch.no_grad():
                return np.random.randint(self.action_dim)
        else:
            with torch.no_grad():
                state = torch.tensor(state, dtype=torch.float32).to(self.device)
                q_values = self.policy_net(state)
                return q_values.argmax().item()

    def store(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)

    def optimize(self):
        if len(self.replay_buffer) < self.batch_size:
            return

        states, actions, rewards, next_states, dones, indices, weights = self.replay_buffer.sample(
            self.batch_size
        )

        states = torch.tensor(states, dtype=torch.float32).to(self.device)
        actions = torch.tensor(actions, dtype=torch.long).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        next_states = torch.tensor(next_states, dtype=torch.float32).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).to(self.device)
        weights = torch.tensor(weights, dtype=torch.float32).to(self.device)

        current_q_values = self.policy_net(states).gather(
            1,
            actions.unsqueeze(1)
        ).squeeze(1)

        with torch.no_grad():
            if self.use_double_dqn:
                # Double DQN
                # 1. policy_net selects the best next action
                next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)

                # 2. target_net evaluates that selected action
                next_q_values = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            else:
                # Vanilla DQN
                next_q_values = self.target_net(next_states).max(1).values

            target_q_values = rewards + (self.gamma ** self.n_step) * next_q_values * (1 - dones)

        td_errors = target_q_values - current_q_values

        losses = nn.functional.smooth_l1_loss(
            current_q_values,
            target_q_values,
            reduction="none",
        )
        loss = (weights * losses).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        if self.noisy_nets:
            if hasattr(self.policy_net, "reset_noise"):
                self.policy_net.reset_noise()
            if hasattr(self.target_net, "reset_noise"):
                self.target_net.reset_noise()

        self.replay_buffer.update_priorities(
            indices,
            td_errors.detach().cpu().numpy(),
        )

    def update_target(self):
        for target_param, policy_param in zip(
            self.target_net.parameters(),
            self.policy_net.parameters(),
        ):
            target_param.data.copy_(
                self.tau * policy_param.data + (1.0 - self.tau) * target_param.data
            )


def load_dqn_agent(pth_file, state_dim, action_dim):
    agent = DQNAgent(state_dim, action_dim, epsilon=0)
    agent.policy_net.load_state_dict(torch.load(pth_file))
    return agent


class DuelingDQNAgent(DQNAgent):
    """
    Dueling DQN agent that uses the DuelingQNetwork architecture.
    Separates state value estimation from action advantage.
    """

    def __init__(
        self, state_dim, action_dim,
        learning_rate=1e-4,
        gamma=0.99,
        tau=0.005,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01,
        buffer_capacity=100_000,
        batch_size=64,
        replay_type="standard",
        per_alpha=0.6,
        per_beta=0.4,
        per_beta_increment=1e-3,
        n_step=1,
        noisy_nets=False,
        noisy_std_init=0.5,
        use_double_dqn=True,
    ):
        super().__init__(
            state_dim,
            action_dim,
            learning_rate,
            gamma,
            tau,
            epsilon,
            epsilon_decay,
            epsilon_min,
            buffer_capacity,
            batch_size,
            replay_type,
            per_alpha,
            per_beta,
            per_beta_increment,
            n_step,
            noisy_nets,
            noisy_std_init,
            use_double_dqn,
        )

        from model import DuelingQNetwork, NoisyDuelingQNetwork

        network_cls = NoisyDuelingQNetwork if self.noisy_nets else DuelingQNetwork
        if self.noisy_nets:
            self.policy_net = network_cls(state_dim, action_dim, noisy_std_init=self.noisy_std_init).to(self.device)
            self.target_net = network_cls(state_dim, action_dim, noisy_std_init=self.noisy_std_init).to(self.device)
        else:
            self.policy_net = network_cls(state_dim, action_dim).to(self.device)
            self.target_net = network_cls(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.optimizer = optim.AdamW(
            self.policy_net.parameters(),
            lr=self.learning_rate,
            amsgrad=True,
        )


class RainbowAgent(DQNAgent):
    def __init__(
        self, state_dim, action_dim,
        learning_rate=1e-4,
        gamma=0.99,
        tau=0.005,
        epsilon=0.0,
        epsilon_decay=1.0,
        epsilon_min=0.0,
        buffer_capacity=100_000,
        batch_size=64,
        replay_type="prioritized",
        per_alpha=0.6,
        per_beta=0.4,
        per_beta_increment=1e-3,
        n_step=3,
        noisy_nets=True,
        noisy_std_init=0.5,
        num_atoms=51,
        v_min=-300.0,
        v_max=300.0,
    ):
        self.num_atoms = num_atoms
        self.v_min = v_min
        self.v_max = v_max

        super().__init__(
            state_dim,
            action_dim,
            learning_rate,
            gamma,
            tau,
            epsilon,
            epsilon_decay,
            epsilon_min,
            buffer_capacity,
            batch_size,
            replay_type,
            per_alpha,
            per_beta,
            per_beta_increment,
            n_step,
            noisy_nets,
            noisy_std_init,
        )

        self.support = torch.linspace(
            self.v_min,
            self.v_max,
            self.num_atoms,
            device=self.device,
        )
        self.delta_z = (self.v_max - self.v_min) / (self.num_atoms - 1)

        self.policy_net = C51DuelingQNetwork(
            state_dim,
            action_dim,
            num_atoms=self.num_atoms,
            noisy_nets=self.noisy_nets,
            noisy_std_init=self.noisy_std_init,
        ).to(self.device)

        self.target_net = C51DuelingQNetwork(
            state_dim,
            action_dim,
            num_atoms=self.num_atoms,
            noisy_nets=self.noisy_nets,
            noisy_std_init=self.noisy_std_init,
        ).to(self.device)

        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.optimizer = optim.AdamW(
            self.policy_net.parameters(),
            lr=self.learning_rate,
            amsgrad=True,
        )

    def _expected_q_values(self, distributions):
        return torch.sum(distributions * self.support, dim=2)

    def select_action(self, state):
        with torch.no_grad():
            state = torch.tensor(state, dtype=torch.float32).to(self.device)
            distributions = self.policy_net(state)
            q_values = self._expected_q_values(distributions)
            return q_values.argmax(dim=1).item()

    def optimize(self):
        if len(self.replay_buffer) < self.batch_size:
            return

        states, actions, rewards, next_states, dones, indices, weights = self.replay_buffer.sample(
            self.batch_size
        )

        states = torch.tensor(states, dtype=torch.float32).to(self.device)
        actions = torch.tensor(actions, dtype=torch.long).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        next_states = torch.tensor(next_states, dtype=torch.float32).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).to(self.device)
        weights = torch.tensor(weights, dtype=torch.float32).to(self.device)

        batch_indices = torch.arange(self.batch_size, device=self.device)

        current_distributions = self.policy_net(states)
        chosen_action_distributions = current_distributions[batch_indices, actions]

        with torch.no_grad():
            next_policy_distributions = self.policy_net(next_states)
            next_q_values = self._expected_q_values(next_policy_distributions)
            next_actions = next_q_values.argmax(dim=1)

            next_target_distributions = self.target_net(next_states)
            next_chosen_distributions = next_target_distributions[
                batch_indices,
                next_actions,
            ]

            target_support = rewards.unsqueeze(1) + (
                (self.gamma ** self.n_step)
                * self.support.unsqueeze(0)
                * (1 - dones.unsqueeze(1))
            )
            target_support = target_support.clamp(self.v_min, self.v_max)

            b = (target_support - self.v_min) / self.delta_z
            lower = b.floor().long()
            upper = b.ceil().long()

            projected_distribution = torch.zeros_like(next_chosen_distributions)

            offset = (
                torch.linspace(
                    0,
                    (self.batch_size - 1) * self.num_atoms,
                    self.batch_size,
                    device=self.device,
                )
                .long()
                .unsqueeze(1)
                .expand(self.batch_size, self.num_atoms)
            )

            projected_distribution.view(-1).index_add_(
                0,
                (lower + offset).view(-1),
                (next_chosen_distributions * (upper.float() - b)).view(-1),
            )

            projected_distribution.view(-1).index_add_(
                0,
                (upper + offset).view(-1),
                (next_chosen_distributions * (b - lower.float())).view(-1),
            )

        per_sample_losses = -torch.sum(
            projected_distribution * torch.log(chosen_action_distributions),
            dim=1,
        )

        loss = (weights * per_sample_losses).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if hasattr(self.policy_net, "reset_noise"):
            self.policy_net.reset_noise()
        if hasattr(self.target_net, "reset_noise"):
            self.target_net.reset_noise()

        self.replay_buffer.update_priorities(
            indices,
            per_sample_losses.detach().cpu().numpy(),
        )


def load_dueling_dqn_agent(pth_file, state_dim, action_dim):
    agent = DuelingDQNAgent(state_dim, action_dim, epsilon=0)
    agent.policy_net.load_state_dict(torch.load(pth_file))
    return agent