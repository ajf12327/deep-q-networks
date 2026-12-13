import torch
import torch.nn as nn
import math
import torch.nn.functional as F


class NoisyLinear(nn.Module):
    def __init__(self, in_features, out_features, std_init=0.5):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init

        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer("weight_epsilon", torch.empty(out_features, in_features))

        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer("bias_epsilon", torch.empty(out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        mu_range = 1 / math.sqrt(self.in_features)

        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))

        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))

    def _scale_noise(self, size):
        x = torch.randn(size, device=self.weight_mu.device)
        return x.sign() * x.abs().sqrt()

    def reset_noise(self):
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)

        self.weight_epsilon.copy_(epsilon_out.outer(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)

    def forward(self, x):
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu

        return F.linear(x, weight, bias)

class NoisyQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128, noisy_std_init=0.5):
        super().__init__()
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.output_layer = NoisyLinear(
            hidden_dim,
            action_dim,
            std_init=noisy_std_init,
        )
    def forward(self, x):
        return self.output_layer(self.feature_layer(x))
    def reset_noise(self):
        self.output_layer.reset_noise()

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(QNetwork, self).__init__()
        # input is 8 values -> Linear -> ReLU -> Linear -> ReLU -> Linear -> output is 4 values
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        return self.network(x)
    

class DuelingQNetwork(nn.Module):
    """
    Dueling Q-Network architecture, which separates the estimation of 
    state value and advantage for each action.

    i.e. Q(s,a) = V(s) + A(s,a) - mean(A(s, a')) for all a'
    """
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(DuelingQNetwork, self).__init__()

        # shared feature extractor needed
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # Value stream/path Estimates V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim //2),
            nn.ReLU(),
            nn.Linear(hidden_dim //2, 1)
        )
        
        # Advantage stream Estimates A(s, a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim //2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        features = self.feature_layer(x)

        value = self.value_stream(features)
        advantage = self.advantage_stream(features)

        # Aggregation Q = V + (A - mean(A))
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_values
    


class NoisyDuelingQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128, noisy_std_init=0.5):
        super().__init__()

        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.value_hidden = NoisyLinear(
            hidden_dim,
            hidden_dim // 2,
            std_init=noisy_std_init,
        )
        self.value_output = NoisyLinear(
            hidden_dim // 2,
            1,
            std_init=noisy_std_init,
        )

        self.advantage_hidden = NoisyLinear(
            hidden_dim,
            hidden_dim // 2,
            std_init=noisy_std_init,
        )
        self.advantage_output = NoisyLinear(
            hidden_dim // 2,
            action_dim,
            std_init=noisy_std_init,
        )

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)

        features = self.feature_layer(x)

        value = F.relu(self.value_hidden(features))
        value = self.value_output(value)

        advantage = F.relu(self.advantage_hidden(features))
        advantage = self.advantage_output(advantage)

        return value + (advantage - advantage.mean(dim=1, keepdim=True))

    def reset_noise(self):
        self.value_hidden.reset_noise()
        self.value_output.reset_noise()
        self.advantage_hidden.reset_noise()
        self.advantage_output.reset_noise()



class C51DuelingQNetwork(nn.Module):
    """
    Dueling distributional Q-network for C51 / Rainbow.

    Outputs probability distributions over value atoms:
        shape = [batch_size, action_dim, num_atoms]
    """

    def __init__(
        self,
        state_dim,
        action_dim,
        hidden_dim=128,
        num_atoms=51,
        noisy_nets=True,
        noisy_std_init=0.5,
    ):
        super().__init__()

        self.action_dim = action_dim
        self.num_atoms = num_atoms
        linear_layer = NoisyLinear if noisy_nets else nn.Linear

        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        if noisy_nets:
            self.value_hidden = linear_layer(hidden_dim, hidden_dim // 2, std_init=noisy_std_init)
            self.value_output = linear_layer(hidden_dim // 2, num_atoms, std_init=noisy_std_init)

            self.advantage_hidden = linear_layer(hidden_dim, hidden_dim // 2, std_init=noisy_std_init)
            self.advantage_output = linear_layer(
                hidden_dim // 2,
                action_dim * num_atoms,
                std_init=noisy_std_init,
            )
        else:
            self.value_hidden = linear_layer(hidden_dim, hidden_dim // 2)
            self.value_output = linear_layer(hidden_dim // 2, num_atoms)

            self.advantage_hidden = linear_layer(hidden_dim, hidden_dim // 2)
            self.advantage_output = linear_layer(hidden_dim // 2, action_dim * num_atoms)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)

        batch_size = x.size(0)
        features = self.feature_layer(x)

        value = F.relu(self.value_hidden(features))
        value = self.value_output(value)
        value = value.view(batch_size, 1, self.num_atoms)

        advantage = F.relu(self.advantage_hidden(features))
        advantage = self.advantage_output(advantage)
        advantage = advantage.view(batch_size, self.action_dim, self.num_atoms)

        logits = value + (advantage - advantage.mean(dim=1, keepdim=True))
        probabilities = F.softmax(logits, dim=2)

        return probabilities.clamp(min=1e-6)

    def reset_noise(self):
        noisy_layers = [
            self.value_hidden,
            self.value_output,
            self.advantage_hidden,
            self.advantage_output,
        ]

        for layer in noisy_layers:
            if hasattr(layer, "reset_noise"):
                layer.reset_noise()