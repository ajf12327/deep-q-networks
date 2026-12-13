import os
import random
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from agent import DQNAgent


OUTPUT_DIR = "hyperparam_outputs"

EPISODES = 1000
LEARNING_RATE = 1e-3
GAMMA = 0.99
TAU = 0.005
EPSILON = 1.0
EPSILON_DECAY = 0.995
EPSILON_MIN = 0.01

BUFFER_CAPACITY = 100_000
BATCH_SIZE = 64

REPLAY_TYPE = "standard"
PER_ALPHA = 0.6
PER_BETA = 0.4
PER_BETA_INCREMENT = 1e-3

SEED = 67
EARLY_STOP_AVG_REWARD = 200

BASE_HIDDEN_DIM = 128
BASE_HIDDEN_LAYERS = 2


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128, hidden_layers=2):
        super(QNetwork, self).__init__()

        layers = []

        if hidden_layers == 0:
            layers.append(nn.Linear(state_dim, action_dim))
        else:
            layers.append(nn.Linear(state_dim, hidden_dim))
            layers.append(nn.ReLU())

            for _ in range(hidden_layers - 1):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(nn.ReLU())

            layers.append(nn.Linear(hidden_dim, action_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class NetworkSizeDQNAgent(DQNAgent):
    def __init__(
        self,
        state_dim,
        action_dim,
        hidden_dim=128,
        hidden_layers=2,
        **kwargs
    ):
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            **kwargs
        )

        self.policy_net = QNetwork(state_dim, action_dim,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers
        ).to(self.device)

        self.target_net = QNetwork(state_dim, action_dim,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers
        ).to(self.device)

        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.optimizer = optim.AdamW(
            self.policy_net.parameters(),
            lr=self.learning_rate,
            amsgrad=True
        )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def moving_average(values, window):
    smoothed = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        smoothed.append(np.mean(values[start:i + 1]))
    return smoothed


def run_training(
    hidden_dim=BASE_HIDDEN_DIM,
    hidden_layers=BASE_HIDDEN_LAYERS,
    run_name="run"
):
    set_seed(SEED)

    env = gym.make("LunarLander-v3")
    env.action_space.seed(SEED)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = NetworkSizeDQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        hidden_layers=hidden_layers,
        learning_rate=LEARNING_RATE,
        gamma=GAMMA,
        tau=TAU,
        epsilon=EPSILON,
        epsilon_decay=EPSILON_DECAY,
        epsilon_min=EPSILON_MIN,
        buffer_capacity=BUFFER_CAPACITY,
        batch_size=BATCH_SIZE,
        replay_type=REPLAY_TYPE,
        per_alpha=PER_ALPHA,
        per_beta=PER_BETA,
        per_beta_increment=PER_BETA_INCREMENT
    )

    reward_history = []

    print(f"\nStarting run: {run_name}")
    print(f"Hidden Dim: {hidden_dim}")
    print(f"Hidden Layers: {hidden_layers}")
    print(f"Device: {agent.device}")

    for episode in range(EPISODES):
        state, info = env.reset(seed=SEED + episode)
        total_reward = 0

        while True:
            action = agent.select_action(state)

            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.store(state, action, reward, next_state, done)
            agent.optimize()
            agent.update_target()

            state = next_state
            total_reward += reward

            if done:
                break

        reward_history.append(total_reward)
        avg_reward = np.mean(reward_history[-100:])

        print(
            f"[{run_name}] Episode {episode}, "
            f"Reward: {total_reward:.1f}, "
            f"Avg(100): {avg_reward:.1f}, "
            f"Epsilon: {agent.epsilon:.3f}"
        )

        agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)

        if avg_reward >= EARLY_STOP_AVG_REWARD:
            print(f"Solved at episode {episode} with Avg(100) = {avg_reward:.1f}")
            break

    env.close()

    return np.array(reward_history)


def plot_results(results, title, output_filename):
    plt.figure()

    for label, rewards in results.items():
        smooth_rewards = moving_average(rewards, 100)
        plt.plot(smooth_rewards, label=label)

    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title(title)
    plt.legend()
    plt.savefig(f"{OUTPUT_DIR}/{output_filename}")
    plt.close()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    hidden_layer_values = [
        0,
        1,
        2,
        3,
    ]

    hidden_width_values = [
        4,
        16,
        64,
        256,
        2048,
    ]

    depth_results = {}
    for hidden_layers in hidden_layer_values:
        label = f"hidden_layers={hidden_layers}"
        depth_results[label] = run_training(
            hidden_dim=BASE_HIDDEN_DIM,
            hidden_layers=hidden_layers,
            run_name=label
        )

    width_results = {}
    for hidden_dim in hidden_width_values:
        label = f"hidden_dim={hidden_dim}"
        width_results[label] = run_training(
            hidden_dim=hidden_dim,
            hidden_layers=BASE_HIDDEN_LAYERS,
            run_name=label
        )

    plot_results(
        depth_results,
        "Network Depth Experiment (100 Episode Moving Avg.)",
        "network_depth_experiment.png"
    )

    plot_results(
        width_results,
        "Network Width Experiment (100 Episode Moving Avg.)",
        "network_width_experiment.png"
    )

    print(f"\nSaved all outputs to {OUTPUT_DIR}/")
    print(f"Saved plot: {OUTPUT_DIR}/network_depth_experiment.png")
    print(f"Saved plot: {OUTPUT_DIR}/network_width_experiment.png")


if __name__ == "__main__":
    main()