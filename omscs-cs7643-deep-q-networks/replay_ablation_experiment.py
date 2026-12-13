import os
import random
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import torch

from agent import DQNAgent


OUTPUT_DIR = "replay_ablation_outputs"

EPISODES = 1000
LEARNING_RATE = 1e-3
GAMMA = 0.99
TAU = 0.005
EPSILON = 1.0
EPSILON_DECAY = 0.995
EPSILON_MIN = 0.01

BUFFER_CAPACITY = 100_000
BATCH_SIZE = 64

PER_ALPHA = 0.6
PER_BETA = 0.4
PER_BETA_INCREMENT = 1e-3

SEED = 67
EARLY_STOP_AVG_REWARD = 200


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


def run_training(replay_type):
    set_seed(SEED)

    env = gym.make("LunarLander-v3")
    env.action_space.seed(SEED)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        learning_rate=LEARNING_RATE,
        gamma=GAMMA,
        tau=TAU,
        epsilon=EPSILON,
        epsilon_decay=EPSILON_DECAY,
        epsilon_min=EPSILON_MIN,
        buffer_capacity=BUFFER_CAPACITY,
        batch_size=BATCH_SIZE,
        replay_type=replay_type,
        per_alpha=PER_ALPHA,
        per_beta=PER_BETA,
        per_beta_increment=PER_BETA_INCREMENT
    )

    reward_history = []

    print(f"\nStarting run: {replay_type}")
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
            f"[{replay_type}] Episode {episode}, "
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


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    experiments = [
        ("no_replay", "No Replay"),
        ("standard", "Standard Replay"),
        ("prioritized", "Prioritized Replay"),
    ]

    results = {}

    for replay_type, label in experiments:
        results[replay_type] = run_training(replay_type)

    plt.figure()

    for replay_type, label in experiments:
        rewards = results[replay_type]
        smooth_rewards = moving_average(rewards, 100)
        plt.plot(smooth_rewards, label=label)

    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Replay Buffer Ablation (100 Episode Moving Avg.)")
    plt.legend()
    plt.savefig(f"{OUTPUT_DIR}/replay_ablation.png")
    plt.show()

    plt.close()

    for replay_type, label in experiments:
        rewards = results[replay_type]
        final_avg_100 = np.mean(rewards[-100:])
        print(f"{label}: final Avg(100) = {final_avg_100:.2f}")

    print(f"\nSaved plot to {OUTPUT_DIR}/replay_ablation.png")


if __name__ == "__main__":
    main()
