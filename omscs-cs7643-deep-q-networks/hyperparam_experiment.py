import os
import random
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import torch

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
    learning_rate=LEARNING_RATE,
    gamma=GAMMA,
    tau=TAU,
    run_name="run"
):
    set_seed(SEED)

    env = gym.make("LunarLander-v3")
    env.action_space.seed(SEED)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        learning_rate=learning_rate,
        gamma=gamma,
        tau=tau,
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
    print(f"Learning Rate: {learning_rate}")
    print(f"Gamma: {gamma}")
    print(f"Tau: {tau}")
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

    learning_rates = [
        1e-5,
        1e-4,
        1e-3,
        1e-2,
        1e-1
    ]

    gammas = [
        0.8,
        0.9,
        0.99,
        0.999
    ]

    taus = [
        0.0005,
        0.005,
        0.05,
        0.5,
    ]

    lr_results = {}
    for lr in learning_rates:
        label = f"lr={lr}"
        lr_results[label] = run_training(
            learning_rate=lr,
            gamma=GAMMA,
            tau=TAU,
            run_name=label
        )

    gamma_results = {}
    for gamma in gammas:
        label = f"gamma={gamma}"
        gamma_results[label] = run_training(
            learning_rate=LEARNING_RATE,
            gamma=gamma,
            tau=TAU,
            run_name=label
        )

    tau_results = {}
    for tau in taus:
        label = f"tau={tau}"
        tau_results[label] = run_training(
            learning_rate=LEARNING_RATE,
            gamma=GAMMA,
            tau=tau,
            run_name=label
        )

    plot_results(
        lr_results,
        "Learning Rate Experiment (100 Episode Moving Avg.)",
        "learning_rate_experiment.png"
    )

    plot_results(
        gamma_results,
        "Gamma Experiment (100 Episode Moving Avg.)",
        "gamma_experiment.png"
    )

    plot_results(
        tau_results,
        "Tau Experiment (100 Episode Moving Avg.)",
        "tau_experiment.png"
    )

    print(f"\nSaved all outputs to {OUTPUT_DIR}/")
    print(f"Saved plot: {OUTPUT_DIR}/learning_rate_experiment.png")
    print(f"Saved plot: {OUTPUT_DIR}/gamma_experiment.png")
    print(f"Saved plot: {OUTPUT_DIR}/tau_experiment.png")


if __name__ == "__main__":
    main()