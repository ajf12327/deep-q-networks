import numpy as np
import matplotlib.pyplot as plt


def moving_average(x, window=100):
    return np.array([
        np.mean(x[max(0, i - window + 1): i + 1])
        for i in range(len(x))
    ])


files = [
    "outputs/Rainbow_Wind_rewards_1.npy",
    "outputs/Rainbow_Wind_rewards_2.npy",
    "outputs/Rainbow_Wind_rewards_3.npy",
]

plt.figure(figsize=(12, 6))

for i, path in enumerate(files, start=1):
    rewards = np.load(path)
    avg_rewards = moving_average(rewards)

    episodes = np.arange(len(avg_rewards))

    plt.plot(episodes, avg_rewards, linewidth=2, label=f"Rainbow Wind Run {i}")

plt.axhline(y=200, linestyle="--", linewidth=1.5, label="Solved threshold (200)")
plt.xlabel("Episode")
plt.ylabel("Avg(100) Total Reward")
plt.title("Rainbow DQN with Wind Across Runs")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/rainbow_wind_runs.png", dpi=150)
plt.show()