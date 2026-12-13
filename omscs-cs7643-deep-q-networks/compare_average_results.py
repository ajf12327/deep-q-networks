import numpy as np
import matplotlib.pyplot as plt


def moving_average(x, window=100):
    return np.array([
        np.mean(x[max(0, i - window + 1): i + 1])
        for i in range(len(x))
    ])


def load_runs(paths):
    runs = [np.load(path) for path in paths]
    max_len = max(len(run) for run in runs)

    padded = np.full((len(runs), max_len), np.nan)

    for i, run in enumerate(runs):
        padded[i, :len(run)] = run

    return padded


def plot_mean_with_std(paths, label):
    runs = load_runs(paths)

    smoothed_runs = np.array([moving_average(run) for run in runs])

    mean = np.nanmean(smoothed_runs, axis=0)
    std = np.nanstd(smoothed_runs, axis=0)

    episodes = np.arange(len(mean))

    plt.plot(episodes, mean, linewidth=2, label=label)
    plt.fill_between(episodes, mean - std, mean + std, alpha=0.15)


experiments = {
    #"Vanilla DQN": [
    #    "outputs/Vanilla_no_wind_rewards_1.npy",
    #    "outputs/Vanilla_no_wind_rewards_2.npy",
    #    "outputs/Vanilla_no_wind_rewards_3.npy",
    #],
#
    #"Double DQN": [
    #    "outputs/Double_DQN_no_wind_rewards_1.npy",
    #    "outputs/Double_DQN_no_wind_rewards_2.npy",
    #    "outputs/Double_DQN_no_wind_rewards_3.npy",
    #],
    #"Dueling DQN + Double": [
    #    "outputs/Dueling_no_wind_rewards_1.npy",
    #    "outputs/Dueling_no_wind_rewards_2.npy",
    #    "outputs/Dueling_no_wind_rewards_3.npy",
    #],
    #"Rainbow DQN": [
    #    "outputs/Rainbow_no_wind_rewards_1.npy",
    #    "outputs/Rainbow_no_wind_rewards_2.npy",
    #    "outputs/Rainbow_no_wind_rewards_3.npy",
    #],

    "Vanilla DQN + Wind": [
        "outputs/Vanilla_Wind_rewards_1.npy",
        "outputs/Vanilla_Wind_rewards_2.npy",
        "outputs/Vanilla_Wind_rewards_3.npy",
    ],

    "Double DQN + Wind": [
        "outputs/Double_Wind_rewards_1.npy",
        "outputs/Double_Wind_rewards_2.npy",
        "outputs/Double_Wind_rewards_3.npy",
    ],
    "Dueling DQN + Double + Wind": [
        "outputs/Dueling_Wind_rewards_1.npy",
        "outputs/Dueling_Wind_rewards_2.npy",
        "outputs/Dueling_Wind_rewards_3.npy",
    ],
    "Rainbow DQN + Wind": [
        "outputs/Rainbow_Wind_rewards_1.npy",
        "outputs/Rainbow_Wind_rewards_2.npy",
        "outputs/Rainbow_Wind_rewards_3.npy",
    ],
}


plt.figure(figsize=(13, 7))

for label, paths in experiments.items():
    plot_mean_with_std(paths, label)

plt.axhline(y=200, linestyle="--", linewidth=1.5, label="Solved threshold (200)")
plt.xlabel("Episode")
plt.ylabel("Avg(100) Total Reward")
plt.title("DQN Variant Comparison (with Wind) ")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/average_dqn_variant_comparison_wind.png", dpi=150)
plt.show()