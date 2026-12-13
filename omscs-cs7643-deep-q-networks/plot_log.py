import re
import matplotlib.pyplot as plt

rewards = []
avgs = []

with open('outputs/log.txt', 'r') as f:
    for line in f:
        match = re.search(r'Episode (\d+), Reward: ([-\d.]+), Avg\(100\): ([-\d.]+)', line)
        if match:
            rewards.append(float(match.group(2)))
            avgs.append(float(match.group(3)))

plt.figure(figsize=(10, 6))
plt.plot(rewards, alpha=0.5, label='Episode Reward')
plt.plot(avgs, linewidth=2, label='Avg (100 episodes)')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('DQN Training - Lunar Lander')
plt.legend()
plt.grid(True)
plt.savefig('outputs/training_plot.png')
plt.show()