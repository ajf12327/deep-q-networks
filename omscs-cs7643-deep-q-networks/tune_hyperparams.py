import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import torch
import itertools
from agent import DQNAgent

hyperparams = {
    "learning_rate": [1e-3, 5e-3],
    "epsilon_decay": [0.995, 0.997],
    "batch_size": [64, 128],
    "gamma": [0.99, 0.995, 0.999],
} 

# hyperparams that wont change
EPISODES = 1000
EPSILON = 1.0
EPSILON_MIN = 0.01
BUFFER_CAPACITY = 100000


combos = list(itertools.product(
    hyperparams["learning_rate"],
    hyperparams["epsilon_decay"],
    hyperparams["batch_size"],
    hyperparams["gamma"]
))
print(f"Total combinations: {len(combos)}")

results = {}

for i, combo in enumerate(combos):
    params = dict(zip(hyperparams.keys(), combo))
    print(f"\n--- Run {i+1}/{len(combos)} ---")
    print(params)

    env = gym.make("LunarLander-v3")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n   

    # create agent
    agent = DQNAgent(
        state_dim, action_dim,
        learning_rate=params["learning_rate"],
        gamma=params["gamma"],
        epsilon_decay=params["epsilon_decay"],
        batch_size=params["batch_size"]
    )

    reward_history = []
    solved_at = None

    # training loop
    for episode in range(EPISODES):
        state, info = env.reset()
        total_reward = 0

        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            agent.store(state, action, reward, next_state, done)
            agent.optimize()
            agent.update_target()  # soft update every step
            
            state = next_state
            total_reward += reward
            
            if done:
                break
            
        # track and print
        reward_history.append(total_reward)
        # standard way to measure averaging only the 100 episodes in range
        # might want to change this
        avg_reward = np.mean(reward_history[-100:])
        print(f"Episode {episode}, Reward: {total_reward:.1f}, Avg(100): {avg_reward:.1f}, Epsilon: {agent.epsilon:.3f}")

        agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)


        # save model when solved
        if avg_reward >= 200 and solved_at is None:
            solved_at = episode
            print(f"Solved at episode {episode}!")
            torch.save(agent.policy_net.state_dict(), f"results/model_run_{i+1}.pth")

    env.close()
    results[f"run_{i+1}"] = {"params": params, "rewards": reward_history, "solved_at": solved_at}
print("\n=== RESULTS SUMMARY ===")
for key, result in results.items():
    solved = result["solved_at"] if result["solved_at"] else "Not solved"
    final_avg = np.mean(result["rewards"][-100:])
    print(f"{key} | Solved: {solved} | Final Avg: {final_avg:.1f} | Params: {result['params']}")