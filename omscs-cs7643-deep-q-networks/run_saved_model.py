import argparse, yaml, os
from config import Config
from util import Log
from agent import load_dqn_agent
from agent_factory import get_agent_name, load_agent_from_checkpoint
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from environment import get_environment


def init():
    parser = argparse.ArgumentParser(description="trainer")
    parser.add_argument('--model_file', type=str, required=True, help="Path to .pth file")
    parser.add_argument('--config_file', type=str, default='configs/base_config.yaml', help="path to YAML config")
    parser.add_argument('--output_dir', type=str, default='inference_outputs', help="path to output directory (optional); defaults to inference_outputs/")
    parser.add_argument('--visualize', action='store_true', help='Render episodes to the screen')
    parser.add_argument('--episodes', type=int, default = 10, help="Total episodes to run this saved agent on")
    args = parser.parse_args()
    assert args.model_file[-4: ] == '.pth'
    with open(args.config_file, 'r') as file:
        config_dict = yaml.safe_load(file)
        config = Config(config_dict=config_dict)
    
    os.makedirs(args.output_dir, exist_ok=True)

    return config, args


config, args = init()

logger = Log(f"{args.output_dir}/log.txt")


env, reward_structure = get_environment(config, args.visualize)
state_dim = env.observation_space.shape[0]  # 8
action_dim = env.action_space.n             # 4

# Load agent based on algorithm type from config
agent_name = get_agent_name(config)
agent = load_agent_from_checkpoint(config, args.model_file, state_dim, action_dim)

print(f"Loading agent: {agent_name}")


print(f"Device: {agent.device}")
print(f"config_file: {args.config_file}")
print(f"output_directory: {args.output_dir}")
print(f"model_file: {args.model_file}")
print(f"Total episodes: {args.episodes}")
print(f"Reward structure: {reward_structure}")
print("Demonstrating saved model ...")

# track rewards
reward_history = []

for episode in range(args.episodes):
    state, info = env.reset()
    total_reward = 0
    while True:
        action = agent.select_action(state)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        state = next_state
        total_reward += reward
        
        if done:
            break

    reward_history.append(total_reward)
    avg_reward = np.mean(reward_history[-100:])
    logger.log(f"Episode {episode}, Reward: {total_reward:.1f}, Avg(100): {avg_reward:.1f}")



plt.plot(reward_history)
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("DQN - LunarLander-v3")
plt.savefig(f"{args.output_dir}/rewards.png")
plt.show()

env.close()