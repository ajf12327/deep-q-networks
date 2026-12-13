import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import torch
from agent import DQNAgent
from agent_factory import build_agent, get_agent_name
from config import Config
import argparse, yaml, os
from util import Log
from environment import get_environment

##resource: train.py from assignment4 code
def init():
    parser = argparse.ArgumentParser(description="trainer")
    parser.add_argument('--config_file', type=str, default='configs/base_config.yaml', help="path to YAML config")
    parser.add_argument('--output_dir', type=str, default='outputs', help="path to output directory (optional); defaults to outputs")
    parser.add_argument('--silent', action='store_true', default=False, help="Run without printing logs to screen")
    parser.add_argument('--save-intermediates', action='store_true', help="Save intermediate models after X steps (defined in config file)", default = False)
    parser.add_argument('--run_name', type=str, help="The name of this run", default = 'Lunar Lander DQN')

    args = parser.parse_args()
    with open(args.config_file, 'r') as file:
        config_dict = yaml.safe_load(file)
        config = Config(config_dict=config_dict)
    
    os.makedirs(args.output_dir, exist_ok=True)
    setattr(args, 'output_file_prefix', args.run_name.replace(" ", "_") )
    return config, args

def train(config, args):
    ##SETUP##
    logger =  Log(f"{args.output_dir}/log.txt", SILENT=args.silent)


    # hyperparameters
    EPISODES = config.EPISODES
    

    # create environment
    env, reward_structure_name = get_environment(config)
    state_dim = env.observation_space.shape[0]  # 8
    action_dim = env.action_space.n             # 4

    agent_name = get_agent_name(config)
    agent = build_agent(config, state_dim, action_dim)
    print(f"Using agent: {agent_name}")
    print(f"Policy Network Architecture:\n{agent.policy_net}")

    # track rewards
    reward_history = []

    print(f"Device: {agent.device}")
    print(f"config_file: {args.config_file}")
    print(f"output_directory: {args.output_dir}")
    print(f"Save intermediates: {args.save_intermediates}")
    print(f"Silent: {args.silent}")
    print(f"Reward Environment: {reward_structure_name}")
    print(f"\tReward environment params: {config.reward_structure}")
    print("Beginning training run...")
    ##END OF SETUP

    # training loop
    for episode in range(EPISODES):
        state, info = env.reset()
        total_reward = 0

        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            if args.save_intermediates and episode % config.execution.policy_net_checkpoint_intervals == 0:
                torch.save(agent.policy_net.state_dict(), f"{args.output_dir}/{args.output_file_prefix}.episode_{episode}.pth")

            agent.store(state, action, reward, next_state, done)
            agent.optimize()
            agent.update_target()
            
            state = next_state
            total_reward += reward
            
            if done:
                break


        # track and print
        reward_history.append(total_reward)
        # standard way to measure averaging only the 100 episodes in range
        # might want to change this
        avg_reward = np.mean(reward_history[-100:])

        logger.log(f"Episode {episode}, Reward: {total_reward:.1f}, Avg(100): {avg_reward:.1f}, Epsilon: {agent.epsilon:.3f}")

        agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)


        # save model when solved
        if avg_reward >= 200:
            logger.log(f"Solved at episode {episode}!")
            torch.save(agent.policy_net.state_dict(), f"{args.output_dir}/{args.output_file_prefix}.pth")
            break

    # save final model
    torch.save(agent.policy_net.state_dict(), f"{args.output_dir}/{args.output_file_prefix}_final.pth")
    # save rewards for later comparison plots
    np.save(
        f"{args.output_dir}/{args.output_file_prefix}_rewards.npy",
        np.array(reward_history)
    )

    env.close()
    return reward_history


def old_plot(reward_history, run_name, output_dir):
    plt.plot(reward_history)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title(run_name)
    plt.savefig(f"{output_dir}/rewards.png")
    plt.show()

def pretty_plot(reward_histories, plot_name, output_dir):
    fig, ax = plt.subplots(figsize=(12, 6))
    
    number_of_runs = n = len(reward_histories)
    colors = plt.cm.tab20(np.linspace(0, 1, number_of_runs))

    for i, run in enumerate(reward_histories):
        run_name, reward_history = run
        color = colors[i]
        # rolling average
        avg_rewards = [np.mean(reward_history[max(0, i-100):i+1]) for i in range(len(reward_history))]
        ax.plot(reward_history, alpha=0.2, color=color)
        ax.plot(avg_rewards, color=color, linewidth=2, label=f"Avg(100) ({run_name})")
    
    
    ax.axhline(y=200, color='green', linestyle='--', linewidth=1.5, label="Solved (200)")
    ax.set_xlabel("Episode", fontsize=13)
    ax.set_ylabel("Total Reward", fontsize=13)
    ax.set_title(plot_name, fontsize=15, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig(f"{output_dir}/rewards.png", dpi=150)
    plt.show()


if __name__ == '__main__':
    config, args = init()
    reward_history = train(config, args)
    pretty_plot([(args.run_name, reward_history)], "DQN Lunar Lander", args.output_dir)