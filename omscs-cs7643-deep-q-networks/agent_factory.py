import torch

from agent import DQNAgent, DuelingDQNAgent, RainbowAgent

def get_agent_name(config):
    return str(getattr(config, "ALGORITHM", "dqn")).lower()

def build_agent(config, state_dim, action_dim, inference=False):
    agent_name = get_agent_name(config)

    common_kwargs = dict(
        state_dim=state_dim,
        action_dim=action_dim,
        gamma=config.GAMMA,
        learning_rate=config.LEARNING_RATE,
        tau=config.TAU,
        epsilon=0.0 if inference else config.EPSILON,
        epsilon_decay=1.0 if inference else config.EPSILON_DECAY,
        epsilon_min=0.0 if inference else config.EPSILON_MIN,
        buffer_capacity=config.BUFFER_CAPACITY,
        batch_size=config.BATCH_SIZE,
        replay_type=config.REPLAY_TYPE,
        per_alpha=config.PER_ALPHA,
        per_beta=config.PER_BETA,
        per_beta_increment=config.PER_BETA_INCREMENT,
        n_step=config.N_STEP,
        noisy_nets=config.NOISY_NETS,
        noisy_std_init=config.NOISY_STD_INIT,
        use_double_dqn=config.USE_DOUBLE_DQN,
    )

    if agent_name =="dqn":
        return DQNAgent(**common_kwargs)
    
    if agent_name =="dueling":
        return DuelingDQNAgent(**common_kwargs)
    
    if agent_name == "rainbow":
        rainbow_kwargs = common_kwargs.copy()
        rainbow_kwargs.pop("use_double_dqn", None)
        return RainbowAgent(
            **rainbow_kwargs,
            num_atoms=config.NUM_ATOMS,
            v_min=config.V_MIN,
            v_max=config.V_MAX,
        )
    
    raise ValueError(
        f"Unknown Algorithm={agent_name}. Expected either dqn, dueling, or rainbow"
    )

def load_agent_from_checkpoint(config, checkpoint_path, state_dim, action_dim):
    agent = build_agent(config, state_dim, action_dim, inference=True)
    state_dict = torch.load(checkpoint_path, map_location=agent.device)
    agent.policy_net.load_state_dict(state_dict)
    agent.target_net.load_state_dict(agent.policy_net.state_dict())
    return agent