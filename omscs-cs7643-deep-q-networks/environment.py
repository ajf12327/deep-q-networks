import gymnasium as gym

action_definitions = {
    0: 'Do Nothing',
    1: 'Fire Left Engine (move right)',
    2: 'Fire Main Engine (thrust up)',
    3: 'Fire Right Engine (move right)',
}

##Source: https://gymnasium.farama.org/environments/box2d/lunar_lander/#rewards
MAIN_ENGINE_PENALTY = .3
SIDE_ENGINE_PENALTY = .03
default_fuel_penalties = {
    0: 0, ##No fuel penalty for doing nothing
    1: SIDE_ENGINE_PENALTY,
    2: MAIN_ENGINE_PENALTY,
    3: SIDE_ENGINE_PENALTY,
}


class SimpleBeEfficient(gym.Wrapper):
    def step(self, action):
        assert hasattr(self.reward_structure, 'fuel_multiplier'), "The SimpleBeEfficient reward_structure must have the field 'fuel_multiplier' defined in the config.yaml"
        fuel_multiplier = self.reward_structure.fuel_multiplier
        default_fuel_cost = default_fuel_penalties[action]
        next_state, original_reward, terminated, truncated, info = self.env.step(action)

        ##Add back the default fuel penalty and then apply the new fuel penalty multiple 
        new_reward = (original_reward + default_fuel_cost) - (default_fuel_cost * fuel_multiplier)
        return next_state, new_reward, terminated, truncated, info

#At each step we apply a constant penalty to the default reward.
#The agents that land in fewer timesteps will do better.
class GetOnTheGround(gym.Wrapper):
    
    def step(self, action):
        assert hasattr(self.reward_structure, 'constant_time_penalty'), "The GetOnTheGround reward_structure must have the field 'constant_time_penalty' defined in the config.yaml"
        constant_time_penalty = self.reward_structure.constant_time_penalty
        next_state, reward, terminated, truncated, info = self.env.step(action)

        return next_state, reward - constant_time_penalty, terminated, truncated, info


reward_structure_mapper = {
    'SimpleBeEfficient': SimpleBeEfficient,
    'GetOnTheGround': GetOnTheGround
}

#def get_base_environment(visualize):
#    return gym.make("LunarLander-v3") if not visualize else gym.make("LunarLander-v3", render_mode='human')

def get_base_environment(visualize, enable_wind=False):
    kwargs = {"enable_wind": enable_wind}

    if visualize:
        kwargs["render_mode"] = "human"

    return gym.make("LunarLander-v3", **kwargs)


def get_environment(config, visualize=False):
    enable_wind = getattr(config, "enable_wind", False)

    if not (hasattr(config, 'reward_structure') and hasattr(config.reward_structure, 'name')) or config.reward_structure.name.lower() == 'default':
        return get_base_environment(visualize, enable_wind), 'default'
    if config.reward_structure.name not in reward_structure_mapper:
        raise ValueError(f'{config.reward_structure.name} is not defined in the reward_structure_mapper object in the environment.py file')
    env = get_base_environment(visualize, enable_wind)
    env = reward_structure_mapper[config.reward_structure.name](env)
    env.reward_structure = config.reward_structure
    return env, config.reward_structure.name
