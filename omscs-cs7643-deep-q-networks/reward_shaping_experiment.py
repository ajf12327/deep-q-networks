from train import train, pretty_plot
from argparse import Namespace

import yaml
from config import Config



def run_constant_penalty_experiment():
    with open('configs/get_on_the_ground_config.yaml', 'r') as file:
        config_dict = yaml.safe_load(file)
        base_get_on_the_ground = Config(config_dict=config_dict)


    default_args = Namespace(
        config_file=None,
        output_dir="outputs",
        silent=False,
        save_intermediates=True,
        run_name=None
    )
    
    experiments = [
        (0, "penalty eq 0"),
        (0.01, "penalty eq 0.01"),
        (0.1, "penalty eq 0.1"),
        (0.25, "penalty eq 0.25"),
        (0.5, "penalty eq 0.5"),
        (1, "penalty eq 1")
    ]

    runs = []

    for experiment in experiments:
        penalty, name = experiment
        config = base_get_on_the_ground
        args = default_args
        
        setattr(args, "output_file_prefix", name.replace(" ", "_"))

        config.reward_structure.constant_time_penalty = penalty
        args.run_name = name

        reward_history = train(config, args)
        runs.append( (name , reward_history) )
    

    pretty_plot(runs, "Constant Penalty Reward Shaping", args.output_dir)


if __name__ == '__main__':
    run_constant_penalty_experiment()