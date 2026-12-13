# omscs-cs7643-deep-q-networks

### Run a saved model

Run the following command to load a saved policy network model and render the agent in the environment:

```bash
python run_saved_model.py \
  --model_file outputs/lunar_lander_dqn.episode_50.pth \
  --visualize
```

Notes: 
1. Running this command will also keep track of the rewards across the inference run and save that information to either the specified or default output directory. 
2. You can also run it without the visualize command, if you'd like to only track the average rewards for this particular model.