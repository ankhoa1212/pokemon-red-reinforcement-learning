# Goals
- Create a reinforcement learning agent that can play Pokemon Red without any external knowledge
- Utilize a reward purely based on exploration

Inspired by Peter Whidden's YouTube video: 
https://www.youtube.com/watch?v=DcYLT37ImBY&ab_channel=PeterWhidden

# Requirements
- Python3
- Pokemon Red ROM
- Linux (or WSL on Windows)

# Usage
It is recommended to use a Python virtual environment. Official documentation is [here](https://docs.python.org/3/library/venv.html).
After installing Python, the venv module can be used to create a virtual environment:
```
python -m venv venv
```
To activate the virtual environment on Linux:
```
source venv/bin/activate
```
To install requirements:
```
pip install -U -r requirements.txt
``` 
To run the program:
```
python main.py
```
Training saves a video of every 10th episode of one worker to `videos/<run_id>/`; stopping it early (e.g. Ctrl+C) still saves the episode being recorded.
To watch the latest trained model play and save a video of each episode to `videos/<run_id>/`:
```
python test.py --run_mode load_from_file --record_video --episodes 1 --episode_length 1000
```
To check area mapping against the game's own map ids (the harness reads them from RAM; the mapper never does):
```
python tools/evaluate_area_mapping.py --rom path/to/pokemon_red.gb --steps 6000 --out area_eval/
```
It prints false splits, merges, and per-step mapping cost, and saves the atlas and sample screenshots to the output directory.

# Roadmap
- [x] Create [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) environment for reinforcement learning
- [x] Implement [PyBoy](https://github.com/Baekalfen/PyBoy) for simulation
- [x] Track data of runs for evaluation
- [x] Add persistent, count-based exploration reward (shared across parallel training workers)
- [ ] Tune exploration-reward hash granularity (downsample resolution, quantization levels) based on observed training behavior (now per-run configurable and observable via TensorBoard distinct-state metrics; picking final values needs a real training run, not yet performed)
- [x] Register Gymnasium environment to be able to use ```gym.make()``` ([here](https://gymnasium.farama.org/introduction/create_custom_env/#registering-and-making-the-environment))
- [x] Add map stitching of current area (each worker pastes frames at measured camera shifts into undistorted per-area maps; every sync merges all workers into one per-run atlas, logged to TensorBoard and saved to `env_data/<run_id>/atlas/`; observational only, no reward/termination/observation impact)
- [x] Add identification of new areas (pixel-only and game-agnostic for 2D scrolling games: each step reports newly revealed territory as `new_territory_px` in `info`, and TensorBoard tracks `areas_total`, `areas_new`, and `territory_px_total`)
  - [x] Test template matching method (sprite-tolerant matching recognizes revisited areas after doors and fades: a hash index of map squares proposes placements and a pixel check confirms them, so lookups stay fast however many areas are known; scored against the ROM's own map ids with `tools/evaluate_area_mapping.py`)
- [ ] Adjust reward based on exploring map with map stitching and new area identification
  - [x] Reward newly revealed map territory on top of the visit-count reward (`TERRITORY_REWARD_WEIGHT` in `main.py`, per full screen revealed)
  - [ ] Tune the weight in a real training run (compare `territory_reward_episode` with `fitness` in TensorBoard)
- [x] Save video of agent runs ([here](https://gymnasium.farama.org/introduction/record_agent/)) (Gymnasium `RecordVideo`; see Usage)
- [ ] Optimize training (consider cnn policy [here](https://stable-baselines.readthedocs.io/en/master/modules/policies.html#stable_baselines.common.policies.CnnPolicy) for gpu acceleration)
