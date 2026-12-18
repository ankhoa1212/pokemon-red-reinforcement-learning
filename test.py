from main import VIDEO_DIR, create_env
from image_checker import DOWNSAMPLE_SIZE, QUANTIZATION_LEVELS
import os
import glob
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from tensorboard_callback import TensorBoardCallback
import argparse
from enum import Enum
from typing import Optional
import uuid
import datetime

IMAGE_DIR = 'images/'             # directory to images
CHECKPOINT_DIR = 'checkpoints/'   # directory to save checkpoints
LOG_DIR = 'logs/'                 # directory to save logs
MODEL_DIR = 'models/'             # directory to save models
ENV_DATA_DIR = 'env_data/'        # directory to save environment data

SCREENSHOT_FILENAME = 'screenshot.png'  # screenshot filename
MASTER_MAP_FILENAME = 'master_map.png'  # master map filename
MASTER_MAP_BACKUP_FILENAME = 'master_map.prev.png'  # one-shot master map backup filename

num_cpu = 1  # Number of CPU cores to use, set to 1 for testing

# How many rollouts to wait between master-map stitching syncs. Kept
# independent of PPO's n_steps -- cv2.Stitcher costs meaningfully more per
# call than the visit-count merge (see TensorBoardCallback).
STITCH_SYNC_INTERVAL = 10

class RunMode(Enum):
    MANUAL = 1
    LOAD_FROM_FILE = 2
    TRAIN_FROM_SCRATCH = 3

def latest_model_path():
    """
    Returns the most recently written model: the newest training
    checkpoint or the final model main.py saves, whichever is newer.
    """
    candidates = glob.glob(os.path.join(CHECKPOINT_DIR, 'trainer_*.zip'))
    candidates += glob.glob(os.path.join(MODEL_DIR, 'trainer_ppo_model.zip'))
    if not candidates:
        raise FileNotFoundError(
            f"No model found in {CHECKPOINT_DIR} or {MODEL_DIR}; train one first."
        )
    return max(candidates, key=os.path.getctime)

def test(episode_length: int, run_mode=RunMode.MANUAL, debug=False,
         record_video=False, episodes: Optional[int] = None):
    run_id = f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4()}"  # unique run identifier with timestamp
    env_settings = {
        "game_path": "pokemon_red.gb",
        "debug": True,
        "frame_rate": 24,
        "output_shape": (144, 160),
        "max_steps": episode_length,
        "image_directory": IMAGE_DIR,
        "view": "SDL2",
        "env_data_directory": ENV_DATA_DIR + run_id + "/",
        "start_state_path": "start_states/fast_off_set_start.state",
        "save_info": True,
        # Seed value for each worker's local visit-count table. This is the
        # hook a future checkpoint-resume feature would populate with a
        # restored table; today there is no such feature, so it is empty.
        "initial_visit_counts": {},
        # Exploration-hash granularity. Left at image_checker's defaults;
        # override here to compare configs across runs without editing code.
        "hash_downsample_size": DOWNSAMPLE_SIZE,
        "hash_quantization_levels": QUANTIZATION_LEVELS,
    }
    if run_mode == RunMode.MANUAL:
        from pyboy import PyBoy
        test = PyBoy(env_settings['game_path'], window=env_settings['view'], debug=debug, sound_emulated=False)
        # with open(os.path.join('start_states', 'fast_off_shift_start.state'), 'rb') as f:
        #     test.load_state(f)
        while test:
            test.tick()

    elif run_mode == RunMode.LOAD_FROM_FILE:
        print("Running by loading from file.")
        model_path = latest_model_path()
        video_folder = os.path.join(VIDEO_DIR, run_id) if record_video else None
        env = create_env(env_settings, render_mode="rgb_array" if record_video else None,
                         video_folder=video_folder, video_name_prefix="playback")
        print(f"Loading model from: {model_path}")
        model = PPO.load(model_path, env=env)
        if record_video:
            print(f"Recording one video per episode to {video_folder}")
        try:
            episode = 0
            while episodes is None or episode < episodes:
                obs, info = env.reset()
                terminated = truncated = False
                while not (terminated or truncated):
                    action, _states = model.predict(obs, deterministic=False)
                    obs, rewards, terminated, truncated, info = env.step(action)
                episode += 1
        finally:
            # Also saves the episode RecordVideo is still recording, so a
            # run stopped early (e.g. Ctrl+C) keeps its partial video.
            env.close()
    elif run_mode == RunMode.TRAIN_FROM_SCRATCH:
        env = create_env(env_settings)
        print("Training from scratch.")
        model = PPO("MultiInputPolicy", env, n_steps=episode_length, batch_size=2, n_epochs=1, tensorboard_log=LOG_DIR, verbose=1, device='cpu')  # initialize PPO model
        checkpoint_callback = CheckpointCallback(
            save_freq=episode_length // 2,
            save_path=CHECKPOINT_DIR,
            name_prefix="trainer",
            verbose=1,
        )
        callbacks = CallbackList(
            [
                checkpoint_callback,
                TensorBoardCallback(
                    CHECKPOINT_DIR,
                    verbose=1,
                    stitch_sync_interval=STITCH_SYNC_INTERVAL,
                    master_map_path=os.path.join(IMAGE_DIR, MASTER_MAP_FILENAME),
                    master_map_backup_path=os.path.join(
                        IMAGE_DIR, MASTER_MAP_BACKUP_FILENAME
                    ),
                    env_data_directory=env_settings["env_data_directory"],
                    image_directory=IMAGE_DIR,
                ),
            ]
        )
        model.learn(total_timesteps=episode_length*num_cpu*5, callback=callbacks, tb_log_name="trainer_ppo", progress_bar=True)
        model.save(os.path.join(MODEL_DIR, 'trainer_ppo_model.zip'))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test PPO agent on Pokemon Red environment.")
    parser.add_argument('--episode_length', type=int, default=10, help='Maximum steps per episode')
    parser.add_argument('--run_mode', type=str.upper, default=RunMode.MANUAL.name, help='Select a run mode', choices=[mode.name for mode in RunMode])
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--record_video', action='store_true',
                        help=f'LOAD_FROM_FILE only: save one mp4 per episode under {VIDEO_DIR}<run_id>/')
    parser.add_argument('--episodes', type=int, default=None,
                        help='LOAD_FROM_FILE only: number of episodes to play (default: until interrupted)')
    args = parser.parse_args()

    test(args.episode_length, run_mode=RunMode[args.run_mode], debug=args.debug,
         record_video=args.record_video, episodes=args.episodes)