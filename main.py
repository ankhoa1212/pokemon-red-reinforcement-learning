import gymnasium as gym
import pokemon_red_env  # noqa: F401 -- import triggers gym.register(pokemon_red_env.ENV_ID)
from image_checker import DOWNSAMPLE_SIZE, QUANTIZATION_LEVELS
from gymnasium.utils.env_checker import check_env
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
)
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from tensorboard_callback import TensorBoardCallback
from contextlib import contextmanager
from copy import deepcopy
import multiprocessing
import os
import signal
import time
import uuid
import datetime

IMAGE_DIR = "images/"  # directory to images
CHECKPOINT_DIR = "checkpoints/"  # directory to save checkpoints
LOG_DIR = "logs/"  # directory to save logs
MODEL_DIR = "models/"  # directory to save models
ENV_DATA_DIR = "env_data/"  # directory to save environment data
VIDEO_DIR = "videos/"  # directory to save recorded agent videos

SCREENSHOT_FILENAME = "screenshot.png"  # screenshot filename

NUM_CPU = os.cpu_count() if os.cpu_count() is not None else 1

# How many rollouts to wait between cross-worker visit-count syncs. Named
# and tunable independently of PPO's n_steps (see TensorBoardCallback).
SYNC_INTERVAL = 1

# How many rollouts to wait between logging an image of the area atlas.
# Rendering every area costs more than the per-sync patch merge (see
# TensorBoardCallback).
ATLAS_IMAGE_INTERVAL = 10

# Reward for revealing one full screen of new map territory, on top of the
# visit-count reward (at most 1 per step, for a never-seen state). At 1.0,
# a screenful of new map is worth as much as one never-seen state. Both decay
# as the screen is revisited (see PokemonRedEnv.calculate_fitness). This is a
# starting point, not a tuned value: compare env_stats/territory_reward_episode
# with env_stats/fitness in TensorBoard to adjust it. 0 disables it.
TERRITORY_REWARD_WEIGHT = 1.0

# Training records every Nth episode of worker 0 only (one mp4 per recorded
# episode under VIDEO_DIR/<run_id>/), so the other workers never render
# and the encode cost is amortized over N episodes. Set to None to
# disable. A recorded episode is buffered in memory until it ends, at
# ~69KB per step (one 144x160 RGB frame), so keep this in mind alongside
# max_steps.
TRAINING_VIDEO_EPISODE_INTERVAL = 10

# How long closing the training envs after a failure waits, in total, for
# the workers to exit, which includes worker 0's RecordVideo encoding its
# last episode. Workers still running after that are killed.
WORKER_CLOSE_TIMEOUT_SECONDS = 120


def create_env(
    env_settings,
    env_id=0,
    debug=False,
    seed=0,
    render_mode=None,
    video_folder=None,
    video_name_prefix="rl-video",
    video_episode_interval=1,
):
    """
    Builds one PokemonRedEnv through gym.make and resets it.

    When video_folder is given (which requires render_mode="rgb_array"),
    the environment is wrapped in Gymnasium's RecordVideo, saving every
    video_episode_interval-th episode (counted from the first reset after
    this function returns) as
    <video_folder>/<video_name_prefix>-episode-<n>.mp4 once that episode
    ends or the environment is closed.
    """
    set_random_seed(seed)
    # Give this environment instance its own deep copy of env_settings,
    # rather than a shared reference -- under SubprocVecEnv each worker
    # already gets an independent copy via pickling, and copying here keeps
    # DummyVecEnv/in-process construction consistent with that: no two
    # environment instances mutate the same visit_counts dict by accident
    # before the cross-worker merge is what reconciles their state.
    settings = deepcopy(env_settings)
    env = gym.make(pokemon_red_env.ENV_ID, settings=settings, render_mode=render_mode)
    env.reset(seed=seed + env_id)
    if debug:
        try:
            check_env(env)
        except Exception as e:
            print(f"Environment check failed: {e}")
    if video_folder is not None:
        # Wrapped only after the reset above: every caller resets again
        # (VecEnv construction, or a playback loop) before stepping, and
        # wrapping earlier would save that throwaway first reset as a
        # one-frame "episode 0" video.
        env = RecordVideo(
            env,
            video_folder=video_folder,
            name_prefix=video_name_prefix,
            episode_trigger=lambda episode_id: episode_id % video_episode_interval == 0,
        )
    return env


def make_training_worker(env_settings, env_id, render_mode=None, video_folder=None):
    """
    Builds one training worker's environment (see training_env_fns).

    Inside a SubprocVecEnv worker process it first ignores SIGINT. Ctrl+C
    reaches the whole foreground process group, and Stable-Baselines3's
    worker loop exits on KeyboardInterrupt without closing its env, which
    would lose the episode worker 0 is recording and leave the main
    process's VecEnv.close() talking to dead pipes. Ignoring it in the
    workers leaves the interrupt to the main process alone, whose
    VecEnv.close() then closes every worker normally. Under the DummyVecEnv
    fallback this runs in the main process itself, which must keep
    handling Ctrl+C, so the handler is only changed in a child process.
    """
    if multiprocessing.parent_process() is not None:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    return create_env(
        env_settings,
        env_id=env_id,
        render_mode=render_mode,
        video_folder=video_folder,
        video_name_prefix="training",
        video_episode_interval=TRAINING_VIDEO_EPISODE_INTERVAL,
    )


def training_env_fns(env_settings, num_envs, video_folder=None):
    """
    Builds the per-worker constructors for the training VecEnv.

    With a video_folder, only worker 0 records (every
    TRAINING_VIDEO_EPISODE_INTERVAL-th episode, as training-episode-<n>.mp4),
    but every worker gets render_mode="rgb_array": Stable-Baselines3's
    VecEnv requires all workers to share one render_mode, and render() is
    only ever called by worker 0's recorder, so the others pay nothing.
    """
    render_mode = "rgb_array" if video_folder is not None else None
    # `i=i` binds each worker's own index at definition time; a bare
    # closure would see the comprehension's final i in every worker.
    return [
        lambda i=i: make_training_worker(
            env_settings,
            env_id=i,
            render_mode=render_mode,
            video_folder=video_folder if i == 0 else None,
        )
        for i in range(num_envs)
    ]


def close_training_envs_after_failure(environments):
    """
    Closes the training VecEnv after the training block raised, delivering
    'close' to every worker that is still alive and waiting for them to
    exit, so a surviving worker 0's RecordVideo writes the episode it was
    recording before the interpreter exits and kills daemonic workers.

    SubprocVecEnv.close() is not used here: the exception (a Ctrl+C or a
    crashed worker's EOFError) can land while step_wait has read only some
    of the workers' step replies, and close() would wait for every reply
    again and hang on a worker whose reply was already read. It also stops
    at the first dead worker's broken pipe without joining the others.
    Each live worker instead finishes its step, leaves its reply unread,
    and closes on 'close'.

    All workers share one WORKER_CLOSE_TIMEOUT_SECONDS deadline. A worker
    still running after it (stuck in a step it never finishes) is killed:
    otherwise interpreter exit would send it SIGTERM, which SDL2 workers
    ignore, and then wait for it forever. A killed worker 0 loses the
    episode it was recording.
    """
    if not isinstance(environments, SubprocVecEnv):
        environments.close()
        return
    for remote in environments.remotes:
        try:
            remote.send(("close", None))
        except ConnectionError:
            pass
    deadline = time.monotonic() + WORKER_CLOSE_TIMEOUT_SECONDS
    for process in environments.processes:
        process.join(timeout=max(0.0, deadline - time.monotonic()))
    for index, process in enumerate(environments.processes):
        if process.is_alive():
            print(
                f"Training worker {index} did not exit within "
                f"{WORKER_CLOSE_TIMEOUT_SECONDS}s of closing; killing it."
            )
            process.kill()
            process.join()
    environments.closed = True


@contextmanager
def closing_training_envs(environments):
    """
    Closes the training VecEnv however the block inside exits, which also
    makes worker 0's RecordVideo save an episode it is still recording
    when training ends, raises, or is stopped with Ctrl+C (workers ignore
    SIGINT, see make_training_worker). If closing after a failure fails
    too, the original exception still propagates, with the close failure
    attached as a note.
    """
    try:
        yield environments
    except BaseException as error:
        try:
            close_training_envs_after_failure(environments)
        except Exception as close_error:
            error.add_note(f"Closing the training envs also failed: {close_error!r}")
        raise
    else:
        environments.close()


if __name__ == "__main__":
    episode_length = 10  # number of steps per episode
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
        "territory_reward_weight": TERRITORY_REWARD_WEIGHT,
    }

    training_video_folder = (
        os.path.join(VIDEO_DIR, run_id)
        if TRAINING_VIDEO_EPISODE_INTERVAL is not None
        else None
    )
    env_fns = training_env_fns(env_settings, NUM_CPU, training_video_folder)
    try:
        # raise Exception("Forcing DummyVecEnv for testing purposes")
        environments = SubprocVecEnv(env_fns)
    except Exception as e:
        print(f"SubprocVecEnv failed, falling back to DummyVecEnv: {e}")
        environments = DummyVecEnv(env_fns)

    checkpoint_callback = CheckpointCallback(
        save_freq=episode_length // 2,
        save_path=CHECKPOINT_DIR,
        name_prefix="trainer",
        verbose=1,
    )
    # eval_callback = EvalCallback(environments, best_model_save_path=MODEL_DIR)

    callbacks = CallbackList(
        [
            checkpoint_callback,
            TensorBoardCallback(
                CHECKPOINT_DIR,
                verbose=1,
                sync_interval=SYNC_INTERVAL,
                atlas_image_interval=ATLAS_IMAGE_INTERVAL,
                env_data_directory=env_settings["env_data_directory"],
            ),
        ]
    )

    # latest_checkpoint = None
    # checkpoint_files = glob.glob(os.path.join(CHECKPOINT_DIRECTORY, 'trainer_*.zip'))
    # if checkpoint_files:
    #     latest_checkpoint = max(checkpoint_files, key=os.path.getctime)
    #     print(f"Loading model from checkpoint: {latest_checkpoint}")
    #     model = PPO.load(latest_checkpoint, env=environments)
    #     model.n_steps = episode_length
    #     model.n_envs = NUM_CPU
    #     model.rollout_buffer.buffer_size = episode_length
    #     model.rollout_buffer.n_envs = NUM_CPU
    #     model.rollout_buffer.reset()
    # else:
    #     model = PPO("MultiInputPolicy", environments, n_steps=episode_length, batch_size=episode_length*NUM_CPU,tensorboard_log=LOG_DIRECTORY, verbose=1)  # initialize PPO model

    # Close the workers however training exits, including PPO construction
    # failing: SDL2 workers ignore the SIGTERM multiprocessing sends at
    # interpreter exit, so an unclosed SubprocVecEnv keeps the process from
    # ever exiting.
    with closing_training_envs(environments):
        model = PPO(
            "MultiInputPolicy",
            environments,
            n_steps=episode_length,
            batch_size=2,
            n_epochs=1,
            tensorboard_log=CHECKPOINT_DIR,
            verbose=1,
            device="cpu",
        )  # initialize PPO model
        model.learn(
            total_timesteps=episode_length * NUM_CPU * 5,
            callback=callbacks,
            tb_log_name="trainer_ppo",
            progress_bar=True,
        )
        model.save(os.path.join(MODEL_DIR, "trainer_ppo_model.zip"))
