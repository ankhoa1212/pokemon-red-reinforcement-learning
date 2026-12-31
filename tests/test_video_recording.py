import functools
import importlib.util
import os
import signal
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import imageio_ffmpeg
import numpy as np
import pytest
from gymnasium.wrappers import RecordVideo
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from conftest import REPO_ROOT, SCREEN_HEIGHT, SCREEN_WIDTH, default_env_settings, make_frame
from main import closing_training_envs, create_env, training_env_fns
from pokemon_red_env import PokemonRedEnv


def build_env(tmp_path, render_mode=None):
    """Constructs a PokemonRedEnv directly with PyBoy mocked out."""
    with patch("pokemon_red_env.PyBoy") as mock_pyboy_class:
        mock_pyboy_class.return_value.screen.ndarray = make_frame(100)
        return PokemonRedEnv(settings=default_env_settings(tmp_path), render_mode=render_mode)


def play_episodes(env, num_episodes, max_steps):
    """Runs whole episodes, painting the mocked screen a different shade
    every step so each recorded frame is distinguishable. The screen is
    repainted in place, like PyBoy's live screen buffer."""
    screen = env.unwrapped.pyboy.screen.ndarray
    for _ in range(num_episodes):
        screen[:] = 0
        env.reset()
        for step in range(max_steps):
            screen[:] = 255 if step % 2 == 0 else 0
            env.step(0)


def load_playback_script():
    """Imports the repo's test.py by path: `import test` would resolve to
    the standard library's `test` package instead."""
    spec = importlib.util.spec_from_file_location("playback_script", REPO_ROOT / "test.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def decoded_frames(path):
    """Decodes an mp4 back into (frames, rows, cols, 3) uint8 RGB."""
    reader = imageio_ffmpeg.read_frames(str(path))
    meta = next(reader)
    cols, rows = meta["size"]
    return np.stack([np.frombuffer(frame, np.uint8).reshape(rows, cols, 3) for frame in reader])


# --- Happy path ---------------------------------------------------------

def test_metadata_declares_rgb_array_render_mode_and_fps():
    assert PokemonRedEnv.metadata["render_modes"] == ["rgb_array"]
    assert PokemonRedEnv.metadata["render_fps"] > 0


def test_rgb_array_render_returns_rgb_screen_frame(tmp_path):
    env = build_env(tmp_path, render_mode="rgb_array")
    screen = np.arange(SCREEN_HEIGHT * SCREEN_WIDTH * 4, dtype=np.uint32)
    env.pyboy.screen.ndarray = (screen % 256).astype(np.uint8).reshape(SCREEN_HEIGHT, SCREEN_WIDTH, 4)

    frame = env.render()

    assert frame.shape == (SCREEN_HEIGHT, SCREEN_WIDTH, 3)
    assert frame.dtype == np.uint8
    np.testing.assert_array_equal(frame, env.pyboy.screen.ndarray[:, :, :3])


def test_create_env_records_one_full_video_per_episode(tmp_path):
    max_steps = 4
    settings = default_env_settings(tmp_path, max_steps=max_steps)
    video_folder = tmp_path / "videos"
    with patch("pokemon_red_env.PyBoy") as mock_pyboy_class:
        mock_pyboy_class.return_value.screen.ndarray = make_frame(100)
        env = create_env(
            settings,
            render_mode="rgb_array",
            video_folder=str(video_folder),
            video_name_prefix="playback",
        )
        play_episodes(env, num_episodes=2, max_steps=max_steps)
        env.close()

    # create_env's own reset is not recorded, so there is no one-frame
    # video in front of the two real episodes.
    assert sorted(os.listdir(video_folder)) == [
        "playback-episode-0.mp4",
        "playback-episode-1.mp4",
    ]
    frames = decoded_frames(video_folder / "playback-episode-0.mp4")
    # One frame for the reset plus one per step.
    assert frames.shape == (max_steps + 1, SCREEN_HEIGHT, SCREEN_WIDTH, 3)
    # The frames follow the screen (black reset, then white/black steps)
    # rather than all repeating the last screen.
    assert frames[0].mean() < 30
    assert frames[1].mean() > 225
    assert frames[2].mean() < 30


def test_create_env_records_only_every_nth_episode(tmp_path):
    max_steps = 2
    settings = default_env_settings(tmp_path, max_steps=max_steps)
    video_folder = tmp_path / "videos"
    with patch("pokemon_red_env.PyBoy") as mock_pyboy_class:
        mock_pyboy_class.return_value.screen.ndarray = make_frame(100)
        env = create_env(
            settings,
            render_mode="rgb_array",
            video_folder=str(video_folder),
            video_name_prefix="training",
            video_episode_interval=2,
        )
        play_episodes(env, num_episodes=4, max_steps=max_steps)
        env.close()

    assert sorted(os.listdir(video_folder)) == [
        "training-episode-0.mp4",
        "training-episode-2.mp4",
    ]


# --- Integration ---------------------------------------------------------

def test_training_env_fns_records_worker_zero_only(tmp_path):
    max_steps = 3
    settings = default_env_settings(tmp_path, max_steps=max_steps)
    video_folder = tmp_path / "videos"
    with patch("pokemon_red_env.PyBoy") as mock_pyboy_class:
        mock_pyboy_class.return_value.screen.ndarray = make_frame(100)
        vec_env = DummyVecEnv(training_env_fns(settings, 3, str(video_folder)))
        try:
            assert isinstance(vec_env.envs[0], RecordVideo)
            assert not any(isinstance(env, RecordVideo) for env in vec_env.envs[1:])
            # Each worker is built with its own env_id (seeded seed + env_id),
            # not the comprehension's last index.
            assert [env.unwrapped.np_random_seed for env in vec_env.envs] == [0, 1, 2]

            vec_env.reset()
            for _ in range(max_steps):
                vec_env.step(np.zeros(3, dtype=np.int64))
        finally:
            vec_env.close()

    # The VecEnv auto-resets every worker when its episode ends, which is
    # what makes worker 0's recorder save episode 0.
    assert os.listdir(video_folder) == ["training-episode-0.mp4"]


def _recording_training_worker_in_subprocess(video_folder, max_steps):
    """Runs inside a SubprocVecEnv worker process: builds worker 0 through
    training_env_fns, with PyBoy mocked locally since a mock applied in the
    parent process can't cross the process boundary."""
    settings = default_env_settings(Path(tempfile.mkdtemp()), max_steps=max_steps)
    with patch("pokemon_red_env.PyBoy") as mock_pyboy_class:
        mock_pyboy_class.return_value.screen.ndarray = make_frame(100)
        return training_env_fns(settings, 1, video_folder)[0]()


def test_ctrl_c_in_subproc_worker_still_saves_in_progress_video(tmp_path):
    """Ctrl+C sends SIGINT to every process in the foreground group, workers
    included. The worker must survive it so the main process's close()
    still reaches it and its recorder writes the unfinished episode."""
    video_folder = tmp_path / "videos"
    vec_env = SubprocVecEnv(
        [functools.partial(_recording_training_worker_in_subprocess, str(video_folder), 100)]
    )
    try:
        vec_env.reset()
        for _ in range(3):
            vec_env.step(np.zeros(1, dtype=np.int64))

        os.kill(vec_env.processes[0].pid, signal.SIGINT)

        # A worker that exited on the SIGINT can no longer answer.
        assert vec_env.get_attr("steps") == [3]
    finally:
        vec_env.close()

    assert os.listdir(video_folder) == ["training-episode-0.mp4"]
    # The reset frame plus the three steps taken before the interrupt.
    assert len(decoded_frames(video_folder / "training-episode-0.mp4")) == 4


class SlowStepWrapper(gym.Wrapper):
    def __init__(self, env, delay):
        super().__init__(env)
        self.delay = delay

    def step(self, action):
        time.sleep(self.delay)
        return self.env.step(action)


def _slow_worker_in_subprocess(delay):
    """Runs inside a SubprocVecEnv worker process: a non-recording worker
    whose every step takes `delay` seconds."""
    settings = default_env_settings(Path(tempfile.mkdtemp()))
    with patch("pokemon_red_env.PyBoy") as mock_pyboy_class:
        mock_pyboy_class.return_value.screen.ndarray = make_frame(100)
        return SlowStepWrapper(create_env(settings, env_id=1, render_mode="rgb_array"), delay)


def test_ctrl_c_while_waiting_on_a_slow_worker_still_closes_and_saves_video(tmp_path):
    """Ctrl+C can land in SubprocVecEnv.step_wait after worker 0's step
    reply was read but while a slower worker is still stepping. Closing
    must not wait for worker 0's reply a second time (which would hang),
    and worker 0's recorder must still write the unfinished episode."""
    video_folder = tmp_path / "videos"
    vec_env = SubprocVecEnv(
        [
            functools.partial(_recording_training_worker_in_subprocess, str(video_folder), 100),
            functools.partial(_slow_worker_in_subprocess, 2.0),
        ]
    )

    def hung(signum, frame):
        raise TimeoutError("closing the training envs hung")

    previous_alarm_handler = signal.signal(signal.SIGALRM, hung)
    signal.alarm(10)
    interrupt = threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGINT))
    try:
        vec_env.reset()
        with pytest.raises(KeyboardInterrupt):
            with closing_training_envs(vec_env):
                interrupt.start()
                vec_env.step(np.zeros(2, dtype=np.int64))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_alarm_handler)
        interrupt.cancel()
        for process in vec_env.processes:
            process.terminate()

    assert vec_env.closed
    assert os.listdir(video_folder) == ["training-episode-0.mp4"]
    # The reset frame plus the one step worker 0 finished before the interrupt.
    assert len(decoded_frames(video_folder / "training-episode-0.mp4")) == 2


class CrashingStepWrapper(gym.Wrapper):
    def step(self, action):
        raise RuntimeError("worker crashed mid-step")


def _crashing_worker_in_subprocess():
    """Runs inside a SubprocVecEnv worker process: a non-recording worker
    whose step raises, which ends the worker process."""
    settings = default_env_settings(Path(tempfile.mkdtemp()))
    with patch("pokemon_red_env.PyBoy") as mock_pyboy_class:
        mock_pyboy_class.return_value.screen.ndarray = make_frame(100)
        return CrashingStepWrapper(create_env(settings, env_id=1, render_mode="rgb_array"))


def test_worker_crash_mid_step_still_closes_and_raises_the_original_error(tmp_path):
    """When a worker other than 0 crashes in step, SubprocVecEnv.step_wait
    has already read worker 0's reply before it hits the dead worker's
    EOFError. Closing must not wait for worker 0's reply a second time
    (which would hang), the crash must still surface as the original
    error, and closing must wait for worker 0 to exit so its recorder has
    written the unfinished episode before the interpreter would kill it."""
    video_folder = tmp_path / "videos"
    vec_env = SubprocVecEnv(
        [
            functools.partial(_recording_training_worker_in_subprocess, str(video_folder), 100),
            _crashing_worker_in_subprocess,
        ]
    )

    def hung(signum, frame):
        raise TimeoutError("closing the training envs hung")

    previous_alarm_handler = signal.signal(signal.SIGALRM, hung)
    signal.alarm(10)
    try:
        vec_env.reset()
        with pytest.raises(EOFError):
            with closing_training_envs(vec_env):
                vec_env.step(np.zeros(2, dtype=np.int64))
        worker_zero_exitcode = vec_env.processes[0].exitcode
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_alarm_handler)
        for process in vec_env.processes:
            process.terminate()

    assert worker_zero_exitcode == 0
    assert vec_env.closed
    assert os.listdir(video_folder) == ["training-episode-0.mp4"]
    # The reset frame plus the one step worker 0 finished before the crash.
    assert len(decoded_frames(video_folder / "training-episode-0.mp4")) == 2


class HungStepWrapper(gym.Wrapper):
    def step(self, action):
        # Like an SDL2 worker, ignore the SIGTERM that terminate() and
        # interpreter exit send, then never finish the step.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        while True:
            time.sleep(1)


def _hung_worker_in_subprocess():
    """Runs inside a SubprocVecEnv worker process: a non-recording worker
    whose step never returns and which ignores SIGTERM."""
    settings = default_env_settings(Path(tempfile.mkdtemp()))
    with patch("pokemon_red_env.PyBoy") as mock_pyboy_class:
        mock_pyboy_class.return_value.screen.ndarray = make_frame(100)
        return HungStepWrapper(create_env(settings, env_id=1, render_mode="rgb_array"))


def test_closing_after_a_failure_kills_workers_that_never_exit(tmp_path):
    """A worker stuck in step never reads 'close'. Closing must not leave
    it running: interpreter exit would send it SIGTERM, which SDL2 workers
    ignore, and then wait for it forever. Stuck workers share one close
    timeout rather than each getting their own, and worker 0 still saves
    its unfinished episode."""
    video_folder = tmp_path / "videos"
    vec_env = SubprocVecEnv(
        [
            functools.partial(_recording_training_worker_in_subprocess, str(video_folder), 100),
            _hung_worker_in_subprocess,
            _hung_worker_in_subprocess,
        ]
    )
    close_timeout = 2.0
    try:
        vec_env.reset()
        vec_env.step_async(np.zeros(3, dtype=np.int64))
        time.sleep(0.5)  # let worker 0 finish its step and the others hang
        with patch("main.WORKER_CLOSE_TIMEOUT_SECONDS", close_timeout):
            with pytest.raises(KeyboardInterrupt):
                with closing_training_envs(vec_env):
                    started = time.monotonic()
                    raise KeyboardInterrupt
        elapsed = time.monotonic() - started
        alive = [process.is_alive() for process in vec_env.processes]
    finally:
        for process in vec_env.processes:
            if process.is_alive():
                process.kill()
            process.join()

    assert alive == [False, False, False]
    assert vec_env.closed
    assert elapsed < 2 * close_timeout
    assert os.listdir(video_folder) == ["training-episode-0.mp4"]


def test_make_training_worker_keeps_ctrl_c_in_the_main_process(tmp_path):
    """Under the DummyVecEnv fallback workers are built in the main process,
    which must keep handling Ctrl+C."""
    handler_before = signal.getsignal(signal.SIGINT)
    with patch("pokemon_red_env.PyBoy") as mock_pyboy_class:
        mock_pyboy_class.return_value.screen.ndarray = make_frame(100)
        env = training_env_fns(default_env_settings(tmp_path), 1)[0]()
    env.close()

    assert signal.getsignal(signal.SIGINT) is handler_before


def test_training_env_fns_without_video_folder_does_not_render(tmp_path):
    settings = default_env_settings(tmp_path)
    with patch("pokemon_red_env.PyBoy") as mock_pyboy_class:
        mock_pyboy_class.return_value.screen.ndarray = make_frame(100)
        vec_env = DummyVecEnv(training_env_fns(settings, 2))
        try:
            assert not any(isinstance(env, RecordVideo) for env in vec_env.envs)
            assert vec_env.render_mode is None
        finally:
            vec_env.close()


def test_latest_model_path_picks_newest_checkpoint_or_final_model(tmp_path, monkeypatch):
    playback = load_playback_script()
    monkeypatch.chdir(tmp_path)
    os.makedirs(playback.CHECKPOINT_DIR)
    os.makedirs(playback.MODEL_DIR)
    final_model = os.path.join(playback.MODEL_DIR, "trainer_ppo_model.zip")
    checkpoint = os.path.join(playback.CHECKPOINT_DIR, "trainer_100_steps.zip")
    for path in (final_model, checkpoint):
        open(path, "wb").close()

    os.utime(final_model, (2000, 2000))
    os.utime(checkpoint, (1000, 1000))
    assert playback.latest_model_path() == final_model
    os.utime(final_model, (1000, 1000))
    os.utime(checkpoint, (2000, 2000))
    assert playback.latest_model_path() == checkpoint


def test_latest_model_path_ignores_metadata_changes(tmp_path, monkeypatch):
    """Copying or chmod-ing an older model updates its inode change time but
    not when it was written; the newest written model still wins."""
    playback = load_playback_script()
    monkeypatch.chdir(tmp_path)
    os.makedirs(playback.CHECKPOINT_DIR)
    os.makedirs(playback.MODEL_DIR)
    final_model = os.path.join(playback.MODEL_DIR, "trainer_ppo_model.zip")
    checkpoint = os.path.join(playback.CHECKPOINT_DIR, "trainer_100_steps.zip")
    for path in (checkpoint, final_model):
        open(path, "wb").close()
    os.utime(checkpoint, (1000, 1000))
    os.utime(final_model, (2000, 2000))
    time.sleep(0.05)

    os.chmod(checkpoint, 0o600)

    assert playback.latest_model_path() == final_model


# --- Edge case -----------------------------------------------------------

def test_rgb_array_render_returns_a_copy_not_the_live_screen_buffer(tmp_path):
    """pyboy.screen.ndarray is a view of the emulator's live buffer, which
    PyBoy overwrites in place every tick. A recorder holding views instead
    of copies would end up with every frame showing the last screen."""
    env = build_env(tmp_path, render_mode="rgb_array")
    live_buffer = make_frame(10)
    env.pyboy.screen.ndarray = live_buffer

    frame = env.render()
    live_buffer[:] = 200

    assert (frame == 10).all()


def test_render_without_render_mode_returns_none(tmp_path):
    env = build_env(tmp_path)

    assert env.render() is None


def test_unsupported_render_mode_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="human"):
        build_env(tmp_path, render_mode="human")


def test_latest_model_path_without_any_model_raises(tmp_path, monkeypatch):
    playback = load_playback_script()
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError):
        playback.latest_model_path()

