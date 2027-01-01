from collections import Counter
import gymnasium as gym
from gymnasium import spaces, Env
import numpy as np
from pyboy import PyBoy
from pyboy.utils import WindowEvent
from PIL import Image
from image_checker import DOWNSAMPLE_SIZE, QUANTIZATION_LEVELS, hash_screen_state
from area_mapping.mapper import AreaMapper
import uuid
import pandas as pd
from pathlib import Path
from copy import deepcopy
from math import sqrt

ENV_ID = "PokemonRed-v0"


def worker_data_directory(env_data_directory, worker_id):
    """
    Builds the per-worker root directory every PokemonRedEnv instance saves
    its own trainer_info/screenshots under, keyed by worker_id.

    env_data_directory is normalized to end with exactly one "/" before
    worker_id is appended: every real caller already passes a trailing
    "/" (matching this function's own output, since a worker directory is
    itself a valid env_data_directory for a nested caller), so this is a
    no-op there and the result is byte-identical to the plain
    `env_data_directory + str(worker_id) + "/"` concatenation this
    replaces. It only changes behavior for a bare path with no trailing
    slash (e.g. a pathlib.Path passed directly in tests), where it
    inserts the missing separator instead of gluing worker_id onto the
    last path segment.
    """
    root = str(env_data_directory)
    if not root.endswith("/"):
        root += "/"
    return f"{root}{worker_id}/"


class PokemonRedEnv(Env):

    # "rgb_array" is the mode Gymnasium's RecordVideo wrapper needs (see
    # render()). Live viewing is not a Gymnasium render mode here: it is
    # PyBoy's own window, toggled by settings["view"].
    #
    # render_fps only sets the playback speed of recorded videos, which
    # capture one frame per agent step. Each step advances the emulator
    # settings["frame_rate"] ticks (24 by default, i.e. 0.4s of game time
    # at the Game Boy's ~60Hz), so 15 fps plays back at ~6x real time.
    metadata = {"render_modes": ["rgb_array"], "render_fps": 15}

    def __init__(self, settings=None, render_mode=None):
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode {render_mode!r}; "
                f"expected None or one of {self.metadata['render_modes']}"
            )
        self.render_mode = render_mode
        self.id = uuid.uuid4()
        self.game_path = settings["game_path"]
        self.start_state_path = settings["start_state_path"]
        self.image_directory = settings["image_directory"]
        self.env_data_directory = settings["env_data_directory"]
        self.saved_info_directory = worker_data_directory(self.env_data_directory, self.id)
        self.save_info = settings["save_info"]
        self.debug = settings["debug"]
        self.view = settings["view"]
        self.frame_rate = settings["frame_rate"]
        self.frames_to_track = 1
        self.steps = 0
        self.max_steps = settings["max_steps"]
        self.visit_counts = Counter(settings.get("initial_visit_counts", {}))
        # Hash granularity, sourced from settings so different runs can
        # compare configs without editing image_checker.py directly.
        self.hash_downsample_size = settings.get("hash_downsample_size", DOWNSAMPLE_SIZE)
        self.hash_quantization_levels = settings.get("hash_quantization_levels", QUANTIZATION_LEVELS)
        # Counts incremented locally since the last cross-worker sync (see
        # tensorboard_callback.sync_visit_counts). Cleared by
        # pop_visit_count_delta() each time this worker's delta is pulled.
        self._visit_count_delta = Counter()
        # Pixel-only area mapping (see area_mapping/). Lives for the whole
        # run, across episode resets, so territory it recognizes is not
        # reported as new again in a later episode. Never affects termination
        # or observations; it affects reward only through the weight below.
        self.area_mapper = AreaMapper()
        self._territory_px_episode = 0
        # Reward for revealing one full screen of new map territory, added
        # to the visit-count reward (whose maximum is 1 per step). Smaller
        # reveals earn a proportional share, and it decays with the screen's
        # visit count (see calculate_fitness). 0 disables it.
        self.territory_reward_weight = settings.get("territory_reward_weight", 0.0)
        self._territory_reward_episode = 0.0
        self.info = []
        self._fitness = 0
        self._previous_fitness = 0
        self.output_shape = settings["output_shape"]

        Path(self.env_data_directory).mkdir(parents=True, exist_ok=True)
        Path(self.saved_info_directory).mkdir(exist_ok=True)

        self.actions = [            
            WindowEvent.PRESS_ARROW_DOWN,
            WindowEvent.PRESS_ARROW_LEFT,
            WindowEvent.PRESS_ARROW_RIGHT,
            WindowEvent.PRESS_ARROW_UP,
            WindowEvent.PRESS_BUTTON_A,
            WindowEvent.PRESS_BUTTON_B,
            WindowEvent.PRESS_BUTTON_START,
        ]

        self.release_actions = [
            WindowEvent.RELEASE_ARROW_DOWN,
            WindowEvent.RELEASE_ARROW_LEFT,
            WindowEvent.RELEASE_ARROW_RIGHT,
            WindowEvent.RELEASE_ARROW_UP,
            WindowEvent.RELEASE_BUTTON_A,
            WindowEvent.RELEASE_BUTTON_B,
            WindowEvent.RELEASE_BUTTON_START,
        ]

        self.action_space = spaces.Discrete(len(self.actions))
        self.observation_space = spaces.Dict({
            "screen": spaces.Box(low=0, high=255, shape=settings["output_shape"], dtype=np.uint8),
            "last_actions": spaces.MultiDiscrete([len(self.actions)] * self.frames_to_track)
        })

        self.pyboy = PyBoy(self.game_path, window=self.view, sound_emulated=False)
        if not self.debug:
            self.pyboy.set_emulation_speed(6)


    def step(self, action):
        if action is not None:
            self.do_action(action)
        observation=self._get_obs()
        new_territory_px = self.area_mapper.observe(observation["screen"])
        self._territory_px_episode += new_territory_px
        reward=self.calculate_fitness(new_territory_px)
        self.steps += 1
        if self.debug:
            print(f"Step: {self.steps}/{self.max_steps}, Fitness: {self._fitness}, Reward: {reward}, Id: {self.id}")
        info = {
            "steps": deepcopy(self.steps),
            "fitness": deepcopy(self._fitness),
            "reward": deepcopy(reward),
            "action": deepcopy(int(action)) if action is not None else None,
            "last_actions": deepcopy(self.last_actions),
            # Screen pixels this step revealed that were not yet in this
            # worker's area maps or its latest copy of the global atlas.
            "new_territory_px": new_territory_px,
            # Running total for the episode, so the callback's final-step
            # aggregation (calculate_values) logs a meaningful episode value.
            "territory_px_episode": self._territory_px_episode,
            # The part of "fitness" (the episode's total reward) that came
            # from territory; the rest came from visit counts. Compare the
            # two in TensorBoard to tune territory_reward_weight.
            "territory_reward_episode": self._territory_reward_episode,
        }
        self.info.append(info)

        terminated = False
        truncated = self.truncated_check()
        if (terminated or truncated) and self.save_info:
            pd.DataFrame(self.info).to_csv(
                self.saved_info_directory / Path('trainer_info.csv.gz'), compression='gzip', mode='a')
        return observation, reward, terminated, truncated, info

    def truncated_check(self):
        return self.steps >= self.max_steps

    def pre_truncated_check(self):
        return self.steps >= self.max_steps - 1

    def update_actions(self, action):
        self.last_actions = np.roll(self.last_actions, shift=1)
        self.last_actions[0] = action

    def _get_obs(self):
        observation = {
            "screen": self.pyboy.screen.ndarray[:, :, 0].astype(np.uint8),
            "last_actions": self.last_actions}
        return observation

    def do_action(self, action):
        self.pyboy.send_input(self.actions[action])
        self.update_actions(action)
        for i in range(self.frame_rate):
            if i == 8:
                self.pyboy.send_input(self.release_actions[action])
            self.pyboy.tick()

    def territory_reward(self, new_territory_px):
        """
        Reward for new_territory_px newly revealed map pixels, before the
        visit-count decay: territory_reward_weight per full screen of them.

        Measured in screens, not pixels, so the weight means the same for
        any screen size and compares directly with the visit-count reward.
        """
        rows, cols = self.output_shape
        return self.territory_reward_weight * new_territory_px / (rows * cols)

    def calculate_fitness(self, new_territory_px=0):
        """
        Counts a visit to the current screen and returns the step's reward:
        (1 + territory reward) / sqrt(visit count).

        Territory reward decays with the visit count because the mapper can
        report the same ground as new again: where it cannot place a screen
        unambiguously (repeating terrain), it maps that ground as another
        area every time. Undecayed, re-walking it would pay in full forever.
        New ground normally shows never-seen screens, so it pays in full.
        """
        self._previous_fitness=self._fitness
        screen = self._get_obs()["screen"]
        state_hash = hash_screen_state(
            screen, self.hash_downsample_size, self.hash_quantization_levels
        )
        self.visit_counts[state_hash] += 1
        self._visit_count_delta[state_hash] += 1
        visit_count = self.visit_counts[state_hash]
        visit_reward = 1 / sqrt(visit_count)
        territory_reward = visit_reward * self.territory_reward(new_territory_px)
        self._territory_reward_episode += territory_reward
        reward = visit_reward + territory_reward

        if visit_count == 1:
            img = Image.fromarray(screen)
            image_dir = Path(self.saved_info_directory) / self.image_directory
            image_dir.mkdir(exist_ok=True)
            img.save(image_dir / f"{state_hash.hex()}.png")

        self._fitness += reward
        return reward

    def reset(self, seed=None, **kwargs):
        super().reset(seed=seed, **kwargs)

        initial_state = self.start_state_path
        with open(initial_state, "rb") as f:
            self.pyboy.load_state(f)

        self._fitness=0
        self._previous_fitness=0

        self.last_actions = np.zeros((self.frames_to_track,), dtype=np.uint8)
        self.info = []
        self.steps = 0
        self._territory_px_episode = 0
        self._territory_reward_episode = 0.0

        observation = self._get_obs()
        # Loading the start state jumps the screen, so the new episode
        # begins a fresh mapping segment from its first frame.
        self.area_mapper.start_segment()
        self.area_mapper.observe(observation["screen"])
        return observation, {}

    def pop_visit_count_delta(self):
        """
        Returns the visit counts incremented locally since the last call to
        this method, then clears the local delta tracker.

        This is the "pull" half of the cross-worker visit-count merge
        (see tensorboard_callback.sync_visit_counts): the main process
        calls this via VecEnv.env_method on every worker to collect what
        each worker has newly observed since its last sync, without
        needing to transfer that worker's entire (unboundedly growing)
        local table.

        Returns:
            A dict mapping state hash -> count incremented since the last
            pop, i.e. this worker's delta.
        """
        delta = self._visit_count_delta
        self._visit_count_delta = Counter()
        return delta

    def set_visit_counts(self, counts):
        """
        Replaces this worker's local visit-count table.

        This is the "push" half of the cross-worker visit-count merge (see
        tensorboard_callback.sync_visit_counts): the main process calls
        this via VecEnv.env_method on every worker to broadcast the merged
        global table. env_method resolves through Gymnasium's
        Wrapper.get_wrapper_attr, which reaches this instance even when a
        gym.make() wrapper sits in front of it -- unlike VecEnv.set_attr's
        plain setattr, which would only shadow an attribute on the outer
        wrapper.

        Args:
            counts: the visit-count table to adopt as this worker's local
                table.
        """
        self.visit_counts = counts

    def pending_atlas_patches(self):
        """
        Returns this worker's area-map patches not yet synced.

        The "pull" half of the cross-worker atlas sync (see
        tensorboard_callback.sync_atlas), called via VecEnv.env_method
        like pop_visit_count_delta. Unlike that delta, the patches stay
        pending until apply_atlas_update delivers the update merged from
        them, so a merge that fails loses nothing.
        """
        return self.area_mapper.pending_patches()

    def apply_atlas_update(self, update):
        """
        Adopts the merged global atlas: global area ids, fusions, and other
        workers' territory. The "push" half of the atlas sync, called via
        VecEnv.env_method like set_visit_counts.
        """
        self.area_mapper.apply_update(update)

    def render(self):
        """
        Returns the current screen as an (rows, cols, 3) uint8 RGB array
        when render_mode is "rgb_array", and None otherwise (the Gymnasium
        convention for an environment created without a render mode).

        The frame is a copy: pyboy.screen.ndarray is a view of the
        emulator's live screen buffer, so returning it (or a slice of it)
        directly would make every frame a recorder collected end up
        showing whatever the screen displays last.
        """
        if self.render_mode != "rgb_array":
            return None
        return self.pyboy.screen.ndarray[:, :, :3].copy()

    def close(self):
        self.pyboy.stop()

    def save_state(self, filename):
        with open(f"{filename}", "wb") as f:
            f.seek(0)
            self.pyboy.save_state(f)


if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point="pokemon_red_env:PokemonRedEnv", max_episode_steps=None)