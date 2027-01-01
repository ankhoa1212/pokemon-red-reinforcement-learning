from math import sqrt
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import image_checker
from area_mapping.global_atlas import GlobalAtlas
from conftest import SCREEN_HEIGHT, SCREEN_WIDTH, default_env_settings, make_frame
from image_checker import hash_screen_state
from pokemon_red_env import PokemonRedEnv


def make_random_frame(seed: int) -> np.ndarray:
    """Builds a synthetic multi-channel screen of random noise, so distinct
    seeds are (with overwhelming probability) genuinely distinct states."""
    rng = np.random.RandomState(seed)
    return rng.randint(0, 256, size=(SCREEN_HEIGHT, SCREEN_WIDTH, 4)).astype(np.uint8)


def build_env(tmp_path, fill_value=100, **setting_overrides):
    """Constructs a PokemonRedEnv with PyBoy mocked out, seeded with a
    synthetic screen frame."""
    settings = default_env_settings(tmp_path, **setting_overrides)
    with patch("pokemon_red_env.PyBoy") as mock_pyboy_class:
        mock_pyboy_class.return_value.screen.ndarray = make_frame(fill_value)
        env = PokemonRedEnv(settings=settings)
    env.last_actions = np.zeros((env.frames_to_track,), dtype=np.uint8)
    return env


def image_dir_for(env) -> Path:
    return Path(env.saved_info_directory) / env.image_directory


# --- Happy path ---------------------------------------------------------

def test_first_visit_yields_max_per_visit_reward(tmp_path):
    env = build_env(tmp_path, fill_value=100)

    reward = env.calculate_fitness()

    assert reward == pytest.approx(1.0)


def test_revisit_yields_strictly_smaller_reward(tmp_path):
    env = build_env(tmp_path, fill_value=100)

    first_reward = env.calculate_fitness()
    second_reward = env.calculate_fitness()

    assert second_reward < first_reward


def test_default_hash_settings_match_pre_configurability_behavior(tmp_path):
    env = build_env(tmp_path, fill_value=100)

    screen = env._get_obs()["screen"]
    state_hash = hash_screen_state(screen)

    env.calculate_fitness()

    assert env.visit_counts[state_hash] == 1


def test_overridden_hash_settings_change_visit_count_behavior(tmp_path):
    coarse_env = build_env(
        tmp_path, fill_value=40, hash_quantization_levels=2
    )
    fine_env = build_env(tmp_path, fill_value=40, hash_quantization_levels=8)

    coarse_env.pyboy.screen.ndarray = make_frame(40)
    coarse_env.calculate_fitness()
    coarse_env.pyboy.screen.ndarray = make_frame(70)
    coarse_reward = coarse_env.calculate_fitness()

    fine_env.pyboy.screen.ndarray = make_frame(40)
    fine_env.calculate_fitness()
    fine_env.pyboy.screen.ndarray = make_frame(70)
    fine_reward = fine_env.calculate_fitness()

    # At quantization_levels=2, both fill values fall in the same coarse
    # bucket, so the second frame is treated as a revisit (smaller reward).
    # At quantization_levels=8, they fall in different buckets, so the
    # second frame is treated as a first visit (max reward).
    assert coarse_reward < fine_reward


# --- Integration ---------------------------------------------------------

def test_step_reward_equals_one_over_sqrt_count(tmp_path):
    env = build_env(tmp_path, fill_value=50)
    env.reset()

    _obs, reward, _terminated, _truncated, _info = env.step(0)

    screen = env._get_obs()["screen"]
    state_hash = hash_screen_state(screen)
    count = env.visit_counts[state_hash]
    assert reward == pytest.approx(1 / sqrt(count))


def test_visit_count_survives_reset(tmp_path):
    env = build_env(tmp_path, fill_value=77)
    env.reset()
    env.step(0)

    screen = env._get_obs()["screen"]
    state_hash = hash_screen_state(screen)
    count_before_reset = env.visit_counts[state_hash]

    env.reset()
    env.step(0)

    count_after_reset = env.visit_counts[state_hash]
    assert count_after_reset == count_before_reset + 1
    assert count_after_reset > 1


def test_first_visit_writes_screenshot_revisit_does_not_duplicate(tmp_path):
    env = build_env(tmp_path, fill_value=33)
    env.reset()

    env.step(0)
    screen = env._get_obs()["screen"]
    state_hash = hash_screen_state(screen)
    expected_file = image_dir_for(env) / f"{state_hash.hex()}.png"
    assert expected_file.exists()

    env.step(0)  # revisit: same mocked frame, same hash
    matching_files = list(image_dir_for(env).glob(f"{state_hash.hex()}*"))
    assert len(matching_files) == 1


# --- Edge case -------------------------------------------------------------

def test_many_distinct_states_keep_count_table_correct(tmp_path):
    env = build_env(tmp_path, fill_value=0)
    env.reset()

    num_steps = 50
    for i in range(num_steps):
        env.pyboy.screen.ndarray = make_random_frame(seed=i)
        env.step(0)

    # Every step increments exactly one hash's count by one, so the total
    # of all counts must equal the number of steps taken, regardless of
    # any hash collisions among the random frames.
    assert sum(env.visit_counts.values()) == num_steps
    # With random noise frames, distinct seeds are overwhelmingly likely to
    # hash to distinct state cells.
    assert len(env.visit_counts) > 1


# --- Regression --------------------------------------------------------

def test_compare_images_removed_from_image_checker():
    assert not hasattr(image_checker, "compare_images")


def test_env_has_no_memory_attribute(tmp_path):
    env = build_env(tmp_path)
    assert not hasattr(env, "memory")


def test_env_creates_missing_nested_env_data_directory(tmp_path):
    # A fresh checkout has no env_data/ (it is gitignored), while main.py
    # points each run at env_data/<run_id>/, so construction must create
    # every missing parent rather than fail with FileNotFoundError.
    run_directory = tmp_path / "env_data" / "run_id"
    env = build_env(tmp_path, env_data_directory=str(run_directory) + "/")

    assert run_directory.is_dir()
    assert Path(env.saved_info_directory).is_dir()


# --- Area mapping integration ----------------------------------------------

from synthetic_world import make_world, walk  # noqa: E402


def _as_raw_screen(frame):
    """PyBoy's screen.ndarray carries channels; _get_obs slices channel 0."""
    return np.repeat(frame[:, :, None], 4, axis=2)


def _walk_env(env, frames):
    env.pyboy.screen.ndarray = _as_raw_screen(frames[0])
    env.reset()
    infos, rewards = [], []
    for frame in frames[1:]:
        env.pyboy.screen.ndarray = _as_raw_screen(frame)
        _, reward, _, _, info = env.step(0)
        infos.append(info)
        rewards.append(reward)
    return infos, rewards


def test_step_info_reports_new_and_episode_territory(tmp_path):
    env = build_env(tmp_path)
    frames, _ = walk(make_world(seed=5), (0, 0), [(16, 0)] * 3)

    infos, _ = _walk_env(env, frames)

    assert [i["new_territory_px"] for i in infos] == [144 * 176, 144 * 16, 144 * 16]
    assert infos[-1]["territory_px_episode"] == 144 * 208


def test_reset_zeroes_episode_territory_but_keeps_the_maps(tmp_path):
    env = build_env(tmp_path)
    world = make_world(seed=5)
    _walk_env(env, walk(world, (0, 0), [(16, 0)] * 3)[0])

    infos, _ = _walk_env(env, walk(world, (0, 0), [(16, 0)] * 3)[0])

    assert len(env.area_mapper.areas) == 1
    assert [i["new_territory_px"] for i in infos] == [0, 0, 0]
    assert infos[-1]["territory_px_episode"] == 0


def test_territory_reward_adds_a_share_of_the_weight_per_screen_revealed(tmp_path):
    frames, _ = walk(make_world(seed=5), (0, 0), [(16, 0)] * 3)
    counts_only = build_env(tmp_path / "a")
    weighted = build_env(tmp_path / "b", territory_reward_weight=2.0)

    _, count_rewards = _walk_env(counts_only, frames)
    infos, rewards = _walk_env(weighted, frames)

    # The first shift reveals the 160px-wide start screen plus 16px.
    territory = [2.0 * 176 / 160, 2.0 * 16 / 160, 2.0 * 16 / 160]
    assert rewards == pytest.approx([c + t for c, t in zip(count_rewards, territory)])
    assert [i["reward"] for i in infos] == rewards
    assert infos[-1]["territory_reward_episode"] == pytest.approx(sum(territory))
    assert infos[-1]["fitness"] == pytest.approx(sum(rewards))


def test_known_territory_earns_no_reward_in_a_later_episode(tmp_path):
    env = build_env(tmp_path, territory_reward_weight=2.0)
    frames, _ = walk(make_world(seed=5), (0, 0), [(16, 0)] * 3)
    _walk_env(env, frames)

    infos, rewards = _walk_env(env, frames)

    # Only the visit-count reward is left: second visit to each screen.
    assert rewards == pytest.approx([1 / sqrt(2)] * 3)
    assert infos[-1]["territory_reward_episode"] == 0


def test_territory_reward_decays_when_the_mapper_reports_old_ground_as_new(tmp_path):
    env = build_env(tmp_path, territory_reward_weight=2.0)
    # Terrain repeating every 96px matches at several positions, so the
    # mapper cannot place it and maps it as a new area in every episode.
    world = np.tile(make_world(width=96, seed=5), (1, 6))
    frames, _ = walk(world, (0, 0), [(16, 0)] * 5)

    episodes = [_walk_env(env, frames)[0][-1] for _ in range(4)]

    px = [e["territory_px_episode"] for e in episodes]
    assert px[0] > 0 and px == [px[0]] * 4  # the mapper really is fooled
    first = episodes[0]["territory_reward_episode"]
    assert [e["territory_reward_episode"] for e in episodes] == pytest.approx(
        [first / sqrt(n) for n in (1, 2, 3, 4)]
    )


def test_territory_synced_from_another_worker_earns_no_reward(tmp_path):
    scout = build_env(tmp_path / "a", territory_reward_weight=2.0)
    follower = build_env(tmp_path / "b", territory_reward_weight=2.0)
    frames, _ = walk(make_world(seed=5), (0, 0), [(16, 0)] * 3)
    _walk_env(scout, frames)
    updates, _ = GlobalAtlas((SCREEN_HEIGHT, SCREEN_WIDTH)).merge(
        [scout.pending_atlas_patches(), follower.pending_atlas_patches()]
    )
    follower.apply_atlas_update(updates[1])

    infos, _ = _walk_env(follower, frames)

    assert infos[-1]["territory_reward_episode"] == 0


def test_area_mapping_failure_leaves_only_the_visit_count_reward(tmp_path):
    frames, _ = walk(make_world(seed=6), (0, 0), [(16, 0)] * 4)
    counts_only = build_env(tmp_path / "a")
    broken = build_env(tmp_path / "b", territory_reward_weight=2.0)

    def boom(frame):
        raise RuntimeError("mapping failure")

    broken.area_mapper._observe = boom

    _, count_rewards = _walk_env(counts_only, frames)
    broken_infos, broken_rewards = _walk_env(broken, frames)

    assert broken_rewards == count_rewards
    assert all(i["new_territory_px"] == 0 for i in broken_infos)


def test_atlas_sync_methods_resolve_through_gym_make_wrapper(tmp_path):
    from stable_baselines3.common.vec_env import DummyVecEnv

    from area_mapping.global_atlas import AtlasUpdate
    from main import create_env

    settings = default_env_settings(tmp_path)
    with patch("pokemon_red_env.PyBoy") as mock_pyboy_class:
        mock_pyboy_class.return_value.screen.ndarray = make_frame(100)
        vec_env = DummyVecEnv([lambda: create_env(settings)])
    try:
        assert vec_env.env_method("pending_atlas_patches") == [[]]
        vec_env.env_method("apply_atlas_update", AtlasUpdate())
    finally:
        vec_env.close()
