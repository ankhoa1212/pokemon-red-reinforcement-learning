import numpy as np
from stable_baselines3.common.logger import Image, KVWriter, Logger
from stable_baselines3.common.vec_env import DummyVecEnv

from area_mapping.atlas import Patch
from area_mapping.global_atlas import GlobalAtlas
from area_mapping.mapper import AreaMapper
from synthetic_world import make_world, walk
from tensorboard_callback import TensorBoardCallback
from test_visit_count_merge import StubCountEnv, make_stub_env


class StubLogger:
    """Minimal stand-in for SB3's Logger, capturing record() calls.

    Also tracks every call whose value is an SB3 Image separately, so
    tests can assert on "exactly one image was logged" without the
    scalar/image calls' keys colliding in `recorded`.
    """

    def __init__(self):
        self.recorded = {}
        self.image_calls = []

    def record(self, key, value, exclude=None):
        # Mirrors SB3's real writers: stdout and log raise on images unless
        # excluded, which a stub that accepts anything would hide.
        if isinstance(value, Image):
            excluded = set(exclude or ())
            assert {"stdout", "log"} <= excluded, "images must exclude stdout and log"
            self.image_calls.append((key, value))
        self.recorded[key] = value


class StubModel:
    def __init__(self, logger, vec_env):
        self.logger = logger
        self._vec_env = vec_env

    def get_env(self):
        return self._vec_env


def make_callback(vec_env, sync_interval=1):
    callback = TensorBoardCallback(log_dir="unused", sync_interval=sync_interval)
    callback.model = StubModel(StubLogger(), vec_env)
    return callback


# --- Happy path ---------------------------------------------------------

def test_sync_round_with_new_states_logs_cumulative_and_delta():
    vec_env = DummyVecEnv([make_stub_env, make_stub_env])
    try:
        callback = make_callback(vec_env)
        vec_env.env_method("increment", "state_a", indices=[0])
        vec_env.env_method("increment", "state_b", indices=[1])

        callback._on_rollout_end()

        recorded = callback.model.logger.recorded
        assert recorded["env_stats/distinct_states_total"] == 2
        assert recorded["env_stats/distinct_states_new"] == 2
    finally:
        vec_env.close()


# --- Edge case -----------------------------------------------------------

def test_sync_short_circuit_logs_zero_delta_and_unchanged_total():
    vec_env = DummyVecEnv([make_stub_env, make_stub_env])
    try:
        callback = make_callback(vec_env)
        # First round establishes a non-empty global table.
        vec_env.env_method("increment", "state_a", indices=[0])
        callback._on_rollout_end()
        assert callback.model.logger.recorded["env_stats/distinct_states_total"] == 1

        # Second round: no worker has anything new, so sync_visit_counts
        # short-circuits and returns the same table unchanged.
        callback._on_rollout_end()

        recorded = callback.model.logger.recorded
        assert recorded["env_stats/distinct_states_total"] == 1
        assert recorded["env_stats/distinct_states_new"] == 0
    finally:
        vec_env.close()


# --- Integration -----------------------------------------------------------

def test_cumulative_metric_grows_monotonically_across_rollouts():
    vec_env = DummyVecEnv([make_stub_env, make_stub_env])
    try:
        callback = make_callback(vec_env)

        vec_env.env_method("increment", "state_a", indices=[0])
        callback._on_rollout_end()
        first_total = callback.model.logger.recorded["env_stats/distinct_states_total"]
        first_delta = callback.model.logger.recorded["env_stats/distinct_states_new"]

        vec_env.env_method("increment", "state_a", indices=[0])  # revisit, not new
        vec_env.env_method("increment", "state_b", indices=[1])  # genuinely new
        callback._on_rollout_end()
        second_total = callback.model.logger.recorded["env_stats/distinct_states_total"]
        second_delta = callback.model.logger.recorded["env_stats/distinct_states_new"]

        assert first_total == 1
        assert first_delta == 1
        assert second_total == 2
        assert second_delta == 1  # only state_b is genuinely new, not double-counted
    finally:
        vec_env.close()


# --- Area atlas sync ----------------------------------------------------

def _textured(shape, seed):
    return np.random.RandomState(seed).randint(0, 256, size=shape).astype(np.uint8)


class AtlasStubEnv(StubCountEnv):
    """StubCountEnv whose next pending_atlas_patches returns queued patches and
    which records every update it is pushed."""

    def __init__(self):
        super().__init__()
        self.queued = []
        self.updates = []

    def queue(self, patch):
        self.queued.append(patch)

    def pending_atlas_patches(self):
        patches, self.queued = self.queued, []
        return patches

    def apply_atlas_update(self, update):
        self.updates.append(update)


def make_atlas_callback(vec_env, tmp_path, atlas_image_interval=1):
    callback = TensorBoardCallback(
        log_dir="unused",
        sync_interval=1,
        atlas_image_interval=atlas_image_interval,
        env_data_directory=str(tmp_path / "env_data"),
    )
    callback.model = StubModel(StubLogger(), vec_env)
    return callback


def _full_patch(area_id, seed):
    pixels = _textured((144, 160), seed)
    return Patch(area_id, 0, 0, pixels, np.ones_like(pixels, dtype=bool))


def test_atlas_sync_logs_area_and_territory_totals_and_one_image(tmp_path):
    vec_env = DummyVecEnv([AtlasStubEnv, AtlasStubEnv])
    try:
        callback = make_atlas_callback(vec_env, tmp_path)
        vec_env.env_method("queue", _full_patch(-1, seed=1), indices=[0])
        vec_env.env_method("queue", _full_patch(-1, seed=2), indices=[1])

        callback._on_rollout_end()

        logger = callback.model.logger
        assert logger.recorded["env_stats/areas_total"] == 2
        assert logger.recorded["env_stats/areas_new"] == 2
        assert logger.recorded["env_stats/territory_px_total"] == 2 * 144 * 160
        assert len(logger.image_calls) == 1
        assert logger.image_calls[0][0] == "env_stats/atlas"
        pushed = vec_env.get_attr("updates")
        assert all(len(updates) == 1 for updates in pushed)
    finally:
        vec_env.close()


def test_atlas_sync_with_no_patches_pushes_nothing(tmp_path):
    vec_env = DummyVecEnv([AtlasStubEnv])
    try:
        callback = make_atlas_callback(vec_env, tmp_path)

        callback._on_rollout_end()

        assert callback.model.logger.recorded["env_stats/areas_total"] == 0
        assert vec_env.get_attr("updates")[0] == []
    finally:
        vec_env.close()


def test_atlas_image_waits_for_its_interval(tmp_path):
    vec_env = DummyVecEnv([AtlasStubEnv])
    try:
        callback = make_atlas_callback(vec_env, tmp_path, atlas_image_interval=3)
        vec_env.env_method("queue", _full_patch(-1, seed=1), indices=[0])

        callback._on_rollout_end()
        callback._on_rollout_end()
        assert callback.model.logger.image_calls == []

        callback._on_rollout_end()
        assert len(callback.model.logger.image_calls) == 1
    finally:
        vec_env.close()


class FailingAtlasEnv(AtlasStubEnv):
    def pending_atlas_patches(self):
        raise RuntimeError("worker failure")


def test_atlas_sync_failure_is_contained(tmp_path):
    vec_env = DummyVecEnv([FailingAtlasEnv])
    try:
        callback = make_atlas_callback(vec_env, tmp_path)

        callback._on_rollout_end()  # must not raise

        recorded = callback.model.logger.recorded
        assert "env_stats/areas_total" not in recorded
        assert recorded["env_stats/distinct_states_total"] == 0
    finally:
        vec_env.close()


class MapperEnv(StubCountEnv):
    """StubCountEnv whose atlas sync runs a real AreaMapper."""

    def __init__(self):
        super().__init__()
        self.area_mapper = AreaMapper()

    def explore(self, start, steps):
        frames, _ = walk(_ROUTE, start, [(16, 0)] * steps)
        for frame in frames:
            self.area_mapper.observe(frame)

    def pending_atlas_patches(self):
        return self.area_mapper.pending_patches()

    def apply_atlas_update(self, update):
        self.area_mapper.apply_update(update)


_ROUTE = make_world(height=144, width=960, seed=40)


def test_failed_atlas_merge_loses_no_territory(tmp_path, monkeypatch):
    """A merge that raises is retried with the same territory next sync,
    rather than the workers' patches being dropped for good."""
    vec_env = DummyVecEnv([MapperEnv])
    try:
        callback = make_atlas_callback(vec_env, tmp_path)
        vec_env.env_method("explore", (0, 0), 10)
        explored = vec_env.get_attr("area_mapper")[0].areas
        explored_px = sum(area.known_pixels for area in explored.values())
        assert explored_px > 0

        real_merge = GlobalAtlas.merge
        calls = []

        def merge_failing_once(self, worker_patches):
            calls.append(worker_patches)
            if len(calls) == 1:
                raise RuntimeError("merge failure")
            return real_merge(self, worker_patches)

        monkeypatch.setattr(GlobalAtlas, "merge", merge_failing_once)
        callback._on_rollout_end()  # merge fails; must not raise
        assert "env_stats/territory_px_total" not in callback.model.logger.recorded

        callback._on_rollout_end()  # retried

        assert callback.model.logger.recorded["env_stats/territory_px_total"] == explored_px
        assert callback.global_atlas.known_pixels == explored_px
    finally:
        vec_env.close()


class CapturingWriter(KVWriter):
    """An SB3 output format that keeps every dump it is given."""

    def __init__(self):
        self.dumps = []

    def write(self, key_values, key_excluded, step=0):
        self.dumps.append((step, dict(key_values)))


def test_training_end_syncs_saves_and_writes_final_atlas_logs(tmp_path):
    """SB3 dumps its logger only inside the training loop, so the final
    atlas metrics and image recorded at training end must be flushed by the
    callback itself to reach TensorBoard."""
    vec_env = DummyVecEnv([AtlasStubEnv])
    try:
        callback = make_atlas_callback(vec_env, tmp_path, atlas_image_interval=100)
        writer = CapturingWriter()
        callback.model.logger = Logger(folder=None, output_formats=[writer])
        vec_env.env_method("queue", _full_patch(-1, seed=1), indices=[0])

        callback._on_training_end()

        atlas_dir = tmp_path / "env_data" / "atlas"
        assert (atlas_dir / "atlas.png").exists()
        assert (atlas_dir / "area_0.png").exists()
        assert len(writer.dumps) == 1
        _, written = writer.dumps[0]
        assert written["env_stats/areas_total"] == 1
        assert written["env_stats/territory_px_total"] == 144 * 160
        assert isinstance(written["env_stats/atlas"], Image)
    finally:
        vec_env.close()
