from collections import Counter
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Image
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from area_mapping.global_atlas import GlobalAtlas
from area_mapping.render import fit_for_logging, render_grid, save_atlas
import logging
import numpy as np

logger = logging.getLogger(__name__)

def merge_visit_count_deltas(global_counts, deltas):
    """
    Merges one or more worker-local visit-count deltas into a global
    visit-count table.

    Each delta represents a single worker's counts incremented since its
    last sync (see PokemonRedEnv.pop_visit_count_delta). A given state is
    only ever incremented, between two syncs, by the worker(s) that
    actually observed it during that interval, so when a key appears in
    more than one delta (or already exists in global_counts) the counts
    represent independent new observations and are summed together, not
    deduplicated.

    This is pure and standalone -- it doesn't touch any vectorized-env
    machinery -- so it can be unit tested directly against plain dicts.

    Args:
        global_counts: the current global visit-count table. Not mutated.
        deltas: an iterable of per-worker delta dicts (state hash -> count
            increment observed since that worker's last sync).

    Returns:
        A new Counter: global_counts with every delta's counts added in.
        Returned as a Counter, not a plain dict -- this value gets pushed
        back onto each worker's `visit_counts` via
        VecEnv.env_method("set_visit_counts", ...), and
        PokemonRedEnv.calculate_fitness relies on Counter's zero-default
        behavior (`self.visit_counts[key] += 1`) for keys it hasn't seen
        yet; downgrading to a plain dict here would KeyError on that line
        the next time a worker visits a genuinely new state.
    """
    merged = Counter(global_counts)
    for delta in deltas:
        merged.update(delta)
    return merged


def sync_visit_counts(vec_env, global_counts):
    """
    Runs one pull/merge/push visit-count sync round across every worker in
    a vectorized environment.

    Pulls each worker's local delta via env_method("pop_visit_count_delta")
    (all workers, not just index 0). If every worker's delta is empty (no
    new states since the last sync), every local table already matches
    global_counts from the previous round, so the merge and the
    full-table env_method broadcast are skipped -- that broadcast cost
    grows with the number of distinct states found so far, and paying it
    when nothing changed is pure waste. Otherwise, merges the deltas into
    global_counts with merge_visit_count_deltas, then broadcasts a copy of
    the resulting global table to every worker via
    env_method("set_visit_counts", ...) so each worker's local table
    converges on the shared baseline.

    A distinct Counter copy is set per worker rather than sharing one
    object across the broadcast: under DummyVecEnv, all workers run in
    this same process, so pushing the same mutable object to every
    worker (and global_counts itself) would let every worker's subsequent
    local increments double-count directly into global_counts, silently
    inflating visit counts further with every sync. SubprocVecEnv doesn't
    have this problem (each worker is a separate process, so env_method's
    pickling already copies the value), but the fix must hold for both.

    The broadcast uses VecEnv.env_method("set_visit_counts", ...) rather
    than VecEnv.set_attr("visit_counts", ...): set_attr does a plain
    setattr on whatever object each VecEnv slot holds, while env_method
    resolves through Gymnasium's Wrapper.get_wrapper_attr, which reaches
    the wrapped PokemonRedEnv instance correctly even when a gym.make()
    wrapper sits in front of it. set_attr would silently shadow the
    attribute on the outer wrapper instead.

    Args:
        vec_env: a VecEnv-like object (DummyVecEnv, SubprocVecEnv, or a
            duck-typed stub for testing) exposing env_method.
        global_counts: the current global visit-count table.

    Returns:
        The updated global visit-count table (also pushed to every
        worker, unless no worker had anything new to report). Never the
        same object as any worker's local table.
    """
    deltas = vec_env.env_method("pop_visit_count_delta")
    if not any(deltas):
        return global_counts
    merged = merge_visit_count_deltas(global_counts, deltas)
    for i in range(vec_env.num_envs):
        vec_env.env_method("set_visit_counts", Counter(merged), indices=[i])
    return merged


def sync_atlas(vec_env, global_atlas):
    """
    Runs one pull/merge/push round of the cross-worker area atlas sync.

    Pulls every worker's area-map patches not yet synced
    (PokemonRedEnv.pending_atlas_patches), merges them into global_atlas
    (assigning global area ids and fusing areas that turn out to be one
    place), and pushes each worker its own AtlasUpdate
    (PokemonRedEnv.apply_atlas_update) so every worker's maps converge on
    the shared atlas. Mirrors sync_visit_counts: when no worker painted
    anything, the push is skipped entirely.

    A worker marks its patches synced only when its update arrives, so if
    the merge raises, every worker offers the same territory (plus anything
    newer) again at the next sync instead of losing it.

    Each worker receives its update through its own env_method call, so
    under DummyVecEnv no two workers are handed the same mutable object;
    workers only read the patch arrays inside an update and never keep
    references to them.

    Args:
        vec_env: a VecEnv-like object exposing env_method and num_envs.
        global_atlas: the area_mapping.global_atlas.GlobalAtlas to merge
            into. Mutated in place.

    Returns:
        The merge's MergeStats.
    """
    worker_patches = vec_env.env_method("pending_atlas_patches")
    updates, stats = global_atlas.merge(worker_patches)
    if any(worker_patches):
        for i in range(vec_env.num_envs):
            vec_env.env_method("apply_atlas_update", updates[i], indices=[i])
    return stats


def calculate_values(info):
    sum_dict = {}
    count_dict = {}
    distrib_dict = {}
    scalar_list = []

    for dict in info:
        del dict["TimeLimit.truncated"]
        scalar_dict = {}
        for k, v in dict.items():
            if isinstance(v, (int, float)): 
                sum_dict[k] = sum_dict.get(k, 0) + v
                count_dict[k] = count_dict.get(k, 0) + 1
                distrib_dict.setdefault(k, []).append(v)
                scalar_dict[dict["steps"]] = dict[k] if k != "steps" else None
        if scalar_dict:
            scalar_list.append(scalar_dict)

    mean_dict = {}
    for k in sum_dict:
        mean_dict[k] = sum_dict[k] / count_dict[k]
        distrib_dict[k] = np.array(distrib_dict[k])

    return scalar_list, mean_dict, distrib_dict


class TensorBoardCallback(BaseCallback):
    def __init__(
        self,
        log_dir,
        verbose: int = 0,
        sync_interval: int = 1,
        atlas_image_interval: int = 10,
        env_data_directory=None,
    ):
        super().__init__(verbose)
        self.log_dir = log_dir
        self.writer = None
        # How many rollouts to wait between cross-worker syncs (visit
        # counts and the area atlas). Named and tunable independently of
        # PPO's n_steps -- see sync_visit_counts / _on_rollout_end.
        self.sync_interval = sync_interval
        self._rollouts_since_sync = 0
        self.global_visit_counts = {}

        # How many rollouts to wait between logging an image of the atlas.
        # Rendering every area costs more than the patch merge, so it runs
        # on its own, sparser cadence.
        self.atlas_image_interval = atlas_image_interval
        self._rollouts_since_atlas_image = 0
        # Root directory of this run's data; the final atlas is saved in
        # its "atlas" subdirectory.
        self.env_data_directory = env_data_directory
        self.global_atlas = None

    def _on_training_start(self) -> None:
        if self.verbose >= 1:
            print(f"Logging with TensorBoard to {self.log_dir}")
        if self.writer is None:
            self.writer = SummaryWriter(log_dir=Path(self.log_dir))

    def _on_step(self) -> bool:
        truncated = self.training_env.env_method("pre_truncated_check", indices=[0])[0]
        if self.verbose > 1:
            print(f"Truncated check: {truncated}")

        if truncated:
            info = self.training_env.get_attr("info")
            if self.verbose > 1:
                print(f"Info: {info}")
            final_info = [stat[-1] for stat in info]
            _, mean, distributions = calculate_values(final_info)
            # for scalar in scalars:
            #     for key, val in scalar.items():
            #         self.writer.add_scalar(f"env_stats/{key}", val, self.n_calls)

            if self.verbose > 1:
                print("Recording environment mean stats:", mean)
            for key, val in mean.items():
                self.logger.record(f"env_stats/{key}", val)

            if self.verbose > 1:
                print("Recording environment distribution stats:", distributions)
            for key, distrib in distributions.items():
                self.writer.add_histogram(f"env_stats_distribs/{key}", distrib, self.n_calls)
                self.logger.record(f"env_stats_max/{key}", max(distrib))
        return True

    def _on_training_end(self) -> None:
        if self.verbose > 1:
            print(f"Ending training with TensorBoard to {self.log_dir}")
        self._sync_atlas()
        self._log_atlas_image()
        self._save_atlas()
        try:
            self.logger.dump(self.num_timesteps)
        except Exception:
            logger.exception("Writing the final training logs failed")
        if self.writer:
            self.writer.close()

    def _on_rollout_start(self) -> None:
        pass

    def _on_rollout_end(self) -> None:
        self._rollouts_since_sync += 1
        if self._rollouts_since_sync >= self.sync_interval:
            self._rollouts_since_sync = 0
            distinct_before = len(self.global_visit_counts)
            self.global_visit_counts = sync_visit_counts(
                self.training_env, self.global_visit_counts
            )
            distinct_after = len(self.global_visit_counts)
            self.logger.record("env_stats/distinct_states_total", distinct_after)
            self.logger.record(
                "env_stats/distinct_states_new", distinct_after - distinct_before
            )
            self._sync_atlas()

        self._rollouts_since_atlas_image += 1
        if self._rollouts_since_atlas_image >= self.atlas_image_interval:
            self._rollouts_since_atlas_image = 0
            self._log_atlas_image()

    def _ensure_global_atlas(self):
        if self.global_atlas is None:
            screen_space = self.training_env.observation_space["screen"]
            self.global_atlas = GlobalAtlas(screen_space.shape)
        return self.global_atlas

    def _sync_atlas(self) -> None:
        """
        Merges every worker's new area-map patches into the global atlas,
        pushes the result back, and logs area and territory totals. Any
        failure here is logged and skipped rather than allowed to stop
        training: until a later sync succeeds, workers just keep earning
        territory reward against their own maps.
        """
        try:
            stats = sync_atlas(self.training_env, self._ensure_global_atlas())
        except Exception:
            logger.exception("Area atlas sync failed; skipping this round")
            return
        self.logger.record("env_stats/areas_total", stats.areas_total)
        self.logger.record("env_stats/areas_new", stats.areas_new)
        self.logger.record("env_stats/areas_fused", stats.areas_fused)
        self.logger.record("env_stats/territory_px_total", stats.known_pixels)

    def _log_atlas_image(self) -> None:
        if self.global_atlas is None:
            return
        try:
            grid = render_grid(self.global_atlas.areas)
        except Exception:
            logger.exception("Rendering the area atlas failed; skipping this image")
            return
        if grid is not None:
            # SB3's stdout and log writers cannot render images and raise
            # if asked to; TensorBoard is the only destination.
            self.logger.record(
                "env_stats/atlas", Image(fit_for_logging(grid), "HW"), exclude=("stdout", "log")
            )

    def _save_atlas(self) -> None:
        if self.global_atlas is None or self.env_data_directory is None:
            return
        try:
            save_atlas(self.global_atlas.areas, Path(self.env_data_directory) / "atlas")
        except Exception:
            logger.exception("Saving the area atlas failed")
