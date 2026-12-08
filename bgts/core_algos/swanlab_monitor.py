import os
import time
from typing import Optional, Any

from omegaconf import OmegaConf, DictConfig


def _is_package_available(pkg: str) -> bool:
    try:
        __import__(pkg)
        return True
    except ImportError:
        return False


def _to_serializable(obj):
    """Convert config object to a JSON-serializable dict, resolving Enums to their values."""
    if isinstance(obj, DictConfig):
        obj = OmegaConf.to_container(obj, resolve=True)
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(v) for v in obj]
    if hasattr(obj, "value"):
        return obj.value
    return obj


if _is_package_available("swanlab"):
    import swanlab


class TreeSearchMonitor:
    def __init__(
        self,
        config: Any,
        project_name: str = "bgts-data-generation",
        experiment_name: Optional[str] = None,
        mode: str = "cloud",
        log_interval: int = 5,
        total_tasks: Optional[int] = None,
    ):
        self.config = config
        self.start_time = time.time()
        self.total_processed = 0
        self.empty_count = 0
        self.error_count = 0
        self.success_count = 0
        self.total_nodes = 0
        self.max_depth_reached = 0
        self.stop_reasons = {}
        self.reward_sum = 0.0
        self.log_interval = max(1, log_interval)

        algo_name = config.method.algorithm.value if hasattr(config.method.algorithm, 'value') else str(config.method.algorithm)
        env_name = config.method.env_name.value if hasattr(config.method.env_name, 'value') else str(config.method.env_name)
        self.total_tasks = total_tasks if total_tasks is not None else len(config.env.env_paths)

        if experiment_name is None:
            experiment_name = f"{algo_name}_{env_name}_beam{config.algo.beam_size}_child{config.algo.max_child}_sims{config.algo.max_simulations}"

        swanlab_key = os.getenv("SWANLAB_API_KEY")
        swanlab_dir = os.getenv("SWANLAB_DIR", "swanlab_log")
        swanlab_mode = os.getenv("SWANLAB_MODE", mode)
        if swanlab_key:
            swanlab.login(swanlab_key)

        config_dict = _to_serializable(OmegaConf.structured(config))
        swanlab.init(
            project=project_name,
            experiment_name=experiment_name,
            config={
                "pipeline": "data_generation_tree_search",
                "algorithm": algo_name,
                "env_name": env_name,
                "task_num": self.total_tasks,
                "beam_size": config.algo.beam_size,
                "group_size": config.algo.max_child,
                "max_child": config.algo.max_child,
                "max_simulations": config.algo.max_simulations,
                "max_depth": config.algo.max_depth,
                "workers": config.algo.workers,
                "model_name": config.model.model_name,
                "temperature": config.model.temperature,
                "save_path": config.method.save_path,
                **config_dict,
            },
            logdir=swanlab_dir,
            mode=swanlab_mode,
        )

    def log_task_result(self, task_idx: int, env_id: str, tree_nodes: list, is_error: bool = False):
        self.total_processed += 1
        if is_error:
            self.error_count += 1
            self.empty_count += 1
            if self.total_processed % self.log_interval == 0 or self.total_processed == self.total_tasks:
                self._log_progress()
            return
        if not tree_nodes:
            self.empty_count += 1
            # Still log progress even for empty results
            if self.total_processed % self.log_interval == 0 or self.total_processed == self.total_tasks:
                self._log_progress()
            return

        # tree_nodes is a flat list of node dicts from serialize_node.
        # Index 0 is the root node (id=1).
        total_nodes = len(tree_nodes)
        self.total_nodes += total_nodes

        terminal_count = 0
        complete_count = 0
        stop_error_count = 0
        duplicate_count = 0
        max_depth_count = 0
        max_depth = 0
        best_reward = 0.0
        all_rewards = []
        q_values = []
        visits_list = []

        for node in tree_nodes:
            depth = node.get("depth", 0)
            max_depth = max(max_depth, depth)

            visits = node.get("visits", 0)
            visits_list.append(visits)
            q_val = node.get("q_value", 0)
            if visits > 0:
                q_values.append(q_val / visits)

            node_rewards = node.get("reward", [])
            if node_rewards:
                all_rewards.extend([r for r in node_rewards if isinstance(r, (int, float))])

            if node.get("terminal", False):
                terminal_count += 1
                stop_reason = node.get("stop_reason", "") or ""
                self.stop_reasons[stop_reason] = self.stop_reasons.get(stop_reason, 0) + 1

                last_reward = node_rewards[-1] if node_rewards else 0
                if stop_reason == "complete":
                    complete_count += 1
                    if last_reward > best_reward:
                        best_reward = last_reward
                elif "error" in stop_reason:
                    stop_error_count += 1
                elif "duplicate" in stop_reason:
                    duplicate_count += 1
                elif "max depth" in stop_reason:
                    max_depth_count += 1

        self.max_depth_reached = max(self.max_depth_reached, max_depth)

        success = 1 if best_reward > 0 else 0
        self.success_count += success
        self.reward_sum += best_reward

        # Only log to swanlab every log_interval tasks, or on the last task
        if self.total_processed % self.log_interval != 0 and self.total_processed != self.total_tasks:
            return

        total_seen = self.total_processed
        success_rate = self.success_count / total_seen
        avg_reward = self.reward_sum / total_seen

        elapsed = time.time() - self.start_time
        tasks_per_sec = total_seen / elapsed if elapsed > 0 else 0
        remaining_tasks = self.total_tasks - total_seen
        eta_sec = remaining_tasks / tasks_per_sec if tasks_per_sec > 0 else 0
        percent = (total_seen / self.total_tasks) * 100 if self.total_tasks > 0 else 0

        metrics = {
            # Progress metrics (always visible)
            "progress/completed": total_seen,
            "progress/total": self.total_tasks,
            "progress/percent": percent,
            "progress/eta_hours": eta_sec / 3600,
            "progress/speed_tasks_per_hour": tasks_per_sec * 3600,
            "progress/elapsed_hours": elapsed / 3600,
            # Quality metrics (running cumulative)
            "search/success_rate": success_rate,
            "search/avg_reward": avg_reward,
            "search/avg_nodes_per_task": self.total_nodes / total_seen,
            "search/max_depth_reached": self.max_depth_reached,
            "search/empty_tasks": self.empty_count,
            "search/error_tasks": self.error_count,
            # Per-task detail (of the current task)
            "search/task_success": success,
            "search/final_reward": best_reward,
            "search/nodes_count": total_nodes,
            "search/tree_depth": max_depth,
            "search/stop_error_count": stop_error_count,
        }

        if all_rewards:
            nonzero = [r for r in all_rewards if r != 0]
            if nonzero:
                metrics["search/avg_nonzero_reward"] = sum(nonzero) / len(nonzero)
            metrics["search/reward_mean"] = sum(all_rewards) / len(all_rewards)
            metrics["search/reward_max"] = max(all_rewards)
            metrics["search/reward_min"] = min(all_rewards)

        if q_values:
            metrics["node/avg_q_value"] = sum(q_values) / len(q_values)
            metrics["node/max_q_value"] = max(q_values)

        if visits_list:
            metrics["node/avg_visits"] = sum(visits_list) / len(visits_list)
            metrics["node/max_visits"] = max(visits_list)

        # Best-first tree search specific
        root = tree_nodes[0] if tree_nodes else {}
        if root.get("best_first_best_value") is not None:
            metrics["bfts/best_value"] = root.get("best_first_best_value", 0)
            metrics["bfts/evaluations_count"] = root.get("best_first_evaluations", 0)

        swanlab.log(metrics, step=self.total_processed)

    def _log_progress(self):
        """Log only progress metrics for empty/skipped tasks."""
        elapsed = time.time() - self.start_time
        total_seen = self.total_processed
        tasks_per_sec = total_seen / elapsed if elapsed > 0 else 0
        remaining_tasks = self.total_tasks - total_seen
        eta_sec = remaining_tasks / tasks_per_sec if tasks_per_sec > 0 else 0
        percent = (total_seen / self.total_tasks) * 100 if self.total_tasks > 0 else 0

        metrics = {
            "progress/completed": total_seen,
            "progress/total": self.total_tasks,
            "progress/percent": percent,
            "progress/eta_hours": eta_sec / 3600,
            "progress/speed_tasks_per_hour": tasks_per_sec * 3600,
            "progress/elapsed_hours": elapsed / 3600,
            "search/empty_tasks": self.empty_count,
            "search/error_tasks": self.error_count,
        }
        swanlab.log(metrics, step=self.total_processed)

    def log_dataset_file(self, file_path: str, dataset_name: str = "dataset"):
        if not os.path.exists(file_path):
            print(f"[SwanLab Monitor] File not found (skipping upload): {file_path}")
            return

        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        swanlab.log({f"dataset/{dataset_name}_size_mb": file_size_mb})

        try:
            swanlab.save(file_path)
            print(f"[SwanLab Monitor] Uploaded file to SwanLab: {file_path} ({file_size_mb:.2f} MB)")
        except Exception as e:
            print(f"[SwanLab Monitor] Failed to save file {file_path}: {e}")

    def finish(self):
        elapsed = time.time() - self.start_time
        total_tasks = self.total_processed

        summary = {
            "summary/total_tasks": total_tasks,
            "summary/empty_tasks": self.empty_count,
            "summary/error_tasks": self.error_count,
            "summary/total_success": self.success_count,
            "summary/success_rate": self.success_count / max(total_tasks, 1),
            "summary/avg_reward": self.reward_sum / max(total_tasks, 1),
            "summary/total_nodes": self.total_nodes,
            "summary/max_depth": self.max_depth_reached,
            "summary/total_time_hours": elapsed / 3600,
        }
        for reason, count in self.stop_reasons.items():
            safe_key = (reason or "unknown").replace(" ", "_")
            summary[f"summary/stop_{safe_key}"] = count

        swanlab.log(summary)
        swanlab.finish()


class DatasetBuildMonitor:
    def __init__(
        self,
        config: Any,
        raw_data_path: str,
        save_path: str,
        project_name: str = "bgts-dataset-build",
        experiment_name: Optional[str] = None,
        mode: str = "cloud",
    ):
        self.config = config
        self.start_time = time.time()
        self.save_path = save_path

        build_method = config.dataset.build_method.value if hasattr(config.dataset.build_method, 'value') else str(config.dataset.build_method)
        env_name = config.method.env_name.value if hasattr(config.method.env_name, 'value') else str(config.method.env_name)
        algo_name = config.method.algorithm.value if hasattr(config.method.algorithm, 'value') else str(config.method.algorithm)

        if experiment_name is None:
            experiment_name = f"{build_method}_{env_name}_from_{algo_name}"

        swanlab_key = os.getenv("SWANLAB_API_KEY")
        swanlab_dir = os.getenv("SWANLAB_DIR", "swanlab_log")
        swanlab_mode = os.getenv("SWANLAB_MODE", mode)
        if swanlab_key:
            swanlab.login(swanlab_key)

        config_dict = _to_serializable(OmegaConf.structured(config))
        swanlab.init(
            project=project_name,
            experiment_name=experiment_name,
            config={
                "pipeline": "dataset_build",
                "build_method": build_method,
                "env_name": env_name,
                "algorithm": algo_name,
                "algorithm_used": algo_name,
                "beam_size": config.algo.beam_size,
                "max_child": config.algo.max_child,
                "group_size": config.algo.max_child,
                "min_std": config.dataset.min_std,
                "max_trail": config.dataset.max_trail,
                "raw_data_path": raw_data_path,
                "save_path": save_path,
                **config_dict,
            },
            logdir=swanlab_dir,
            mode=swanlab_mode,
        )

    def log_build_result(self, raw_data_count: int, dataset_count: int, filtered_count: int = 0):
        elapsed = time.time() - self.start_time
        metrics = {
            "dataset/raw_trees": raw_data_count,
            "dataset/output_samples": dataset_count,
            "dataset/filtered_samples": filtered_count,
            "dataset/retention_rate": dataset_count / max(raw_data_count, 1),
            "dataset/build_time_seconds": elapsed,
        }
        swanlab.log(metrics)

    def log_dataset_file(self):
        if os.path.exists(self.save_path):
            file_size_mb = os.path.getsize(self.save_path) / (1024 * 1024)
            swanlab.log({"dataset/output_file_size_mb": file_size_mb})
            try:
                swanlab.save(self.save_path)
                print(f"[SwanLab Monitor] Uploaded dataset to SwanLab: {self.save_path} ({file_size_mb:.2f} MB)")
            except Exception as e:
                print(f"[SwanLab Monitor] Failed to save dataset file: {e}")

    def finish(self, dataset_count: int):
        self.log_dataset_file()
        swanlab.log({"summary/final_dataset_size": dataset_count})
        swanlab.finish()
