import json
import os
import time
import traceback

from tqdm import tqdm
import multiprocessing as mp
from omegaconf import OmegaConf

from .configs import Config, get_algorithm_class, build_config
from .mcts import serialize_node


def _config_dict_to_config(config_dict: dict) -> Config:
    """Reconstruct a Config dataclass from a plain dict (Enum values as strings)."""
    base = OmegaConf.structured(Config)
    override = OmegaConf.create(config_dict)
    merged = OmegaConf.merge(base, override)
    OmegaConf.resolve(merged)
    return OmegaConf.to_object(merged)


def run_env(
    config,
    env_id: str,
    arg3=None,
):
    """Run algorithm on a single environment.

    Supports two calling conventions:
    1. Multi-process data collection:
       run_env(config_dict: dict, env_id: str, algorithm_name: str)
       -> returns tree_dict
    2. Online rollout/validation (with vLLM engine):
       run_env(config: Config, env_id: str, engine: LLM)
       -> returns tree_dict
    """
    try:
        if isinstance(config, Config):
            algorithm_name = config.method.algorithm.value
            engine = arg3
        else:
            config = _config_dict_to_config(config)
            algorithm_name = arg3
            engine = None

        algorithm_cls = get_algorithm_class(algorithm_name)
        solver = algorithm_cls(config, engine=engine)

        env_node = solver.run(env_id=env_id)

        node_list = serialize_node(env_node)
        tree_dict = {"path": env_id, "node": node_list}

        return tree_dict
    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}"
        print(f"[run_env ERROR] env={env_id} {error_msg}", flush=True)
        traceback.print_exc()
        error_result = {"path": env_id, "node": [], "_error": error_msg}
        return error_result


def _run_env_star(args):
    """Helper to unpack tuple arguments for imap_unordered."""
    return run_env(*args)


def build_tree_multiprocess(config: Config, use_swanlab: bool = True):
    save_path = config.method.save_path
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    tree_save_path = save_path

    log_path = getattr(config.method, "log_path", None)
    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

    existing_tree = set()
    completed_count = 0
    if not config.env.restart:
        if os.path.exists(tree_save_path):
            with open(tree_save_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        if isinstance(data, dict):
                            existing_tree.add(data.get("path", ""))
                        elif isinstance(data, list) and len(data) > 0:
                            existing_tree.add(data[0].get("env_id", ""))
                    except json.JSONDecodeError:
                        continue
       
        completed_count = len(existing_tree)

    env_paths = []
    for env_id in config.env.env_paths:
        if env_id in existing_tree:
            continue
        env_paths.append(env_id)

    if not env_paths:
        print(f"[build_tree_multiprocess] all {len(config.env.env_paths)} envs already done, nothing to run.")
        return tree_save_path

    workers = min(getattr(config.algo, "workers", 1) or 1, len(env_paths))
    algorithm_name = config.method.algorithm.value
    from .swanlab_monitor import _to_serializable
    config_structured = OmegaConf.structured(config)
    config_dict = _to_serializable(config_structured)

    print(f"[build_tree_multiprocess] algorithm={algorithm_name} workers={workers} "
          f"envs={len(env_paths)} save_path={save_path}")

    monitor = None
    if use_swanlab:
        try:
            from .swanlab_monitor import TreeSearchMonitor
            log_interval = max(1, min(10, len(env_paths) // 100))
            monitor = TreeSearchMonitor(
                config=config,
                project_name="bgts-data-generation",
                total_tasks=len(env_paths),
                log_interval=log_interval,
            )
        except Exception as e:
            print(f"[build_tree_multiprocess] Failed to initialize SwanLab monitor: {e}")
            import traceback
            traceback.print_exc()
            monitor = None

    start_time = time.time()
    time_record = []
    error_count = 0

    tasks = [(config_dict, env_id, algorithm_name) for env_id in env_paths]

    tree_f = open(tree_save_path, "a", encoding="utf-8")
    try:
        with mp.Pool(processes=workers) as pool:
            results_iter = pool.imap_unordered(_run_env_star, tasks)
            for idx, tree_dict in enumerate(tqdm(
                results_iter, total=len(tasks), ncols=80
            )):
                env_id = tree_dict.get("path", "")
                node_list = tree_dict.get("node", [])
                is_error = tree_dict.get("_error") is not None

                if is_error:
                    error_count += 1
                    tqdm.write(f"  [ERROR skipped] {env_id}: {tree_dict['_error']}")
                else:
                    tree_f.write(json.dumps(tree_dict, ensure_ascii=False) + "\n")
                    tree_f.flush()

                global_idx = completed_count + idx
                if (global_idx + 1) % 50 == 0:
                    time_record.append((global_idx + 1 - completed_count, time.time() - start_time))

                if monitor is not None:
                    monitor.log_task_result(
                        task_idx=global_idx,
                        env_id=env_id,
                        tree_nodes=node_list if not is_error else [],
                        is_error=is_error,
                    )
    finally:
        tree_f.close()

    if error_count > 0:
        print(f"[build_tree_multiprocess] WARNING: {error_count}/{len(tasks)} tasks failed with errors")

    time_record.append((len(env_paths), time.time() - start_time))

    if log_path:
        try:
            with open(log_path, "w") as f:
                f.write(json.dumps(time_record, indent=4))
        except Exception as e:
            print(f"[build_tree_multiprocess] Failed to write timing log: {e}")

    if monitor is not None:
        monitor.log_dataset_file(tree_save_path, dataset_name="tree_jsonl")
        monitor.finish()

    print(f"[build_tree_multiprocess] done. tree -> {tree_save_path}")
    return tree_save_path


if __name__ == "__main__":
    import sys
    use_swanlab = True
    remaining_args = []
    for arg in sys.argv[1:]:
        if arg == "--no_swanlab":
            use_swanlab = False
        else:
            remaining_args.append(arg)

    old_argv = sys.argv
    sys.argv = [old_argv[0]] + remaining_args
    try:
        config = build_config()
    finally:
        sys.argv = old_argv

    build_tree_multiprocess(config, use_swanlab=use_swanlab)
