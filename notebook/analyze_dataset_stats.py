#!/usr/bin/env python3
"""
分析数据集统计信息：
1. 原始jsonl树文件的数量
2. 筛选后parquet训练文件的数量
3. 按GRPO/SFT数据构建逻辑进行详细分析
"""
import json
import sys
import os
from collections import defaultdict

def count_jsonl(path):
    """统计jsonl文件的行数（即原始树的数量）"""
    count = 0
    success_count = 0
    fail_count = 0
    total_nodes = 0
    
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            count += 1
            data = json.loads(line)
            nodes = data.get("node", [])
            total_nodes += len(nodes)
            
            # 检查根节点是否成功
            if nodes:
                root = nodes[0]
                reward_sum = sum(root.get("reward", [0]))
                if reward_sum > 0:
                    success_count += 1
                else:
                    fail_count += 1
    
    return {
        "total_trees": count,
        "success_trees": success_count,
        "fail_trees": fail_count,
        "total_nodes": total_nodes,
        "avg_nodes_per_tree": total_nodes / count if count > 0 else 0
    }

def count_parquet(path):
    """统计parquet文件的行数（即训练数据条数）"""
    import pandas as pd
    df = pd.read_parquet(path)
    
    # 检查是否有rollout列（GRPO格式）
    has_rollout = "rollout" in df.columns
    
    rollout_counts = []
    if has_rollout:
        for idx, row in df.iterrows():
            try:
                rollout_data = json.loads(row["rollout"])
                rollout_counts.append(len(rollout_data))
            except:
                rollout_counts.append(0)
    
    return {
        "total_samples": len(df),
        "columns": list(df.columns),
        "has_rollout": has_rollout,
        "avg_rollouts": sum(rollout_counts)/len(rollout_counts) if rollout_counts else 0,
        "min_rollouts": min(rollout_counts) if rollout_counts else 0,
        "max_rollouts": max(rollout_counts) if rollout_counts else 0,
    }

def main():
    jsonl_path = "datas/alfworld-beam_search-1000-20260801_064124.jsonl"
    parquet_path = "dataset/alfworld/20260801_132830/train.parquet"
    
    if len(sys.argv) >= 3:
        jsonl_path = sys.argv[1]
        parquet_path = sys.argv[2]
    
    print("=" * 60)
    print("数据集统计分析")
    print("=" * 60)
    
    # 统计原始jsonl
    print(f"\n[1] 原始树搜索文件: {jsonl_path}")
    if os.path.exists(jsonl_path):
        jsonl_stats = count_jsonl(jsonl_path)
        print(f"  - 原始树数量 (total_trees): {jsonl_stats['total_trees']}")
        print(f"  - 成功完成任务的树: {jsonl_stats['success_trees']}")
        print(f"  - 失败的树: {jsonl_stats['fail_trees']}")
        print(f"  - 总节点数: {jsonl_stats['total_nodes']}")
        print(f"  - 平均每棵树节点数: {jsonl_stats['avg_nodes_per_tree']:.1f}")
    else:
        print(f"  文件不存在!")
        jsonl_stats = None
    
    # 统计parquet
    print(f"\n[2] 训练数据文件: {parquet_path}")
    if os.path.exists(parquet_path):
        parquet_stats = count_parquet(parquet_path)
        print(f"  - 训练样本数量: {parquet_stats['total_samples']}")
        print(f"  - 数据列: {parquet_stats['columns']}")
        print(f"  - GRPO格式(含rollout): {parquet_stats['has_rollout']}")
        if parquet_stats['has_rollout']:
            print(f"  - 平均rollout数: {parquet_stats['avg_rollouts']:.1f}")
            print(f"  - rollout数范围: {parquet_stats['min_rollouts']} ~ {parquet_stats['max_rollouts']}")
    else:
        print(f"  文件不存在!")
        parquet_stats = None
    
    # 对比总结
    print(f"\n" + "=" * 60)
    print("数据筛选总结")
    print("=" * 60)
    
    if jsonl_stats and parquet_stats:
        raw = jsonl_stats['total_trees']
        trained = parquet_stats['total_samples']
        print(f"原始树数量: {raw}")
        print(f"筛选后训练样本数: {trained}")
        print(f"保留比例: {trained/raw*100:.2f}%")
        print(f"过滤掉: {raw - trained} 个树的相关数据")
    
    print(f"\n[筛选逻辑说明 - 来自build_dataset.py]")
    print(f"1. GRPO模式 (select_grpo_data):")
    print(f"   - 计算每个节点的期望分数 (compute_expect_score)")
    print(f"   - 递归遍历树，选择满足条件的节点：")
    print(f"     * 子节点数量 >= min_child (config.algo.max_child)")
    print(f"     * 子节点reward标准差 >= min_std (config.dataset.min_std)")
    print(f"   - 从选中节点的子节点生成rollout数据")
    print(f"2. filtrate去重:")
    print(f"   - 基于完整JSON序列化进行去重")
    print(f"3. 注意: 一棵原始树可能生成多条训练样本")

if __name__ == '__main__':
    main()
