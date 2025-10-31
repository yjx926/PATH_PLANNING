#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
悬停点缓存加载器
从预计算的JSON文件加载悬停点信息和距离矩阵
"""

import json
import os
from BaseClass.CalMod import Loc


class HoverPointCache:
    """悬停点缓存数据结构（使用ID索引）"""
    
    def __init__(self, hover_points, distance_cache, config):
        """
        Args:
            hover_points: 悬停点列表，每个元素包含 {id, position, covered_nodes}
            distance_cache: 基于ID的距离缓存字典 {"-1,0": distance, "0,1": distance}
                           -1 代表起点，其他为悬停点ID
            config: 配置信息 {obstacle_clearance, speed, cost_metric, map_size, uav_start_position}
        """
        self.hover_points = hover_points
        self.distance_cache = distance_cache  # 新格式：基于ID的缓存
        self.config = config
        
        # 构建悬停点索引
        self.hover_point_by_id = {hp['id']: hp for hp in hover_points}
        
        # 构建节点到悬停点的映射
        self.node_to_hover_point = {}
        for hp in hover_points:
            for node_id in hp['covered_nodes']:
                self.node_to_hover_point[node_id] = hp['id']
        
        # 保存UAV起点位置（用于可视化等）
        if 'uav_start_position' in config:
            start_pos = config['uav_start_position']
            self.uav_start_position = Loc(start_pos['x'], start_pos['y'], start_pos['z'])
        else:
            self.uav_start_position = None
        
        # 起点ID常量
        self.START_ID = -1
    
    def get_distance(self, id1, id2):
        """基于ID获取两点之间的距离
        
        Args:
            id1: 起点ID (-1) 或 悬停点ID (int >= 0)
            id2: 起点ID (-1) 或 悬停点ID (int >= 0)
            
        Returns:
            float: 距离/时间，如果不可达返回None
            
        Examples:
            get_distance(-1, 0)  # 起点到悬停点0
            get_distance(0, 1)   # 悬停点0到悬停点1
            get_distance(1, -1)  # 悬停点1返回起点
        """
        # 确保id1, id2都是整数
        if not isinstance(id1, int) or not isinstance(id2, int):
            return None
        
        # 构建缓存键（对称查询，使用更小的ID在前）
        if id1 < id2:
            key1 = f"{id1},{id2}"
            key2 = f"{id2},{id1}"
        else:
            key1 = f"{id2},{id1}"
            key2 = f"{id1},{id2}"
        
        # 查找缓存
        if key1 in self.distance_cache:
            return self.distance_cache[key1]
        elif key2 in self.distance_cache:
            return self.distance_cache[key2]
        else:
            return None
    
    def get_hover_point_position(self, hp_id):
        """获取悬停点位置（Loc对象）
        
        Args:
            hp_id: 悬停点ID
            
        Returns:
            Loc: 悬停点位置
        """
        hp = self.hover_point_by_id.get(hp_id)
        if hp is None:
            return None
        
        pos = hp['position']
        return Loc(pos['x'], pos['y'], pos['z'])
    
    def get_covered_nodes(self, hp_id):
        """获取悬停点覆盖的节点ID列表
        
        Args:
            hp_id: 悬停点ID
            
        Returns:
            list: 节点ID列表
        """
        hp = self.hover_point_by_id.get(hp_id)
        if hp is None:
            return []
        return hp['covered_nodes']
    
    def get_hover_point_for_node(self, node_id):
        """获取覆盖某个节点的悬停点ID
        
        Args:
            node_id: 节点ID
            
        Returns:
            int: 悬停点ID，如果节点未被覆盖返回None
        """
        return self.node_to_hover_point.get(node_id)
    
    def get_all_hover_point_ids(self):
        """获取所有悬停点ID列表"""
        return [hp['id'] for hp in self.hover_points]
    
    def __len__(self):
        """返回悬停点数量"""
        return len(self.hover_points)
    
    def __repr__(self):
        return (f"HoverPointCache({len(self.hover_points)} hover points, "
                f"{len(self.distance_cache)} distance entries)")


class HoverCacheLoader:
    """悬停点缓存加载器"""
    
    @staticmethod
    def load(cache_file='config/hover_point_distance_cache.json', verbose=True):
        """加载悬停点缓存文件
        
        Args:
            cache_file: JSON缓存文件路径
            verbose: 是否打印详细信息
            
        Returns:
            HoverPointCache: 缓存对象
            
        Raises:
            FileNotFoundError: 缓存文件不存在
            ValueError: 文件格式错误
        """
        if not os.path.exists(cache_file):
            raise FileNotFoundError(
                f"悬停点缓存文件不存在: {cache_file}\n"
                f"请先运行: python utils/precompute_distance_cache.py"
            )
        
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"缓存文件格式错误: {e}")
        
        # 解析数据
        config = data.get('config', {})
        hover_points = data.get('hover_points', [])
        distance_cache_raw = data.get('distance_cache', {})
        
        if not hover_points:
            raise ValueError("缓存文件中没有悬停点数据")
        
        # 新格式：基于ID的距离缓存，直接使用字符串键
        distance_cache = distance_cache_raw
        
        if verbose:
            print(f"[HoverCacheLoader] 成功加载缓存文件: {cache_file}")
            print(f"  悬停点数量: {len(hover_points)}")
            print(f"  距离缓存格式: 基于ID索引")
            print(f"  距离缓存条目: {len(distance_cache)}")
            
            # 统计不同类型的距离
            start_distances = sum(1 for k in distance_cache.keys() if k.startswith('-1,'))
            hover_distances = len(distance_cache) - start_distances
            print(f"    - 起点到悬停点: {start_distances} 条")
            print(f"    - 悬停点之间: {hover_distances} 条")
            
            print(f"  配置: obstacle_clearance={config.get('obstacle_clearance')}m, "
                  f"speed={config.get('speed')}m/s, cost_metric={config.get('cost_metric')}")
            
            # 统计覆盖的节点
            all_covered_nodes = set()
            for hp in hover_points:
                all_covered_nodes.update(hp['covered_nodes'])
            print(f"  覆盖的IoT节点数量: {len(all_covered_nodes)}")
        
        return HoverPointCache(hover_points, distance_cache, config)
    
    @staticmethod
    def validate_cache(cache: HoverPointCache, expected_node_count=None):
        """验证缓存完整性
        
        Args:
            cache: HoverPointCache对象
            expected_node_count: 期望的节点数量
            
        Returns:
            bool: 是否通过验证
        """
        issues = []
        
        # 检查1: 所有节点是否被覆盖
        if expected_node_count is not None:
            covered_nodes = set()
            for hp in cache.hover_points:
                covered_nodes.update(hp['covered_nodes'])
            
            expected_nodes = set(range(expected_node_count))
            missing_nodes = expected_nodes - covered_nodes
            extra_nodes = covered_nodes - expected_nodes
            
            if missing_nodes:
                issues.append(f"缺失节点: {sorted(missing_nodes)}")
            if extra_nodes:
                issues.append(f"多余节点: {sorted(extra_nodes)}")
        
        # 检查2: 距离缓存覆盖率
        n = len(cache.hover_points)
        max_pairs = n * (n - 1) // 2
        coverage = len(cache.distance_cache) / max_pairs if max_pairs > 0 else 0
        
        if coverage < 0.7:
            issues.append(f"距离缓存覆盖率过低: {coverage:.1%} (建议>70%)")
        
        # 检查3: 悬停点位置有效性
        for hp in cache.hover_points:
            pos = hp['position']
            if not (isinstance(pos['x'], (int, float)) and 
                   isinstance(pos['y'], (int, float)) and 
                   isinstance(pos['z'], (int, float))):
                issues.append(f"悬停点{hp['id']}位置格式错误")
        
        # 打印验证结果
        if issues:
            print(f"[验证失败] 发现 {len(issues)} 个问题:")
            for issue in issues:
                print(f"  - {issue}")
            return False
        else:
            print(f"[验证通过] 缓存完整性检查通过")
            print(f"  悬停点数量: {n}")
            print(f"  距离缓存覆盖率: {coverage:.1%}")
            return True


# 测试代码
if __name__ == '__main__':
    print("=" * 60)
    print("悬停点缓存加载器测试")
    print("=" * 60)
    
    try:
        # 加载缓存
        cache = HoverCacheLoader.load()
        
        print(f"\n缓存对象: {cache}")
        
        # 测试功能
        print(f"\n测试功能:")
        hp_ids = cache.get_all_hover_point_ids()
        print(f"所有悬停点ID: {hp_ids[:5]}..." if len(hp_ids) > 5 else f"所有悬停点ID: {hp_ids}")
        
        if len(hp_ids) >= 2:
            hp1, hp2 = hp_ids[0], hp_ids[1]
            dist = cache.get_distance(hp1, hp2)
            print(f"悬停点{hp1} -> 悬停点{hp2} 距离: {dist:.2f}" if dist else f"不可达")
            
            pos1 = cache.get_hover_point_position(hp1)
            print(f"悬停点{hp1} 位置: ({pos1.x:.1f}, {pos1.y:.1f}, {pos1.z:.1f})")
            
            nodes1 = cache.get_covered_nodes(hp1)
            print(f"悬停点{hp1} 覆盖节点: {nodes1}")
        
        # 验证缓存
        print(f"\n验证缓存...")
        HoverCacheLoader.validate_cache(cache)
        
        print(f"\n测试成功！")
        
    except Exception as e:
        print(f"\n测试失败: {e}")
        import traceback
        traceback.print_exc()

