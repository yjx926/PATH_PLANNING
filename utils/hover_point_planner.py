"""
悬停点规划模块 - 端到端的多约束优化悬停点规划功能
包含: 主规划器、贪心聚类、重叠合并、AOI优化、多起点SQP优化器
支持动态优化、多约束处理和高性能计算

作者: AI Assistant  
版本: 2.0 (Enhanced)
"""

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    from scipy.optimize import minimize
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("警告: scipy不可用，将使用简化的优化方法")

import random
import time
import logging
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../BaseClass')
from BaseClass.CalMod import Loc
from typing import Tuple, List, Dict, Any, Optional, Union
from dataclasses import dataclass
from enum import Enum
from .spatial_utils import SpatialUtils, LOSChecker
from .sensor_interface import SensorNode


class OptimizationStatus(Enum):
    """优化状态枚举"""
    SUCCESS = "success"
    INFEASIBLE = "infeasible"
    FAILED = "failed"
    TIMEOUT = "timeout"
    INVALID_INPUT = "invalid_input"


@dataclass
class OptimizationResult:
    """优化结果数据类"""
    position: Tuple[float, float]
    status: OptimizationStatus
    objective_value: float
    constraint_violations: Dict[str, float]
    computation_time: float
    iterations: int
    metadata: Dict[str, Any]


@dataclass
class ClusterNode:
    """聚类节点数据类"""
    node_id: int
    position: Tuple[float, float]
    data_demand: float
    priority: float = 1.0


@dataclass
class Obstacle:
    """障碍物数据类"""
    center: Tuple[float, float]
    radius: float
    height: float = float('inf')


@dataclass
class OptimizationConstraints:
    """优化约束条件数据类"""
    communication_range: float
    obstacles: List[Obstacle]
    safety_distance: float
    map_bounds: Tuple[float, float, float, float]  # (x_min, y_min, x_max, y_max)
    los_required: bool = True
    max_hover_height: float = 100.0
    min_hover_height: float = 10.0


class HoverPointPlannerError(Exception):
    """悬停点规划器基础异常类"""
    pass


class InfeasibleConstraintsError(HoverPointPlannerError):
    """约束不可满足异常"""
    pass


class OptimizationFailureError(HoverPointPlannerError):
    """优化算法失败异常"""
    pass


class InvalidInputError(HoverPointPlannerError):
    """输入数据无效异常"""
    pass


class ComputationTimeoutError(HoverPointPlannerError):
    """计算超时异常"""
    pass

class HoverPoint:
    """悬停点数据结构"""  
    
    def __init__(self, position, covered_sensors, collection_time=0, merge_info=None):
        # 统一转换为Loc对象
        if isinstance(position, Loc):
            self.position = position
        elif hasattr(position, 'x') and hasattr(position, 'y'):
            self.position = position  # 已经是Loc对象
        else:
            # 元组或列表转换为Loc对象，z坐标为100（悬停高度）
            self.position = Loc(position[0], position[1], 100)
        self.covered_sensors = covered_sensors  # 覆盖的传感器列表
        self.collection_time = collection_time  # 预估采集时间
        self.merge_info = merge_info or {}  # 合并信息
        self.coverage_area = {'center': self.position, 'radius': 100}  # 默认覆盖区域
    
    def to_dict(self):
        """转换为字典格式"""
        return {
            'position': self.position,
            'sensor_count': len(self.covered_sensors),
            'sensor_ids': [s.id for s in self.covered_sensors],
            'collection_time': self.collection_time,
            'merge_info': self.merge_info
        }
    
    def __repr__(self):
        return f"HoverPoint(pos={self.position}, sensors={len(self.covered_sensors)}, time={self.collection_time:.2f})"

class AOIOptimizer:
    """AOI优化器 - 负责优化悬停点位置以最小化采集时间"""
    
    def __init__(self, base_rate=37/6, distance_penalty=-2/150, interference_factor=0.7):
        self.base_rate = base_rate  # 基础采集速率 (mbps)
        self.distance_penalty = distance_penalty  # 距离惩罚因子
        self.interference_factor = interference_factor  # 多节点干扰因子
    
    def optimize_hover_position(self, sensors, initial_position, collection_radius=100):
        """优化悬停点位置"""
        
        print(f"开始AOI优化:")
        print(f"   初始位置: {initial_position}")
        print(f"   传感器数量: {len(sensors)}")
        print(f"   通信范围: {collection_radius}m")
        print(f"   基础速率: {self.base_rate:.3f} Mbps")
        print(f"   距离惩罚: {self.distance_penalty:.6f}")
        print(f"   干扰因子: {self.interference_factor:.3f}")
        
        # 计算初始采集时间
        initial_time = self.calculate_collection_time(initial_position, sensors)
        print(f"   初始采集时间: {initial_time:.3f}s")
        
        if not SCIPY_AVAILABLE:
            print("scipy不可用，使用网格搜索方法")
            # 使用简化的网格搜索方法
            return self.grid_search_optimize(sensors, initial_position, collection_radius)
        
        def objective_function(hover_coords):
            """目标函数：最小化采集时间"""
            hover_point = tuple(hover_coords)
            
            # 约束1：必须能覆盖所有传感器
            for sensor in sensors:
                distance = SpatialUtils.euclidean_distance(hover_point, sensor.position)
                if distance > collection_radius:
                    return float('inf')
            
            # 目标：最小化采集时间
            collection_time = self.calculate_collection_time(hover_point, sensors)
            return collection_time
        
        try:
            print("开始scipy优化...")
            result = minimize(
                objective_function,
                initial_position,
                method='SLSQP',
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            
            print(f"优化结果:")
            print(f"   成功: {result.success}")
            print(f"   迭代次数: {result.nit}")
            print(f"   函数评估次数: {result.nfev}")
            print(f"   最终目标值: {result.fun:.6f}")
            print(f"   优化后位置: {tuple(result.x)}")
            
            if result.success:
                optimized_time = self.calculate_collection_time(tuple(result.x), sensors)
                improvement = ((initial_time - optimized_time) / initial_time) * 100
                print(f"   优化后采集时间: {optimized_time:.3f}s")
                print(f"   改进幅度: {improvement:.2f}%")
                return tuple(result.x)
            else:
                print(f"优化失败: {result.message}")
                return initial_position  # 优化失败，返回初始位置
                
        except Exception as e:
            print(f"AOI优化异常: {e}")
            return initial_position
    
    def grid_search_optimize(self, sensors, initial_position, collection_radius=100):
        """使用网格搜索进行简化优化"""
        
        print("使用网格搜索优化...")
        
        # 围绕初始位置进行网格搜索
        best_position = initial_position
        best_time = self.calculate_collection_time(initial_position, sensors)
        
        # 搜索范围
        search_range = 20  # 搜索半径
        grid_step = 5      # 网格步长
        
        initial_x, initial_y = initial_position
        candidates_evaluated = 0
        valid_candidates = 0
        
        print(f"   搜索范围: ±{search_range}m, 步长: {grid_step}m")
        
        for dx in range(-search_range, search_range + 1, grid_step):
            for dy in range(-search_range, search_range + 1, grid_step):
                candidate = (initial_x + dx, initial_y + dy)
                candidates_evaluated += 1
                
                # 检查是否能覆盖所有传感器
                valid = True
                for sensor in sensors:
                    distance = SpatialUtils.euclidean_distance(candidate, sensor.position)
                    if distance > collection_radius:
                        valid = False
                        break
                
                if valid:
                    valid_candidates += 1
                    collection_time = self.calculate_collection_time(candidate, sensors)
                    if collection_time < best_time:
                        improvement = ((best_time - collection_time) / best_time) * 100
                        print(f"   找到更优位置: {candidate}, 时间: {collection_time:.3f}s (改进: {improvement:.2f}%)")
                        best_time = collection_time
                        best_position = candidate
        
        print(f"网格搜索完成:")
        print(f"   评估候选点: {candidates_evaluated}")
        print(f"   有效候选点: {valid_candidates}")
        print(f"   最佳位置: {best_position}")
        print(f"   最佳时间: {best_time:.3f}s")
        
        return best_position
    
    def calculate_collection_time(self, hover_position, sensors):
        """计算多传感器采集时间"""
        
        if not sensors:
            return 0
        
        if len(sensors) == 1:
            # 单传感器采集
            sensor = sensors[0]
            distance = SpatialUtils.euclidean_distance(hover_position, sensor.position)
            effective_rate = self.base_rate * (1 + self.distance_penalty * distance)
            effective_rate = max(effective_rate, 0.1)  # 最低速率保护
            collection_time = sensor.data_size / effective_rate
            
            print(f"      单传感器采集:")
            print(f"         距离: {distance:.2f}m")
            print(f"         数据量: {sensor.data_size:.2f} MB")
            print(f"         有效速率: {effective_rate:.3f} Mbps")
            print(f"         采集时间: {collection_time:.3f}s")
            
            return collection_time
        else:
            # 多传感器同时采集（带宽分享+干扰）
            per_node_bandwidth = (self.base_rate * self.interference_factor) / len(sensors)
            
            print(f"      多传感器采集 ({len(sensors)}个):")
            print(f"         每节点带宽: {per_node_bandwidth:.3f} Mbps")
            
            max_time = 0
            for i, sensor in enumerate(sensors):
                distance = SpatialUtils.euclidean_distance(hover_position, sensor.position)
                effective_rate = per_node_bandwidth * (1 + self.distance_penalty * distance)
                effective_rate = max(effective_rate, 0.01)  # 最低速率保护
                
                collection_time = sensor.data_size / effective_rate
                max_time = max(max_time, collection_time)
                
                print(f"         传感器{i+1}: 距离={distance:.2f}m, 数据={sensor.data_size:.2f}MB, 速率={effective_rate:.3f}Mbps, 时间={collection_time:.3f}s")
            
            print(f"         总采集时间: {max_time:.3f}s (取最大值)")
            return max_time

class OverlapMerger:
    """重叠区域合并器 - 处理覆盖区域重叠的悬停点合并"""
    
    def __init__(self, buildings=None, spatial_utils=None, los_checker=None, collection_radius=100):
        self.buildings = buildings or []
        self.spatial_utils = spatial_utils or SpatialUtils()
        self.los_checker = los_checker or LOSChecker(buildings)
        self.collection_radius = collection_radius
    
    def merge_hover_group_smart(self, hover_group):
        """智能合并悬停点组"""
        
        if len(hover_group) == 1:
            return hover_group[0]
        
        print(f"智能合并 {len(hover_group)} 个悬停点...")
        
        # 收集所有传感器和原始位置
        all_sensors = []
        original_positions = []
        
        for hover in hover_group:
            all_sensors.extend(hover.covered_sensors)
            original_positions.append(hover.position)
        
        # 去重传感器
        unique_sensors = self.deduplicate_sensors(all_sensors)
        
        if len(unique_sensors) > 5:  # 限制最多5个传感器
            unique_sensors = self.select_best_sensors(unique_sensors, original_positions)
        
        # 计算几何质心
        sensor_positions = [s.position for s in unique_sensors]
        centroid = self.spatial_utils.calculate_geometric_centroid(sensor_positions)
        
        # 检查质心是否满足约束
        if self.validate_merge_position(centroid, unique_sensors, original_positions):
            print("几何质心合并可行")
            return self.create_merged_hover_point(centroid, unique_sensors, 'geometric_centroid')
        
        # 质心不可行，尝试重叠区域搜索
        print("几何质心不可行，启用智能重叠搜索")
        
        overlap_region = self.calculate_overlap_region(hover_group)
        if overlap_region:
            optimal_position = self.find_optimal_in_overlap(overlap_region, unique_sensors, original_positions)
            
            if optimal_position:
                print("智能重叠搜索成功")
                return self.create_merged_hover_point(optimal_position, unique_sensors, 'smart_overlap')
        
        # 所有合并尝试都失败
        print("合并失败，返回原始悬停点")
        return None
    
    def calculate_overlap_region(self, hover_group):
        """计算多个覆盖区域的交集"""
        
        circles = []
        for hover in hover_group:
            if hasattr(hover, 'coverage_area'):
                area = hover.coverage_area
            else:
                area = {'center': hover.position, 'radius': self.collection_radius}
            
            circles.append({
                'center': area['center'],
                'radius': area['radius']
            })
        
        # 计算所有圆的交集
        overlap_region = self.spatial_utils.circles_intersection(circles)
        return overlap_region
    
    def find_optimal_in_overlap(self, overlap_region, sensors, original_positions):
        """在重叠区域寻找最优位置"""
        
        if not overlap_region:
            return None
        
        # 生成候选点
        candidates = self.generate_overlap_candidates(overlap_region)
        
        # 筛选有效候选点
        valid_candidates = []
        for candidate in candidates:
            if self.validate_merge_position(candidate, sensors, original_positions):
                valid_candidates.append(candidate)
        
        if not valid_candidates:
            return None
        
        # 选择AOI最优的候选点
        aoi_optimizer = AOIOptimizer()
        best_position = None
        best_time = float('inf')
        
        for candidate in valid_candidates:
            collection_time = aoi_optimizer.calculate_collection_time(candidate, sensors)
            if collection_time < best_time:
                best_time = collection_time
                best_position = candidate
        
        return best_position
    
    def generate_overlap_candidates(self, overlap_region):
        """在重叠区域生成候选点"""
        
        candidates = []
        
        if overlap_region.get('type') == 'intersection':
            bounds = overlap_region['bounds']
            
            # 网格采样
            grid_candidates = self.spatial_utils.generate_grid_candidates(bounds, grid_size=20)
            for candidate in grid_candidates:
                # 验证候选点确实在所有原始圆内
                if self.spatial_utils.point_in_all_circles(candidate, overlap_region['original_circles']):
                    candidates.append(candidate)
            
            # 原始圆心
            for circle in overlap_region['original_circles']:
                center = circle['center']
                if self.spatial_utils.point_in_all_circles(center, overlap_region['original_circles']):
                    candidates.append(center)
            
            # 重叠区域中心
            center_x = (bounds['min_x'] + bounds['max_x']) / 2
            center_y = (bounds['min_y'] + bounds['max_y']) / 2
            overlap_center = (center_x, center_y)
            if self.spatial_utils.point_in_all_circles(overlap_center, overlap_region['original_circles']):
                candidates.append(overlap_center)
        
        # 去重
        unique_candidates = list(set(candidates))
        return unique_candidates
    
    def validate_merge_position(self, position, sensors, original_positions):
        """验证合并位置是否满足约束"""
        
        # 约束1: 不能在建筑物内
        if not self.los_checker.is_valid_hover_point(position):
            return False
        
        # 约束2: 必须能覆盖所有传感器
        for sensor in sensors:
            if SpatialUtils.euclidean_distance(position, sensor.position) > self.collection_radius:
                return False
        
        # 约束3: 必须与所有原始悬停点有LOS
        for orig_pos in original_positions:
            if not self.los_checker.check_line_of_sight(position, orig_pos):
                return False
        
        return True
    
    def deduplicate_sensors(self, sensors):
        """传感器去重"""
        unique_sensors = []
        seen_ids = set()
        
        for sensor in sensors:
            if sensor.id not in seen_ids:
                unique_sensors.append(sensor)
                seen_ids.add(sensor.id)
        
        return unique_sensors
    
    def select_best_sensors(self, sensors, reference_positions):
        """选择最佳传感器子集（限制为5个）"""
        
        # 计算参考质心
        centroid = self.spatial_utils.calculate_geometric_centroid(reference_positions)
        
        # 按综合评分排序
        sensor_scores = []
        for sensor in sensors:
            # 数据量评分
            data_score = sensor.data_size
            # 距离评分（距离越近评分越高）
            distance = SpatialUtils.euclidean_distance(sensor.position, centroid)
            distance_score = 1.0 / (1.0 + distance/100)
            
            # 综合评分（数据量权重0.6，距离权重0.4）
            total_score = 0.6 * data_score + 0.4 * distance_score * 50
            sensor_scores.append((sensor, total_score))
        
        # 按评分排序，选择前5个
        sensor_scores.sort(key=lambda x: x[1], reverse=True)
        best_sensors = [item[0] for item in sensor_scores[:5]]
        
        return best_sensors
    
    def create_merged_hover_point(self, position, sensors, merge_method):
        """创建合并后的悬停点"""
        
        aoi_optimizer = AOIOptimizer()
        collection_time = aoi_optimizer.calculate_collection_time(position, sensors)
        
        return HoverPoint(
            position=position,
            covered_sensors=sensors,
            collection_time=collection_time,
            merge_info={
                'method': merge_method,
                'sensor_count': len(sensors),
                'original_count': 'multiple'
            }
        )

class GreedyClusterer:
    """贪心聚类器 - 实现论文的贪心聚类算法"""
    
    def __init__(self, max_cluster_size=5, collection_radius=50):
        self.max_cluster_size = max_cluster_size
        self.collection_radius = collection_radius
    
    def cluster_sensors_greedy(self, sensors):
        """执行贪心聚类主流程"""
        
        print("=== 贪心聚类算法 ===")
        print(f"输入传感器数量: {len(sensors)}")
        
        # Step 1: 初始化悬停点（每个传感器上方）
        initial_hover_points = []
        for i, sensor in enumerate(sensors):
            hover_point = HoverPoint(
                position=sensor.position,
                covered_sensors=[sensor],
                merge_info={'method': 'initial', 'original_count': 1}
            )
            initial_hover_points.append(hover_point)
        
        print(f"初始悬停点数量: {len(initial_hover_points)}")
        
        # Step 2: 贪心合并循环
        final_hover_points = []
        uncovered_sensors = set(sensors)
        remaining_hover_points = initial_hover_points.copy()
        
        iteration = 1
        while uncovered_sensors and remaining_hover_points:
            
            print(f"\n--- 第{iteration}轮合并 ---")
            print(f"剩余未覆盖传感器: {len(uncovered_sensors)}")
            print(f"剩余悬停点: {len(remaining_hover_points)}")
            
            # 找到所有可能的合并组合
            merge_candidates = self.find_merge_candidates(remaining_hover_points, uncovered_sensors)
            
            if not merge_candidates:
                print("无更多合并候选，结束合并过程")
                break
            
            # 选择覆盖最多未覆盖传感器的合并组合
            best_merge = self.select_best_merge(merge_candidates, uncovered_sensors)
            
            if best_merge is None:
                print("无有效合并候选，结束合并过程")
                break
            
            # 执行合并 - 处理新的数据格式
            if 'merged_hover_point' in best_merge:
                # 旧格式
                merged_hover_point = best_merge['merged_hover_point']
                hover_indices_to_remove = best_merge['hover_indices']
            else:
                # 新格式 - 直接从合并结果创建悬停点
                sensors = best_merge.get('sensors', [])
                position = best_merge.get('position')
                
                if not sensors or not position:
                    print("合并结果无效，跳过")
                    break
                
                # 简单计算采集时间（不依赖AOI优化器）
                collection_time = len(sensors) * 2.0  # 简化计算
                
                merged_hover_point = HoverPoint(
                    position=position,
                    covered_sensors=sensors,
                    collection_time=collection_time,
                    merge_info={
                        'method': best_merge.get('method', 'unknown'),
                        'group_size': len(sensors),
                        'common_coverage': best_merge.get('common_coverage', False)
                    }
                )
                hover_indices_to_remove = best_merge.get('indices', [])
            
            final_hover_points.append(merged_hover_point)
            
            # 更新状态
            covered_sensors = set(merged_hover_point.covered_sensors)
            uncovered_sensors -= covered_sensors
            
            # 移除参与合并的悬停点
            remaining_hover_points = [hp for i, hp in enumerate(remaining_hover_points) 
                                    if i not in hover_indices_to_remove]
            
            print(f"合并成功: {len(hover_indices_to_remove)}个悬停点 → 1个")
            print(f"   覆盖传感器: {len(covered_sensors)}个")
            print(f"   剩余未覆盖: {len(uncovered_sensors)}个")
            
            iteration += 1
        
        # Step 3: 处理剩余的单独悬停点
        for hover_point in remaining_hover_points:
            # 检查是否还能覆盖未覆盖的传感器
            coverable_sensors = [s for s in uncovered_sensors 
                               if SpatialUtils.euclidean_distance(hover_point.position, s.position) <= self.collection_radius]
            
            if coverable_sensors:
                hover_point.covered_sensors = coverable_sensors
                final_hover_points.append(hover_point)
                uncovered_sensors -= set(coverable_sensors)
        
        print(f"\n=== 贪心聚类完成 ===")
        print(f"最终悬停点数量: {len(final_hover_points)}")
        print(f"未覆盖传感器: {len(uncovered_sensors)}")
        
        return final_hover_points
    
    def find_merge_candidates(self, hover_points, uncovered_sensors):
        """寻找所有可能的合并候选，支持多节点合并"""
        
        print(f"寻找合并候选 (悬停点数: {len(hover_points)})")
        
        # 1. 构建重叠图
        overlap_graph = self.build_overlap_graph(hover_points)
        
        # 2. 寻找连通分量（重叠群组）
        overlap_groups = self.find_overlap_groups(overlap_graph, hover_points)
        
        # 3. 评估每个群组的合并候选
        merge_candidates = []
        for group in overlap_groups:
            if group['size'] >= 2:  # 只考虑有重叠的群组
                print(f"评估群组: 大小={group['size']}, 索引={group['indices']}")
                candidate = self.evaluate_group_merge(group, uncovered_sensors)
                if candidate:
                    merge_candidates.append(candidate)
        
        print(f"找到 {len(merge_candidates)} 个合并候选")
        return merge_candidates
    
    def build_overlap_graph(self, hover_points):
        """构建悬停点重叠图"""
        n = len(hover_points)
        overlap_graph = {i: set() for i in range(n)}
        
        # 检查所有悬停点对的重叠关系
        for i in range(n):
            for j in range(i + 1, n):
                if self.check_hover_points_overlap(hover_points[i], hover_points[j]):
                    overlap_graph[i].add(j)
                    overlap_graph[j].add(i)
        
        return overlap_graph
    
    def find_overlap_groups(self, overlap_graph, hover_points):
        """使用DFS寻找重叠连通分量"""
        visited = set()
        overlap_groups = []
        
        for node in overlap_graph:
            if node not in visited:
                group = []
                self.dfs_collect_group(node, overlap_graph, visited, group)
                if group:
                    # 转换为悬停点对象
                    hover_group = [hover_points[i] for i in group]
                    overlap_groups.append({
                        'hover_points': hover_group,
                        'indices': group,
                        'size': len(group)
                    })
        
        return overlap_groups
    
    def dfs_collect_group(self, node, graph, visited, group):
        """深度优先搜索收集连通分量"""
        visited.add(node)
        group.append(node)
        
        for neighbor in graph[node]:
            if neighbor not in visited:
                self.dfs_collect_group(neighbor, graph, visited, group)
    
    def check_hover_points_overlap(self, hover_a, hover_b):
        """检查两个悬停点的覆盖区域是否重叠"""
        
        distance = SpatialUtils.euclidean_distance(hover_a.position, hover_b.position)
        combined_radius = self.collection_radius + self.collection_radius
        
        return distance < combined_radius
    
    def evaluate_group_merge(self, group_info, uncovered_sensors):
        """评估群组合并的可行性（支持多节点）"""
        hover_points = group_info['hover_points']
        indices = group_info['indices']
        group_size = group_info['size']
        
        print(f"评估 {group_size} 个悬停点的合并: 索引 {indices}")
        
        # 收集所有涉及的传感器
        all_sensors = []
        for hover in hover_points:
            all_sensors.extend(hover.covered_sensors)
        
        # 去重并限制数量
        unique_sensors = self.deduplicate_and_limit_sensors(all_sensors)
        
        if len(unique_sensors) == 0:
            return None
        
        # 多节点合并策略
        merge_strategies = [
            self.try_geometric_centroid_merge,
            self.try_weighted_centroid_merge,
            self.try_sensor_centroid_merge,
        ]
        
        for strategy in merge_strategies:
            try:
                result = strategy(hover_points, unique_sensors, indices)
                if result:
                    result['group_size'] = group_size
                    result['strategy'] = strategy.__name__
                    # 计算收益
                    benefit = self.calculate_merge_benefit(result, uncovered_sensors)
                    result['benefit'] = benefit
                    print(f"{strategy.__name__} 成功，位置: {result['position']}, 收益: {benefit}")
                    return result
            except Exception as e:
                print(f"{strategy.__name__} 失败: {e}")
                continue
        
        print(f"所有合并策略都失败，群组大小: {group_size}")
        return None
    
    def evaluate_merge_candidate(self, hover_group, hover_indices, uncovered_sensors):
        """评估合并候选的可行性和收益（兼容旧接口）"""
        
        # 转换为新的群组格式
        group_info = {
            'hover_points': hover_group,
            'indices': hover_indices,
            'size': len(hover_group)
        }
        
        return self.evaluate_group_merge(group_info, uncovered_sensors)
    
    def deduplicate_and_limit_sensors(self, sensors):
        """去重并限制传感器数量"""
        print(f"      去重和限制传感器数量:")
        print(f"         输入传感器数量: {len(sensors)}")
        print(f"         最大聚类大小: {self.max_cluster_size}")
        
        # 去重
        unique_sensors = []
        seen_ids = set()
        for sensor in sensors:
            if sensor.id not in seen_ids:
                unique_sensors.append(sensor)
                seen_ids.add(sensor.id)
        
        print(f"         去重后数量: {len(unique_sensors)}")
        
        # 限制数量
        if len(unique_sensors) > self.max_cluster_size:
            print(f"         传感器数量超过最大聚类大小，截断为前{self.max_cluster_size}个")
            unique_sensors = sorted(unique_sensors, key=lambda s: s.data_size, reverse=True)[:self.max_cluster_size]
        
        print(f"         最终传感器数量: {len(unique_sensors)}")
        return unique_sensors
    
    def try_geometric_centroid_merge(self, hover_points, sensors, indices):
        """尝试几何质心合并（基于公共覆盖区域）"""
        # 首先检查是否存在公共覆盖区域
        common_coverage = self.calculate_common_coverage_area(sensors)
        
        if not common_coverage:
            print(f"传感器无公共覆盖区域，无法合并")
            return None
        
        # 在公共覆盖区域中寻找最优位置
        positions = [hp.position for hp in hover_points]
        centroid = SpatialUtils.calculate_geometric_centroid(positions)
        
        # 检查质心是否在公共覆盖区域内
        if self.point_in_coverage_area(centroid, common_coverage):
            return {
                'position': centroid,
                'sensors': sensors,
                'indices': indices,
                'method': 'geometric_centroid',
                'feasible': True,
                'common_coverage': True
            }
        
        # 如果质心不在公共区域，寻找公共区域内的最优点
        optimal_pos = self.find_optimal_position_in_common_area(common_coverage, sensors)
        if optimal_pos:
            return {
                'position': optimal_pos,
                'sensors': sensors,
                'indices': indices,
                'method': 'common_area_optimal',
                'feasible': True,
                'common_coverage': True
            }
        
        return None
    
    def try_weighted_centroid_merge(self, hover_points, sensors, indices):
        """尝试按数据量加权的质心合并（基于公共覆盖区域）"""
        # 首先检查是否存在公共覆盖区域
        common_coverage = self.calculate_common_coverage_area(sensors)
        
        if not common_coverage:
            print(f"传感器无公共覆盖区域，加权质心合并失败")
            return None
        
        total_weight = 0
        weighted_x = 0
        weighted_y = 0
        
        for hover in hover_points:
            # 计算该悬停点的总数据量作为权重
            weight = sum(s.data_size for s in hover.covered_sensors)
            if weight > 0:
                x, y = self._get_position_coords(hover.position)
                weighted_x += x * weight
                weighted_y += y * weight
                total_weight += weight
        
        if total_weight > 0:
            weighted_centroid = Loc(weighted_x / total_weight, weighted_y / total_weight, 100)
            
            # 检查加权质心是否在公共覆盖区域内
            if self.point_in_coverage_area(weighted_centroid, common_coverage):
                return {
                    'position': weighted_centroid,
                    'sensors': sensors,
                    'indices': indices,
                    'method': 'weighted_centroid',
                    'feasible': True,
                    'common_coverage': True
                }
            
            # 如果加权质心不在公共区域，寻找公共区域内的最优点
            optimal_pos = self.find_optimal_position_in_common_area(common_coverage, sensors)
            if optimal_pos:
                return {
                    'position': optimal_pos,
                    'sensors': sensors,
                    'indices': indices,
                    'method': 'weighted_common_area',
                    'feasible': True,
                    'common_coverage': True
                }
        
        return None
    
    def try_sensor_centroid_merge(self, hover_points, sensors, indices):
        """尝试传感器质心合并（基于公共覆盖区域）"""
        # 首先检查是否存在公共覆盖区域
        common_coverage = self.calculate_common_coverage_area(sensors)
        
        if not common_coverage:
            print(f"传感器无公共覆盖区域，传感器质心合并失败")
            return None
        
        sensor_positions = [s.position for s in sensors]
        centroid = SpatialUtils.calculate_geometric_centroid(sensor_positions)
        
        # 检查传感器质心是否在公共覆盖区域内
        if self.point_in_coverage_area(centroid, common_coverage):
            return {
                'position': centroid,
                'sensors': sensors,
                'indices': indices,
                'method': 'sensor_centroid',
                'feasible': True,
                'common_coverage': True
            }
        
        # 如果传感器质心不在公共区域，寻找公共区域内的最优点
        optimal_pos = self.find_optimal_position_in_common_area(common_coverage, sensors)
        if optimal_pos:
            return {
                'position': optimal_pos,
                'sensors': sensors,
                'indices': indices,
                'method': 'sensor_common_area',
                'feasible': True,
                'common_coverage': True
            }
        
        return None
    
    def can_position_cover_sensors(self, position, sensors):
        """检查位置是否能覆盖所有传感器"""
        for sensor in sensors:
            if SpatialUtils.euclidean_distance(position, sensor.position) > self.collection_radius:
                return False
        return True
    
    def calculate_merge_benefit(self, merge_result, uncovered_sensors):
        """计算合并的收益"""
        if not merge_result or not merge_result.get('sensors'):
            return 0
        
        # 计算能覆盖多少个未覆盖的传感器
        covered_uncovered = 0
        for sensor in merge_result['sensors']:
            if sensor in uncovered_sensors:
                covered_uncovered += 1
        
        # 收益 = 覆盖的未覆盖传感器数量 + 群组大小奖励
        group_size = merge_result.get('group_size', 2)
        benefit = covered_uncovered + (group_size - 1) * 0.5  # 群组越大奖励越多
        
        return benefit
    
    def calculate_common_coverage_area(self, sensors):
        """计算所有传感器的公共覆盖区域"""
        if not sensors:
            return None
        
        print(f"计算 {len(sensors)} 个传感器的公共覆盖区域...")
        print(f"     传感器位置: {[s.position for s in sensors]}")
        print(f"     通信半径: {self.collection_radius}m")
        
        # 每个传感器周围有一个覆盖圆，我们需要找到所有圆的交集
        sensor_circles = []
        for i, sensor in enumerate(sensors):
            circle_info = {
                'center': sensor.position,
                'radius': self.collection_radius
            }
            sensor_circles.append(circle_info)
            print(f"     传感器{i+1}: 中心={sensor.position}, 半径={self.collection_radius}m")
        
        # 计算多个圆的交集区域
        intersection_area = self.calculate_circles_intersection(sensor_circles)
        
        if intersection_area:
            print(f"找到公共覆盖区域，包含 {len(intersection_area)} 个候选点")
        else:
            print(f"无公共覆盖区域")
        
        return intersection_area
    
    def calculate_circles_intersection(self, circles):
        """计算多个圆的交集区域"""
        if not circles:
            return None
        
        # 找到所有圆心的包围盒
        min_x = min(c['center'].x - c['radius'] for c in circles)
        max_x = max(c['center'].x + c['radius'] for c in circles)
        min_y = min(c['center'].y - c['radius'] for c in circles)
        max_y = max(c['center'].y + c['radius'] for c in circles)
        
        # 使用网格采样方法找到交集区域
        intersection_points = []
        step = 10  # 网格步长，可以调整精度
        
        for x in range(int(min_x), int(max_x) + step, step):
            for y in range(int(min_y), int(max_y) + step, step):
                point = (x, y)
                
                # 检查该点是否在所有圆内
                in_all_circles = True
                for circle in circles:
                    distance = SpatialUtils.euclidean_distance(point, circle['center'])
                    if distance > circle['radius']:
                        in_all_circles = False
                        break
                
                if in_all_circles:
                    intersection_points.append(point)
        
        return intersection_points if intersection_points else None
    
    def point_in_coverage_area(self, point, coverage_area):
        """检查点是否在覆盖区域内"""
        if not coverage_area:
            return False
        
        # 简单检查：点是否接近覆盖区域中的任意一个点
        min_distance = float('inf')
        for area_point in coverage_area:
            distance = SpatialUtils.euclidean_distance(point, area_point)
            min_distance = min(min_distance, distance)
        
        # 如果距离小于网格步长，认为在区域内
        return min_distance <= 15  # 允许一定的误差
    
    def find_optimal_position_in_common_area(self, common_area, sensors):
        """在公共覆盖区域中寻找最优位置"""
        if not common_area:
            return None
        
        best_position = None
        best_score = float('inf')
        
        # 在公共区域中寻找使所有传感器距离最小化的点
        for candidate in common_area:
            # 计算到所有传感器的最大距离
            max_distance = 0
            total_distance = 0
            
            for sensor in sensors:
                distance = SpatialUtils.euclidean_distance(candidate, sensor.position)
                max_distance = max(max_distance, distance)
                total_distance += distance
            
            # 评分函数：优先最小化最大距离，然后最小化总距离
            score = max_distance * 10 + total_distance
            
            if score < best_score:
                best_score = score
                best_position = candidate
        
        return best_position
    
    def select_best_merge(self, merge_candidates, uncovered_sensors):
        """选择覆盖最多未覆盖传感器的合并候选"""
        
        print(f"评估 {len(merge_candidates)} 个合并候选...")
        
        if not merge_candidates:
            return None
        
        # 新的数据结构已经包含了合并结果，直接选择最佳候选
        best_candidate = max(merge_candidates, key=lambda c: c.get('benefit', 0))
        
        print(f"选中最佳候选: 收益={best_candidate.get('benefit', 0)}, 方法={best_candidate.get('method', 'unknown')}")
        
        # 直接返回合并结果，不进行额外转换
        return best_candidate
    

# ===== 障碍物感知聚类算法 =====

import math
import itertools

class ObstacleAwareCoverageClustering:
    """障碍物感知的覆盖优化聚类算法
    
    特点:
    - 基于覆盖集合的贪心选择
    - 多中心随机采样优化
    - 支持障碍物LOS检查
    - 可选的负载重分配
    """
    
    def __init__(self, obstacles, communication_radius=50.0, 
                 max_cluster_size=5, safety_distance=5.0,
                 hover_height=50.0, enable_rebalancing=False):
        """初始化聚类器
        
        Args:
            obstacles: 障碍物列表，每个障碍物是字典 {'center': Loc, 'radius': float, 'id': str}
            communication_radius: 通信范围（水平距离，单位m）
            max_cluster_size: 最大聚类大小
            safety_distance: 障碍物安全距离（单位m）
            hover_height: 悬停高度（单位m）
            enable_rebalancing: 是否启用负载重分配
        """
        self.obstacles = obstacles
        self.comm_radius = communication_radius
        self.max_size = max_cluster_size
        self.safety_distance = safety_distance
        self.hover_height = hover_height
        self.enable_rebalancing = enable_rebalancing
        self.spatial_utils = SpatialUtils()
        
        print(f"=== 障碍物感知聚类算法初始化 ===")
        print(f"通信范围: {self.comm_radius}m")
        print(f"最大聚类大小: {self.max_size}")
        print(f"障碍物数量: {len(self.obstacles)}")
        print(f"障碍物安全距离: {self.safety_distance}m")
        print(f"悬停高度: {self.hover_height}m")
        print(f"节点重分配: {'启用' if self.enable_rebalancing else '禁用'}")
    
    def cluster(self, nodes):
        """主聚类函数"""
        print(f"\n=== 开始聚类 ===")
        print(f"节点数量: {len(nodes)}")
        print(f"DEBUG: 前3个节点位置: {[(node.position.x, node.position.y) for node in nodes[:3]]}")
        print(f"DEBUG: 通信半径: {self.comm_radius}")
        
        try:
            # Step 1: 生成候选悬停区域
            print("\n--- Step 1: 生成候选悬停区域 ---")
            candidate_regions = self._generate_candidate_hover_regions(nodes)
            print(f"生成候选区域数量: {len(candidate_regions)}")
            
            # Step 2: 求解覆盖优化问题
            print("\n--- Step 2: 求解覆盖优化问题 ---")
            selected_regions = self._solve_coverage_optimization(nodes, candidate_regions)
            print(f"选择的悬停点数量: {len(selected_regions)}")
            
            # Step 3: 尝试进一步合并
            print("\n--- Step 3: 尝试进一步合并 ---")
            merged_clusters = self._merge_clusters(selected_regions, nodes)
            print(f"合并后悬停点数量: {len(merged_clusters)}")
            
            # Step 4: 节点重分配（可选）
            if self.enable_rebalancing:
                final_clusters = self._rebalance_clusters(merged_clusters)
            else:
                final_clusters = merged_clusters
            
            print(f"最终悬停点数量: {len(final_clusters)}")
            print(f"DEBUG: 最终聚类详情: {[{'nodes': len(c['nodes']), 'hover_point': (c['hover_point'].x, c['hover_point'].y) if hasattr(c['hover_point'], 'x') else 'No position'} for c in final_clusters[:3]]}")
            
            return final_clusters
            
        except Exception as e:
            import traceback
            print(f"DEBUG: 聚类过程中发生异常: {e}")
            print(f"DEBUG: 异常详情: {traceback.format_exc()}")
            raise
    
    def _generate_candidate_hover_regions(self, nodes):
        """生成候选悬停区域"""
        regions = []
        
        # 单节点区域
        print("生成单节点区域...")
        for node in nodes:
            region = self._calculate_single_node_region(node)
            if region:
                regions.append({
                    'nodes': [node],
                    'region': region,
                    'hover_point': region['centroid'],
                    'type': 'single'
                })
        print(f"  单节点区域: {len(regions)}")
        
        # 多节点区域
        for size in range(2, min(len(nodes), self.max_size) + 1):
            print(f"生成 {size} 节点组合...")
            count = 0
            for combination in itertools.combinations(nodes, size):
                region = self._calculate_multi_node_region(combination)
                if region:
                    regions.append({
                        'nodes': list(combination),
                        'region': region,
                        'hover_point': region['centroid'],
                        'type': f'{size}-node'
                    })
                    count += 1
            print(f"  {size}节点区域: {count}")
        
        return regions
    
    def _calculate_single_node_region(self, node):
        """计算单节点悬停区域"""
        # 单节点的悬停区域是以节点为中心，半径为通信范围的圆
        circles = [{
            'center': (node.position.x, node.position.y),
            'radius': self.comm_radius
        }]
        
        # 检查是否有效（是否避开障碍物）
        centroid = self._find_centroid_in_region(circles, [node])
        if centroid:
            return {
                'circles': circles,
                'centroid': centroid,
                'type': 'circle'
            }
        return None
    
    def _calculate_multi_node_region(self, nodes):
        """计算多节点悬停区域"""
        try:
 
            # 计算所有节点的通信圆
            circles = []
            for node in nodes:
                circles.append({
                    'center': (node.position.x, node.position.y),
                    'radius': self.comm_radius
                })
            

            
            # 计算圆的交集
            intersection = self.spatial_utils.circles_intersection(circles)

            if intersection is None:

                return None
            
            # 检查交集区域是否有效（避开障碍物）
            centroid = self._find_centroid_in_region(circles, nodes)

            
            if centroid:
                result = {
                    'circles': circles,
                    'intersection': intersection,
                    'centroid': centroid,
                    'type': 'intersection'
                }

                return result
            
            return None
            
        except Exception as e:
            import traceback
            print(f"DEBUG: _calculate_multi_node_region异常: {e}")
            print(f"DEBUG: 异常详情: {traceback.format_exc()}")
            return None
    
    def _find_centroid_in_region(self, circles, nodes):
        """在可行区域内找到悬停点位置"""
        if not nodes:
            return None
            
        # 方法1: 尝试几何重心
        positions = [node.position for node in nodes]
        centroid = self.spatial_utils.calculate_geometric_centroid(positions)
        
        # 检查重心是否满足约束
        if self._is_valid_hover_point(centroid, nodes):
            return centroid
        
        # 方法2: 多中心随机采样
        
        # 根据节点数量动态调整尝试次数
        max_attempts = min(100, max(50, 10 * len(nodes)))
        
        for attempt in range(max_attempts):
            # 多中心策略：轮流以不同节点为中心采样
            center_node = nodes[attempt % len(nodes)]
            
            # 动态调整采样范围，节点越多范围越小
            max_radius = self.comm_radius * (0.9 - 0.05 * min(len(nodes)/10, 0.4))
            
            # 随机角度和距离
            angle = random.uniform(0, 2 * math.pi)
            distance = random.uniform(0, max_radius)
            
            sample_x = center_node.position.x + distance * math.cos(angle)
            sample_y = center_node.position.y + distance * math.sin(angle)
            sample_point = Loc(sample_x, sample_y, self.hover_height)
            
            if self._is_valid_hover_point(sample_point, nodes):
                return sample_point
        
        # 方法3: 尝试节点位置作为悬停点（作为最后的回退策略）
        for node in nodes:
            # 创建一个在节点正上方的悬停点
            hover_at_node = Loc(node.position.x, node.position.y, self.hover_height)
            if self._is_valid_hover_point(hover_at_node, nodes):
                return hover_at_node
        
        return None
    
    def _is_valid_hover_point(self, hover_point, nodes):
        """检查悬停点是否有效"""
        # 约束1: 悬停点到所有节点的水平距离都要 <= 通信范围
        for node in nodes:
            # 计算水平距离
            horizontal_distance = math.sqrt(
                (hover_point.x - node.position.x)**2 + 
                (hover_point.y - node.position.y)**2
            )
            if horizontal_distance > self.comm_radius:
                return False
        
        # 约束2: 悬停点不能在障碍物内部
        if self._point_inside_obstacle(hover_point):
            return False
        
        # 约束3: 悬停点到所有节点的连线不能被障碍物阻挡
        for node in nodes:
            if self._path_blocked_by_obstacles(hover_point, node.position):
                return False
        
        return True
    
    def _point_inside_obstacle(self, point):
        """检查点是否在障碍物内部"""
        for obstacle in self.obstacles:
            center = obstacle['center']  # Loc对象
            radius = obstacle['radius']
            
            distance = math.sqrt(
                (point.x - center.x)**2 + 
                (point.y - center.y)**2
            )
            
            if distance < radius + self.safety_distance:
                return True
        
        return False
    
    def _path_blocked_by_obstacles(self, start_pos, end_pos):
        """检查路径是否被障碍物阻挡"""
        for obstacle in self.obstacles:
            center = obstacle['center']
            radius = obstacle['radius'] + self.safety_distance
            
            if self._line_intersects_circle(start_pos, end_pos, center, radius):
                return True
        
        return False
    
    def _line_intersects_circle(self, start, end, center, radius):
        """检查线段是否与圆相交"""
        # 向量计算
        dx = end.x - start.x
        dy = end.y - start.y
        fx = start.x - center.x
        fy = start.y - center.y
        
        a = dx * dx + dy * dy
        
        # 处理起点和终点相同的情况
        if a == 0:
            # 检查点是否在圆内
            distance = math.sqrt(fx * fx + fy * fy)
            return distance <= radius
        
        b = 2 * (fx * dx + fy * dy)
        c = (fx * fx + fy * fy) - radius * radius
        
        discriminant = b * b - 4 * a * c
        
        if discriminant < 0:
            return False
        
        discriminant = discriminant ** 0.5
        
        t1 = (-b - discriminant) / (2 * a)
        t2 = (-b + discriminant) / (2 * a)
        
        return (0 <= t1 <= 1) or (0 <= t2 <= 1) or (t1 < 0 and t2 > 1)
    
    def _solve_coverage_optimization(self, nodes, candidate_regions):
        """使用贪心算法求解覆盖优化问题"""
        uncovered_nodes = set(nodes)
        selected_regions = []
        
        iteration = 1
        while uncovered_nodes:
            print(f"  迭代 {iteration}: 剩余未覆盖节点 {len(uncovered_nodes)}")
            
            # 选择覆盖最多未覆盖节点的区域
            best_region = None
            best_coverage = 0
            
            for region in candidate_regions:
                # 计算这个区域能覆盖多少未覆盖节点
                covered = set(region['nodes']).intersection(uncovered_nodes)
                coverage_count = len(covered)
                
                if coverage_count > best_coverage:
                    best_coverage = coverage_count
                    best_region = region
            
            if best_region is None:
                print(f"  警告: 无法覆盖剩余节点 {[n.id for n in uncovered_nodes]}")
                # 为每个未覆盖节点创建单独的悬停点
                for node in uncovered_nodes:
                    hover_point = Loc(node.position.x, node.position.y, self.hover_height)
                    selected_regions.append({
                        'nodes': [node],
                        'hover_point': hover_point,
                        'region': {'centroid': hover_point, 'type': 'fallback'}
                    })
                break
            
            # 选择这个区域
            selected_regions.append(best_region)
            uncovered_nodes -= set(best_region['nodes'])
            print(f"    选择区域: 覆盖 {best_coverage} 个节点 (节点ID: {[n.id for n in best_region['nodes']]})")
            
            iteration += 1
        
        return selected_regions
    
    def _merge_clusters(self, clusters, all_nodes):
        """尝试进一步合并聚类"""
        merged = True
        iteration = 1
        
        while merged:
            merged = False
            print(f"  合并迭代 {iteration}: 当前聚类数 {len(clusters)}")
            
            # 尝试合并任意两个聚类
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    if self._can_merge_clusters(clusters[i], clusters[j]):
                        print(f"    合并聚类 {i} 和 {j}")
                        # 合并这两个聚类
                        merged_nodes = clusters[i]['nodes'] + clusters[j]['nodes']
                        merged_region = self._calculate_multi_node_region(merged_nodes)
                        
                        if merged_region:
                            # 移除旧聚类，添加新聚类
                            new_clusters = [c for k, c in enumerate(clusters) if k != i and k != j]
                            new_clusters.append({
                                'nodes': merged_nodes,
                                'hover_point': merged_region['centroid'],
                                'region': merged_region
                            })
                            clusters = new_clusters
                            merged = True
                            break
                
                if merged:
                    break
            
            iteration += 1
        
        print(f"  合并完成: 最终聚类数 {len(clusters)}")
        return clusters
    
    def _can_merge_clusters(self, cluster1, cluster2):
        """检查两个聚类是否可以合并"""
        # 检查合并后的节点数量是否超过最大聚类大小
        total_nodes = len(cluster1['nodes']) + len(cluster2['nodes'])
        if total_nodes > self.max_size:
            return False
        
        # 尝试计算合并后的悬停区域
        merged_nodes = cluster1['nodes'] + cluster2['nodes']
        merged_region = self._calculate_multi_node_region(merged_nodes)
        
        if merged_region is None:
            return False
        
        # 新增：验证悬停点到所有节点的距离都在通信范围内
        hover_point = merged_region['centroid']
        for node in merged_nodes:
            distance = math.sqrt(
                (hover_point.x - node.position.x)**2 + 
                (hover_point.y - node.position.y)**2
            )
            if distance > self.comm_radius:
                return False  # 有节点超出通信范围，不能合并
        
        return True
    
    # ===== 节点重分配相关函数 =====
    
    def _rebalance_clusters(self, clusters):
        """平衡聚类负载"""
        print("\n--- Step 4: 节点重分配（负载均衡）---")
        
        # 1. 找出重叠节点
        overlapping_nodes = self._find_overlapping_nodes(clusters)
        print(f"  发现 {len(overlapping_nodes)} 个重叠节点")
        
        if len(overlapping_nodes) == 0:
            print("  无重叠节点，跳过重分配")
            return clusters
        
        # 2. 计算当前负载
        initial_loads = self._calculate_cluster_loads(clusters)
        initial_variance = self._calculate_load_variance(initial_loads)
        print(f"  重分配前负载方差: {initial_variance:.3f}")
        print(f"  重分配前服务时间分布: 最大{max(initial_loads):.3f}s, 最小{min(initial_loads):.3f}s, 平均{sum(initial_loads)/len(initial_loads):.3f}s")
        
        # 3. 对每个重叠节点进行重分配评估
        reallocation_count = 0
        for node_info in overlapping_nodes:
            node = node_info['node']
            current_cluster_idx = node_info['current_cluster_idx']
            candidate_cluster_indices = node_info['candidate_cluster_indices']
            
            # 计算节点在当前聚类的采集时间
            current_time = self._calculate_node_collection_time(
                node, clusters[current_cluster_idx]
            )
            
            # 找到采集时间最相近的候选聚类
            best_cluster_idx = self._find_best_cluster_by_time_similarity(
                node, current_time, candidate_cluster_indices, clusters
            )
            
            # 如果重分配能改善负载均衡，则执行
            if self._should_reallocate(node, current_cluster_idx, 
                                       best_cluster_idx, clusters, initial_loads):
                self._reassign_node(node, current_cluster_idx, 
                                   best_cluster_idx, clusters)
                # 重新计算负载（基于服务时间）
                initial_loads = self._calculate_cluster_loads(clusters)
                reallocation_count += 1
        
        print(f"  重分配了 {reallocation_count} 个节点")
        
        # 4. 处理空聚类
        clusters = self._handle_empty_clusters(clusters)
        
        # 5. 计算新负载
        final_loads = self._calculate_cluster_loads(clusters)
        final_variance = self._calculate_load_variance(final_loads)
        print(f"  重分配后负载方差: {final_variance:.3f}")
        print(f"  重分配后服务时间分布: 最大{max(final_loads):.3f}s, 最小{min(final_loads):.3f}s, 平均{sum(final_loads)/len(final_loads):.3f}s")
        
        if initial_variance > 0:
            improvement = (initial_variance - final_variance) / initial_variance * 100
            print(f"  负载改善: {improvement:.1f}%")
        
        return clusters
    
    def _find_overlapping_nodes(self, clusters):
        """找出能被多个悬停点覆盖的节点"""
        overlapping_nodes = []
        
        # 为每个节点找出所有能覆盖它的悬停点
        all_nodes = set()
        for cluster in clusters:
            all_nodes.update(cluster['nodes'])
        
        for node in all_nodes:
            candidate_clusters = []
            current_cluster_idx = None
            
            for idx, cluster in enumerate(clusters):
                hover_point = cluster['hover_point']
                
                # 检查这个悬停点是否能覆盖该节点
                if self._can_hover_cover_node(hover_point, node):
                    candidate_clusters.append(idx)
                    
                    # 记录当前所属聚类
                    if node in cluster['nodes']:
                        current_cluster_idx = idx
            
            # 如果能被多个悬停点覆盖
            if len(candidate_clusters) > 1:
                overlapping_nodes.append({
                    'node': node,
                    'current_cluster_idx': current_cluster_idx,
                    'candidate_cluster_indices': candidate_clusters
                })
        
        return overlapping_nodes
    
    def _can_hover_cover_node(self, hover_point, node):
        """检查悬停点是否能覆盖节点"""
        # 检查水平距离（通信范围是地面投影半径）
        distance = math.sqrt(
            (hover_point.x - node.position.x)**2 + 
            (hover_point.y - node.position.y)**2
        )
        if distance > self.comm_radius:  # 水平距离超出通信范围
            return False
        
        # 检查LOS（视线不被障碍物阻挡）
        if self._path_blocked_by_obstacles(hover_point, node.position):
            return False
        
        return True
    
    def _calculate_cluster_loads(self, clusters):
        """计算每个聚类的负载（服务时间）"""
        return [self._calculate_cluster_service_time(cluster) for cluster in clusters]
    
    def _calculate_load_variance(self, loads):
        """计算负载方差"""
        if len(loads) == 0:
            return 0.0
        mean = sum(loads) / len(loads)
        variance = sum((x - mean) ** 2 for x in loads) / len(loads)
        return variance
    
    def _calculate_node_collection_time(self, node, cluster):
        """计算节点的采集时间"""
        hover_point = cluster['hover_point']
        num_nodes = len(cluster['nodes'])
        
        # 计算水平距离
        distance = math.sqrt(
            (hover_point.x - node.position.x)**2 + 
            (hover_point.y - node.position.y)**2
        )
        
        # 检查通信范围约束（水平距离）
        if distance > self.comm_radius:  # 水平距离超出通信范围
            return float('inf')  # 超出通信范围，返回无穷大
        
        # 计算传输速率
        rate = self._calculate_transmission_rate(distance, num_nodes)
        
        # 采集时间 = 数据量 / 传输速率
        if rate > 0:
            collection_time = node.data_size / rate
        else:
            collection_time = float('inf')  # 传输速率为0，返回无穷大
        
        return collection_time
    
    def _calculate_transmission_rate(self, distance, num_nodes):
        """计算传输速率（使用香农公式模型，与原始代码完全一致）"""
        import numpy as np
        
        # 传输速率模型参数（与原始代码保持一致）
        B = 20e6  # 带宽 20 MHz
        Pt = 0.1  # 发射功率 20 dBm = 0.1 W
        sigma2 = 10**(-10.1)  # 噪声功率 -174 dBm/Hz * 20 MHz
        beta0 = 0.001  # 参考信道增益 -30 dB
        alpha = 2  # 路径损耗指数
        h = self.hover_height  # 固定UAV高度
        Nu = 1  # UAV数量
        
        # 计算信道增益和SNR
        G_ij = beta0 / ((distance**2 + h**2)**alpha)
        SNR = (Pt * G_ij) / sigma2
        
        # 计算传输速率（香农公式）
        Nhj = num_nodes  # 节点数量
        rate_bps = (B / (Nhj + Nu)) * np.log2(1 + SNR)
        rate_mbps = rate_bps / 1e6  # 转换为Mbps
        
        return rate_mbps
    
    def _find_best_cluster_by_time_similarity(self, node, node_time, 
                                             candidate_indices, clusters):
        """找到采集时间最相近的聚类"""
        best_cluster_idx = candidate_indices[0]
        min_time_diff = float('inf')
        
        for cluster_idx in candidate_indices:
            cluster = clusters[cluster_idx]
            
            # 计算该聚类中节点的平均采集时间
            avg_time = self._calculate_average_collection_time(cluster)
            
            # 计算时间差异
            time_diff = abs(node_time - avg_time)
            
            if time_diff < min_time_diff:
                min_time_diff = time_diff
                best_cluster_idx = cluster_idx
        
        return best_cluster_idx
    
    def _calculate_average_collection_time(self, cluster):
        """计算聚类的平均采集时间（用于相似度比较）"""
        if len(cluster['nodes']) == 0:
            return 0.0
        
        # 计算每个节点的采集时间
        collection_times = []
        for node in cluster['nodes']:
            time = self._calculate_node_collection_time(node, cluster)
            if time != float('inf'):  # 只考虑有效的采集时间
                collection_times.append(time)
        
        if not collection_times:
            return 0.0
        
        # 返回平均采集时间（用于相似度比较）
        return sum(collection_times) / len(collection_times)
    
    def _calculate_cluster_service_time(self, cluster):
        """计算聚类的服务时间（并行采集，取最大时间）"""
        if len(cluster['nodes']) == 0:
            return 0.0
        
        max_collection_time = 0.0
        for node in cluster['nodes']:
            time = self._calculate_node_collection_time(node, cluster)
            if time != float('inf'):  # 只考虑有效的采集时间
                max_collection_time = max(max_collection_time, time)
        
        return max_collection_time
    
    def _should_reallocate(self, node, current_idx, target_idx, clusters, loads):
        """判断是否应该重分配节点"""
        # 如果目标聚类就是当前聚类，不重分配
        if current_idx == target_idx:
            return False
        
        # 如果当前聚类只有1个节点，不重分配（避免空聚类）
        if len(clusters[current_idx]['nodes']) <= 1:
            return False
        
        # 计算重分配后的负载（需要重新计算服务时间）
        # 临时重分配节点
        clusters[current_idx]['nodes'].remove(node)
        clusters[target_idx]['nodes'].append(node)
        
        # 计算新的负载
        new_loads = self._calculate_cluster_loads(clusters)
        
        # 恢复原状态
        clusters[target_idx]['nodes'].remove(node)
        clusters[current_idx]['nodes'].append(node)
        
        # 如果重分配后方差减小，则重分配
        current_variance = self._calculate_load_variance(loads)
        new_variance = self._calculate_load_variance(new_loads)
        
        return new_variance < current_variance
    
    def _reassign_node(self, node, from_cluster_idx, to_cluster_idx, clusters):
        """重分配节点"""
        # 从原聚类移除
        clusters[from_cluster_idx]['nodes'].remove(node)
        
        # 添加到新聚类
        clusters[to_cluster_idx]['nodes'].append(node)
    
    def _handle_empty_clusters(self, clusters):
        """处理重分配后的空聚类"""
        non_empty_clusters = []
        empty_count = 0
        
        for cluster in clusters:
            if len(cluster['nodes']) > 0:
                non_empty_clusters.append(cluster)
            else:
                empty_count += 1
                print(f"  警告: 聚类变为空，已移除")
        
        if empty_count > 0:
            print(f"  移除了 {empty_count} 个空聚类")
        
        return non_empty_clusters


class HoverPointPlanner:
    """主悬停点规划器 (原有实现)"""
    
    def __init__(self, buildings=None, config=None):
        # 配置参数
        self.config = config or {}
        self.max_cluster_size = self.config.get('max_cluster_size', 5)
        self.collection_radius = self.config.get('collection_radius', 100)
        self.interference_factor = self.config.get('interference_factor', 0.7)
        self.base_rate = self.config.get('base_rate', 37/6)
        self.distance_penalty = self.config.get('distance_penalty', -2/150)
        
        # 新增：聚类方法选择
        self.clustering_method = self.config.get('clustering_method', 'obstacle_aware')  # 'greedy' 或 'obstacle_aware'
        self.hover_height = self.config.get('hover_height', 50.0)
        self.safety_distance = self.config.get('safety_distance', 5.0)
        self.enable_rebalancing = self.config.get('enable_rebalancing', False)
        
        # 初始化各个组件
        self.spatial_utils = SpatialUtils()
        self.los_checker = LOSChecker(buildings)
        self.overlap_merger = OverlapMerger(buildings, self.spatial_utils, self.los_checker, self.collection_radius)
        self.aoi_optimizer = AOIOptimizer(self.base_rate, self.distance_penalty, self.interference_factor)
        
        # 根据配置选择聚类器
        if self.clustering_method == 'obstacle_aware':
            # 转换建筑物为障碍物格式（使用Loc对象）
            print("使用障碍物感知聚类算法")
            obstacles = self._convert_buildings_to_obstacles(buildings)
            print(f"转换建筑物为障碍物格式完成，障碍物数量: {len(obstacles)}")
            self.clusterer = ObstacleAwareCoverageClustering(
                obstacles=obstacles,
                communication_radius=self.collection_radius,
                max_cluster_size=self.max_cluster_size,
                safety_distance=self.safety_distance,
                hover_height=self.hover_height,
                enable_rebalancing=self.enable_rebalancing
            )
            # 保存障碍物信息供优化函数使用
            self.obstacles = obstacles
            self.safety_distance = self.safety_distance
            print("障碍物感知聚类算法初始化完成")
            print(f"[调试] 已保存障碍物信息到 self.obstacles: {len(obstacles)} 个障碍物")
            print(f"[调试] 安全距离: {self.safety_distance}")
            for i, obs in enumerate(obstacles):
                print(f"[调试] 障碍物{i}: 中心=({obs['center'].x:.1f}, {obs['center'].y:.1f}), 半径={obs['radius']:.1f}")
        else:
            # 使用原有的贪心聚类器
            print("失败！！！！！使用贪心聚类算法")
            self.greedy_clusterer = GreedyClusterer(self.max_cluster_size, self.collection_radius)
        
        print(f"悬停点规划器初始化完成")
        print(f"  聚类方法: {self.clustering_method}")
        print(f"  最大聚类大小: {self.max_cluster_size}")
        print(f"  采集半径: {self.collection_radius}m")
        print(f"  建筑物数量: {len(buildings) if buildings else 0}")
    
    def _convert_buildings_to_obstacles(self, buildings):
        """将building对象转换为障碍物格式（使用Loc对象）
        
        Args:
            buildings: building对象列表，每个building有 position (Loc) 和 _R (半径) 属性
            
        Returns:
            obstacles: 障碍物列表，格式为 [{'center': Loc, 'radius': float, 'id': str}, ...]
        """
        if not buildings:
            return []
        
        obstacles = []
        for i, building in enumerate(buildings):
            # 确保center是Loc对象，z坐标设为0（地面）
            center = Loc(building.position.x, building.position.y, 0)
            obstacles.append({
                'center': center,
                'radius': building._R,
                'id': getattr(building, 'id', f'building_{i}')
            })
        
        print(f"  转换 {len(obstacles)} 个建筑物为障碍物格式（Loc对象）")
        return obstacles
    
    def _get_position_coords(self, position):
        """安全获取位置坐标，支持Loc对象和元组"""
        if hasattr(position, 'x') and hasattr(position, 'y'):
            return position.x, position.y
        else:
            return position[0], position[1]
    
    def _safe_position_access(self, position, index):
        """安全访问位置坐标的特定索引"""
        if hasattr(position, 'x') and hasattr(position, 'y'):
            return position.x if index == 0 else position.y
        else:
            return position[index]
    
    def plan_hover_points(self, sensors, mode='full_planning'):
        """主规划接口
        
        Args:
            sensors: 传感器列表(UE对象或SensorNode对象)
            mode: 规划模式，默认'full_planning'
            
        Returns:
            hover_points: HoverPoint对象列表
        """
        start_time = time.time()
        print(f"\n开始悬停点规划 (模式: {mode})")
        print(f"输入传感器: {len(sensors)}个")
        
        # 保存传感器引用（用于后续查找）
        self.sensors = sensors
        
        # Step 1: 聚类
        print("\n--- 执行聚类 ---")
        if self.clustering_method == 'obstacle_aware':
            # 使用障碍物感知聚类
            print("使用障碍物感知聚类算法")
            clusters = self.clusterer.cluster(sensors)
            
            # 将cluster格式转换为HoverPoint格式
            clustered_hover_points = []
            print(f"DEBUG: 开始转换聚类结果，聚类数: {len(clusters)}")
            for i, cluster in enumerate(clusters):
                try:
                    print(f"DEBUG: 处理聚类 {i}, 节点数: {len(cluster['nodes'])}, hover_point类型: {type(cluster['hover_point'])}")
                    print(f"DEBUG: hover_point值: {cluster['hover_point']}")
                    
                    hover_point = HoverPoint(
                        position=cluster['hover_point'],  # 已经是Loc对象
                        covered_sensors=cluster['nodes'],  # 直接使用原始传感器对象
                        collection_time=0,  # 将在后续步骤计算
                        merge_info={
                            'method': 'obstacle_aware',
                            'cluster_id': i,
                            'group_size': len(cluster['nodes']),
                            'region_type': cluster.get('region', {}).get('type', 'unknown')
                        }
                    )
                    clustered_hover_points.append(hover_point)
                    print(f"DEBUG: 聚类 {i} 转换成功")
                    
                except Exception as e:
                    import traceback
                    print(f"DEBUG: 聚类 {i} 转换失败: {e}")
                    print(f"DEBUG: 异常详情: {traceback.format_exc()}")
                    raise
            
            print(f"障碍物感知聚类完成: {len(clustered_hover_points)} 个悬停点")
        else:
            # 使用原有的贪心聚类
            print("使用贪心聚类算法")
            clustered_hover_points = self.greedy_clusterer.cluster_sensors_greedy(sensors)
        
        # Step 2: 基于传输速率模型的位置优化
        print("\n--- 执行位置优化 ---")
        optimized_hover_points = []
        
        for i, hover_point in enumerate(clustered_hover_points):
            print(f"优化悬停点 {i+1}/{len(clustered_hover_points)}")
            
            # 获取前一个和后一个悬停点位置（用于路径优化）
            prev_hover_loc = optimized_hover_points[-1].position if optimized_hover_points else None
            next_hover_loc = clustered_hover_points[i+1].position if i+1 < len(clustered_hover_points) else None
            
            # 转换为元组（优化器需要数值格式）
            if prev_hover_loc is None:
                prev_hover = (0, 0)  # 起始位置
            else:
                prev_hover = (prev_hover_loc.x, prev_hover_loc.y)
            
            if next_hover_loc is None:
                next_hover = (0, 0)  # 结束位置
            else:
                next_hover = (next_hover_loc.x, next_hover_loc.y)
            
            # 将传感器转换为节点格式
            cluster_nodes = []
            for sensor in hover_point.covered_sensors:
                cluster_nodes.append({
                    'x': sensor.position.x,
                    'y': sensor.position.y, 
                    'data_size': getattr(sensor, 'data_size', 10.0),  # 默认10MB
                    'id': getattr(sensor, 'id', 'N/A')
                })
            
            # 打印聚类节点详细信息
            print(f"   聚类节点详情:")
            for i, node in enumerate(cluster_nodes):
                print(f"     节点{i+1}: ID={node['id']}, 位置=({node['x']:.1f}, {node['y']:.1f}), 数据量={node['data_size']:.1f}MB")
            
            # 打印聚类成员信息
            sensor_ids = [getattr(sensor, 'id', f'sensor_{i}') for i, sensor in enumerate(hover_point.covered_sensors)]
            print(f"   聚类成员: {sensor_ids}")
            
            # 使用基于传输速率模型的优化（传入元组）
            optimized_position = self._optimize_hover_position_with_transmission_model(
                prev_hover, next_hover, cluster_nodes, (hover_point.position.x, hover_point.position.y)
            )
            
            # 计算优化前后的采集时间对比
            initial_time = self._calculate_collection_time_with_transmission_model(
                (hover_point.position.x, hover_point.position.y), cluster_nodes
            )
            optimized_time = self._calculate_collection_time_with_transmission_model(
                optimized_position, cluster_nodes
            )
            
            # 计算位置变化距离
            import numpy as np
            position_change = np.sqrt(
                (optimized_position[0] - hover_point.position.x)**2 + 
                (optimized_position[1] - hover_point.position.y)**2
            )
            
            # 计算改进幅度
            improvement_percent = ((initial_time - optimized_time) / initial_time * 100) if initial_time > 0 else 0
            
            # 打印优化结果对比
            print(f"   优化结果对比:")
            print(f"     位置变化:")
            print(f"       优化前: ({hover_point.position.x:.2f}, {hover_point.position.y:.2f})")
            print(f"       优化后: ({optimized_position[0]:.2f}, {optimized_position[1]:.2f})")
            print(f"       移动距离: {position_change:.2f}m")
            print(f"     采集时间对比:")
            print(f"       优化前: {initial_time:.3f}s")
            print(f"       优化后: {optimized_time:.3f}s")
            print(f"       改进幅度: {improvement_percent:.1f}%")
            
            # 创建优化后的悬停点
            optimized_hover = HoverPoint(
                position=optimized_position,
                covered_sensors=hover_point.covered_sensors,
                collection_time=optimized_time,
                merge_info=hover_point.merge_info
            )
            
            optimized_hover_points.append(optimized_hover)
        
        # Step 3: 返回结果
        planning_time = time.time() - start_time
        
        print(f"\n悬停点规划完成!")
        print(f"最终悬停点数量: {len(optimized_hover_points)}")
        print(f"规划用时: {planning_time:.2f}s")
        
        # 统计信息
        total_sensors = sum(len(hp.covered_sensors) for hp in optimized_hover_points)
        total_collection_time = sum(hp.collection_time for hp in optimized_hover_points)
        
        print(f"覆盖传感器总数: {total_sensors}")
        print(f"总预估采集时间: {total_collection_time:.2f}s")
        print(f"平均每个悬停点: {total_collection_time/len(optimized_hover_points):.2f}s")
        
        return optimized_hover_points
    
    def update_hover_points(self, current_hovers, new_sensors):
        """动态更新接口（用于实时决策）"""
        
        print(f"\n🔄 动态更新悬停点")
        print(f"当前悬停点: {len(current_hovers)}")
        print(f"新感知传感器: {len(new_sensors)}")
        
        # 简化实现：重新规划所有悬停点
        # 更复杂的增量更新可以在后续版本中实现
        
        all_sensors = []
        for hover in current_hovers:
            all_sensors.extend(hover.covered_sensors)
        all_sensors.extend(new_sensors)
        
        # 去重
        unique_sensors = []
        seen_ids = set()
        for sensor in all_sensors:
            if sensor.id not in seen_ids:
                unique_sensors.append(sensor)
                seen_ids.add(sensor.id)
        
        # 重新规划
        updated_hovers = self.plan_hover_points(unique_sensors, mode='incremental_update')
        
        return updated_hovers
    
    def evaluate_clustering_quality(self, hover_points):
        """评估聚类质量"""
        
        if not hover_points:
            return {'error': 'No hover points to evaluate'}
        
        # 基本统计
        total_sensors = sum(len(hp.covered_sensors) for hp in hover_points)
        total_collection_time = sum(hp.collection_time for hp in hover_points)
        
        # 聚类大小分布
        cluster_sizes = [len(hp.covered_sensors) for hp in hover_points]
        
        # 采集时间分布
        collection_times = [hp.collection_time for hp in hover_points]
        
        quality_metrics = {
            'hover_point_count': len(hover_points),
            'total_sensors_covered': total_sensors,
            'total_collection_time': total_collection_time,
            'average_collection_time': total_collection_time / len(hover_points),
            'cluster_size_stats': {
                'min': min(cluster_sizes),
                'max': max(cluster_sizes),
                'mean': sum(cluster_sizes) / len(cluster_sizes),
                'distribution': cluster_sizes
            },
            'collection_time_stats': {
                'min': min(collection_times),
                'max': max(collection_times),
                'mean': sum(collection_times) / len(collection_times),
                'distribution': collection_times
            }
        }
        
        return quality_metrics
    
    def _optimize_hover_position_with_transmission_model(
        self, 
        prev_hover: tuple, 
        next_hover: tuple, 
        cluster_nodes: list, 
        initial_position: tuple
    ) -> tuple:
        """
        使用传输速率模型优化悬停点位置
        
        Args:
            prev_hover: 前一个悬停点位置
            next_hover: 后一个悬停点位置  
            cluster_nodes: 聚类节点列表
            initial_position: 初始位置
            
        Returns:
            优化后的位置 (x, y)
        """
        print(f"使用传输速率模型优化位置:")
        print(f"   前一个悬停点: {prev_hover}")
        print(f"   后一个悬停点: {next_hover}")
        print(f"   聚类节点数量: {len(cluster_nodes)}")
        print(f"   初始位置: {initial_position}")
        
        try:
            from scipy.optimize import minimize
            import numpy as np
            
            # 传输速率模型参数
            B = self.config.get('bandwidth', 20e6)
            Pt = self.config.get('tx_power_W', 0.1)
            h = self.config.get('uav_height', 100)
            
            # 地空链路路径损耗模型参数 (从测试脚本移植)
            FC = self.config.get('carrier_frequency', 2e9)
            C = 3e8  # 光速
            MU_LOS = self.config.get('mu_los', 3.0)
            MU_NLOS = self.config.get('mu_nlos', 23.0)
            PHI = self.config.get('los_phi', 11.95)
            BETA = self.config.get('los_beta', 0.14)
            TX_POWER_DBM = self.config.get('tx_power_dBm', 30)
            NOISE_POWER_DBM = self.config.get('noise_power_dBm', -100)
            
            print(f"   [优化器] 使用地空链路模型进行优化")
            print(f"     发射功率: {TX_POWER_DBM} dBm, 噪声功率: {NOISE_POWER_DBM} dBm")
            
            def _calculate_air_ground_snr(hover_pos, node_pos):
                """
                计算地空链路路径损耗模型下的SNR (移植自测试脚本)
                """
                horizontal_distance = np.sqrt((hover_pos[0] - node_pos['x'])**2 + (hover_pos[1] - node_pos['y'])**2)
                total_distance = np.sqrt(horizontal_distance**2 + h**2)
                
                if total_distance < 1e-6:
                    return float('inf')

                elevation_angle_rad = np.arcsin(h / total_distance)
                elevation_angle_deg = np.rad2deg(elevation_angle_rad)
                
                p_los = 1 / (1 + PHI * np.exp(-BETA * (elevation_angle_deg - PHI)))
                
                # 附加损耗 (dB)
                additional_loss_db = p_los * MU_LOS + (1 - p_los) * MU_NLOS
                
                # 自由空间路径损耗 (dB) @ 2GHz
                fspl_db = 20 * np.log10(total_distance) + 32.45 + 20 * np.log10(FC / 1e9)
                
                total_path_loss_db = fspl_db + additional_loss_db
                
                snr_db = TX_POWER_DBM - NOISE_POWER_DBM - total_path_loss_db
                return 10**(snr_db / 10)

            def _calculate_transmission_rate(snr, cluster_size):
                """计算传输速率 (Mbps)"""
                Nhj = cluster_size
                Nu = 1  # UAV数量，通常为1
                rate_bps = (B / (Nhj + Nu)) * np.log2(1 + snr)
                rate_mbps = rate_bps / 1e6  # 转换为Mbps
                return rate_mbps
            
            # 目标函数：最小化总时间 (飞行时间 + 采集时间)
            def objective(hover_pos):
                cluster_size = len(cluster_nodes)
                
                print(f"      评估位置: ({hover_pos[0]:.2f}, {hover_pos[1]:.2f})")
                
                # 1. 计算飞行时间
                flight_time_from_prev = np.sqrt(
                    (hover_pos[0] - prev_hover[0])**2 + 
                    (hover_pos[1] - prev_hover[1])**2
                ) / 20.0  # 假设20m/s飞行速度
                flight_time_to_next = np.sqrt(
                    (next_hover[0] - hover_pos[0])**2 + 
                    (next_hover[1] - hover_pos[1])**2
                ) / 20.0
                total_flight_time = flight_time_from_prev + flight_time_to_next
                
                print(f"         飞行时间: 从上一个点={flight_time_from_prev:.3f}s, 到下一个点={flight_time_to_next:.3f}s, 总计={total_flight_time:.3f}s")
                
                # 2. 计算采集时间
                max_collection_time = 0  # 并行采集，取最大值
                
                for i, node in enumerate(cluster_nodes):
                    # 计算水平距离
                    distance = np.sqrt(
                        (hover_pos[0] - node['x'])**2 + 
                        (hover_pos[1] - node['y'])**2
                    )
                    
                    # 检查通信范围约束 (使用水平距离)
                    collection_radius = float(self.config.get('collection_radius', 100))
                    if distance > collection_radius:  # 使用配置参数
                        print(f"         节点{i+1}: 超出通信范围 (距离={distance:.2f}m, 范围={collection_radius}m)")
                        return 1e9  # 返回一个巨大的惩罚值
                    
                    # 计算SNR和传输速率
                    snr = _calculate_air_ground_snr(hover_pos, node)
                    rate = _calculate_transmission_rate(snr, cluster_size)
                    
                    # 计算采集时间
                    data_size = node.get('data_size', 10.0)  # MB，速率已经是Mbps，单位匹配
                    
                    if rate > 1e-6:
                        collection_time = data_size / rate
                    else:
                        collection_time = 1e6  # 惩罚值
                    
                    # 并行采集，取最大时间
                    max_collection_time = max(max_collection_time, collection_time)
                    print(f"         节点{i+1}: 距离={distance:.2f}m, SNR={snr:.2e}, 速率={rate:.3f}Mbps, 时间={collection_time:.3f}s")
                
                # 3. 总时间 = 飞行时间 + 采集时间
                total_time = total_flight_time + max_collection_time
                print(f"         采集时间(并行): {max_collection_time:.3f}s")
                print(f"         总时间: {total_time:.3f}s (飞行{total_flight_time:.3f}s + 采集{max_collection_time:.3f}s)")
                return total_time
            
            # 约束条件
            constraint_list = []
            
            # 边界约束：x,y ∈ [-500, 500]
            constraint_list.append({
                'type': 'ineq', 
                'fun': lambda x: x[0] + 500  # x >= -500
            })
            constraint_list.append({
                'type': 'ineq', 
                'fun': lambda x: 500 - x[0]  # x <= 500
            })
            constraint_list.append({
                'type': 'ineq', 
                'fun': lambda x: x[1] + 500  # y >= -500
            })
            constraint_list.append({
                'type': 'ineq', 
                'fun': lambda x: 500 - x[1]  # y <= 500
            })
            
            # 通信范围约束 - 所有节点水平距离都应该 ≤ 通信范围
            def communication_constraint(x):
                hover_pos = (x[0], x[1])
                collection_radius = float(self.config.get('collection_radius', 100))
                
                for node in cluster_nodes:
                    horizontal_distance = np.sqrt(
                        (hover_pos[0] - node['x'])**2 + 
                        (hover_pos[1] - node['y'])**2
                    )
                    if horizontal_distance > collection_radius:
                        return collection_radius - horizontal_distance  # 返回负值，表示违反约束
                
                return 0  # 所有节点都在范围内，返回0表示满足约束
            
            constraint_list.append({
                'type': 'ineq',
                'fun': communication_constraint
            })
            
            # 障碍物约束 - 悬停点不能在障碍物+安全距离范围内
            def obstacle_constraint(x):
                hover_pos = (x[0], x[1])
                min_safe_distance = float('inf')
                
                # 检查是否有障碍物信息
                print(f"      [障碍物约束] 检查位置 ({hover_pos[0]:.2f}, {hover_pos[1]:.2f})")
                print(f"      [障碍物约束] hasattr(self, 'obstacles'): {hasattr(self, 'obstacles')}")
                
                if hasattr(self, 'obstacles'):
                    print(f"      [障碍物约束] self.obstacles 存在: {self.obstacles is not None}")
                    if self.obstacles:
                        print(f"      [障碍物约束] 障碍物数量: {len(self.obstacles)}")
                        print(f"      [障碍物约束] 障碍物类型: {type(self.obstacles)}")
                        print(f"      [障碍物约束] 安全距离: {getattr(self, 'safety_distance', '未设置')}")
                        
                        for i, obstacle in enumerate(self.obstacles):
                            print(f"      [障碍物约束] 障碍物{i} 类型: {type(obstacle)}")
                            
                            # 处理不同的障碍物格式
                            if isinstance(obstacle, dict):
                                print(f"        障碍物{i} 字典格式: {obstacle.keys()}")
                                if 'center' in obstacle:
                                    center = obstacle['center']
                                    print(f"        障碍物{i} 中心类型: {type(center)}")
                                    if hasattr(center, 'x'):  # Loc对象
                                        center_x, center_y = center.x, center.y
                                        print(f"        障碍物{i} Loc对象: ({center_x:.1f}, {center_y:.1f})")
                                    else:  # 元组格式
                                        center_x, center_y = center[0], center[1]
                                        print(f"        障碍物{i} 元组格式: ({center_x:.1f}, {center_y:.1f})")
                                    radius = obstacle['radius']
                                else:
                                    print(f"        障碍物{i} 缺少center字段")
                                    continue
                            else:
                                # Obstacle对象格式
                                print(f"        障碍物{i} 对象格式: {type(obstacle)}")
                                center_x, center_y = obstacle.center[0], obstacle.center[1]
                                radius = obstacle.radius
                                print(f"        障碍物{i} 对象中心: ({center_x:.1f}, {center_y:.1f})")
                            
                            distance = np.sqrt((hover_pos[0] - center_x)**2 + (hover_pos[1] - center_y)**2)
                            # 约束: distance >= obstacle_radius + safety_distance
                            safety_distance = getattr(self, 'safety_distance', 8.0)  # 默认安全距离8m
                            required_distance = radius + safety_distance
                            safe_distance = distance - required_distance
                            min_safe_distance = min(min_safe_distance, safe_distance)
                            
                            print(f"        障碍物{i}: 中心=({center_x:.1f}, {center_y:.1f}), 半径={radius:.1f}, 距离={distance:.1f}, 安全距离={safety_distance:.1f}, 余量={safe_distance:.1f}")
                        
                        print(f"      [障碍物约束] 最小安全余量: {min_safe_distance:.2f}")
                    else:
                        print(f"      [障碍物约束] 障碍物列表为空")
                else:
                    # 没有障碍物信息，返回0表示满足约束
                    print(f"      [障碍物约束] 无障碍物属性")
                    min_safe_distance = 0
                
                return min_safe_distance  # 返回正值表示满足约束，负值表示违反约束
            
            constraint_list.append({
                'type': 'ineq',
                'fun': obstacle_constraint
            })
            
            # 多起点优化：尝试多个初始点
            initial_points = []
            
            # 1. 使用提供的初始位置
            if initial_position:
                initial_points.append((initial_position[0], initial_position[1]))
            
            # 2. 聚类中心
            center_x = np.mean([node['x'] for node in cluster_nodes])
            center_y = np.mean([node['y'] for node in cluster_nodes])
            initial_points.append((center_x, center_y))
            
            # 3. 节点中位数
            median_x = np.median([node['x'] for node in cluster_nodes])
            median_y = np.median([node['y'] for node in cluster_nodes])
            initial_points.append((median_x, median_y))
            
            # 4. 加权中心（按数据量加权）
            total_data = sum(node.get('data_size', 1.0) for node in cluster_nodes)
            if total_data > 0:
                weighted_x = sum(node['x'] * node.get('data_size', 1.0) for node in cluster_nodes) / total_data
                weighted_y = sum(node['y'] * node.get('data_size', 1.0) for node in cluster_nodes) / total_data
                initial_points.append((weighted_x, weighted_y))
            
            print(f"   尝试 {len(initial_points)} 个初始点")
            
            best_result = None
            best_objective = float('inf')
            
            for i, start_point in enumerate(initial_points):
                print(f"\n   起点 {i+1}: ({start_point[0]:.2f}, {start_point[1]:.2f})")
                x0 = np.array(start_point)
                
                # 确保初始点在边界内
                x0[0] = np.clip(x0[0], 0, 1000)
                x0[1] = np.clip(x0[1], 0, 1000)
                
                # 优化
                print(f"   开始scipy优化...")
                print(f"   初始位置: ({x0[0]:.2f}, {x0[1]:.2f})")
                print(f"   约束数量: {len(constraint_list)}")
                
                result = minimize(
                    objective, 
                    x0, 
                    method='SLSQP',
                    bounds=[(-500, 500), (-500, 500)],  # 添加边界约束
                    constraints=constraint_list,
                    options={'maxiter': 500, 'ftol': 1e-6, 'disp': False}
                )
                
                print(f"   优化结果:")
                print(f"   成功: {result.success}")
                print(f"   迭代次数: {result.nit}")
                print(f"   函数评估次数: {result.nfev}")
                print(f"   最终目标值: {result.fun:.6f}")
                print(f"   优化后位置: ({result.x[0]:.2f}, {result.x[1]:.2f})")
                
                # 选择最佳结果
                if result.success and result.fun < best_objective:
                    best_result = result
                    best_objective = result.fun
                    print(f"   ✅ 新的最佳结果!")
                elif result.success:
                    print(f"   ⚠️ 结果不如当前最佳 ({best_objective:.6f})")
                else:
                    print(f"   ❌ 优化失败: {result.message}")
            
            # 返回最佳结果
            if best_result and best_result.success:
                print(f"\n[成功] 多起点优化完成!")
                print(f"   最佳位置: ({best_result.x[0]:.2f}, {best_result.x[1]:.2f})")
                print(f"   最佳目标值: {best_result.fun:.6f}")
                return (float(best_result.x[0]), float(best_result.x[1]))
            else:
                print(f"\n[警告] 所有起点优化都失败，使用聚类中心")
                return (center_x, center_y)
                
        except Exception as e:
            print(f"位置优化异常: {e}")
            if best_result and best_result.success:
                print(f"使用已找到的最佳结果: ({best_result.x[0]:.2f}, {best_result.x[1]:.2f})")
                return (float(best_result.x[0]), float(best_result.x[1]))
            else:
                print(f"使用初始位置作为回退")
                return initial_position
    
    def _calculate_collection_time_with_transmission_model(
        self, 
        position: tuple, 
        cluster_nodes: list
    ) -> float:
        """
        使用传输速率模型计算采集时间
        
        Args:
            position: 悬停点位置
            cluster_nodes: 聚类节点列表
            
        Returns:
            总采集时间
        """
        try:
            import numpy as np
            
            # 传输速率模型参数
            B = self.config.get('bandwidth', 20e6)
            Pt = self.config.get('tx_power_W', 0.1)
            h = self.config.get('uav_height', 100)
            
            # 地空链路路径损耗模型参数 (从测试脚本移植)
            FC = self.config.get('carrier_frequency', 2e9)
            C = 3e8  # 光速
            MU_LOS = self.config.get('mu_los', 3.0)
            MU_NLOS = self.config.get('mu_nlos', 23.0)
            PHI = self.config.get('los_phi', 11.95)
            BETA = self.config.get('los_beta', 0.14)
            TX_POWER_DBM = self.config.get('tx_power_dBm', 30)
            NOISE_POWER_DBM = self.config.get('noise_power_dBm', -100)
            
            print(f"   [优化器] 使用地空链路模型进行优化")
            print(f"     发射功率: {TX_POWER_DBM} dBm, 噪声功率: {NOISE_POWER_DBM} dBm")
            
            def _calculate_air_ground_snr(hover_pos, node_pos):
                """
                计算地空链路路径损耗模型下的SNR (移植自测试脚本)
                """
                horizontal_distance = np.sqrt((hover_pos[0] - node_pos['x'])**2 + (hover_pos[1] - node_pos['y'])**2)
                total_distance = np.sqrt(horizontal_distance**2 + h**2)
                
                if total_distance < 1e-6:
                    return float('inf')

                elevation_angle_rad = np.arcsin(h / total_distance)
                elevation_angle_deg = np.rad2deg(elevation_angle_rad)
                
                p_los = 1 / (1 + PHI * np.exp(-BETA * (elevation_angle_deg - PHI)))
                
                # 附加损耗 (dB)
                additional_loss_db = p_los * MU_LOS + (1 - p_los) * MU_NLOS
                
                # 自由空间路径损耗 (dB) @ 2GHz
                fspl_db = 20 * np.log10(total_distance) + 32.45 + 20 * np.log10(FC / 1e9)
                
                total_path_loss_db = fspl_db + additional_loss_db
                
                snr_db = TX_POWER_DBM - NOISE_POWER_DBM - total_path_loss_db
                return 10**(snr_db / 10)

            def _calculate_transmission_rate(snr, cluster_size):
                """计算传输速率 (Mbps)"""
                Nhj = cluster_size
                Nu = 1  # UAV数量，通常为1
                rate_bps = (B / (Nhj + Nu)) * np.log2(1 + snr)
                rate_mbps = rate_bps / 1e6  # 转换为Mbps
                return rate_mbps
            
            max_collection_time = 0
            cluster_size = len(cluster_nodes)
            
            for node in cluster_nodes:
                # 计算水平距离
                distance = np.sqrt(
                    (position[0] - node['x'])**2 + 
                    (position[1] - node['y'])**2
                )
                
                # 计算SNR和传输速率
                snr = _calculate_air_ground_snr(position, node)
                rate = _calculate_transmission_rate(snr, cluster_size)
                
                # 计算采集时间
                data_size = node.get('data_size', 1.0)
                if rate > 0:
                    collection_time = data_size / rate
                else:
                    collection_time = 1e6  # 惩罚值
                
                max_collection_time = max(max_collection_time, collection_time)
            
            return max_collection_time
            
        except Exception as e:
            print(f"采集时间计算异常: {e}")
            return 1e6  # 返回大值作为惩罚


class EndToEndHoverOptimizer:
    """
    端到端悬停点优化器 - 新增的多约束优化功能
    
    实现多约束条件下的悬停点优化算法，支持：
    - 通信范围约束
    - 障碍物安全距离约束  
    - 视线(LOS)约束
    - 路径优化考虑
    - 多起点并行优化
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化端到端悬停点优化器
        
        Args:
            config: 配置参数字典，包含算法参数和优化选项
        """
        self.config = self._load_default_config()
        if config:
            self.config.update(config)
        
        self.logger = self._setup_logger()
        self.logger.info("EndToEndHoverOptimizer initialized")
        
        # 优化算法状态
        self._last_result: Optional[OptimizationResult] = None
        self._optimization_history: List[OptimizationResult] = []
     
    def optimize_hover_point(
        self,
        prev_hover: Tuple[float, float],
        next_hover: Tuple[float, float],
        cluster_nodes: List[ClusterNode],
        constraints: OptimizationConstraints
    ) -> OptimizationResult:
        """
        主要接口方法：优化悬停点位置
        
        Args:
            prev_hover: 前一个悬停点位置 (x, y)
            next_hover: 下一个悬停点位置 (x, y)
            cluster_nodes: 当前聚类内的节点列表
            constraints: 优化约束条件
            
        Returns:
            OptimizationResult: 包含优化结果和元数据的完整结果对象
            
        Raises:
            InvalidInputError: 输入数据无效
            InfeasibleConstraintsError: 约束条件不可满足
            OptimizationFailureError: 优化算法失败
            ComputationTimeoutError: 计算超时
        """
        start_time = self._get_current_time()
        
        try:
            # 第一步：数据预处理和验证
            self.logger.info("Starting hover point optimization")
            processed_data = self._preprocess_data(cluster_nodes, constraints)
            
            # 第二步：计算可行域
            feasible_region = self._calculate_feasible_region(constraints, cluster_nodes)
            
            # 第三步：生成初始点
            initial_points = self._generate_initial_points(
                feasible_region, prev_hover, next_hover, cluster_nodes
            )
            
            # 第四步：多起点优化
            optimization_result = self._multi_start_optimization(
                initial_points, prev_hover, next_hover, cluster_nodes, constraints
            )
            
            # 第五步：结果后处理和验证
            final_result = self._post_process_result(
                optimization_result, constraints, cluster_nodes
            )
            
            # 记录结果
            final_result.computation_time = self._get_current_time() - start_time
            self._last_result = final_result
            self._optimization_history.append(final_result)
            
            self.logger.info(f"Optimization completed: {final_result.status.value}")
            return final_result
            
        except Exception as e:
            computation_time = self._get_current_time() - start_time
            error_result = OptimizationResult(
                position=(0.0, 0.0),
                status=OptimizationStatus.FAILED,
                objective_value=float('inf'),
                constraint_violations={},
                computation_time=computation_time,
                iterations=0,
                metadata={'error': str(e)}
            )
            self.logger.error(f"Optimization failed: {str(e)}")
            return error_result
    
    def _preprocess_data(
        self, 
        cluster_nodes: List[ClusterNode], 
        constraints: OptimizationConstraints
    ) -> Dict[str, Any]:
        """
        数据预处理和验证模块
        
        Args:
            cluster_nodes: 聚类节点列表
            constraints: 优化约束条件
            
        Returns:
            Dict: 预处理后的数据字典
            
        Raises:
            InvalidInputError: 输入数据无效
        """
        self.logger.debug("Starting data preprocessing")
        
        # 1. 输入数据验证
        self._validate_input_data(cluster_nodes, constraints)
        
        # 2. 节点数据标准化
        normalized_nodes = self._normalize_cluster_nodes(cluster_nodes, constraints)
        
        # 3. 约束参数预处理
        processed_constraints = self._preprocess_constraints(constraints)
        
        # 4. 距离矩阵预计算
        distance_matrix = self._compute_distance_matrix(normalized_nodes)
        
        # 5. 权重系数计算
        node_weights = self._compute_node_weights(normalized_nodes)
        
        # 6. 优化参数生成
        optimization_params = self._generate_optimization_params(
            normalized_nodes, processed_constraints
        )
        
        preprocessed_data = {
            'normalized_nodes': normalized_nodes,
            'processed_constraints': processed_constraints,
            'distance_matrix': distance_matrix,
            'node_weights': node_weights,
            'optimization_params': optimization_params,
            'validation_info': {
                'node_count': len(normalized_nodes),
                'constraint_count': len(processed_constraints['obstacles']),
                'map_area': self._calculate_map_area(constraints.map_bounds),
                'preprocessing_timestamp': self._get_current_time()
            }
        }
        
        self.logger.debug(f"Data preprocessing completed: {len(normalized_nodes)} nodes processed")
        return preprocessed_data
    
    def _validate_input_data(
        self, 
        cluster_nodes: List[ClusterNode], 
        constraints: OptimizationConstraints
    ) -> None:
        """验证输入数据的有效性"""
        
        # 验证节点数据
        if not cluster_nodes:
            raise InvalidInputError("聚类节点列表不能为空")
        

        # 检查节点ID唯一性
        node_ids = [node.node_id for node in cluster_nodes]
        if len(set(node_ids)) != len(node_ids):
            raise InvalidInputError("节点ID必须唯一")
        
        # 验证节点位置和参数
        for i, node in enumerate(cluster_nodes):
            # 位置坐标验证
            if not self._is_valid_position(node.position, constraints.map_bounds):
                raise InvalidInputError(f"节点{node.node_id}位置超出地图边界: {node.position}")
            
            # 数据需求验证
            if node.data_demand <= 0:
                raise InvalidInputError(f"节点{node.node_id}数据需求必须大于0: {node.data_demand}")
            
            # 优先级验证
            if node.priority < 0:
                raise InvalidInputError(f"节点{node.node_id}优先级不能为负数: {node.priority}")
        
        # 验证约束条件
        if constraints.communication_range <= 0:
            raise InvalidInputError(f"通信范围必须大于0: {constraints.communication_range}")
        
        if constraints.safety_distance < 0:
            raise InvalidInputError(f"安全距离不能为负数: {constraints.safety_distance}")
        
        # 验证地图边界
        x_min, y_min, x_max, y_max = constraints.map_bounds
        if x_max <= x_min or y_max <= y_min:
            raise InvalidInputError(f"地图边界无效: {constraints.map_bounds}")
        
        # 验证障碍物
        for i, obstacle in enumerate(constraints.obstacles):
            if obstacle.radius <= 0:
                raise InvalidInputError(f"障碍物{i}半径必须大于0: {obstacle.radius}")
            
            if not self._is_valid_position(obstacle.center, constraints.map_bounds):
                raise InvalidInputError(f"障碍物{i}中心超出地图边界: {obstacle.center}")
        
        self.logger.debug("Input data validation passed")
    
    def _normalize_cluster_nodes(
        self, 
        cluster_nodes: List[ClusterNode], 
        constraints: OptimizationConstraints
    ) -> List[Dict[str, Any]]:
        """标准化聚类节点数据"""
        
        normalized_nodes = []
        
        # 计算数据需求的统计信息用于归一化
        data_demands = [node.data_demand for node in cluster_nodes]
        min_demand = min(data_demands)
        max_demand = max(data_demands)
        demand_range = max_demand - min_demand if max_demand > min_demand else 1.0
        
        # 计算优先级的统计信息
        priorities = [node.priority for node in cluster_nodes]
        min_priority = min(priorities)
        max_priority = max(priorities)
        priority_range = max_priority - min_priority if max_priority > min_priority else 1.0
        
        for node in cluster_nodes:
            # 归一化数据需求 (0-1范围)
            normalized_demand = (node.data_demand - min_demand) / demand_range if demand_range > 0 else 0.5
            
            # 归一化优先级 (0-1范围)
            normalized_priority = (node.priority - min_priority) / priority_range if priority_range > 0 else 0.5
            
            normalized_node = {
                'node_id': node.node_id,
                'position': node.position,
                'original_data_demand': node.data_demand,
                'normalized_data_demand': normalized_demand,
                'original_priority': node.priority,
                'normalized_priority': normalized_priority,
                'map_relative_position': self._get_relative_position(node.position, constraints.map_bounds)
            }
            
            normalized_nodes.append(normalized_node)
        
        self.logger.debug(f"Normalized {len(normalized_nodes)} cluster nodes")
        return normalized_nodes
    
    def _calculate_feasible_region(
        self, 
        constraints: OptimizationConstraints,
        cluster_nodes: List[ClusterNode]
    ) -> Dict[str, Any]:
        """
        可行域计算模块
        
        Args:
            constraints: 优化约束条件
            cluster_nodes: 聚类节点列表
            
        Returns:
            Dict: 可行域描述和相关信息
        """
        self.logger.debug("Starting feasible region calculation")
        
        # 1. 基于通信范围约束计算可行区域
        communication_regions = self._calculate_communication_feasible_regions(
            cluster_nodes, constraints.communication_range
        )
        
        # 2. 计算障碍物禁止区域
        obstacle_forbidden_regions = self._calculate_obstacle_forbidden_regions(
            constraints.obstacles, constraints.safety_distance
        )
        
        # 3. 计算地图边界约束
        map_boundary = self._get_map_boundary_constraints(constraints.map_bounds)
        
        # 4. 计算LOS约束影响区域（如果需要）
        los_constraints = None
        if constraints.los_required:
            los_constraints = self._calculate_los_constraints(
                cluster_nodes, constraints.obstacles
            )
        
        # 5. 计算可行域交集
        feasible_intersection = self._compute_feasible_intersection(
            communication_regions, obstacle_forbidden_regions, map_boundary, los_constraints
        )
        
        # 6. 生成可行域网格采样点
        feasible_grid_points = self._generate_feasible_grid_points(
            feasible_intersection, constraints.map_bounds
        )
        
        # 7. 计算可行域统计信息
        feasible_stats = self._calculate_feasible_region_statistics(
            feasible_intersection, feasible_grid_points, constraints.map_bounds
        )
        
        feasible_region = {
            'communication_regions': communication_regions,
            'obstacle_forbidden_regions': obstacle_forbidden_regions,
            'map_boundary': map_boundary,
            'los_constraints': los_constraints,
            'feasible_intersection': feasible_intersection,
            'grid_points': feasible_grid_points,
            'statistics': feasible_stats,
            'is_feasible': len(feasible_grid_points) > 0,
            'complexity_score': self._calculate_region_complexity(feasible_intersection)
        }
        
        self.logger.debug(f"Feasible region calculated: {len(feasible_grid_points)} grid points")
        
        if not feasible_region['is_feasible']:
            self.logger.warning("No feasible region found - constraints may be too restrictive")
        
        return feasible_region
    
    def _generate_initial_points(
        self,
        feasible_region: Dict[str, Any],
        prev_hover: Tuple[float, float],
        next_hover: Tuple[float, float],
        cluster_nodes: List[ClusterNode]
    ) -> List[Tuple[float, float]]:
        """
        初始点生成模块
        
        Args:
            feasible_region: 可行域信息
            prev_hover: 前一个悬停点位置
            next_hover: 下一个悬停点位置
            cluster_nodes: 聚类节点列表
            
        Returns:
            List: 初始优化点列表
        """
        self.logger.debug("Starting initial points generation")
        
        if not feasible_region.get('is_feasible'):
            self.logger.warning("No feasible region available for initial point generation")
            return []
        
        initial_points = []
        target_num_points = self.config.get('num_start_points', 15)
        
        # 策略1: 几何质心法
        centroid_points = self._generate_geometric_centroid_points(
            cluster_nodes, prev_hover, next_hover, feasible_region
        )
        initial_points.extend(centroid_points)
        
        # 策略2: 网格采样法
        if len(initial_points) < target_num_points:
            grid_points = self._generate_grid_based_points(
                feasible_region, target_num_points - len(initial_points)
            )
            initial_points.extend(grid_points)
        
        # 策略3: 路径优化启发式法
        if len(initial_points) < target_num_points:
            path_heuristic_points = self._generate_path_heuristic_points(
                prev_hover, next_hover, cluster_nodes, feasible_region,
                target_num_points - len(initial_points)
            )
            initial_points.extend(path_heuristic_points)
        
        # 策略4: 随机采样法（填充不足）
        if len(initial_points) < target_num_points:
            random_points = self._generate_random_points(
                feasible_region, target_num_points - len(initial_points)
            )
            initial_points.extend(random_points)
        
        # 策略5: 边界探索法
        boundary_points = self._generate_boundary_exploration_points(
            feasible_region, min(3, max(0, target_num_points - len(initial_points)))
        )
        initial_points.extend(boundary_points)
        
        # 去重和验证
        unique_initial_points = self._deduplicate_and_validate_points(
            initial_points, feasible_region
        )
        
        # 如果点数仍然不足，尝试密集化策略
        if len(unique_initial_points) < max(5, target_num_points // 3):
            densified_points = self._densify_initial_points(
                unique_initial_points, feasible_region, target_num_points
            )
            unique_initial_points = densified_points
        
        self.logger.debug(f"Generated {len(unique_initial_points)} initial points")
        return unique_initial_points
    
    def _multi_start_optimization(
        self,
        initial_points: List[Tuple[float, float]],
        prev_hover: Tuple[float, float],
        next_hover: Tuple[float, float],
        cluster_nodes: List[ClusterNode],
        constraints: OptimizationConstraints
    ) -> OptimizationResult:
        """
        多起点优化策略
        
        Args:
            initial_points: 初始优化点列表
            prev_hover: 前一个悬停点
            next_hover: 下一个悬停点
            cluster_nodes: 聚类节点列表
            constraints: 优化约束条件
            
        Returns:
            OptimizationResult: 最佳优化结果
        """
        start_time = self._get_current_time()
        
        if not initial_points:
            return OptimizationResult(
                position=(0.0, 0.0),
                status=OptimizationStatus.INVALID_INPUT,
                objective_value=float('inf'),
                constraint_violations={},
                computation_time=0.0,
                iterations=0,
                metadata={'error': 'No initial points provided'}
            )
        
        # 获取预处理数据
        preprocessed_data = self._preprocess_data(cluster_nodes, constraints)
        
        # 并行或串行优化策略选择
        use_parallel = (
            len(initial_points) >= 4 and 
            self.config.get('parallel_processes', 1) > 1
        )
        
        if use_parallel:
            optimization_results = self._parallel_multi_start_optimization(
                initial_points, prev_hover, next_hover, 
                cluster_nodes, constraints, preprocessed_data
            )
        else:
            optimization_results = self._sequential_multi_start_optimization(
                initial_points, prev_hover, next_hover,
                cluster_nodes, constraints, preprocessed_data
            )
        
        # 选择最佳结果
        best_result = self._select_best_result(optimization_results)
        
        # 更新计算时间和元数据
        total_computation_time = self._get_current_time() - start_time
        best_result.computation_time = total_computation_time
        
        # 增强元数据
        if 'multi_start_info' not in best_result.metadata:
            best_result.metadata['multi_start_info'] = {}
        
        best_result.metadata['multi_start_info'].update({
            'total_initial_points': len(initial_points),
            'successful_optimizations': len([r for r in optimization_results 
                                           if r.status == OptimizationStatus.SUCCESS]),
            'parallel_execution': use_parallel,
            'result_diversity': self._calculate_result_diversity(optimization_results),
            'convergence_analysis': self._analyze_convergence_patterns(optimization_results)
        })
        
        self.logger.debug(f"Multi-start optimization completed: {len(optimization_results)} runs, "
                         f"best objective: {best_result.objective_value:.6f}")
        
        return best_result
    
    def _post_process_result(
        self,
        result: OptimizationResult,
        constraints: OptimizationConstraints,
        cluster_nodes: List[ClusterNode]
    ) -> OptimizationResult:
        """
        结果后处理和验证模块
        
        Args:
            result: 原始优化结果
            constraints: 优化约束条件
            cluster_nodes: 聚类节点列表
            
        Returns:
            OptimizationResult: 后处理和验证后的结果
        """
        self.logger.debug("Starting result post-processing and validation")
        
        # 1. 结果有效性验证
        validation_report = self._validate_optimization_result(
            result, constraints, cluster_nodes
        )
        
        # 2. 性能指标计算
        performance_metrics = self._calculate_performance_metrics(
            result, constraints, cluster_nodes
        )
        
        # 3. 约束满足度详细分析
        constraint_analysis = self._detailed_constraint_analysis(
            result, constraints, cluster_nodes
        )
        
        # 4. 解的质量评估
        solution_quality = self._evaluate_solution_quality(
            result, constraints, cluster_nodes
        )
        
        # 5. 备选方案生成（如果需要）
        alternative_solutions = self._generate_alternative_solutions(
            result, constraints, cluster_nodes
        )
        
        # 6. 结果后处理和调整
        processed_result = self._apply_post_processing_adjustments(
            result, validation_report, performance_metrics
        )
        
        # 7. 增强元数据
        processed_result.metadata.update({
            'post_processing': {
                'validation_report': validation_report,
                'performance_metrics': performance_metrics,
                'constraint_analysis': constraint_analysis,
                'solution_quality': solution_quality,
                'alternative_solutions': alternative_solutions,
                'processing_timestamp': self._get_current_time()
            }
        })
        
        # 8. 最终状态更新
        processed_result = self._update_final_status(
            processed_result, validation_report, constraint_analysis
        )
        
        self.logger.debug(f"Result post-processing completed: status = {processed_result.status.value}")
        return processed_result
    
    def _load_default_config(self) -> Dict[str, Any]:
        """加载默认配置"""
        return {
            'algorithm': 'multi_start_sqp',
            'max_iterations': 1000,
            'tolerance': 1e-6,
            'num_start_points': 15,
            'parallel_processes': 4,
            'timeout_seconds': 30.0,
            'verbose': False
        }
    
    def _setup_logger(self) -> logging.Logger:
        """设置日志记录器"""
        logger = logging.getLogger('EndToEndHoverOptimizer')
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
    
    def _get_current_time(self) -> float:
        """获取当前时间戳"""
        return time.time()
    
    def get_last_result(self) -> Optional[OptimizationResult]:
        """获取最后一次优化结果"""
        return self._last_result
    
    def get_optimization_history(self) -> List[OptimizationResult]:
        """获取优化历史记录"""
        return self._optimization_history.copy()
    
    def clear_history(self) -> None:
        """清空优化历史记录"""
        self._optimization_history.clear()
        self.logger.info("Optimization history cleared")


def create_end_to_end_optimizer(config: Optional[Dict[str, Any]] = None) -> EndToEndHoverOptimizer:
    """
    创建端到端悬停点优化器实例的工厂函数
    
    Args:
        config: 可选的配置参数
        
    Returns:
        EndToEndHoverOptimizer: 配置好的优化器实例
    """
    return EndToEndHoverOptimizer(config)


def optimize_single_hover_point(
    prev_hover: Tuple[float, float],
    next_hover: Tuple[float, float],
    cluster_nodes: List[Dict[str, Any]],
    constraints: Dict[str, Any],
    config: Optional[Dict[str, Any]] = None
) -> Tuple[float, float, bool, Dict[str, Any]]:
    """
    便利函数：优化单个悬停点
    
    Args:
        prev_hover: 前一个悬停点
        next_hover: 下一个悬停点  
        cluster_nodes: 节点数据列表
        constraints: 约束条件字典
        config: 可选配置
        
    Returns:
        Tuple: (x, y, success, metadata)
    """
    try:
        # 转换数据格式
        nodes = [
            ClusterNode(
                node_id=node.get('id', i),
                position=(node['x'], node['y']),
                data_demand=node.get('data_demand', 1.0),
                priority=node.get('priority', 1.0)
            )
            for i, node in enumerate(cluster_nodes)
        ]
        
        obstacles = [
            Obstacle(
                center=(obs['x'], obs['y']),
                radius=obs['radius'],
                height=obs.get('height', float('inf'))
            )
            for obs in constraints.get('obstacles', [])
        ]
        
        opt_constraints = OptimizationConstraints(
            communication_range=constraints['communication_range'],
            obstacles=obstacles,
            safety_distance=constraints['safety_distance'],
            map_bounds=constraints['map_bounds'],
            los_required=constraints.get('los_required', True)
        )
        
        # 执行优化
        optimizer = create_end_to_end_optimizer(config)
        result = optimizer.optimize_hover_point(prev_hover, next_hover, nodes, opt_constraints)
        
        success = result.status == OptimizationStatus.SUCCESS
        metadata = {
            'status': result.status.value,
            'objective_value': result.objective_value,
            'computation_time': result.computation_time,
            'iterations': result.iterations,
            'constraint_violations': result.constraint_violations
        }
        
        # 安全获取位置坐标
        if hasattr(result.position, 'x') and hasattr(result.position, 'y'):
            result_x, result_y = result.position.x, result.position.y
        else:
            result_x, result_y = result.position[0], result.position[1]
        return result_x, result_y, success, metadata
        
    except Exception as e:
        return 0.0, 0.0, False, {'error': str(e)}
    
    def _preprocess_constraints(self, constraints: OptimizationConstraints) -> Dict[str, Any]:
        """预处理约束条件"""
        
        # 障碍物膨胀处理
        inflated_obstacles = []
        for obstacle in constraints.obstacles:
            inflated_obstacle = {
                'center': obstacle.center,
                'original_radius': obstacle.radius,
                'inflated_radius': obstacle.radius + constraints.safety_distance,
                'height': obstacle.height,
                'safety_margin': constraints.safety_distance
            }
            inflated_obstacles.append(inflated_obstacle)
        
        # 通信范围处理
        effective_comm_range = constraints.communication_range * 0.9  # 保留10%安全余量
        
        processed_constraints = {
            'communication_range': constraints.communication_range,
            'effective_comm_range': effective_comm_range,
            'safety_distance': constraints.safety_distance,
            'map_bounds': constraints.map_bounds,
            'los_required': constraints.los_required,
            'height_bounds': (constraints.min_hover_height, constraints.max_hover_height),
            'obstacles': inflated_obstacles,
            'map_area': self._calculate_map_area(constraints.map_bounds),
            'obstacle_coverage_ratio': self._calculate_obstacle_coverage_ratio(
                inflated_obstacles, constraints.map_bounds
            )
        }
        
        self.logger.debug(f"Processed constraints: {len(inflated_obstacles)} obstacles")
        return processed_constraints
    
    def _compute_distance_matrix(self, normalized_nodes: List[Dict[str, Any]]) -> Dict[str, Any]:
        """计算节点间距离矩阵"""
        
        n = len(normalized_nodes)
        distance_matrix = {}
        
        # 计算所有节点对之间的欧几里得距离
        distances = []
        for i in range(n):
            row = []
            for j in range(n):
                if i == j:
                    distance = 0.0
                else:
                    pos1 = normalized_nodes[i]['position']
                    pos2 = normalized_nodes[j]['position']
                    distance = ((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)**0.5
                row.append(distance)
            distances.append(row)
        
        # 计算统计信息
        all_distances = [d for row in distances for d in row if d > 0]
        
        distance_matrix = {
            'matrix': distances,
            'node_count': n,
            'statistics': {
                'min_distance': min(all_distances) if all_distances else 0,
                'max_distance': max(all_distances) if all_distances else 0,
                'mean_distance': sum(all_distances) / len(all_distances) if all_distances else 0,
                'total_pairs': len(all_distances)
            }
        }
        
        self.logger.debug(f"Computed distance matrix: {n}x{n}")
        return distance_matrix
    
    def _compute_node_weights(self, normalized_nodes: List[Dict[str, Any]]) -> Dict[str, Any]:
        """计算节点权重"""
        
        node_weights = {}
        total_weight = 0.0
        
        for node in normalized_nodes:
            # 综合权重 = 数据需求权重 * 优先级权重
            data_weight = node['normalized_data_demand']
            priority_weight = node['normalized_priority']
            
            # 使用加权平均，数据需求占70%，优先级占30%
            combined_weight = 0.7 * data_weight + 0.3 * priority_weight
            
            node_weights[node['node_id']] = {
                'data_weight': data_weight,
                'priority_weight': priority_weight,
                'combined_weight': combined_weight,
                'original_demand': node['original_data_demand'],
                'original_priority': node['original_priority']
            }
            
            total_weight += combined_weight
        
        # 归一化权重使其总和为1
        if total_weight > 0:
            for node_id in node_weights:
                node_weights[node_id]['normalized_weight'] = (
                    node_weights[node_id]['combined_weight'] / total_weight
                )
        
        weights_summary = {
            'node_weights': node_weights,
            'total_weight': total_weight,
            'weight_distribution': [
                node_weights[node['node_id']]['normalized_weight'] 
                for node in normalized_nodes
            ]
        }
        
        self.logger.debug(f"Computed weights for {len(node_weights)} nodes")
        return weights_summary
    
    def _generate_optimization_params(
        self, 
        normalized_nodes: List[Dict[str, Any]], 
        processed_constraints: Dict[str, Any]
    ) -> Dict[str, Any]:
        """生成优化参数"""
        
        # 目标函数权重系数
        objective_weights = {
            'collection_efficiency': 0.4,  # 数据收集效率
            'path_length': 0.3,            # 路径长度优化
            'coverage_quality': 0.2,       # 覆盖质量
            'constraint_penalty': 0.1      # 约束违反惩罚
        }
        
        # 约束容差设置
        constraint_tolerances = {
            'communication_range_tolerance': processed_constraints['communication_range'] * 0.01,
            'obstacle_safety_tolerance': processed_constraints['safety_distance'] * 0.1,
            'position_precision': 0.1,  # 位置精度（米）
            'los_tolerance': 1.0        # LOS检查容差
        }
        
        # 搜索空间边界
        x_min, y_min, x_max, y_max = processed_constraints['map_bounds']
        margin = min(processed_constraints['communication_range'] * 0.1, 10.0)
        
        search_bounds = {
            'x_bounds': (x_min + margin, x_max - margin),
            'y_bounds': (y_min + margin, y_max - margin),
            'search_area': (x_max - x_min - 2*margin) * (y_max - y_min - 2*margin)
        }
        
        # 优化算法参数
        algorithm_params = {
            'max_iterations': self.config.get('max_iterations', 1000),
            'tolerance': self.config.get('tolerance', 1e-6),
            'step_size': min(processed_constraints['communication_range'] * 0.01, 1.0),
            'convergence_window': 10,  # 收敛判断窗口
            'timeout_seconds': self.config.get('timeout_seconds', 30.0)
        }
        
        optimization_params = {
            'objective_weights': objective_weights,
            'constraint_tolerances': constraint_tolerances,
            'search_bounds': search_bounds,
            'algorithm_params': algorithm_params,
            'node_count': len(normalized_nodes),
            'constraint_complexity': len(processed_constraints['obstacles']) + (1 if processed_constraints['los_required'] else 0)
        }
        
        self.logger.debug("Generated optimization parameters")
        return optimization_params
    
    def _is_valid_position(self, position: Tuple[float, float], map_bounds: Tuple[float, float, float, float]) -> bool:
        """检查位置是否在地图边界内"""
        x, y = position
        x_min, y_min, x_max, y_max = map_bounds
        return x_min <= x <= x_max and y_min <= y <= y_max
    
    def _get_relative_position(self, position: Tuple[float, float], map_bounds: Tuple[float, float, float, float]) -> Tuple[float, float]:
        """获取相对于地图的归一化位置 (0-1范围)"""
        x, y = position
        x_min, y_min, x_max, y_max = map_bounds
        
        rel_x = (x - x_min) / (x_max - x_min) if x_max > x_min else 0.5
        rel_y = (y - y_min) / (y_max - y_min) if y_max > y_min else 0.5
        
        return (rel_x, rel_y)
    
    def _calculate_map_area(self, map_bounds: Tuple[float, float, float, float]) -> float:
        """计算地图面积"""
        x_min, y_min, x_max, y_max = map_bounds
        return (x_max - x_min) * (y_max - y_min)
    
    def _calculate_obstacle_coverage_ratio(
        self, 
        inflated_obstacles: List[Dict[str, Any]], 
        map_bounds: Tuple[float, float, float, float]
    ) -> float:
        """计算障碍物覆盖率"""
        if not inflated_obstacles:
            return 0.0
        
        map_area = self._calculate_map_area(map_bounds)
        if map_area <= 0:
            return 0.0
        
        # 简化计算：假设障碍物不重叠
        total_obstacle_area = sum(
            3.14159 * obs['inflated_radius']**2 
            for obs in inflated_obstacles
        )
        
        coverage_ratio = min(total_obstacle_area / map_area, 1.0)
        return coverage_ratio
    
    def _calculate_communication_feasible_regions(
        self, 
        cluster_nodes: List[ClusterNode], 
        communication_range: float
    ) -> Dict[str, Any]:
        """计算基于通信范围约束的可行区域"""
        
        communication_circles = []
        for node in cluster_nodes:
            circle = {
                'center': node.position,
                'radius': communication_range,
                'node_id': node.node_id,
                'data_demand': node.data_demand
            }
            communication_circles.append(circle)
        
        # 计算所有通信圆的交集区域
        if len(communication_circles) == 1:
            # 单个节点情况
            intersection_region = communication_circles[0]
            intersection_type = 'single_circle'
        else:
            # 多个节点情况 - 计算交集
            intersection_region = self._compute_circles_intersection(communication_circles)
            intersection_type = 'multiple_circles_intersection'
        
        return {
            'circles': communication_circles,
            'intersection_region': intersection_region,
            'intersection_type': intersection_type,
            'node_count': len(cluster_nodes),
            'total_coverage_area': sum(3.14159 * c['radius']**2 for c in communication_circles)
        }
    
    def _calculate_obstacle_forbidden_regions(
        self, 
        obstacles: List[Obstacle], 
        safety_distance: float
    ) -> Dict[str, Any]:
        """计算障碍物禁止区域"""
        
        forbidden_circles = []
        for i, obstacle in enumerate(obstacles):
            # 障碍物区域 = 原始半径 + 安全距离
            forbidden_circle = {
                'center': obstacle.center,
                'radius': obstacle.radius + safety_distance,
                'original_radius': obstacle.radius,
                'safety_margin': safety_distance,
                'obstacle_id': i,
                'height': obstacle.height
            }
            forbidden_circles.append(forbidden_circle)
        
        # 计算总禁止面积
        total_forbidden_area = sum(3.14159 * c['radius']**2 for c in forbidden_circles)
        
        return {
            'forbidden_circles': forbidden_circles,
            'obstacle_count': len(obstacles),
            'total_forbidden_area': total_forbidden_area,
            'safety_distance': safety_distance
        }
    
    def _get_map_boundary_constraints(
        self, 
        map_bounds: Tuple[float, float, float, float]
    ) -> Dict[str, Any]:
        """获取地图边界约束"""
        
        x_min, y_min, x_max, y_max = map_bounds
        
        return {
            'bounds': map_bounds,
            'x_range': (x_min, x_max),
            'y_range': (y_min, y_max),
            'width': x_max - x_min,
            'height': y_max - y_min,
            'area': (x_max - x_min) * (y_max - y_min),
            'center': ((x_min + x_max) / 2, (y_min + y_max) / 2)
        }
    
    def _calculate_los_constraints(
        self, 
        cluster_nodes: List[ClusterNode], 
        obstacles: List[Obstacle]
    ) -> Dict[str, Any]:
        """计算视线(LOS)约束影响区域"""
        
        los_blocked_regions = []
        
        # 对每个节点，计算被障碍物阻挡的区域
        for node in cluster_nodes:
            node_blocked_regions = []
            
            for i, obstacle in enumerate(obstacles):
                # 计算从节点到障碍物的阴影区域
                shadow_region = self._compute_obstacle_shadow_region(
                    node.position, obstacle.center, obstacle.radius
                )
                
                if shadow_region:
                    node_blocked_regions.append({
                        'obstacle_id': i,
                        'shadow_region': shadow_region,
                        'obstacle_center': obstacle.center,
                        'obstacle_radius': obstacle.radius
                    })
            
            los_blocked_regions.append({
                'node_id': node.node_id,
                'node_position': node.position,
                'blocked_regions': node_blocked_regions
            })
        
        return {
            'node_los_constraints': los_blocked_regions,
            'total_blocked_regions': sum(len(node['blocked_regions']) for node in los_blocked_regions)
        }
    
    def _compute_feasible_intersection(
        self, 
        communication_regions: Dict[str, Any],
        obstacle_forbidden_regions: Dict[str, Any],
        map_boundary: Dict[str, Any],
        los_constraints: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """计算可行域交集"""
        
        # 基础可行区域：通信范围交集 ∩ 地图边界
        base_feasible = self._intersect_with_map_boundary(
            communication_regions['intersection_region'], 
            map_boundary['bounds']
        )
        
        if not base_feasible:
            return {'type': 'empty', 'reason': 'no_communication_coverage'}
        
        # 排除障碍物禁止区域
        feasible_after_obstacles = self._subtract_forbidden_regions(
            base_feasible, 
            obstacle_forbidden_regions['forbidden_circles']
        )
        
        if not feasible_after_obstacles:
            return {'type': 'empty', 'reason': 'blocked_by_obstacles'}
        
        # 应用LOS约束（如果有）
        final_feasible = feasible_after_obstacles
        if los_constraints:
            final_feasible = self._apply_los_constraints(
                feasible_after_obstacles, 
                los_constraints
            )
        
        if not final_feasible:
            return {'type': 'empty', 'reason': 'blocked_by_los_constraints'}
        
        return {
            'type': 'valid_region',
            'region_data': final_feasible,
            'constraint_stages': {
                'base_communication': base_feasible,
                'after_obstacles': feasible_after_obstacles,
                'final_with_los': final_feasible
            }
        }
    
    def _generate_feasible_grid_points(
        self, 
        feasible_intersection: Dict[str, Any], 
        map_bounds: Tuple[float, float, float, float]
    ) -> List[Tuple[float, float]]:
        """生成可行域网格采样点"""
        
        if feasible_intersection.get('type') == 'empty':
            return []
        
        region_data = feasible_intersection.get('region_data')
        if not region_data:
            return []
        
        x_min, y_min, x_max, y_max = map_bounds
        grid_step = min((x_max - x_min) / 50, (y_max - y_min) / 50, 10.0)  # 自适应网格步长
        
        feasible_points = []
        
        # 网格采样
        x = x_min
        while x <= x_max:
            y = y_min
            while y <= y_max:
                point = (x, y)
                
                # 检查点是否在可行域内
                if self._is_point_in_feasible_region(point, feasible_intersection):
                    feasible_points.append(point)
                
                y += grid_step
            x += grid_step
        
        # 如果网格点太少，尝试更密集的采样
        if len(feasible_points) < 10 and grid_step > 2.0:
            dense_grid_step = grid_step / 2
            additional_points = []
            
            x = x_min
            while x <= x_max:
                y = y_min
                while y <= y_max:
                    point = (x, y)
                    
                    if (point not in feasible_points and 
                        self._is_point_in_feasible_region(point, feasible_intersection)):
                        additional_points.append(point)
                    
                    y += dense_grid_step
                x += dense_grid_step
            
            feasible_points.extend(additional_points)
        
        self.logger.debug(f"Generated {len(feasible_points)} feasible grid points")
        return feasible_points
    
    def _calculate_feasible_region_statistics(
        self, 
        feasible_intersection: Dict[str, Any], 
        grid_points: List[Tuple[float, float]], 
        map_bounds: Tuple[float, float, float, float]
    ) -> Dict[str, Any]:
        """计算可行域统计信息"""
        
        total_map_area = self._calculate_map_area(map_bounds)
        
        if not grid_points:
            return {
                'feasible_area_estimate': 0.0,
                'feasibility_ratio': 0.0,
                'grid_point_count': 0,
                'region_compactness': 0.0,
                'constraint_satisfaction': 'infeasible'
            }
        
        # 估算可行域面积（基于网格点密度）
        x_min, y_min, x_max, y_max = map_bounds
        grid_step = min((x_max - x_min) / 50, (y_max - y_min) / 50, 10.0)
        estimated_area = len(grid_points) * (grid_step ** 2)
        
        # 计算可行性比率
        feasibility_ratio = min(estimated_area / total_map_area, 1.0) if total_map_area > 0 else 0.0
        
        # 计算区域紧凑性（基于点的分布）
        compactness = self._calculate_region_compactness(grid_points)
        
        # 约束满足度评估
        if len(grid_points) > 100:
            constraint_satisfaction = 'excellent'
        elif len(grid_points) > 50:
            constraint_satisfaction = 'good'
        elif len(grid_points) > 20:
            constraint_satisfaction = 'acceptable'
        elif len(grid_points) > 5:
            constraint_satisfaction = 'limited'
        else:
            constraint_satisfaction = 'critical'
        
        return {
            'feasible_area_estimate': estimated_area,
            'feasibility_ratio': feasibility_ratio,
            'grid_point_count': len(grid_points),
            'region_compactness': compactness,
            'constraint_satisfaction': constraint_satisfaction,
            'grid_density': len(grid_points) / total_map_area if total_map_area > 0 else 0.0
        }
    
    def _calculate_region_complexity(self, feasible_intersection: Dict[str, Any]) -> float:
        """计算可行域复杂度评分"""
        
        if feasible_intersection.get('type') == 'empty':
            return float('inf')  # 无解情况
        
        complexity_score = 0.0
        
        # 基于约束阶段数量
        constraint_stages = feasible_intersection.get('constraint_stages', {})
        complexity_score += len(constraint_stages) * 0.2
        
        # 基于区域类型
        if feasible_intersection.get('type') == 'valid_region':
            complexity_score += 1.0
        
        return complexity_score
    
    # 几何计算辅助方法
    def _compute_circles_intersection(self, circles: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """计算多个圆的交集区域（简化实现）"""
        
        if not circles:
            return None
        
        if len(circles) == 1:
            return circles[0]
        
        # 简化方法：找到所有圆心的几何中心，检查该点是否在所有圆内
        # 如果是，则以最小半径创建交集圆
        centers = [c['center'] for c in circles]
        centroid_x = sum(pos[0] for pos in centers) / len(centers)
        centroid_y = sum(pos[1] for pos in centers) / len(centers)
        centroid = (centroid_x, centroid_y)
        
        # 检查质心是否在所有圆内
        min_distance_to_boundary = float('inf')
        for circle in circles:
            distance_to_center = ((centroid[0] - circle['center'][0])**2 + 
                                (centroid[1] - circle['center'][1])**2)**0.5
            distance_to_boundary = circle['radius'] - distance_to_center
            
            if distance_to_boundary <= 0:
                # 质心不在该圆内，无交集
                return None
            
            min_distance_to_boundary = min(min_distance_to_boundary, distance_to_boundary)
        
        # 有交集，返回交集区域（简化为以质心为中心的圆）
        return {
            'center': centroid,
            'radius': min_distance_to_boundary,
            'type': 'intersection_circle'
        }
    
    def _intersect_with_map_boundary(
        self, 
        region: Optional[Dict[str, Any]], 
        map_bounds: Tuple[float, float, float, float]
    ) -> Optional[Dict[str, Any]]:
        """计算区域与地图边界的交集"""
        
        if not region:
            return None
        
        x_min, y_min, x_max, y_max = map_bounds
        
        if region.get('type') == 'intersection_circle' or 'center' in region:
            center = region['center']
            radius = region['radius']
            
            # 检查圆是否与地图边界有交集
            cx, cy = center
            
            # 圆心到地图边界的最近距离
            dist_to_left = cx - x_min
            dist_to_right = x_max - cx
            dist_to_bottom = cy - y_min
            dist_to_top = y_max - cy
            
            min_dist_to_boundary = min(dist_to_left, dist_to_right, dist_to_bottom, dist_to_top)
            
            if min_dist_to_boundary + radius <= 0:
                # 圆完全在地图外
                return None
            
            # 计算有效半径（被地图边界裁剪）
            effective_radius = min(radius, min_dist_to_boundary) if min_dist_to_boundary > 0 else radius
            
            return {
                'center': center,
                'radius': effective_radius,
                'type': 'clipped_circle',
                'original_radius': radius,
                'clipping_applied': effective_radius < radius
            }
        
        # 其他类型的区域处理
        return region
    
    def _subtract_forbidden_regions(
        self, 
        feasible_region: Dict[str, Any], 
        forbidden_circles: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """从可行区域中减去禁止区域"""
        
        if not feasible_region or not forbidden_circles:
            return feasible_region
        
        # 简化实现：检查可行区域的中心点是否被任何禁止圆覆盖
        if 'center' in feasible_region:
            center = feasible_region['center']
            
            for forbidden in forbidden_circles:
                forbidden_center = forbidden['center']
                forbidden_radius = forbidden['radius']
                
                distance = ((center[0] - forbidden_center[0])**2 + 
                           (center[1] - forbidden_center[1])**2)**0.5
                
                if distance < forbidden_radius:
                    # 可行区域中心被禁止圆覆盖
                    return None
            
            # 调整可行半径以避免与禁止圆重叠
            adjusted_radius = feasible_region.get('radius', 0)
            
            for forbidden in forbidden_circles:
                forbidden_center = forbidden['center']
                forbidden_radius = forbidden['radius']
                
                distance = ((center[0] - forbidden_center[0])**2 + 
                           (center[1] - forbidden_center[1])**2)**0.5
                
                # 确保可行圆不与禁止圆重叠
                max_allowed_radius = distance - forbidden_radius
                if max_allowed_radius > 0:
                    adjusted_radius = min(adjusted_radius, max_allowed_radius)
                else:
                    adjusted_radius = 0
            
            if adjusted_radius <= 0:
                return None
            
            return {
                'center': center,
                'radius': adjusted_radius,
                'type': 'obstacle_adjusted_circle',
                'original_radius': feasible_region.get('radius', 0)
            }
        
        return feasible_region
    
    def _apply_los_constraints(
        self, 
        feasible_region: Dict[str, Any], 
        los_constraints: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """应用视线约束"""
        
        if not feasible_region or not los_constraints:
            return feasible_region
        
        # 简化实现：检查可行区域是否被LOS阴影区域阻挡
        # 这里可以实现更复杂的几何计算
        
        # 暂时返回原区域，实际应用中需要更精确的LOS计算
        return feasible_region
    
    def _is_point_in_feasible_region(
        self, 
        point: Tuple[float, float], 
        feasible_intersection: Dict[str, Any]
    ) -> bool:
        """检查点是否在可行域内"""
        
        if feasible_intersection.get('type') == 'empty':
            return False
        
        region_data = feasible_intersection.get('region_data')
        if not region_data:
            return False
        
        # 检查点是否在可行圆内
        if 'center' in region_data and 'radius' in region_data:
            center = region_data['center']
            radius = region_data['radius']
            
            distance = ((point[0] - center[0])**2 + (point[1] - center[1])**2)**0.5
            return distance <= radius
        
        return False
    
    def _calculate_region_compactness(self, points: List[Tuple[float, float]]) -> float:
        """计算区域紧凑性"""
        
        if len(points) < 2:
            return 1.0
        
        # 计算点的质心
        centroid_x = sum(p[0] for p in points) / len(points)
        centroid_y = sum(p[1] for p in points) / len(points)
        centroid = (centroid_x, centroid_y)
        
        # 计算到质心的平均距离
        distances = [((p[0] - centroid[0])**2 + (p[1] - centroid[1])**2)**0.5 for p in points]
        mean_distance = sum(distances) / len(distances)
        
        # 计算距离的标准差
        variance = sum((d - mean_distance)**2 for d in distances) / len(distances)
        std_dev = variance**0.5
        
        # 紧凑性 = 1 / (1 + 标准差/平均距离)
        if mean_distance > 0:
            compactness = 1.0 / (1.0 + std_dev / mean_distance)
        else:
            compactness = 1.0
        
        return compactness
    
    def _compute_obstacle_shadow_region(
        self, 
        node_position: Tuple[float, float], 
        obstacle_center: Tuple[float, float], 
        obstacle_radius: float
    ) -> Optional[Dict[str, Any]]:
        """计算障碍物产生的阴影区域（简化实现）"""
        
        # 简化实现：返回障碍物后方的扇形区域
        # 实际应用中需要更精确的几何计算
        
        node_x, node_y = node_position
        obs_x, obs_y = obstacle_center
        
        # 计算从节点到障碍物中心的距离
        distance = ((node_x - obs_x)**2 + (node_y - obs_y)**2)**0.5
        
        if distance <= obstacle_radius:
            # 节点在障碍物内，无阴影
            return None
        
        # 简化的阴影区域表示
        return {
            'type': 'shadow_sector',
            'node_position': node_position,
            'obstacle_center': obstacle_center,
            'obstacle_radius': obstacle_radius,
            'shadow_distance': distance + obstacle_radius * 2  # 简化的阴影长度
        }
    
    # 初始点生成策略实现
    def _generate_geometric_centroid_points(
        self,
        cluster_nodes: List[ClusterNode],
        prev_hover: Tuple[float, float],
        next_hover: Tuple[float, float],
        feasible_region: Dict[str, Any]
    ) -> List[Tuple[float, float]]:
        """几何质心法生成初始点"""
        
        centroid_points = []
        
        # 1. 节点质心
        if cluster_nodes:
            node_positions = [node.position for node in cluster_nodes]
            node_centroid = (
                sum(pos[0] for pos in node_positions) / len(node_positions),
                sum(pos[1] for pos in node_positions) / len(node_positions)
            )
            if self._is_point_in_feasible_region(node_centroid, feasible_region['feasible_intersection']):
                centroid_points.append(node_centroid)
        
        # 2. 加权质心（基于数据需求）
        if cluster_nodes:
            total_weight = sum(node.data_demand for node in cluster_nodes)
            if total_weight > 0:
                weighted_centroid = (
                    sum(self._safe_position_access(node.position, 0) * node.data_demand for node in cluster_nodes) / total_weight,
                    sum(self._safe_position_access(node.position, 1) * node.data_demand for node in cluster_nodes) / total_weight
                )
                if self._is_point_in_feasible_region(weighted_centroid, feasible_region['feasible_intersection']):
                    centroid_points.append(weighted_centroid)
        
        # 3. 路径中点
        path_midpoint = (
            (prev_hover[0] + next_hover[0]) / 2,
            (prev_hover[1] + next_hover[1]) / 2
        )
        if self._is_point_in_feasible_region(path_midpoint, feasible_region['feasible_intersection']):
            centroid_points.append(path_midpoint)
        
        # 4. 可行域中心（如果可行域是圆形）
        feasible_intersection = feasible_region.get('feasible_intersection', {})
        region_data = feasible_intersection.get('region_data', {})
        if 'center' in region_data:
            feasible_center = region_data['center']
            if self._is_point_in_feasible_region(feasible_center, feasible_intersection):
                centroid_points.append(feasible_center)
        
        self.logger.debug(f"Generated {len(centroid_points)} centroid points")
        return centroid_points
    
    def _generate_grid_based_points(
        self,
        feasible_region: Dict[str, Any],
        num_points: int
    ) -> List[Tuple[float, float]]:
        """网格采样法生成初始点"""
        
        grid_points = feasible_region.get('grid_points', [])
        
        if not grid_points or num_points <= 0:
            return []
        
        # 如果网格点数量充足，均匀采样
        if len(grid_points) >= num_points:
            step = len(grid_points) // num_points
            selected_points = [grid_points[i] for i in range(0, len(grid_points), step)][:num_points]
        else:
            # 网格点不足，返回所有点
            selected_points = grid_points.copy()
        
        self.logger.debug(f"Generated {len(selected_points)} grid-based points")
        return selected_points
    
    def _generate_path_heuristic_points(
        self,
        prev_hover: Tuple[float, float],
        next_hover: Tuple[float, float],
        cluster_nodes: List[ClusterNode],
        feasible_region: Dict[str, Any],
        num_points: int
    ) -> List[Tuple[float, float]]:
        """路径优化启发式法生成初始点"""
        
        if num_points <= 0:
            return []
        
        path_points = []
        
        # 1. 路径分段点
        for i in range(1, num_points + 1):
            t = i / (num_points + 1)  # 参数化路径
            interpolated_point = (
                prev_hover[0] + t * (next_hover[0] - prev_hover[0]),
                prev_hover[1] + t * (next_hover[1] - prev_hover[1])
            )
            
            if self._is_point_in_feasible_region(interpolated_point, feasible_region['feasible_intersection']):
                path_points.append(interpolated_point)
        
        # 2. 节点导向的路径偏移点
        if cluster_nodes and len(path_points) < num_points:
            remaining_points = num_points - len(path_points)
            
            for i, node in enumerate(cluster_nodes[:remaining_points]):
                # 在路径中点向节点方向偏移
                path_midpoint = (
                    (prev_hover[0] + next_hover[0]) / 2,
                    (prev_hover[1] + next_hover[1]) / 2
                )
                
                # 计算偏移向量
                node_x, node_y = self._get_position_coords(node.position)
                offset_vector = (
                    node_x - path_midpoint[0],
                    node_y - path_midpoint[1]
                )
                
                # 偏移距离为节点权重的函数
                offset_factor = min(node.data_demand / 10.0, 0.5)  # 限制偏移幅度
                
                offset_point = (
                    path_midpoint[0] + offset_vector[0] * offset_factor,
                    path_midpoint[1] + offset_vector[1] * offset_factor
                )
                
                if self._is_point_in_feasible_region(offset_point, feasible_region['feasible_intersection']):
                    path_points.append(offset_point)
        
        self.logger.debug(f"Generated {len(path_points)} path heuristic points")
        return path_points
    
    def _generate_random_points(
        self,
        feasible_region: Dict[str, Any],
        num_points: int
    ) -> List[Tuple[float, float]]:
        """随机采样法生成初始点"""
        
        if num_points <= 0:
            return []
        
        random_points = []
        feasible_intersection = feasible_region.get('feasible_intersection', {})
        region_data = feasible_intersection.get('region_data', {})
        
        if not region_data or 'center' not in region_data:
            return []
        
        center = region_data['center']
        radius = region_data.get('radius', 50.0)
        
        # 在可行圆内随机采样
        max_attempts = num_points * 10  # 避免无限循环
        attempts = 0
        
        while len(random_points) < num_points and attempts < max_attempts:
            # 极坐标随机采样
            r = random.random() * radius
            theta = random.random() * 2 * 3.14159
            
            candidate_point = (
                center[0] + r * (theta**0.5),  # 使用sqrt确保均匀分布
                center[1] + r * (1 - theta**0.5)
            )
            
            if self._is_point_in_feasible_region(candidate_point, feasible_intersection):
                random_points.append(candidate_point)
            
            attempts += 1
        
        self.logger.debug(f"Generated {len(random_points)} random points")
        return random_points
    
    def _generate_boundary_exploration_points(
        self,
        feasible_region: Dict[str, Any],
        num_points: int
    ) -> List[Tuple[float, float]]:
        """边界探索法生成初始点"""
        
        if num_points <= 0:
            return []
        
        boundary_points = []
        feasible_intersection = feasible_region.get('feasible_intersection', {})
        region_data = feasible_intersection.get('region_data', {})
        
        if not region_data or 'center' not in region_data:
            return []
        
        center = region_data['center']
        radius = region_data.get('radius', 50.0)
        
        # 在可行域边界附近采样
        boundary_ratio = 0.8  # 在80%半径处采样
        boundary_radius = radius * boundary_ratio
        
        for i in range(num_points):
            # 均匀分布的角度
            theta = (2 * 3.14159 * i) / num_points
            
            boundary_point = (
                center[0] + boundary_radius * (theta**0.5),
                center[1] + boundary_radius * (1 - theta**0.5)
            )
            
            if self._is_point_in_feasible_region(boundary_point, feasible_intersection):
                boundary_points.append(boundary_point)
        
        self.logger.debug(f"Generated {len(boundary_points)} boundary exploration points")
        return boundary_points
    
    def _deduplicate_and_validate_points(
        self,
        points: List[Tuple[float, float]],
        feasible_region: Dict[str, Any]
    ) -> List[Tuple[float, float]]:
        """去重和验证初始点"""
        
        if not points:
            return []
        
        unique_points = []
        min_distance = 5.0  # 最小点间距
        
        for point in points:
            # 验证点是否在可行域内
            if not self._is_point_in_feasible_region(point, feasible_region['feasible_intersection']):
                continue
            
            # 检查与已有点的距离
            is_unique = True
            for existing_point in unique_points:
                distance = ((point[0] - existing_point[0])**2 + (point[1] - existing_point[1])**2)**0.5
                if distance < min_distance:
                    is_unique = False
                    break
            
            if is_unique:
                unique_points.append(point)
        
        self.logger.debug(f"Deduplicated to {len(unique_points)} unique points")
        return unique_points
    
    def _densify_initial_points(
        self,
        existing_points: List[Tuple[float, float]],
        feasible_region: Dict[str, Any],
        target_num_points: int
    ) -> List[Tuple[float, float]]:
        """密集化初始点（当点数不足时）"""
        
        if len(existing_points) >= target_num_points:
            return existing_points
        
        densified_points = existing_points.copy()
        needed_points = target_num_points - len(existing_points)
        
        # 在现有点周围生成新点
        for _ in range(needed_points):
            if not existing_points:
                break
            
            # 随机选择一个现有点作为基础
            base_point = random.choice(existing_points)
            
            # 在基础点周围小范围内生成新点
            max_attempts = 20
            for _ in range(max_attempts):
                offset_distance = random.uniform(2.0, 10.0)
                offset_angle = random.uniform(0, 2 * 3.14159)
                
                new_point = (
                    base_point[0] + offset_distance * (offset_angle**0.5),
                    base_point[1] + offset_distance * (1 - offset_angle**0.5)
                )
                
                if self._is_point_in_feasible_region(new_point, feasible_region['feasible_intersection']):
                    # 检查与现有点的最小距离
                    min_dist = min(
                        ((new_point[0] - p[0])**2 + (new_point[1] - p[1])**2)**0.5
                        for p in densified_points
                    )
                    
                    if min_dist >= 3.0:  # 确保最小间距
                        densified_points.append(new_point)
                        break
        
        self.logger.debug(f"Densified to {len(densified_points)} points")
        return densified_points
    
    # SQP优化器和约束处理实现
    def _single_point_optimization(
        self,
        initial_point: Tuple[float, float],
        prev_hover: Tuple[float, float],
        next_hover: Tuple[float, float],
        cluster_nodes: List[ClusterNode],
        constraints: OptimizationConstraints,
        preprocessed_data: Dict[str, Any]
    ) -> OptimizationResult:
        """
        单点SQP优化
        
        Args:
            initial_point: 初始优化点
            prev_hover: 前一个悬停点
            next_hover: 下一个悬停点
            cluster_nodes: 聚类节点列表
            constraints: 优化约束条件
            preprocessed_data: 预处理数据
            
        Returns:
            OptimizationResult: 单点优化结果
        """
        start_time = self._get_current_time()
        
        try:
            if SCIPY_AVAILABLE:
                result = self._scipy_sqp_optimization(
                    initial_point, prev_hover, next_hover, 
                    cluster_nodes, constraints, preprocessed_data
                )
            else:
                result = self._gradient_descent_optimization(
                    initial_point, prev_hover, next_hover,
                    cluster_nodes, constraints, preprocessed_data
                )
            
            computation_time = self._get_current_time() - start_time
            result.computation_time = computation_time
            
            return result
            
        except Exception as e:
            computation_time = self._get_current_time() - start_time
            return OptimizationResult(
                position=initial_point,
                status=OptimizationStatus.FAILED,
                objective_value=float('inf'),
                constraint_violations={},
                computation_time=computation_time,
                iterations=0,
                metadata={'error': str(e), 'initial_point': initial_point}
            )
    
    def _scipy_sqp_optimization(
        self,
        initial_point: Tuple[float, float],
        prev_hover: Tuple[float, float],
        next_hover: Tuple[float, float],
        cluster_nodes: List[ClusterNode],
        constraints: OptimizationConstraints,
        preprocessed_data: Dict[str, Any]
    ) -> OptimizationResult:
        """使用SciPy的SQP算法进行优化"""
        
        from scipy.optimize import minimize
        
        # 提取优化参数
        opt_params = preprocessed_data['optimization_params']
        objective_weights = opt_params['objective_weights']
        constraint_tolerances = opt_params['constraint_tolerances']
        algorithm_params = opt_params['algorithm_params']
        search_bounds = opt_params['search_bounds']
        
        # 定义目标函数
        def objective_function(x):
            position = (x[0], x[1])
            return self._calculate_objective_value(
                position, prev_hover, next_hover, cluster_nodes, 
                objective_weights, preprocessed_data
            )
        
        # 定义约束函数
        constraint_funcs = self._build_constraint_functions(
            constraints, constraint_tolerances, cluster_nodes
        )
        
        # 设置边界
        bounds = [
            (search_bounds['x_bounds'][0], search_bounds['x_bounds'][1]),
            (search_bounds['y_bounds'][0], search_bounds['y_bounds'][1])
        ]
        
        # 执行优化
        try:
            result = minimize(
                objective_function,
                x0=list(initial_point),
                method='SLSQP',
                bounds=bounds,
                constraints=constraint_funcs,
                options={
                    'maxiter': algorithm_params['max_iterations'],
                    'ftol': algorithm_params['tolerance'],
                    'disp': False
                }
            )
            
            # 处理优化结果
            if result.success:
                final_position = (result.x[0], result.x[1])
                constraint_violations = self._evaluate_constraint_violations(
                    final_position, constraints, cluster_nodes, constraint_tolerances
                )
                
                return OptimizationResult(
                    position=final_position,
                    status=OptimizationStatus.SUCCESS,
                    objective_value=result.fun,
                    constraint_violations=constraint_violations,
                    computation_time=0.0,  # 将在外层设置
                    iterations=result.nit if hasattr(result, 'nit') else 0,
                    metadata={
                        'scipy_result': {
                            'success': result.success,
                            'message': result.message,
                            'method': 'SLSQP'
                        },
                        'initial_point': initial_point
                    }
                )
            else:
                return OptimizationResult(
                    position=initial_point,
                    status=OptimizationStatus.FAILED,
                    objective_value=float('inf'),
                    constraint_violations={},
                    computation_time=0.0,
                    iterations=result.nit if hasattr(result, 'nit') else 0,
                    metadata={
                        'scipy_result': {
                            'success': result.success,
                            'message': result.message,
                            'method': 'SLSQP'
                        },
                        'initial_point': initial_point,
                        'failure_reason': result.message
                    }
                )
                
        except Exception as e:
            return OptimizationResult(
                position=initial_point,
                status=OptimizationStatus.FAILED,
                objective_value=float('inf'),
                constraint_violations={},
                computation_time=0.0,
                iterations=0,
                metadata={
                    'error': str(e),
                    'initial_point': initial_point,
                    'method': 'SLSQP'
                }
            )
    
    def _gradient_descent_optimization(
        self,
        initial_point: Tuple[float, float],
        prev_hover: Tuple[float, float],
        next_hover: Tuple[float, float],
        cluster_nodes: List[ClusterNode],
        constraints: OptimizationConstraints,
        preprocessed_data: Dict[str, Any]
    ) -> OptimizationResult:
        """简化的梯度下降优化（当SciPy不可用时）"""
        
        opt_params = preprocessed_data['optimization_params']
        objective_weights = opt_params['objective_weights']
        algorithm_params = opt_params['algorithm_params']
        search_bounds = opt_params['search_bounds']
        
        current_point = list(initial_point)
        learning_rate = algorithm_params.get('step_size', 0.1)
        max_iterations = algorithm_params['max_iterations']
        tolerance = algorithm_params['tolerance']
        
        best_point = current_point.copy()
        best_value = float('inf')
        
        for iteration in range(max_iterations):
            # 计算当前目标值
            current_value = self._calculate_objective_value(
                tuple(current_point), prev_hover, next_hover, 
                cluster_nodes, objective_weights, preprocessed_data
            )
            
            # 更新最佳点
            if current_value < best_value:
                best_value = current_value
                best_point = current_point.copy()
            
            # 数值梯度计算
            gradient = self._compute_numerical_gradient(
                current_point, prev_hover, next_hover, 
                cluster_nodes, objective_weights, preprocessed_data
            )
            
            # 梯度下降更新
            new_point = [
                current_point[0] - learning_rate * gradient[0],
                current_point[1] - learning_rate * gradient[1]
            ]
            
            # 边界约束
            new_point[0] = max(search_bounds['x_bounds'][0], 
                              min(search_bounds['x_bounds'][1], new_point[0]))
            new_point[1] = max(search_bounds['y_bounds'][0], 
                              min(search_bounds['y_bounds'][1], new_point[1]))
            
            # 检查收敛
            step_size = ((new_point[0] - current_point[0])**2 + 
                        (new_point[1] - current_point[1])**2)**0.5
            
            if step_size < tolerance:
                break
            
            current_point = new_point
        
        # 验证最终结果
        final_position = tuple(best_point)
        constraint_violations = self._evaluate_constraint_violations(
            final_position, constraints, cluster_nodes, {}
        )
        
        # 判断优化状态
        if self._is_solution_feasible(final_position, constraints, cluster_nodes):
            status = OptimizationStatus.SUCCESS
        else:
            status = OptimizationStatus.INFEASIBLE
        
        return OptimizationResult(
            position=final_position,
            status=status,
            objective_value=best_value,
            constraint_violations=constraint_violations,
            computation_time=0.0,
            iterations=iteration + 1,
            metadata={
                'method': 'gradient_descent',
                'initial_point': initial_point,
                'convergence_step_size': step_size
            }
        )
    
    def _calculate_objective_value(
        self,
        position: Tuple[float, float],
        prev_hover: Tuple[float, float],
        next_hover: Tuple[float, float],
        cluster_nodes: List[ClusterNode],
        objective_weights: Dict[str, float],
        preprocessed_data: Dict[str, Any]
    ) -> float:
        """计算目标函数值"""
        
        # 1. 数据收集效率 (最小化总收集时间)
        collection_efficiency = self._calculate_collection_efficiency(
            position, cluster_nodes
        )
        
        # 2. 路径长度优化 (最小化飞行距离)
        path_length = self._calculate_path_length(
            position, prev_hover, next_hover
        )
        
        # 3. 覆盖质量 (最大化覆盖均匀性)
        coverage_quality = self._calculate_coverage_quality(
            position, cluster_nodes
        )
        
        # 4. 约束违反惩罚
        constraint_penalty = self._calculate_constraint_penalty(
            position, cluster_nodes
        )
        
        # 加权目标函数
        total_objective = (
            objective_weights['collection_efficiency'] * collection_efficiency +
            objective_weights['path_length'] * path_length +
            objective_weights['coverage_quality'] * coverage_quality +
            objective_weights['constraint_penalty'] * constraint_penalty
        )
        
        return total_objective
    
    def _calculate_collection_efficiency(
        self,
        position: Tuple[float, float],
        cluster_nodes: List[ClusterNode]
    ) -> float:
        """计算数据收集效率（时间成本）"""
        
        if not cluster_nodes:
            return 0.0
        
        total_collection_time = 0.0
        base_rate = 6.17  # mbps (37/6)
        distance_penalty = -2/150
        
        for node in cluster_nodes:
            node_x, node_y = self._get_position_coords(node.position)
            distance = ((position[0] - node_x)**2 + 
                       (position[1] - node_y)**2)**0.5
            
            # 基于距离的传输速率
            effective_rate = base_rate * (1 + distance_penalty * distance)
            effective_rate = max(effective_rate, 0.1)  # 最低速率保护
            
            # 收集时间 = 数据量 / 传输速率
            collection_time = node.data_demand / effective_rate
            total_collection_time += collection_time
        
        return total_collection_time
    
    def _calculate_path_length(
        self,
        position: Tuple[float, float],
        prev_hover: Tuple[float, float],
        next_hover: Tuple[float, float]
    ) -> float:
        """计算路径长度成本"""
        
        # 计算总飞行距离
        dist_from_prev = ((position[0] - prev_hover[0])**2 + 
                         (position[1] - prev_hover[1])**2)**0.5
        dist_to_next = ((position[0] - next_hover[0])**2 + 
                       (position[1] - next_hover[1])**2)**0.5
        
        total_path_length = dist_from_prev + dist_to_next
        
        # 归一化到合理范围 (0-100)
        normalized_length = min(total_path_length / 100.0, 1.0)
        
        return normalized_length
    
    def _calculate_coverage_quality(
        self,
        position: Tuple[float, float],
        cluster_nodes: List[ClusterNode]
    ) -> float:
        """计算覆盖质量（均匀性）"""
        
        if len(cluster_nodes) <= 1:
            return 0.0
        
        # 计算到所有节点的距离
        distances = []
        for node in cluster_nodes:
            node_x, node_y = self._get_position_coords(node.position)
            distance = ((position[0] - node_x)**2 + 
                       (position[1] - node_y)**2)**0.5
            distances.append(distance)
        
        # 计算距离的标准差（均匀性指标）
        mean_distance = sum(distances) / len(distances)
        variance = sum((d - mean_distance)**2 for d in distances) / len(distances)
        std_deviation = variance**0.5
        
        # 标准差越小，覆盖越均匀
        # 归一化标准差
        normalized_std = min(std_deviation / 50.0, 1.0)
        
        return normalized_std
    
    def _calculate_constraint_penalty(
        self,
        position: Tuple[float, float],
        cluster_nodes: List[ClusterNode]
    ) -> float:
        """计算约束违反惩罚"""
        
        penalty = 0.0
        
        # 通信范围约束惩罚
        communication_range = 100.0  # 默认通信范围
        for node in cluster_nodes:
            node_x, node_y = self._get_position_coords(node.position)
            distance = ((position[0] - node_x)**2 + 
                       (position[1] - node_y)**2)**0.5
            
            if distance > communication_range:
                # 超出通信范围的惩罚
                excess_distance = distance - communication_range
                penalty += excess_distance * 10.0  # 惩罚系数
        
        return penalty
    
    def _build_constraint_functions(
        self,
        constraints: OptimizationConstraints,
        constraint_tolerances: Dict[str, float],
        cluster_nodes: List[ClusterNode]
    ) -> List[Dict[str, Any]]:
        """构建SciPy约束函数"""
        
        constraint_funcs = []
        
        # 1. 通信范围约束
        def communication_constraint(x):
            position = (x[0], x[1])
            violations = []
            
            for node in cluster_nodes:
                node_x, node_y = self._get_position_coords(node.position)
                distance = ((position[0] - node_x)**2 + 
                           (position[1] - node_y)**2)**0.5
                # 约束: distance <= communication_range
                violation = constraints.communication_range - distance
                violations.append(violation)
            
            return min(violations)  # 返回最严格的约束
        
        constraint_funcs.append({
            'type': 'ineq',
            'fun': communication_constraint
        })
        
        # 2. 障碍物安全距离约束
        if constraints.obstacles:
            def obstacle_constraint(x):
                position = (x[0], x[1])
                min_safety_margin = float('inf')
                
                for obstacle in constraints.obstacles:
                    distance = ((position[0] - obstacle.center[0])**2 + 
                               (position[1] - obstacle.center[1])**2)**0.5
                    # 约束: distance >= obstacle_radius + safety_distance
                    required_distance = obstacle.radius + constraints.safety_distance
                    safety_margin = distance - required_distance
                    min_safety_margin = min(min_safety_margin, safety_margin)
                
                return min_safety_margin
            
            constraint_funcs.append({
                'type': 'ineq',
                'fun': obstacle_constraint
            })
        
        return constraint_funcs
    
    def _evaluate_constraint_violations(
        self,
        position: Tuple[float, float],
        constraints: OptimizationConstraints,
        cluster_nodes: List[ClusterNode],
        constraint_tolerances: Dict[str, float]
    ) -> Dict[str, float]:
        """评估约束违反情况"""
        
        violations = {}
        
        # 1. 通信范围约束违反
        max_comm_violation = 0.0
        for node in cluster_nodes:
            node_x, node_y = self._get_position_coords(node.position)
            distance = ((position[0] - node_x)**2 + 
                       (position[1] - node_y)**2)**0.5
            violation = max(0, distance - constraints.communication_range)
            max_comm_violation = max(max_comm_violation, violation)
        
        violations['communication_range'] = max_comm_violation
        
        # 2. 障碍物安全距离违反
        max_obstacle_violation = 0.0
        for obstacle in constraints.obstacles:
            distance = ((position[0] - obstacle.center[0])**2 + 
                       (position[1] - obstacle.center[1])**2)**0.5
            required_distance = obstacle.radius + constraints.safety_distance
            violation = max(0, required_distance - distance)
            max_obstacle_violation = max(max_obstacle_violation, violation)
        
        violations['obstacle_safety'] = max_obstacle_violation
        
        # 3. 地图边界违反
        x_min, y_min, x_max, y_max = constraints.map_bounds
        boundary_violations = [
            max(0, x_min - position[0]),  # 左边界
            max(0, position[0] - x_max),  # 右边界
            max(0, y_min - position[1]),  # 下边界
            max(0, position[1] - y_max)   # 上边界
        ]
        violations['map_boundary'] = max(boundary_violations)
        
        return violations
    
    def _is_solution_feasible(
        self,
        position: Tuple[float, float],
        constraints: OptimizationConstraints,
        cluster_nodes: List[ClusterNode]
    ) -> bool:
        """检查解是否可行"""
        
        violations = self._evaluate_constraint_violations(
            position, constraints, cluster_nodes, {}
        )
        
        # 检查所有约束违反是否在容忍范围内
        tolerance = 1e-6
        for violation_value in violations.values():
            if violation_value > tolerance:
                return False
        
        return True
    
    def _compute_numerical_gradient(
        self,
        point: List[float],
        prev_hover: Tuple[float, float],
        next_hover: Tuple[float, float],
        cluster_nodes: List[ClusterNode],
        objective_weights: Dict[str, float],
        preprocessed_data: Dict[str, Any]
    ) -> List[float]:
        """计算数值梯度"""
        
        epsilon = 1e-6
        gradient = [0.0, 0.0]
        
        # 当前点的目标值
        current_value = self._calculate_objective_value(
            tuple(point), prev_hover, next_hover, 
            cluster_nodes, objective_weights, preprocessed_data
        )
        
        # x方向偏导数
        point_x_plus = point.copy()
        point_x_plus[0] += epsilon
        value_x_plus = self._calculate_objective_value(
            tuple(point_x_plus), prev_hover, next_hover,
            cluster_nodes, objective_weights, preprocessed_data
        )
        gradient[0] = (value_x_plus - current_value) / epsilon
        
        # y方向偏导数
        point_y_plus = point.copy()
        point_y_plus[1] += epsilon
        value_y_plus = self._calculate_objective_value(
            tuple(point_y_plus), prev_hover, next_hover,
            cluster_nodes, objective_weights, preprocessed_data
        )
        gradient[1] = (value_y_plus - current_value) / epsilon
        
        return gradient
    
    # 多起点优化策略实现
    def _sequential_multi_start_optimization(
        self,
        initial_points: List[Tuple[float, float]],
        prev_hover: Tuple[float, float],
        next_hover: Tuple[float, float],
        cluster_nodes: List[ClusterNode],
        constraints: OptimizationConstraints,
        preprocessed_data: Dict[str, Any]
    ) -> List[OptimizationResult]:
        """串行多起点优化"""
        
        optimization_results = []
        timeout_seconds = self.config.get('timeout_seconds', 30.0)
        start_time = self._get_current_time()
        
        for i, initial_point in enumerate(initial_points):
            # 检查是否超时
            elapsed_time = self._get_current_time() - start_time
            if elapsed_time > timeout_seconds:
                self.logger.warning(f"Multi-start optimization timeout after {i} points")
                break
            
            try:
                result = self._single_point_optimization(
                    initial_point, prev_hover, next_hover,
                    cluster_nodes, constraints, preprocessed_data
                )
                
                # 添加起点信息到元数据
                result.metadata['initial_point_index'] = i
                result.metadata['initial_point'] = initial_point
                
                optimization_results.append(result)
                
                # 早停策略：如果找到非常好的解
                if (result.status == OptimizationStatus.SUCCESS and 
                    result.objective_value < 1e-6):
                    self.logger.debug(f"Early termination: excellent solution found at point {i}")
                    break
                    
            except Exception as e:
                # 单点优化失败，记录并继续
                error_result = OptimizationResult(
                    position=initial_point,
                    status=OptimizationStatus.FAILED,
                    objective_value=float('inf'),
                    constraint_violations={},
                    computation_time=0.0,
                    iterations=0,
                    metadata={
                        'error': str(e),
                        'initial_point_index': i,
                        'initial_point': initial_point
                    }
                )
                optimization_results.append(error_result)
                self.logger.warning(f"Optimization failed for point {i}: {str(e)}")
        
        self.logger.debug(f"Sequential optimization completed: {len(optimization_results)} results")
        return optimization_results
    
    def _parallel_multi_start_optimization(
        self,
        initial_points: List[Tuple[float, float]],
        prev_hover: Tuple[float, float],
        next_hover: Tuple[float, float],
        cluster_nodes: List[ClusterNode],
        constraints: OptimizationConstraints,
        preprocessed_data: Dict[str, Any]
    ) -> List[OptimizationResult]:
        """并行多起点优化"""
        
        try:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor, TimeoutError
            
            num_processes = min(
                self.config.get('parallel_processes', 4),
                len(initial_points),
                mp.cpu_count()
            )
            
            timeout_seconds = self.config.get('timeout_seconds', 30.0)
            
            # 准备任务参数
            tasks = []
            for i, initial_point in enumerate(initial_points):
                task = {
                    'initial_point': initial_point,
                    'prev_hover': prev_hover,
                    'next_hover': next_hover,
                    'cluster_nodes': cluster_nodes,
                    'constraints': constraints,
                    'preprocessed_data': preprocessed_data,
                    'config': self.config,
                    'point_index': i
                }
                tasks.append(task)
            
            optimization_results = []
            
            # 执行并行优化
            with ProcessPoolExecutor(max_workers=num_processes) as executor:
                try:
                    futures = [executor.submit(self._parallel_single_optimization, task) 
                              for task in tasks]
                    
                    for i, future in enumerate(futures):
                        try:
                            result = future.result(timeout=timeout_seconds / len(initial_points))
                            optimization_results.append(result)
                        except TimeoutError:
                            # 单个任务超时
                            timeout_result = OptimizationResult(
                                position=initial_points[i],
                                status=OptimizationStatus.TIMEOUT,
                                objective_value=float('inf'),
                                constraint_violations={},
                                computation_time=timeout_seconds / len(initial_points),
                                iterations=0,
                                metadata={
                                    'error': 'Task timeout',
                                    'initial_point_index': i,
                                    'initial_point': initial_points[i]
                                }
                            )
                            optimization_results.append(timeout_result)
                            
                except Exception as e:
                    self.logger.warning(f"Parallel execution error: {str(e)}")
                    # 降级到串行执行
                    return self._sequential_multi_start_optimization(
                        initial_points, prev_hover, next_hover,
                        cluster_nodes, constraints, preprocessed_data
                    )
            
            self.logger.debug(f"Parallel optimization completed: {len(optimization_results)} results")
            return optimization_results
            
        except ImportError:
            # 并行处理不可用，降级到串行
            self.logger.warning("Multiprocessing not available, falling back to sequential")
            return self._sequential_multi_start_optimization(
                initial_points, prev_hover, next_hover,
                cluster_nodes, constraints, preprocessed_data
            )
    
    @staticmethod
    def _parallel_single_optimization(task: Dict[str, Any]) -> OptimizationResult:
        """并行优化的单个任务（静态方法，用于多进程）"""
        
        try:
            # 重建优化器实例（因为多进程环境）
            temp_optimizer = EndToEndHoverOptimizer(task['config'])
            
            result = temp_optimizer._single_point_optimization(
                task['initial_point'],
                task['prev_hover'], 
                task['next_hover'],
                task['cluster_nodes'],
                task['constraints'],
                task['preprocessed_data']
            )
            
            # 添加任务信息
            result.metadata['initial_point_index'] = task['point_index']
            result.metadata['initial_point'] = task['initial_point']
            result.metadata['parallel_execution'] = True
            
            return result
            
        except Exception as e:
            return OptimizationResult(
                position=task['initial_point'],
                status=OptimizationStatus.FAILED,
                objective_value=float('inf'),
                constraint_violations={},
                computation_time=0.0,
                iterations=0,
                metadata={
                    'error': str(e),
                    'initial_point_index': task['point_index'],
                    'initial_point': task['initial_point'],
                    'parallel_execution': True
                }
            )
    
    def _select_best_result(self, optimization_results: List[OptimizationResult]) -> OptimizationResult:
        """选择最佳优化结果"""
        
        if not optimization_results:
            return OptimizationResult(
                position=(0.0, 0.0),
                status=OptimizationStatus.FAILED,
                objective_value=float('inf'),
                constraint_violations={},
                computation_time=0.0,
                iterations=0,
                metadata={'error': 'No optimization results available'}
            )
        
        # 分类结果
        successful_results = [r for r in optimization_results 
                            if r.status == OptimizationStatus.SUCCESS]
        feasible_results = [r for r in optimization_results 
                          if r.status in [OptimizationStatus.SUCCESS, OptimizationStatus.INFEASIBLE]]
        
        # 选择策略
        if successful_results:
            # 优先选择成功的结果中目标值最小的
            best_result = min(successful_results, key=lambda r: r.objective_value)
            self.logger.debug(f"Selected best successful result: objective = {best_result.objective_value:.6f}")
        elif feasible_results:
            # 如果没有完全成功的，选择可行结果中最好的
            best_result = min(feasible_results, key=lambda r: r.objective_value)
            self.logger.debug(f"Selected best feasible result: objective = {best_result.objective_value:.6f}")
        else:
            # 如果都失败了，选择目标值最小的失败结果
            best_result = min(optimization_results, key=lambda r: r.objective_value)
            self.logger.warning(f"All optimizations failed, selected least bad: objective = {best_result.objective_value:.6f}")
        
        # 添加选择信息到元数据
        best_result.metadata['selection_info'] = {
            'total_results': len(optimization_results),
            'successful_results': len(successful_results),
            'feasible_results': len(feasible_results),
            'selection_criterion': 'minimum_objective_value'
        }
        
        return best_result
    
    def _calculate_result_diversity(self, optimization_results: List[OptimizationResult]) -> Dict[str, float]:
        """计算结果多样性指标"""
        
        if len(optimization_results) < 2:
            return {'position_diversity': 0.0, 'objective_diversity': 0.0}
        
        # 位置多样性：计算所有结果位置的标准差
        positions = [r.position for r in optimization_results]
        x_coords = [pos[0] for pos in positions]
        y_coords = [pos[1] for pos in positions]
        
        x_std = (sum((x - sum(x_coords)/len(x_coords))**2 for x in x_coords) / len(x_coords))**0.5
        y_std = (sum((y - sum(y_coords)/len(y_coords))**2 for y in y_coords) / len(y_coords))**0.5
        position_diversity = (x_std + y_std) / 2
        
        # 目标值多样性：计算有限目标值的标准差
        finite_objectives = [r.objective_value for r in optimization_results 
                           if r.objective_value != float('inf')]
        
        if len(finite_objectives) >= 2:
            mean_obj = sum(finite_objectives) / len(finite_objectives)
            obj_variance = sum((obj - mean_obj)**2 for obj in finite_objectives) / len(finite_objectives)
            objective_diversity = obj_variance**0.5
        else:
            objective_diversity = 0.0
        
        return {
            'position_diversity': position_diversity,
            'objective_diversity': objective_diversity,
            'unique_positions': len(set(positions)),
            'finite_objectives_count': len(finite_objectives)
        }
    
    def _analyze_convergence_patterns(self, optimization_results: List[OptimizationResult]) -> Dict[str, Any]:
        """分析收敛模式"""
        
        convergence_analysis = {
            'success_rate': 0.0,
            'average_iterations': 0.0,
            'average_computation_time': 0.0,
            'convergence_distribution': {},
            'failure_reasons': {}
        }
        
        if not optimization_results:
            return convergence_analysis
        
        # 成功率
        successful_count = len([r for r in optimization_results 
                              if r.status == OptimizationStatus.SUCCESS])
        convergence_analysis['success_rate'] = successful_count / len(optimization_results)
        
        # 平均迭代次数和计算时间
        valid_results = [r for r in optimization_results if r.iterations > 0]
        if valid_results:
            convergence_analysis['average_iterations'] = (
                sum(r.iterations for r in valid_results) / len(valid_results)
            )
            convergence_analysis['average_computation_time'] = (
                sum(r.computation_time for r in valid_results) / len(valid_results)
            )
        
        # 收敛状态分布
        status_counts = {}
        for result in optimization_results:
            status = result.status.value
            status_counts[status] = status_counts.get(status, 0) + 1
        convergence_analysis['convergence_distribution'] = status_counts
        
        # 失败原因分析
        failure_reasons = {}
        for result in optimization_results:
            if result.status != OptimizationStatus.SUCCESS:
                error_info = result.metadata.get('error', 'unknown')
                failure_reasons[error_info] = failure_reasons.get(error_info, 0) + 1
        convergence_analysis['failure_reasons'] = failure_reasons
        
        return convergence_analysis
    
    # 结果后处理和验证实现
    def _validate_optimization_result(
        self,
        result: OptimizationResult,
        constraints: OptimizationConstraints,
        cluster_nodes: List[ClusterNode]
    ) -> Dict[str, Any]:
        """验证优化结果的有效性"""
        
        validation_report = {
            'is_valid': True,
            'validation_errors': [],
            'validation_warnings': [],
            'constraint_checks': {},
            'feasibility_score': 0.0
        }
        
        position = result.position
        
        # 1. 基本位置验证
        if not self._is_valid_position(position, constraints.map_bounds):
            validation_report['is_valid'] = False
            validation_report['validation_errors'].append(
                f"Position {position} is outside map bounds {constraints.map_bounds}"
            )
        
        # 2. 通信范围约束验证
        comm_violations = []
        for i, node in enumerate(cluster_nodes):
            node_x, node_y = self._get_position_coords(node.position)
            distance = ((position[0] - node_x)**2 + 
                       (position[1] - node_y)**2)**0.5
            
            if distance > constraints.communication_range:
                violation = distance - constraints.communication_range
                comm_violations.append({
                    'node_id': node.node_id,
                    'distance': distance,
                    'violation': violation
                })
        
        validation_report['constraint_checks']['communication_range'] = {
            'violations': comm_violations,
            'max_violation': max([v['violation'] for v in comm_violations], default=0.0),
            'violation_count': len(comm_violations)
        }
        
        if comm_violations:
            validation_report['is_valid'] = False
            validation_report['validation_errors'].append(
                f"Communication range violated for {len(comm_violations)} nodes"
            )
        
        # 3. 障碍物安全距离验证
        obstacle_violations = []
        for i, obstacle in enumerate(constraints.obstacles):
            distance = ((position[0] - obstacle.center[0])**2 + 
                       (position[1] - obstacle.center[1])**2)**0.5
            required_distance = obstacle.radius + constraints.safety_distance
            
            if distance < required_distance:
                violation = required_distance - distance
                obstacle_violations.append({
                    'obstacle_id': i,
                    'distance': distance,
                    'required_distance': required_distance,
                    'violation': violation
                })
        
        validation_report['constraint_checks']['obstacle_safety'] = {
            'violations': obstacle_violations,
            'max_violation': max([v['violation'] for v in obstacle_violations], default=0.0),
            'violation_count': len(obstacle_violations)
        }
        
        if obstacle_violations:
            validation_report['is_valid'] = False
            validation_report['validation_errors'].append(
                f"Obstacle safety violated for {len(obstacle_violations)} obstacles"
            )
        
        # 4. 计算可行性评分 (0-1，1为完全可行)
        total_violations = len(comm_violations) + len(obstacle_violations)
        total_constraints = len(cluster_nodes) + len(constraints.obstacles)
        
        if total_constraints > 0:
            validation_report['feasibility_score'] = 1.0 - (total_violations / total_constraints)
        else:
            validation_report['feasibility_score'] = 1.0
        
        # 5. 警告检查
        if validation_report['feasibility_score'] < 1.0 and validation_report['feasibility_score'] > 0.8:
            validation_report['validation_warnings'].append(
                f"Solution has minor constraint violations (feasibility score: {validation_report['feasibility_score']:.3f})"
            )
        
        return validation_report
    
    def _calculate_performance_metrics(
        self,
        result: OptimizationResult,
        constraints: OptimizationConstraints,
        cluster_nodes: List[ClusterNode]
    ) -> Dict[str, Any]:
        """计算详细的性能指标"""
        
        position = result.position
        performance_metrics = {}
        
        # 1. 数据收集性能
        total_collection_time = self._calculate_collection_efficiency(position, cluster_nodes)
        performance_metrics['data_collection'] = {
            'total_time': total_collection_time,
            'average_time_per_node': total_collection_time / len(cluster_nodes) if cluster_nodes else 0,
            'efficiency_score': min(1.0, 10.0 / max(total_collection_time, 0.1))  # 归一化
        }
        
        # 2. 覆盖性能
        coverage_uniformity = self._calculate_coverage_quality(position, cluster_nodes)
        performance_metrics['coverage'] = {
            'uniformity_score': 1.0 - coverage_uniformity,  # 转换为正向指标
            'coverage_radius': constraints.communication_range,
            'nodes_covered': len(cluster_nodes)
        }
        
        # 3. 空间效率
        distances_to_nodes = []
        for node in cluster_nodes:
            node_x, node_y = self._get_position_coords(node.position)
            distance = ((position[0] - node_x)**2 + (position[1] - node_y)**2)**0.5
            distances_to_nodes.append(distance)
        avg_distance = sum(distances_to_nodes) / len(distances_to_nodes) if distances_to_nodes else 0
        
        performance_metrics['spatial_efficiency'] = {
            'average_distance_to_nodes': avg_distance,
            'max_distance_to_nodes': max(distances_to_nodes, default=0),
            'distance_efficiency_score': min(1.0, constraints.communication_range / max(avg_distance, 0.1))
        }
        
        # 4. 综合性能评分
        efficiency_score = performance_metrics['data_collection']['efficiency_score']
        uniformity_score = performance_metrics['coverage']['uniformity_score']
        distance_score = performance_metrics['spatial_efficiency']['distance_efficiency_score']
        
        performance_metrics['overall_score'] = (efficiency_score + uniformity_score + distance_score) / 3
        
        return performance_metrics
    
    def _detailed_constraint_analysis(
        self,
        result: OptimizationResult,
        constraints: OptimizationConstraints,
        cluster_nodes: List[ClusterNode]
    ) -> Dict[str, Any]:
        """详细的约束满足度分析"""
        
        position = result.position
        constraint_analysis = {
            'constraint_margins': {},
            'critical_constraints': [],
            'satisfaction_summary': {}
        }
        
        # 1. 计算约束余量
        margins = {}
        
        # 通信范围余量
        for i, node in enumerate(cluster_nodes):
            node_x, node_y = self._get_position_coords(node.position)
            distance = ((position[0] - node_x)**2 + (position[1] - node_y)**2)**0.5
            margin = constraints.communication_range - distance
            margins[f'comm_node_{node.node_id}'] = margin
        
        # 障碍物安全余量
        for i, obstacle in enumerate(constraints.obstacles):
            distance = ((position[0] - obstacle.center[0])**2 + (position[1] - obstacle.center[1])**2)**0.5
            required_distance = obstacle.radius + constraints.safety_distance
            margin = distance - required_distance
            margins[f'obstacle_{i}'] = margin
        
        # 地图边界余量
        x_min, y_min, x_max, y_max = constraints.map_bounds
        margins['boundary_left'] = position[0] - x_min
        margins['boundary_right'] = x_max - position[0]
        margins['boundary_bottom'] = position[1] - y_min
        margins['boundary_top'] = y_max - position[1]
        
        constraint_analysis['constraint_margins'] = margins
        
        # 2. 识别关键约束（余量最小的）
        sorted_margins = sorted(margins.items(), key=lambda x: x[1])
        constraint_analysis['critical_constraints'] = [
            {'constraint': name, 'margin': margin} 
            for name, margin in sorted_margins[:3]  # 前3个最紧的约束
        ]
        
        # 3. 约束满足度总结
        satisfied_count = sum(1 for margin in margins.values() if margin >= 0)
        total_count = len(margins)
        
        constraint_analysis['satisfaction_summary'] = {
            'total_constraints': total_count,
            'satisfied_constraints': satisfied_count,
            'violated_constraints': total_count - satisfied_count,
            'satisfaction_rate': satisfied_count / total_count if total_count > 0 else 1.0,
            'min_margin': min(margins.values(), default=0),
            'max_violation': -min(margins.values(), default=0) if min(margins.values(), default=0) < 0 else 0
        }
        
        return constraint_analysis
    
    def _evaluate_solution_quality(
        self,
        result: OptimizationResult,
        constraints: OptimizationConstraints,
        cluster_nodes: List[ClusterNode]
    ) -> Dict[str, Any]:
        """评估解的质量"""
        
        position = result.position
        quality_evaluation = {
            'overall_score': 0.0,
            'component_scores': {},
            'quality_grade': 'F',
            'strengths': [],
            'weaknesses': []
        }
        
        # 1. 可行性评分 (40%)
        feasibility_score = 1.0 if self._is_solution_feasible(position, constraints, cluster_nodes) else 0.0
        quality_evaluation['component_scores']['feasibility'] = feasibility_score
        
        # 2. 效率评分 (30%)
        total_time = self._calculate_collection_efficiency(position, cluster_nodes)
        efficiency_score = min(1.0, 10.0 / max(total_time, 0.1))
        quality_evaluation['component_scores']['efficiency'] = efficiency_score
        
        # 3. 覆盖均匀性评分 (20%)
        uniformity = self._calculate_coverage_quality(position, cluster_nodes)
        uniformity_score = max(0.0, 1.0 - uniformity)
        quality_evaluation['component_scores']['uniformity'] = uniformity_score
        
        # 4. 优化收敛性评分 (10%)
        convergence_score = 1.0 if result.status == OptimizationStatus.SUCCESS else 0.5
        quality_evaluation['component_scores']['convergence'] = convergence_score
        
        # 5. 计算综合评分
        quality_evaluation['overall_score'] = (
            feasibility_score * 0.4 + 
            efficiency_score * 0.3 + 
            uniformity_score * 0.2 + 
            convergence_score * 0.1
        )
        
        # 6. 评定等级
        score = quality_evaluation['overall_score']
        if score >= 0.9:
            quality_evaluation['quality_grade'] = 'A'
        elif score >= 0.8:
            quality_evaluation['quality_grade'] = 'B'
        elif score >= 0.7:
            quality_evaluation['quality_grade'] = 'C'
        elif score >= 0.6:
            quality_evaluation['quality_grade'] = 'D'
        else:
            quality_evaluation['quality_grade'] = 'F'
        
        # 7. 分析优缺点
        if feasibility_score >= 0.9:
            quality_evaluation['strengths'].append('Solution is highly feasible')
        elif feasibility_score < 0.5:
            quality_evaluation['weaknesses'].append('Solution violates constraints')
        
        if efficiency_score >= 0.8:
            quality_evaluation['strengths'].append('Highly efficient data collection')
        elif efficiency_score < 0.5:
            quality_evaluation['weaknesses'].append('Poor data collection efficiency')
        
        if uniformity_score >= 0.8:
            quality_evaluation['strengths'].append('Excellent coverage uniformity')
        elif uniformity_score < 0.5:
            quality_evaluation['weaknesses'].append('Uneven node coverage')
        
        return quality_evaluation
    
    def _generate_alternative_solutions(
        self,
        result: OptimizationResult,
        constraints: OptimizationConstraints,
        cluster_nodes: List[ClusterNode]
    ) -> List[Dict[str, Any]]:
        """生成备选方案"""
        
        alternatives = []
        position = result.position
        
        # 1. 如果主解不可行，生成可行备选方案
        if not self._is_solution_feasible(position, constraints, cluster_nodes):
            # 向可行域中心移动
            if cluster_nodes:
                centroid = (
                    sum(self._safe_position_access(node.position, 0) for node in cluster_nodes) / len(cluster_nodes),
                    sum(self._safe_position_access(node.position, 1) for node in cluster_nodes) / len(cluster_nodes)
                )
                
                alternatives.append({
                    'position': centroid,
                    'type': 'feasible_centroid',
                    'description': 'Move to cluster centroid for feasibility',
                    'expected_improvement': 'Better constraint satisfaction'
                })
        
        # 2. 生成效率优化备选方案
        if len(cluster_nodes) > 1:
            # 加权质心（基于数据需求）
            total_weight = sum(node.data_demand for node in cluster_nodes)
            if total_weight > 0:
                weighted_centroid = (
                    sum(self._safe_position_access(node.position, 0) * node.data_demand for node in cluster_nodes) / total_weight,
                    sum(self._safe_position_access(node.position, 1) * node.data_demand for node in cluster_nodes) / total_weight
                )
                
                alternatives.append({
                    'position': weighted_centroid,
                    'type': 'efficiency_optimized',
                    'description': 'Weighted centroid for better efficiency',
                    'expected_improvement': 'Reduced data collection time'
                })
        
        # 3. 限制备选方案数量
        return alternatives[:3]
    
    def _apply_post_processing_adjustments(
        self,
        result: OptimizationResult,
        validation_report: Dict[str, Any],
        performance_metrics: Dict[str, Any]
    ) -> OptimizationResult:
        """应用后处理调整"""
        
        # 创建结果副本
        processed_result = OptimizationResult(
            position=result.position,
            status=result.status,
            objective_value=result.objective_value,
            constraint_violations=result.constraint_violations.copy(),
            computation_time=result.computation_time,
            iterations=result.iterations,
            metadata=result.metadata.copy()
        )
        
        # 1. 如果解不可行但接近可行，尝试微调
        if not validation_report['is_valid'] and validation_report['feasibility_score'] > 0.8:
            # 这里可以添加微调逻辑
            processed_result.metadata['post_processing_note'] = 'Solution close to feasible, minor adjustments may help'
        
        # 2. 更新约束违反信息
        if 'constraint_checks' in validation_report:
            processed_result.constraint_violations.update({
                'communication_violations': validation_report['constraint_checks'].get('communication_range', {}).get('violation_count', 0),
                'obstacle_violations': validation_report['constraint_checks'].get('obstacle_safety', {}).get('violation_count', 0)
            })
        
        return processed_result
    
    def _update_final_status(
        self,
        result: OptimizationResult,
        validation_report: Dict[str, Any],
        constraint_analysis: Dict[str, Any]
    ) -> OptimizationResult:
        """更新最终状态"""
        
        # 如果原状态是成功，但验证发现问题，需要更新状态
        if result.status == OptimizationStatus.SUCCESS and not validation_report['is_valid']:
            if validation_report['feasibility_score'] > 0.5:
                result.status = OptimizationStatus.INFEASIBLE
                result.metadata['status_update'] = 'Downgraded from SUCCESS to INFEASIBLE due to constraint violations'
            else:
                result.status = OptimizationStatus.FAILED
                result.metadata['status_update'] = 'Downgraded from SUCCESS to FAILED due to severe constraint violations'
        
        # 如果原状态是失败，但实际可行，可能需要升级状态
        elif result.status == OptimizationStatus.FAILED and validation_report['is_valid']:
            result.status = OptimizationStatus.SUCCESS
            result.metadata['status_update'] = 'Upgraded from FAILED to SUCCESS after validation'
        
        return result
