"""
多无人机悬停点分配器
基于预计算的悬停点进行UAV任务分配

工作流程：
1. 加载预计算的悬停点缓存（包含悬停点位置、覆盖的节点、距离矩阵）
2. 根据策略将悬停点分配给多个UAV
3. 每个UAV获得：分配的悬停点列表 + 每个悬停点覆盖的IoT节点
"""

import numpy as np
import random
from sklearn.cluster import KMeans
from BaseClass.CalMod import Loc


class MultiUAVAllocator:
    """多无人机悬停点分配器"""
    
    def __init__(self, num_uavs=3, strategy='spatial_kmeans', random_seed=42, debug=False,
                 workload_balance_lambda=0.2, max_insert_edges=5):
        """
        初始化分配器
        
        Args:
            num_uavs: UAV数量
            strategy: 分配策略 ('spatial_kmeans', 'distance_based', 'greedy_insertion', 'geodesic_best_insertion')
            random_seed: 随机种子，确保结果可重现
            debug: 调试模式
            workload_balance_lambda: 负载均衡权重（仅用于geodesic_best_insertion）
            max_insert_edges: 最大评估插入位置数（仅用于geodesic_best_insertion）
        """
        self.num_uavs = num_uavs
        self.strategy = strategy
        self.random_seed = random_seed
        self.debug = debug
        self.workload_balance_lambda = workload_balance_lambda
        self.max_insert_edges = max_insert_edges
        
        # 设置随机种子
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        print(f"[MultiUAVAllocator] 初始化: {num_uavs}个UAV, 策略={strategy}")
        if strategy == 'geodesic_best_insertion':
            print(f"  负载均衡权重: {workload_balance_lambda}")
            print(f"  最大评估插入位置: {max_insert_edges if max_insert_edges else '无限制'}")
        if debug:
            print(f"  调试模式: 开启")
    
    def allocate_hover_points(self, hover_cache, uav_positions=None):
        """基于预计算的悬停点进行分配
        
        Args:
            hover_cache: HoverPointCache对象（来自HoverCacheLoader）
            uav_positions: UAV初始位置列表（可选，用于distance_based策略）
            
        Returns:
            dict: {uav_id: {'hover_points': [hp_ids], 'nodes': [node_ids]}}
                  - hover_points: 该UAV分配的悬停点ID列表
                  - nodes: 该UAV需要采集的IoT节点ID列表
        """
        print(f"[MultiUAVAllocator] 基于悬停点分配")
        print(f"  悬停点数量: {len(hover_cache)}")
        print(f"  UAV数量: {self.num_uavs}")
        print(f"  分配策略: {self.strategy}")
        
        if len(hover_cache) == 0:
            print("[MultiUAVAllocator] 警告: 悬停点列表为空")
            return {i: {'hover_points': [], 'nodes': []} for i in range(self.num_uavs)}
        
        if self.strategy == 'spatial_kmeans':
            return self._allocate_hover_points_kmeans(hover_cache)
        elif self.strategy == 'distance_based':
            if not uav_positions:
                print("[MultiUAVAllocator] 警告: distance_based策略需要uav_positions，回退到spatial_kmeans")
                return self._allocate_hover_points_kmeans(hover_cache)
            return self._allocate_hover_points_distance_based(hover_cache, uav_positions)
        elif self.strategy == 'greedy_insertion':
            return self._allocate_hover_points_greedy(hover_cache, hover_cache.distance_cache)
        elif self.strategy == 'geodesic_best_insertion':
            if not uav_positions:
                raise ValueError("geodesic_best_insertion策略需要提供uav_positions参数")
            return self._allocate_geodesic_best_insertion(hover_cache, uav_positions)
        else:
            raise ValueError(f"不支持的悬停点分配策略: {self.strategy}")
    
    def _allocate_hover_points_kmeans(self, hover_cache):
        """使用K-means对悬停点进行空间聚类分配
        
        这是最简单的策略，基于悬停点的空间位置进行聚类
        """
        # 提取悬停点位置
        hover_point_positions = []
        hover_point_ids = hover_cache.get_all_hover_point_ids()
        
        for hp_id in hover_point_ids:
            pos = hover_cache.get_hover_point_position(hp_id)
            hover_point_positions.append([pos.x, pos.y])
        
        hover_point_positions = np.array(hover_point_positions)
        
        # K-means聚类
        kmeans = KMeans(n_clusters=self.num_uavs, random_state=self.random_seed, n_init=10)
        labels = kmeans.fit_predict(hover_point_positions)
        
        # 构建分配结果
        allocation = {}
        for uav_id in range(self.num_uavs):
            # 该UAV分配的悬停点
            assigned_hp_ids = [hover_point_ids[i] for i, label in enumerate(labels) if label == uav_id]
            
            # 收集所有覆盖的节点
            assigned_node_ids = set()
            for hp_id in assigned_hp_ids:
                assigned_node_ids.update(hover_cache.get_covered_nodes(hp_id))
            
            allocation[uav_id] = {
                'hover_points': assigned_hp_ids,
                'nodes': sorted(list(assigned_node_ids))
            }
            
            print(f"  UAV {uav_id}: {len(assigned_hp_ids)} 个悬停点, {len(assigned_node_ids)} 个节点")
        
        return allocation
    
    def _allocate_hover_points_distance_based(self, hover_cache, uav_positions):
        """基于距离的悬停点分配（每个悬停点分配给最近的UAV）
        
        Args:
            hover_cache: HoverPointCache对象
            uav_positions: UAV初始位置列表
        """
        if len(uav_positions) != self.num_uavs:
            raise ValueError(f"需要{self.num_uavs}个UAV位置，但得到{len(uav_positions)}个")
        
        hover_point_ids = hover_cache.get_all_hover_point_ids()
        
        allocation = {uav_id: {'hover_points': [], 'nodes': set()} for uav_id in range(self.num_uavs)}
        
        # 为每个悬停点找最近的UAV
        for hp_id in hover_point_ids:
            hp_pos = hover_cache.get_hover_point_position(hp_id)
            
            # 计算到各个UAV的距离
            min_dist = float('inf')
            nearest_uav = 0
            
            for uav_id, uav_pos in enumerate(uav_positions):
                if isinstance(uav_pos, Loc):
                    dist = ((hp_pos.x - uav_pos.x)**2 + (hp_pos.y - uav_pos.y)**2)**0.5
                elif isinstance(uav_pos, (list, tuple)):
                    dist = ((hp_pos.x - uav_pos[0])**2 + (hp_pos.y - uav_pos[1])**2)**0.5
                else:
                    continue
                
                if dist < min_dist:
                    min_dist = dist
                    nearest_uav = uav_id
            
            # 分配给最近的UAV
            allocation[nearest_uav]['hover_points'].append(hp_id)
            allocation[nearest_uav]['nodes'].update(hover_cache.get_covered_nodes(hp_id))
        
        # 转换nodes为列表
        for uav_id in range(self.num_uavs):
            allocation[uav_id]['nodes'] = sorted(list(allocation[uav_id]['nodes']))
            print(f"  UAV {uav_id}: {len(allocation[uav_id]['hover_points'])} 个悬停点, "
                  f"{len(allocation[uav_id]['nodes'])} 个节点")
        
        return allocation
    
    def _allocate_hover_points_greedy(self, hover_cache, distance_cache):
        """贪心插入策略（基于悬停点距离矩阵）
        
        TODO: 实现基于距离矩阵的贪心插入算法
        目前暂时使用K-means作为替代
        """
        print("[MultiUAVAllocator] 警告: greedy_insertion策略尚未完全实现，使用spatial_kmeans替代")
        return self._allocate_hover_points_kmeans(hover_cache)
    
    def _allocate_geodesic_best_insertion(self, hover_cache, uav_positions):
        """多仓最佳插入策略（考虑绕障距离、TSP成本、AOI、负载均衡）
        
        算法流程：
        1. K-means初始分配（快速初始化）
        2. 全局最小边际插入优化
        3. 输出已排序的悬停点访问序列
        
        Args:
            hover_cache: HoverPointCache对象
            uav_positions: UAV初始位置列表
            
        Returns:
            dict: {uav_id: {'hover_points': [有序hp_ids], 'nodes': [node_ids]}}
        """
        print(f"\n[GeodesicBestInsertion] 开始多仓最佳插入分配")
        print(f"=" * 60)
        
        # 步骤1: K-means初始分配
        print(f"\n步骤1: K-means初始分配")
        initial_allocation = self._allocate_hover_points_kmeans(hover_cache)
        
        # 步骤2: 为每个UAV构建初始TSP路径
        print(f"\n步骤2: 构建初始TSP路径")
        uav_routes = {}  # {uav_id: [有序的hp_id列表]}
        
        for uav_id in range(self.num_uavs):
            hp_ids = initial_allocation[uav_id]['hover_points']
            if len(hp_ids) == 0:
                uav_routes[uav_id] = []
                continue
            
            # 使用贪心最近邻构建初始路径
            route = self._build_greedy_route(hp_ids, uav_positions[uav_id], hover_cache)
            uav_routes[uav_id] = route
            
            # 计算初始路径成本
            route_cost = self._calculate_route_cost(route, uav_positions[uav_id], hover_cache)
            print(f"  UAV {uav_id}: {len(route)} 个悬停点, 初始成本: {route_cost:.2f}秒")
        
        # 步骤3: 全局最小边际插入优化
        print(f"\n步骤3: 全局最小边际插入优化")
        uav_routes = self._global_best_insertion_optimization(
            uav_routes, uav_positions, hover_cache
        )
        
        # 步骤4: 构建最终分配结果
        print(f"\n步骤4: 构建最终分配结果")
        final_allocation = {}
        total_time = 0
        
        for uav_id in range(self.num_uavs):
            route = uav_routes[uav_id]
            
            # 收集所有覆盖的节点
            assigned_node_ids = set()
            for hp_id in route:
                assigned_node_ids.update(hover_cache.get_covered_nodes(hp_id))
            
            # 计算最终路径成本（包括返回起点）
            route_cost = self._calculate_route_cost_with_return(
                route, uav_positions[uav_id], hover_cache
            )
            
            final_allocation[uav_id] = {
                'hover_points': route,  # 已排序的访问序列
                'nodes': sorted(list(assigned_node_ids))
            }
            
            total_time += route_cost
            print(f"  UAV {uav_id}: {len(route)} 个悬停点, {len(assigned_node_ids)} 个节点, "
                  f"总时间: {route_cost:.2f}秒")
        
        # 负载均衡统计
        route_times = [self._calculate_route_cost_with_return(uav_routes[i], uav_positions[i], hover_cache) 
                      for i in range(self.num_uavs)]
        variance = np.var(route_times)
        max_diff = max(route_times) - min(route_times)
        
        print(f"\n负载均衡统计:")
        print(f"  总时间: {total_time:.2f}秒")
        print(f"  平均时间: {total_time/self.num_uavs:.2f}秒")
        print(f"  时间方差: {variance:.2f}")
        print(f"  最大差异: {max_diff:.2f}秒")
        print(f"=" * 60)
        
        return final_allocation
    
    # ========== 辅助函数 ==========
    
    def _build_greedy_route(self, hp_ids, start_position, hover_cache):
        """使用贪心最近邻构建初始TSP路径（基于ID查询距离）
        
        Args:
            hp_ids: 悬停点ID列表
            start_position: UAV起点位置（仅用于记录，实际查询使用START_ID）
            hover_cache: 悬停点缓存
            
        Returns:
            list: 有序的悬停点ID列表
        """
        if len(hp_ids) == 0:
            return []
        
        route = []
        remaining = set(hp_ids)
        current_id = hover_cache.START_ID  # 从起点开始，使用-1作为起点ID
        
        while remaining:
            # 找到最近的悬停点
            best_hp = None
            best_dist = float('inf')
            
            for hp_id in remaining:
                # 使用ID查询距离，避免浮点精度问题
                dist = hover_cache.get_distance(current_id, hp_id)
                
                if dist is not None and dist < best_dist:
                    best_dist = dist
                    best_hp = hp_id
            
            if best_hp is None:
                # 无法到达，随机选一个
                best_hp = remaining.pop()
                route.append(best_hp)
                print(f"    [警告] 悬停点{best_hp}不可达，随机添加")
                break
            else:
                route.append(best_hp)
                remaining.remove(best_hp)
                current_id = best_hp  # 更新当前ID为刚访问的悬停点ID
        
        return route
    
    def _calculate_route_cost(self, route, start_position, hover_cache):
        """计算路径成本（不包括返回起点，基于ID查询）
        
        Args:
            route: 有序的悬停点ID列表
            start_position: UAV起点位置（仅用于记录，实际查询使用START_ID）
            hover_cache: 悬停点缓存
            
        Returns:
            float: 总飞行时间（秒）
        """
        if len(route) == 0:
            return 0.0
        
        total_time = 0.0
        current_id = hover_cache.START_ID  # 从起点开始
        
        for hp_id in route:
            # 使用ID查询距离
            dist = hover_cache.get_distance(current_id, hp_id)
            
            if dist is None or dist == float('inf'):
                return float('inf')
            
            total_time += dist
            current_id = hp_id  # 更新当前ID
        
        return total_time
    
    def _calculate_route_cost_with_return(self, route, start_position, hover_cache):
        """计算路径成本（包括返回起点，基于ID查询）"""
        if len(route) == 0:
            return 0.0
        
        # 去程成本
        outbound_cost = self._calculate_route_cost(route, start_position, hover_cache)
        if outbound_cost == float('inf'):
            return float('inf')
        
        # 返程成本：从最后一个悬停点返回起点
        last_hp_id = route[-1]
        return_dist = hover_cache.get_distance(last_hp_id, hover_cache.START_ID)
        
        if return_dist is None or return_dist == float('inf'):
            return float('inf')
        
        return outbound_cost + return_dist
    
    def _global_best_insertion_optimization(self, uav_routes, uav_positions, hover_cache):
        """全局最小边际插入优化（暂时简化，不做优化）
        
        TODO: 实现全局边际插入优化，考虑跨UAV的悬停点交换
        
        当前版本：直接返回初始路径
        """
        print(f"  [警告] 全局优化功能尚未实现，使用初始K-means+TSP结果")
        return uav_routes
    
    def get_allocation_summary(self, allocation):
        """获取分配结果摘要
        
        Args:
            allocation: 分配结果字典
            
        Returns:
            dict: 摘要信息
        """
        total_hover_points = sum(len(alloc['hover_points']) for alloc in allocation.values())
        total_nodes = sum(len(alloc['nodes']) for alloc in allocation.values())
        
        summary = {
            'total_hover_points': total_hover_points,
            'total_nodes': total_nodes,
            'uav_hover_points': {uav_id: len(alloc['hover_points']) 
                                for uav_id, alloc in allocation.items()},
            'uav_nodes': {uav_id: len(alloc['nodes']) 
                         for uav_id, alloc in allocation.items()},
            'strategy': self.strategy,
            'num_uavs': self.num_uavs
        }
        return summary


# 测试代码
if __name__ == '__main__':
    import sys
    import os
    # 添加项目根目录到路径
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    print("=" * 60)
    print("多UAV悬停点分配器测试")
    print("=" * 60)
    
    try:
        from hover_cache_loader import HoverCacheLoader
        
        # 1. 加载悬停点缓存
        print("\n1. 加载悬停点缓存...")
        cache = HoverCacheLoader.load()
        
        # 2. 创建分配器
        print("\n2. 创建分配器...")
        allocator = MultiUAVAllocator(num_uavs=3, strategy='spatial_kmeans', random_seed=42)
        
        # 3. 执行分配
        print("\n3. 执行悬停点分配...")
        allocation = allocator.allocate_hover_points(cache)
        
        # 4. 打印结果
        print("\n4. 分配结果:")
        summary = allocator.get_allocation_summary(allocation)
        print(f"  总悬停点数: {summary['total_hover_points']}")
        print(f"  总节点数: {summary['total_nodes']}")
        
        for uav_id, alloc in allocation.items():
            print(f"\n  UAV {uav_id}:")
            print(f"    悬停点: {alloc['hover_points']}")
            print(f"    节点: {alloc['nodes']}")
        
        print("\n测试成功！")
        
    except Exception as e:
        print(f"\n测试失败: {e}")
        import traceback
        traceback.print_exc()
