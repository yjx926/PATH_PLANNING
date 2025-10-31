"""
基于Voronoi图的路径规划器
用于在稀疏障碍物环境中进行更高效的路径规划
"""
import numpy as np
import math
from BaseClass.CalMod import Loc
import random

class VoronoiPathPlanner:
    def __init__(self, env):
        self.env = env
        self.voronoi_nodes = []  # Voronoi节点
        self.voronoi_edges = []  # Voronoi边
        self.safe_corridors = []  # 安全走廊
        
        # 缓存机制
        self._path_cache = {}  # 路径缓存 {(start_pos, goal_pos): path}
        self._cache_hits = 0
        self._cache_misses = 0
        self._max_cache_size = 1000  # 最大缓存条目数
        
    def generate_voronoi_diagram(self):
        """
        基于障碍物生成简化的Voronoi图
        这里使用几何方法而不是scipy来保持兼容性
        """
        if not hasattr(self.env, 'buildings') or len(self.env.buildings) == 0:
            print("没有找到建筑物，无法生成Voronoi图")
            return
        
        # 获取所有建筑物的位置作为Voronoi种子点
        building_centers = []
        for building in self.env.buildings:
            building_centers.append([building.position.x, building.position.y])
        
        print(f"基于 {len(building_centers)} 个建筑物生成Voronoi图...")
        
        # 生成Voronoi节点（简化版本）
        self._generate_voronoi_nodes(building_centers)
        
        # 生成安全走廊
        self._generate_safe_corridors()
        
        # 预计算常用路径（可选）
        self._precompute_common_paths()
        
        print(f"生成了 {len(self.voronoi_nodes)} 个Voronoi节点")
        print(f"生成了 {len(self.safe_corridors)} 条安全走廊")
        print(f"预计算了 {len(self._path_cache)} 条常用路径")
    
    def _generate_voronoi_nodes(self, building_centers):
        """生成Voronoi节点（简化实现）"""
        self.voronoi_nodes = []
        
        # 在空间中创建网格点，然后筛选出安全的Voronoi节点
        grid_resolution = 15  # 网格分辨率 (优化: 25→15米, 密度提升77%)
        
        for x in range(0, self.env.len, grid_resolution):
            for y in range(0, self.env.width, grid_resolution):
                point = Loc(x, y, 0)
                
                # 检查这个点是否在所有建筑物的安全距离内
                if self._is_safe_voronoi_node(point, building_centers):
                    self.voronoi_nodes.append(point)
    
    def _is_safe_voronoi_node(self, point, building_centers, min_distance=22):
        """检查点是否是安全的Voronoi节点"""
        for center in building_centers:
            distance = math.sqrt((point.x - center[0])**2 + (point.y - center[1])**2)
            if distance < min_distance:
                return False
        return True
    
    def _generate_safe_corridors(self):
        """生成安全走廊"""
        self.safe_corridors = []
        
        # 连接相邻的Voronoi节点形成安全走廊
        for i, node1 in enumerate(self.voronoi_nodes):
            for j, node2 in enumerate(self.voronoi_nodes[i+1:], i+1):
                if self._can_connect_safely(node1, node2):
                    corridor = {
                        'start': node1,
                        'end': node2,
                        'width': self._calculate_corridor_width(node1, node2),
                        'length': node1.distance(node2)
                    }
                    self.safe_corridors.append(corridor)
    
    def _can_connect_safely(self, node1, node2, max_distance=100):
        """检查两个节点是否可以安全连接"""
        distance = node1.distance(node2)
        
        # 距离太远不连接
        if distance > max_distance:
            return False
        
        # 检查连线是否与建筑物相交
        return self._is_path_clear(node1, node2)
    
    def _is_path_clear(self, start, end, step_size=5):
        """检查路径是否清晰（无障碍物）"""
        steps = int(start.distance(end) / step_size)
        
        for i in range(steps + 1):
            t = i / max(steps, 1)
            x = start.x + (end.x - start.x) * t
            y = start.y + (end.y - start.y) * t
            point = Loc(x, y, 0)
            
            # 检查是否与任何建筑物碰撞
            if hasattr(self.env, 'buildings'):
                for building in self.env.buildings:
                    if building.check_threaten(point):
                        return False
        
        return True
    
    def _calculate_corridor_width(self, node1, node2):
        """计算走廊宽度（基于到最近障碍物的距离）"""
        # 计算走廊中点
        mid_x = (node1.x + node2.x) / 2
        mid_y = (node1.y + node2.y) / 2
        mid_point = Loc(mid_x, mid_y, 0)
        
        # 找到最近的建筑物
        min_distance = float('inf')
        if hasattr(self.env, 'buildings'):
            for building in self.env.buildings:
                distance = math.sqrt((mid_x - building.position.x)**2 + 
                                   (mid_y - building.position.y)**2) - building._R
                min_distance = min(min_distance, distance)
        
        return max(10, min_distance * 0.8)  # 保守的走廊宽度
    
    def find_voronoi_path(self, start, goal):
        """
        使用Voronoi图寻找路径（带缓存优化）
        
        Args:
            start: 起始位置 (Loc)
            goal: 目标位置 (Loc)
            
        Returns:
            path: 路径点列表
        """
        if len(self.voronoi_nodes) == 0:
            print("Voronoi图未生成，使用直线路径")
            return [start, goal]
        
        # 创建缓存键（使用位置坐标的字符串表示）
        cache_key = self._create_cache_key(start, goal)
        
        # 检查缓存
        if cache_key in self._path_cache:
            self._cache_hits += 1
            cached_path = self._path_cache[cache_key]
            # 返回缓存的路径（深拷贝避免修改）
            return [Loc(p.x, p.y, p.z) for p in cached_path]
        
        # 缓存未命中，计算新路径
        self._cache_misses += 1
        
        # 找到最近的Voronoi节点
        start_node = self._find_nearest_safe_node(start)
        goal_node = self._find_nearest_safe_node(goal)
        
        if start_node is None or goal_node is None:
            print("无法找到安全的Voronoi节点")
            path = [start, goal]
        else:
            # 使用A*算法在Voronoi图上寻路
            path_nodes = self._a_star_voronoi(start_node, goal_node)
            
            # 构建完整路径
            full_path = [start]
            full_path.extend(path_nodes)
            full_path.append(goal)
            
            # 平滑路径
            path = self._smooth_path(full_path)
        
        # 缓存路径（限制缓存大小）
        self._cache_path(cache_key, path)
        
        return path
    
    def _find_nearest_safe_node(self, position):
        """找到最近的安全Voronoi节点"""
        if len(self.voronoi_nodes) == 0:
            return None
        
        min_distance = float('inf')
        nearest_node = None
        
        for node in self.voronoi_nodes:
            distance = position.distance(node)
            if distance < min_distance and self._is_path_clear(position, node):
                min_distance = distance
                nearest_node = node
        
        return nearest_node
    
    def _a_star_voronoi(self, start_node, goal_node):
        """在Voronoi图上使用A*算法"""
        if start_node == goal_node:
            return [start_node]
        
        # 构建连接图
        connections = self._build_connection_graph()
        
        # A*算法实现
        open_set = [start_node]
        came_from = {}
        g_score = {node: float('inf') for node in self.voronoi_nodes}
        g_score[start_node] = 0
        f_score = {node: float('inf') for node in self.voronoi_nodes}
        f_score[start_node] = start_node.distance(goal_node)
        
        while open_set:
            # 选择f_score最小的节点
            current = min(open_set, key=lambda node: f_score[node])
            
            if current == goal_node:
                # 重构路径
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.reverse()
                return path
            
            open_set.remove(current)
            
            # 检查邻居节点
            if current in connections:
                for neighbor in connections[current]:
                    tentative_g_score = g_score[current] + current.distance(neighbor)
                    
                    if tentative_g_score < g_score[neighbor]:
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g_score
                        f_score[neighbor] = g_score[neighbor] + neighbor.distance(goal_node)
                        
                        if neighbor not in open_set:
                            open_set.append(neighbor)
        
        # 如果没找到路径，返回直接连接
        return [start_node, goal_node]
    
    def _build_connection_graph(self):
        """构建Voronoi节点的连接图"""
        connections = {}
        
        for corridor in self.safe_corridors:
            start_node = corridor['start']
            end_node = corridor['end']
            
            if start_node not in connections:
                connections[start_node] = []
            if end_node not in connections:
                connections[end_node] = []
            
            connections[start_node].append(end_node)
            connections[end_node].append(start_node)
        
        return connections
    
    def _smooth_path(self, path):
        """平滑路径，移除不必要的路径点"""
        if len(path) <= 2:
            return path
        
        smoothed = [path[0]]
        i = 0
        
        while i < len(path) - 1:
            # 尝试跳过中间点
            j = len(path) - 1
            while j > i + 1:
                if self._is_path_clear(path[i], path[j]):
                    smoothed.append(path[j])
                    i = j
                    break
                j -= 1
            else:
                # 无法跳过，添加下一个点
                smoothed.append(path[i + 1])
                i += 1
        
        return smoothed
    
    def get_voronoi_info(self):
        """获取Voronoi图信息用于可视化"""
        return {
            'nodes': self.voronoi_nodes,
            'corridors': self.safe_corridors,
            'node_count': len(self.voronoi_nodes),
            'corridor_count': len(self.safe_corridors)
        }
    
    def _create_cache_key(self, start, goal):
        """创建缓存键"""
        # 使用位置坐标的字符串表示作为键
        # 精度到米级别，避免浮点数精度问题
        start_key = f"({int(start.x)},{int(start.y)},{int(start.z)})"
        goal_key = f"({int(goal.x)},{int(goal.y)},{int(goal.z)})"
        return f"{start_key}->{goal_key}"
    
    def _cache_path(self, cache_key, path):
        """缓存路径"""
        # 限制缓存大小，使用LRU策略
        if len(self._path_cache) >= self._max_cache_size:
            # 删除最旧的缓存条目（简单实现）
            oldest_key = next(iter(self._path_cache))
            del self._path_cache[oldest_key]
        
        # 深拷贝路径避免后续修改影响缓存
        cached_path = [Loc(p.x, p.y, p.z) for p in path]
        self._path_cache[cache_key] = cached_path
    
    def get_cache_stats(self):
        """获取缓存统计信息"""
        total_requests = self._cache_hits + self._cache_misses
        hit_rate = (self._cache_hits / total_requests * 100) if total_requests > 0 else 0
        
        return {
            'cache_hits': self._cache_hits,
            'cache_misses': self._cache_misses,
            'hit_rate': hit_rate,
            'cache_size': len(self._path_cache),
            'max_cache_size': self._max_cache_size
        }
    
    def clear_cache(self):
        """清空路径缓存"""
        self._path_cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0
        print("路径缓存已清空")
    
    def print_cache_stats(self):
        """打印缓存统计信息"""
        stats = self.get_cache_stats()
        print(f"Voronoi路径缓存统计:")
        print(f"   命中次数: {stats['cache_hits']}")
        print(f"   未命中次数: {stats['cache_misses']}")
        print(f"   命中率: {stats['hit_rate']:.1f}%")
        print(f"   当前缓存大小: {stats['cache_size']}/{stats['max_cache_size']}")
    
    def _precompute_common_paths(self):
        """预计算常用路径以提高缓存命中率"""
        if len(self.voronoi_nodes) == 0:
            return
        
        print("预计算常用路径...")
        
        # 选择一些重要的Voronoi节点作为起点和终点
        important_nodes = self._select_important_nodes()
        
        # 预计算这些节点之间的路径
        precomputed_count = 0
        for i, start_node in enumerate(important_nodes):
            for j, goal_node in enumerate(important_nodes):
                if i != j:  # 不计算自己到自己的路径
                    cache_key = self._create_cache_key(start_node, goal_node)
                    if cache_key not in self._path_cache:
                        # 计算路径
                        path_nodes = self._a_star_voronoi(start_node, goal_node)
                        full_path = [start_node]
                        full_path.extend(path_nodes)
                        full_path.append(goal_node)
                        smoothed_path = self._smooth_path(full_path)
                        
                        # 缓存路径
                        self._cache_path(cache_key, smoothed_path)
                        precomputed_count += 1
                        
                        # 限制预计算数量
                        if precomputed_count >= 50:  # 最多预计算50条路径
                            break
            if precomputed_count >= 50:
                break
        
        print(f"预计算完成，新增 {precomputed_count} 条路径到缓存")
    
    def _select_important_nodes(self):
        """选择重要的Voronoi节点用于预计算"""
        if len(self.voronoi_nodes) == 0:
            return []
        
        # 选择策略：选择距离建筑物较远且分布均匀的节点
        important_nodes = []
        
        # 1. 选择角落节点
        corners = [
            Loc(0, 0, 0),
            Loc(self.env.len, 0, 0),
            Loc(0, self.env.width, 0),
            Loc(self.env.len, self.env.width, 0)
        ]
        
        for corner in corners:
            nearest_node = self._find_nearest_safe_node(corner)
            if nearest_node and nearest_node not in important_nodes:
                important_nodes.append(nearest_node)
        
        # 2. 选择中心区域的节点
        center = Loc(self.env.len // 2, self.env.width // 2, 0)
        center_node = self._find_nearest_safe_node(center)
        if center_node and center_node not in important_nodes:
            important_nodes.append(center_node)
        
        # 3. 随机选择一些其他节点
        remaining_nodes = [node for node in self.voronoi_nodes if node not in important_nodes]
        if len(remaining_nodes) > 0:
            import random
            random.shuffle(remaining_nodes)
            important_nodes.extend(remaining_nodes[:min(10, len(remaining_nodes))])
        
        return important_nodes
