#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测地距离预言机（Geodesic Distance Oracle）
用于多仓最佳插入的绕障可导航距离计算，与路径规划使用相同的障碍膨胀与碰撞检测
"""

import numpy as np
import math
import json
import os
from functools import lru_cache
from BaseClass.CalMod import Loc


class DistanceOracle:
    """绕障可导航距离预言机
    
    统一使用膨胀障碍（原始半径 + obstacle_clearance）计算两点间的最短可行路径代价。
    支持路径长度或飞行时间作为代价度量，与训练阶段规划保持一致。
    """
    
    def __init__(self, env, cost_metric='length', obstacle_clearance=8.0, 
                 speed=10.0, cache_size=50000, debug=False, 
                 cache_file='config/distance_cache.json'):
        """
        Args:
            env: 环境实例，用于获取障碍物信息
            cost_metric: 'time' 或 'length'，代价度量单位
            obstacle_clearance: 安全距离（米），用于膨胀障碍半径
            speed: UAV飞行速度（m/s），用于时间代价计算
            cache_size: 内存LRU缓存大小
            debug: 调试模式，输出详细计算信息
            cache_file: JSON缓存文件路径
        """
        self.env = env
        self.cost_metric = cost_metric
        self.obstacle_clearance = obstacle_clearance
        self.speed = speed
        self.debug = debug
        self.cache_file = cache_file
        
        # 获取膨胀后的障碍物列表
        self.inflated_obstacles = self._get_inflated_obstacles()
        
        # 缓存：使用(x1,y1,x2,y2)的有序元组作为键
        self._cache = {}
        self._cache_size = cache_size
        self._cache_hits = 0
        self._cache_misses = 0
        
        # 加载JSON缓存文件（如果存在）
        self._load_cache_from_file()
        
        if self.debug:
            print(f"[DistanceOracle] 初始化完成")
            print(f"  代价度量: {self.cost_metric}")
            print(f"  安全距离: {self.obstacle_clearance}m")
            print(f"  飞行速度: {self.speed}m/s")
            print(f"  障碍物数量: {len(self.inflated_obstacles)}")
            print(f"  缓存文件: {self.cache_file}")
            print(f"  预加载缓存条目: {len(self._cache)}")
    
    def _normalize_loc(self, pt):
        """最小适配：接受 Loc、(x,y)/(x,y,z) 元组/列表、带 x,y[,z] 的字典。"""
        if isinstance(pt, Loc):
            return pt
        if isinstance(pt, (tuple, list)):
            if len(pt) == 2:
                return Loc(float(pt[0]), float(pt[1]), 0.0)
            if len(pt) == 3:
                return Loc(float(pt[0]), float(pt[1]), float(pt[2]))
        if isinstance(pt, dict):
            x = pt.get('x')
            y = pt.get('y')
            z = pt.get('z', 0.0)
            if x is not None and y is not None:
                return Loc(float(x), float(y), float(z))
        raise TypeError(f"无法转换为Loc: {pt}")

    def _get_inflated_obstacles(self):
        """获取膨胀后的障碍物列表（与路径规划一致）"""
        obstacles = []
        try:
            if hasattr(self.env, 'buildings') and self.env.buildings is not None:
                for building in self.env.buildings:
                    try:
                        # 获取中心位置
                        if hasattr(building, 'position'):
                            center = building.position
                        elif hasattr(building, 'center'):
                            center = building.center
                        else:
                            continue
                        
                        # 获取原始半径
                        radius = None
                        for attr_name in ['radius', 'r', '_R', 'R']:
                            if hasattr(building, attr_name):
                                radius = float(getattr(building, attr_name))
                                break
                        
                        if radius is None or radius <= 0:
                            continue
                        
                        # 膨胀半径（与路径规划一致）
                        inflated_radius = radius + self.obstacle_clearance
                        
                        obstacles.append({
                            'center': center,
                            'radius': inflated_radius,
                            'original_radius': radius
                        })
                    except Exception:
                        continue
        except Exception:
            pass
        
        return obstacles
    
    def distance(self, a: Loc, b: Loc) -> float:
        """计算两点间的绕障可导航距离/时间
        
        Args:
            a, b: 起点和终点位置
            
        Returns:
            绕障可导航代价（长度[米]或时间[秒]）
            
        Raises:
            RuntimeError: 不可达或规划失败
        """
        # 检查缓存（对称）
        cache_key = self._make_cache_key(a, b)
        if cache_key in self._cache:
            self._cache_hits += 1
            return self._cache[cache_key]
        
        self._cache_misses += 1
        
        # 计算绕障路径长度
        try:
            path_length = self._compute_geodesic_length(a, b)
            
            # 转换为目标代价单位
            if self.cost_metric == 'time':
                cost = path_length / self.speed
            else:  # 'length'
                cost = path_length
            
            # 缓存结果
            self._add_to_cache(cache_key, cost)
            
            return cost
            
        except Exception as e:
            # 不可达：抛出详细异常
            error_msg = (
                f"路径规划失败: ({a.x:.1f},{a.y:.1f}) -> ({b.x:.1f},{b.y:.1f})\n"
                f"原因: {str(e)}\n"
                f"安全距离: {self.obstacle_clearance}m\n"
                f"障碍物数量: {len(self.inflated_obstacles)}"
            )
            raise RuntimeError(error_msg) from e
    
    def set_all_hover_points(self, hover_points):
        """设置全局悬停点列表供单跳兜底拼接法使用"""
        self._all_hover_points = hover_points

    def _compute_geodesic_length(self, a, b) -> float:
        a = self._normalize_loc(a)
        b = self._normalize_loc(b)
        # 层1: 检查直线是否可行
        if self._is_line_clear(a, b):
            return self._euclidean_distance(a, b)
        # 层2: 尝试切线绕行（单主障碍，快速）
        tangent_path_length = self._tangent_circumvent_length(a, b)
        if tangent_path_length is not None:
            return tangent_path_length
        # 层3: 稀疏可视图+A*
        try:
            vgraph_length = self._visibility_graph_shortest_path(a, b)
            if vgraph_length is not None:
                if self.debug:
                    print(f"[DistanceOracle] 使用可视图找到路径: {vgraph_length:.2f}m")
                return vgraph_length
        except Exception as e:
            if self.debug:
                print(f"[DistanceOracle] 可视图失败: {e}")
        # 层4: 单跳兜底拼接法（只要有_all_hover_points就尝试）
        if hasattr(self, '_all_hover_points'):
            intermediates = [pt for pt in self._all_hover_points if not (
                abs(self._normalize_loc(pt).x - a.x) < 1e-6 and abs(self._normalize_loc(pt).y - a.y) < 1e-6) and not (
                abs(self._normalize_loc(pt).x - b.x) < 1e-6 and abs(self._normalize_loc(pt).y - b.y) < 1e-6)]
            best = float('inf')
            for c in intermediates:
                try:
                    d1 = self.distance(a, c)
                    d2 = self.distance(c, b)
                    if d1 < float('inf') and d2 < float('inf') and d1 + d2 < best:
                        best = d1 + d2
                except Exception:
                    continue
            if best < float('inf'):
                if self.debug:
                    print(f"[DistanceOracle] 单跳拼接: ({a.x:.1f},{a.y:.1f})->({b.x:.1f},{b.y:.1f}) 拼接距离: {best:.2f}")
                return best
        raise RuntimeError(
            f"所有路径规划方法失败，不可达\n起点: ({a.x:.1f}, {a.y:.1f}), 终点: ({b.x:.1f}, {b.y:.1f})\n障碍物数量: {len(self.inflated_obstacles)}"
        )
    
    def _is_line_clear(self, a: Loc, b: Loc) -> bool:
        """检查直线路径是否无障碍"""
        for obstacle in self.inflated_obstacles:
            if self._line_intersects_circle(a, b, obstacle['center'], obstacle['radius']):
                return False
        return True
    
    def _line_intersects_circle(self, a: Loc, b: Loc, center: Loc, radius: float) -> bool:
        """检查线段是否与圆相交（点到线距离）"""
        # 向量计算
        dx = b.x - a.x
        dy = b.y - a.y
        fx = a.x - center.x
        fy = a.y - center.y
        
        a_coef = dx * dx + dy * dy
        b_coef = 2 * (fx * dx + fy * dy)
        c_coef = (fx * fx + fy * fy) - radius * radius
        
        if a_coef < 1e-9:  # 起点终点重合
            return c_coef <= 0
        
        discriminant = b_coef * b_coef - 4 * a_coef * c_coef
        
        if discriminant < 0:
            return False
        
        sqrt_discriminant = math.sqrt(discriminant)
        t1 = (-b_coef - sqrt_discriminant) / (2 * a_coef)
        t2 = (-b_coef + sqrt_discriminant) / (2 * a_coef)
        
        return (0 <= t1 <= 1) or (0 <= t2 <= 1) or (t1 < 0 and t2 > 1)
    
    def _tangent_circumvent_length(self, a: Loc, b: Loc) -> float:
        """使用切线+短弧计算绕障路径长度
        
        Returns:
            路径长度（米），失败返回None
        """
        # 选择主阻挡障碍
        main_obstacle = self._select_main_blocking_obstacle(a, b)
        if main_obstacle is None:
            return None
        
        center = main_obstacle['center']
        radius = main_obstacle['radius']
        
        # 计算两侧切线点
        tangents_a = self._point_circle_tangents(a, center, radius)
        tangents_b = self._point_circle_tangents(b, center, radius)
        
        if len(tangents_a) != 2 or len(tangents_b) != 2:
            return None
        
        # 计算两侧路径长度
        min_length = float('inf')
        for side in [0, 1]:
            ta = tangents_a[side]
            tb = tangents_b[side]
            
            # 路径：a -> ta（直线）-> 短弧 -> tb（直线）-> b
            seg1 = self._euclidean_distance(a, ta)
            arc = self._arc_length(center, radius, ta, tb)
            seg2 = self._euclidean_distance(tb, b)
            
            total_length = seg1 + arc + seg2
            
            # 检查该路径是否与其他障碍相交
            if self._check_path_clear(a, ta, tb, b, center, radius):
                min_length = min(min_length, total_length)
        
        return min_length if min_length < float('inf') else None
    
    def _select_main_blocking_obstacle(self, a: Loc, b: Loc):
        """选择主阻挡障碍（投影最接近中点的障碍）"""
        mid_x = (a.x + b.x) / 2
        mid_y = (a.y + b.y) / 2
        
        min_dist = float('inf')
        main_obstacle = None
        
        for obstacle in self.inflated_obstacles:
            if self._line_intersects_circle(a, b, obstacle['center'], obstacle['radius']):
                dist = math.sqrt((obstacle['center'].x - mid_x)**2 + 
                               (obstacle['center'].y - mid_y)**2)
                if dist < min_dist:
                    min_dist = dist
                    main_obstacle = obstacle
        
        return main_obstacle
    
    def _point_circle_tangents(self, point: Loc, center: Loc, radius: float):
        """计算点到圆的两个切线点"""
        dx = point.x - center.x
        dy = point.y - center.y
        dist = math.sqrt(dx * dx + dy * dy)
        
        if dist < radius + 1e-6:  # 点在圆内或圆上
            return []
        
        # 切线长度
        tangent_length = math.sqrt(dist * dist - radius * radius)
        angle_to_point = math.atan2(dy, dx)
        angle_offset = math.asin(radius / dist)
        
        tangents = []
        for sign in [1, -1]:
            angle = angle_to_point + sign * angle_offset
            tx = center.x + radius * math.cos(angle + sign * math.pi / 2)
            ty = center.y + radius * math.sin(angle + sign * math.pi / 2)
            tangents.append(Loc(tx, ty, 0))
        
        return tangents
    
    def _arc_length(self, center: Loc, radius: float, p1: Loc, p2: Loc) -> float:
        """计算短弧长度"""
        angle1 = math.atan2(p1.y - center.y, p1.x - center.x)
        angle2 = math.atan2(p2.y - center.y, p2.x - center.x)
        
        delta_angle = angle2 - angle1
        # 归一化到 [-π, π]
        while delta_angle > math.pi:
            delta_angle -= 2 * math.pi
        while delta_angle < -math.pi:
            delta_angle += 2 * math.pi
        
        return abs(delta_angle) * radius
    
    def _check_path_clear(self, a: Loc, ta: Loc, tb: Loc, b: Loc, 
                          main_center: Loc, main_radius: float) -> bool:
        """检查切线路径是否与其他障碍相交（不检查主障碍）"""
        for obstacle in self.inflated_obstacles:
            # 跳过主障碍
            if (abs(obstacle['center'].x - main_center.x) < 1e-3 and 
                abs(obstacle['center'].y - main_center.y) < 1e-3):
                continue
            
            # 检查三段路径
            if (self._line_intersects_circle(a, ta, obstacle['center'], obstacle['radius']) or
                self._line_intersects_circle(tb, b, obstacle['center'], obstacle['radius'])):
                return False
        
        return True
    
    def _euclidean_distance(self, a: Loc, b: Loc) -> float:
        """欧氏距离（2D）"""
        return math.sqrt((b.x - a.x)**2 + (b.y - a.y)**2)
    
    def _make_cache_key(self, a: Loc, b: Loc):
        """生成对称缓存键"""
        # 使用有序对确保对称性
        if (a.x, a.y) <= (b.x, b.y):
            return (round(a.x, 2), round(a.y, 2), round(b.x, 2), round(b.y, 2))
        else:
            return (round(b.x, 2), round(b.y, 2), round(a.x, 2), round(a.y, 2))
    
    def _add_to_cache(self, key, value):
        """添加到缓存（简单LRU）"""
        if len(self._cache) >= self._cache_size:
            # 移除最旧的项（简化版LRU）
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = value
    
    def _load_cache_from_file(self):
        """从JSON文件加载缓存"""
        if not os.path.exists(self.cache_file):
            if self.debug:
                print(f"[DistanceOracle] 缓存文件不存在: {self.cache_file}")
            return
        
        try:
            with open(self.cache_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 验证配置匹配
            config = data.get('config', {})
            if (config.get('obstacle_clearance') != self.obstacle_clearance or
                config.get('speed') != self.speed or
                config.get('cost_metric') != self.cost_metric):
                print(f"[DistanceOracle] 警告: 缓存文件配置不匹配，将重新计算")
                return
            
            # 加载缓存（键转换为元组）
            cache_dict = data.get('cache', {})
            for key_str, value in cache_dict.items():
                # 键格式: "x1,y1,x2,y2"
                coords = tuple(map(float, key_str.split(',')))
                self._cache[coords] = value
            
            if self.debug:
                print(f"[DistanceOracle] 成功加载 {len(self._cache)} 条缓存记录")
                
        except Exception as e:
            print(f"[DistanceOracle] 加载缓存文件失败: {e}")
    
    def save_cache_to_file(self):
        """保存缓存到JSON文件"""
        try:
            # 准备数据
            data = {
                'config': {
                    'obstacle_clearance': self.obstacle_clearance,
                    'speed': self.speed,
                    'cost_metric': self.cost_metric,
                    'map_size': {'width': self.env.width, 'length': self.env.len} if hasattr(self.env, 'width') else None
                },
                'cache': {}
            }
            
            # 转换缓存（元组键转为字符串）
            for key, value in self._cache.items():
                key_str = ','.join(map(str, key))  # (x1,y1,x2,y2) -> "x1,y1,x2,y2"
                data['cache'][key_str] = value
            
            # 确保目录存在
            os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
            
            # 写入文件
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            print(f"[DistanceOracle] 缓存已保存到 {self.cache_file}")
            print(f"  缓存条目数: {len(self._cache)}")
            
        except Exception as e:
            print(f"[DistanceOracle] 保存缓存文件失败: {e}")
    
    def precompute_node_distances(self, nodes, show_failed_samples=40):
        """预计算所有节点对之间的距离并缓存
        
        Args:
            nodes: IoT节点列表（需要有position属性）
            show_failed_samples: 显示前N个失败案例（0表示不显示）
            
        Returns:
            成功计算的节点对数量
        """
        print(f"[DistanceOracle] 开始预计算 {len(nodes)} 个节点的距离矩阵...")
        
        total_pairs = len(nodes) * (len(nodes) - 1) // 2
        computed = 0
        failed = 0
        failed_samples = []
        
        for i, node_i in enumerate(nodes):
            pos_i = node_i.position if hasattr(node_i, 'position') else node_i
            
            for j in range(i + 1, len(nodes)):
                node_j = nodes[j]
                pos_j = node_j.position if hasattr(node_j, 'position') else node_j
                
                try:
                    # 计算距离（会自动缓存）
                    _ = self.distance(pos_i, pos_j)
                    computed += 1
                    
                    # 进度显示
                    if computed % 100 == 0:
                        progress = computed / total_pairs * 100
                        print(f"  进度: {computed}/{total_pairs} ({progress:.1f}%)")
                        
                except Exception as e:
                    failed += 1
                    if show_failed_samples > 0 and len(failed_samples) < show_failed_samples:
                        failed_samples.append((i, j, pos_i, pos_j, str(e)))
                    if self.debug:
                        print(f"  节点{i}-{j}不可达: {e}")
        
        print(f"[DistanceOracle] 预计算完成:")
        print(f"  成功: {computed}/{total_pairs}")
        print(f"  失败: {failed}/{total_pairs}")
        
        # 显示失败案例样本
        if failed > 0 and failed_samples:
            print(f"\n失败案例示例（前{len(failed_samples)}个）:")
            for i, j, pos_i, pos_j, error in failed_samples:
                print(f"  节点{i}({pos_i.x:.1f}, {pos_i.y:.1f}) -> 节点{j}({pos_j.x:.1f}, {pos_j.y:.1f})")
                if self.debug:
                    print(f"    错误: {error}")
        
        return computed
    
    def print_cache_stats(self):
        """打印缓存统计"""
        total = self._cache_hits + self._cache_misses
        hit_rate = self._cache_hits / total if total > 0 else 0
        print(f"[DistanceOracle] 缓存统计:")
        print(f"  命中: {self._cache_hits}, 未命中: {self._cache_misses}")
        print(f"  命中率: {hit_rate:.2%}")
        print(f"  缓存大小: {len(self._cache)}/{self._cache_size}")
    
    # ==================== 稀疏可视图+A*实现 ====================
    
    def _visibility_graph_shortest_path(self, start: Loc, goal: Loc) -> float:
        """使用稀疏可视图+A*计算最短路径长度
        
        Args:
            start, goal: 起点和终点
            
        Returns:
            最短路径长度（米），失败返回None
        """
        # 1. 构建可视图节点（起点+终点+所有障碍切点）
        nodes = [start, goal]
        node_types = ['start', 'goal']  # 用于调试
        
        # 为每个障碍物生成切点
        for i, obstacle in enumerate(self.inflated_obstacles):
            tangent_points = self._get_obstacle_tangent_points(
                start, goal, obstacle['center'], obstacle['radius']
            )
            nodes.extend(tangent_points)
            node_types.extend([f'obs{i}_tangent'] * len(tangent_points))
        
        n = len(nodes)
        if self.debug:
            print(f"[可视图] 构建图: {n}个节点 (起终点2 + 切点{n-2})")
        
        # 2. 构建可视图边（检查节点间可视性）
        edges = {}  # {(i,j): distance}
        for i in range(n):
            edges[i] = {}
            for j in range(i+1, n):
                if self._is_line_clear(nodes[i], nodes[j]):
                    dist = self._euclidean_distance(nodes[i], nodes[j])
                    edges[i][j] = dist
                    if j not in edges:
                        edges[j] = {}
                    edges[j][i] = dist
        
        # 3. A*搜索最短路径
        path_length = self._astar_search(edges, n, nodes, start_idx=0, goal_idx=1)
        
        return path_length
    
    def _get_obstacle_tangent_points(self, start: Loc, goal: Loc, 
                                     center: Loc, radius: float):
        """获取障碍物的关键切点（用于可视图）
        
        对于圆形障碍，选择从起点和终点都能"看到"的切点候选
        """
        tangent_points = []
        
        # 计算从起点和终点到圆的切点
        tangents_from_start = self._point_circle_tangents(start, center, radius)
        tangents_from_goal = self._point_circle_tangents(goal, center, radius)
        
        # 合并所有切点（去重）
        all_tangents = tangents_from_start + tangents_from_goal
        
        # 简单去重（基于坐标）
        unique_tangents = []
        for t in all_tangents:
            is_duplicate = False
            for ut in unique_tangents:
                if abs(t.x - ut.x) < 0.1 and abs(t.y - ut.y) < 0.1:
                    is_duplicate = True
                    break
            if not is_duplicate:
                unique_tangents.append(t)
        
        return unique_tangents
    
    def _astar_search(self, edges: dict, n: int, nodes: list, 
                     start_idx: int, goal_idx: int) -> float:
        """A*搜索最短路径
        
        Args:
            edges: 邻接表 {node_i: {node_j: distance}}
            n: 节点总数
            nodes: 节点坐标列表
            start_idx, goal_idx: 起点和终点索引
            
        Returns:
            最短路径长度，失败返回None
        """
        import heapq
        
        # 启发式函数：欧氏距离
        def heuristic(idx):
            return self._euclidean_distance(nodes[idx], nodes[goal_idx])
        
        # 初始化
        open_set = [(0 + heuristic(start_idx), 0, start_idx)]  # (f, g, node)
        closed_set = set()
        g_score = {start_idx: 0}
        
        while open_set:
            f, g, current = heapq.heappop(open_set)
            
            if current in closed_set:
                continue
            
            # 到达目标
            if current == goal_idx:
                return g
            
            closed_set.add(current)
            
            # 扩展邻居
            if current in edges:
                for neighbor, edge_cost in edges[current].items():
                    if neighbor in closed_set:
                        continue
                    
                    tentative_g = g + edge_cost
                    
                    if neighbor not in g_score or tentative_g < g_score[neighbor]:
                        g_score[neighbor] = tentative_g
                        f_score = tentative_g + heuristic(neighbor)
                        heapq.heappush(open_set, (f_score, tentative_g, neighbor))
        
        # 未找到路径
        return None

