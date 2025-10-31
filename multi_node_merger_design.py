#!/usr/bin/env python3
"""
多节点合并策略设计
支持3个或更多节点的覆盖区域重叠合并
"""

class MultiNodeMerger:
    """多节点合并器 - 支持任意数量节点的重叠合并"""
    
    def __init__(self, collection_radius=100, max_cluster_size=5):
        self.collection_radius = collection_radius
        self.max_cluster_size = max_cluster_size
    
    def find_all_merge_candidates(self, hover_points, uncovered_sensors):
        """寻找所有可能的合并候选，包括多节点合并"""
        
        # 1. 构建重叠图
        overlap_graph = self.build_overlap_graph(hover_points)
        
        # 2. 寻找连通分量（重叠群组）
        overlap_groups = self.find_overlap_groups(overlap_graph, hover_points)
        
        # 3. 评估每个群组的合并候选
        merge_candidates = []
        for group in overlap_groups:
            if len(group) >= 2:  # 只考虑有重叠的群组
                candidate = self.evaluate_group_merge(group, uncovered_sensors)
                if candidate:
                    merge_candidates.append(candidate)
        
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
    
    def evaluate_group_merge(self, group_info, uncovered_sensors):
        """评估群组合并的可行性"""
        hover_points = group_info['hover_points']
        indices = group_info['indices']
        group_size = group_info['size']
        
        print(f"🔍 评估 {group_size} 个悬停点的合并: 索引 {indices}")
        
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
            self.try_overlap_intersection_merge,
            self.try_optimal_position_search
        ]
        
        for strategy in merge_strategies:
            try:
                result = strategy(hover_points, unique_sensors, indices)
                if result:
                    result['group_size'] = group_size
                    result['strategy'] = strategy.__name__
                    print(f"✅ {strategy.__name__} 成功，位置: {result['position']}")
                    return result
            except Exception as e:
                print(f"⚠️ {strategy.__name__} 失败: {e}")
                continue
        
        print(f"❌ 所有合并策略都失败，群组大小: {group_size}")
        return None
    
    def try_geometric_centroid_merge(self, hover_points, sensors, indices):
        """尝试几何质心合并"""
        positions = [hp.position for hp in hover_points]
        centroid = self.calculate_geometric_centroid(positions)
        
        # 检查质心是否能覆盖所有传感器
        if self.can_position_cover_sensors(centroid, sensors):
            return {
                'position': centroid,
                'sensors': sensors,
                'indices': indices,
                'method': 'geometric_centroid',
                'feasible': True
            }
        return None
    
    def try_weighted_centroid_merge(self, hover_points, sensors, indices):
        """尝试按数据量加权的质心合并"""
        total_weight = 0
        weighted_x = 0
        weighted_y = 0
        
        for hover in hover_points:
            # 计算该悬停点的总数据量作为权重
            weight = sum(s.data_size for s in hover.covered_sensors)
            weighted_x += hover.position[0] * weight
            weighted_y += hover.position[1] * weight
            total_weight += weight
        
        if total_weight > 0:
            weighted_centroid = (weighted_x / total_weight, weighted_y / total_weight)
            
            if self.can_position_cover_sensors(weighted_centroid, sensors):
                return {
                    'position': weighted_centroid,
                    'sensors': sensors,
                    'indices': indices,
                    'method': 'weighted_centroid',
                    'feasible': True
                }
        return None
    
    def try_overlap_intersection_merge(self, hover_points, sensors, indices):
        """尝试在重叠区域交集中寻找最优位置"""
        # 计算所有覆盖圆的交集区域
        intersection_region = self.calculate_multi_circle_intersection(hover_points)
        
        if not intersection_region:
            return None
        
        # 在交集区域中搜索最优位置
        best_position = self.find_best_position_in_region(intersection_region, sensors)
        
        if best_position and self.can_position_cover_sensors(best_position, sensors):
            return {
                'position': best_position,
                'sensors': sensors,
                'indices': indices,
                'method': 'overlap_intersection',
                'feasible': True
            }
        return None
    
    def try_optimal_position_search(self, hover_points, sensors, indices):
        """尝试数值优化搜索最优位置"""
        # 使用传感器质心作为初始位置
        sensor_positions = [s.position for s in sensors]
        initial_pos = self.calculate_geometric_centroid(sensor_positions)
        
        # 定义目标函数：最小化最大距离
        def objective(pos):
            max_dist = 0
            for sensor in sensors:
                dist = ((pos[0] - sensor.position[0])**2 + (pos[1] - sensor.position[1])**2)**0.5
                max_dist = max(max_dist, dist)
            return max_dist
        
        # 简单的梯度下降搜索
        current_pos = list(initial_pos)
        step_size = 10.0
        best_pos = current_pos.copy()
        best_obj = objective(current_pos)
        
        for iteration in range(50):
            # 尝试四个方向
            directions = [(step_size, 0), (-step_size, 0), (0, step_size), (0, -step_size)]
            
            improved = False
            for dx, dy in directions:
                test_pos = [current_pos[0] + dx, current_pos[1] + dy]
                test_obj = objective(test_pos)
                
                if test_obj < best_obj and self.can_position_cover_sensors(test_pos, sensors):
                    best_pos = test_pos.copy()
                    best_obj = test_obj
                    improved = True
            
            if improved:
                current_pos = best_pos.copy()
                step_size *= 0.95  # 逐渐减小步长
            else:
                step_size *= 0.8
                if step_size < 1.0:
                    break
        
        if self.can_position_cover_sensors(best_pos, sensors):
            return {
                'position': tuple(best_pos),
                'sensors': sensors,
                'indices': indices,
                'method': 'optimal_search',
                'feasible': True
            }
        return None
    
    def calculate_multi_circle_intersection(self, hover_points):
        """计算多个圆的交集区域（简化版）"""
        if len(hover_points) < 2:
            return None
        
        # 对于多个圆的交集，这里使用简化方法
        # 实际应用中可能需要更复杂的计算几何算法
        
        # 找到所有圆心的包围盒
        min_x = min(hp.position[0] - self.collection_radius for hp in hover_points)
        max_x = max(hp.position[0] + self.collection_radius for hp in hover_points)
        min_y = min(hp.position[1] - self.collection_radius for hp in hover_points)
        max_y = max(hp.position[1] + self.collection_radius for hp in hover_points)
        
        # 生成候选点网格
        candidates = []
        step = 20  # 网格步长
        for x in range(int(min_x), int(max_x), step):
            for y in range(int(min_y), int(max_y), step):
                # 检查该点是否在所有圆内
                if all(self.point_in_circle((x, y), hp.position, self.collection_radius) 
                       for hp in hover_points):
                    candidates.append((x, y))
        
        return candidates if candidates else None
    
    def find_best_position_in_region(self, region_candidates, sensors):
        """在候选区域中找到最佳位置"""
        if not region_candidates:
            return None
        
        best_pos = None
        best_score = float('inf')
        
        for candidate in region_candidates:
            # 计算到所有传感器的最大距离
            max_dist = 0
            for sensor in sensors:
                dist = ((candidate[0] - sensor.position[0])**2 + 
                       (candidate[1] - sensor.position[1])**2)**0.5
                max_dist = max(max_dist, dist)
            
            if max_dist < best_score:
                best_score = max_dist
                best_pos = candidate
        
        return best_pos
    
    # 辅助方法
    def check_hover_points_overlap(self, hover_a, hover_b):
        """检查两个悬停点是否重叠"""
        distance = ((hover_a.position[0] - hover_b.position[0])**2 + 
                   (hover_a.position[1] - hover_b.position[1])**2)**0.5
        return distance < (2 * self.collection_radius)
    
    def calculate_geometric_centroid(self, positions):
        """计算几何质心"""
        if not positions:
            return (0, 0)
        
        avg_x = sum(pos[0] for pos in positions) / len(positions)
        avg_y = sum(pos[1] for pos in positions) / len(positions)
        return (avg_x, avg_y)
    
    def can_position_cover_sensors(self, position, sensors):
        """检查位置是否能覆盖所有传感器"""
        for sensor in sensors:
            dist = ((position[0] - sensor.position[0])**2 + 
                   (position[1] - sensor.position[1])**2)**0.5
            if dist > self.collection_radius:
                return False
        return True
    
    def point_in_circle(self, point, center, radius):
        """检查点是否在圆内"""
        dist = ((point[0] - center[0])**2 + (point[1] - center[1])**2)**0.5
        return dist <= radius
    
    def deduplicate_and_limit_sensors(self, sensors):
        """去重并限制传感器数量"""
        # 去重
        unique_sensors = []
        seen_ids = set()
        for sensor in sensors:
            if sensor.id not in seen_ids:
                unique_sensors.append(sensor)
                seen_ids.add(sensor.id)
        
        # 限制数量
        if len(unique_sensors) > self.max_cluster_size:
            unique_sensors = sorted(unique_sensors, key=lambda s: s.data_size, reverse=True)[:self.max_cluster_size]
        
        return unique_sensors

# 测试示例
def test_multi_node_merger():
    """测试多节点合并功能"""
    print("=== 多节点合并测试 ===")
    
    # 模拟悬停点数据
    class MockSensor:
        def __init__(self, id, position, data_size):
            self.id = id
            self.position = position
            self.data_size = data_size
    
    class MockHoverPoint:
        def __init__(self, position, sensors):
            self.position = position
            self.covered_sensors = sensors
    
    # 创建测试场景：4个悬停点形成重叠链
    sensors = [
        MockSensor(1, (100, 100), 15),
        MockSensor(2, (120, 110), 20),
        MockSensor(3, (200, 150), 25),
        MockSensor(4, (220, 160), 18),
        MockSensor(5, (300, 200), 22),
        MockSensor(6, (320, 210), 16),
        MockSensor(7, (400, 250), 30),
        MockSensor(8, (420, 260), 14),
    ]
    
    hover_points = [
        MockHoverPoint((110, 105), [sensors[0], sensors[1]]),  # HP1
        MockHoverPoint((210, 155), [sensors[2], sensors[3]]),  # HP2: 与HP1和HP3重叠
        MockHoverPoint((310, 205), [sensors[4], sensors[5]]),  # HP3: 与HP2和HP4重叠  
        MockHoverPoint((410, 255), [sensors[6], sensors[7]]),  # HP4: 与HP3重叠
    ]
    
    # 测试多节点合并
    merger = MultiNodeMerger(collection_radius=100)
    merge_candidates = merger.find_all_merge_candidates(hover_points, [])
    
    print(f"\n📊 发现 {len(merge_candidates)} 个合并候选:")
    for i, candidate in enumerate(merge_candidates):
        print(f"候选 {i+1}:")
        print(f"  群组大小: {candidate.get('group_size', 'unknown')}")
        print(f"  策略: {candidate.get('strategy', 'unknown')}")
        print(f"  位置: {candidate.get('position', 'unknown')}")
        print(f"  覆盖传感器: {len(candidate.get('sensors', []))}")

if __name__ == "__main__":
    test_multi_node_merger()
