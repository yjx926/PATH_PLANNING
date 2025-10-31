"""
障碍物感知的覆盖优化聚类算法
"""
import math
import random
import itertools
from BaseClass.CalMod import Loc
from utils.spatial_utils import SpatialUtils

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
        
        return final_clusters
    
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
            return {
                'circles': circles,
                'intersection': intersection,
                'centroid': centroid,
                'type': 'intersection'
            }
        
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
        print(f"    重心不可行，使用多中心采样...")
        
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
        """检查线段是否与圆相交
        
        Args:
            start: Loc对象 - 线段起点
            end: Loc对象 - 线段终点
            center: Loc对象 - 圆心
            radius: float - 圆半径
        """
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
                # 为每个未覆盖节点创建单独的悬停点（使用节点位置上方作为悬停点）
                for node in uncovered_nodes:
                    # 直接使用节点上方作为悬停点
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
        
        return merged_region is not None
    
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
        # 通信范围是指地面投影半径，不是3D距离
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
        
        # 注意：原始代码没有速率限制，直接返回计算结果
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
