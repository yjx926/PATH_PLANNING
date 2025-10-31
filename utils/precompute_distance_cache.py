#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
悬停点距离缓存预计算脚本

流程：
1. 加载所有IoT节点和障碍物
2. 对IoT节点进行障碍物感知聚类（小聚类），生成悬停点
3. 计算悬停点之间的绕障距离矩阵
4. 保存距离矩阵到JSON文件

后续UAV分配将基于这个悬停点距离矩阵进行
调用geodesic_distance.py中的DistanceOracle类进行距离计算
"""

import sys
import os
import xml.etree.ElementTree as ET
import random
import numpy as np

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from BaseClass.CalMod import Loc
from utils.geodesic_distance import DistanceOracle
from utils.hover_point_planner import ObstacleAwareCoverageClustering


class MockEnv:
    """模拟环境类，用于加载障碍物和节点信息"""
    
    def __init__(self, config_path='config/PathPlan_City.xml'):
        self.config_path = config_path
        self.buildings = []
        self.iot_nodes = []
        self.len = 1000
        self.width = 1000
        
        self._load_config()
        self._load_buildings()
        self._load_iot_nodes()
    
    def _load_config(self):
        """加载环境配置"""
        try:
            tree = ET.parse(self.config_path)
            root = tree.getroot()
            env_elem = root.find('env')
            
            if env_elem is not None:
                self.len = int(env_elem.find('len').text)
                self.width = int(env_elem.find('width').text)
                
            print(f"[MockEnv] 配置加载成功:")
            print(f"  地图尺寸: {self.len}x{self.width}")
            
        except Exception as e:
            print(f"[MockEnv] 配置加载失败: {e}")
    
    def _load_buildings(self):
        """加载障碍物"""
        buildings_path = 'config/buildings.xml'
        
        try:
            if not os.path.exists(buildings_path):
                print(f"[MockEnv] 障碍物文件不存在: {buildings_path}")
                return
            
            tree = ET.parse(buildings_path)
            root = tree.getroot()
            
            for building_elem in root.findall('Threaten'):
                try:
                    pos_elem = building_elem.find('position')
                    x = float(pos_elem.find('x').text)
                    y = float(pos_elem.find('y').text)
                    z = float(pos_elem.find('z').text)
                    
                    radius = float(building_elem.find('_R').text)
                    
                    # 创建简单的障碍物对象
                    building = type('Building', (), {
                        'position': Loc(x, y, z),
                        '_R': radius,
                        'radius': radius
                    })()
                    
                    self.buildings.append(building)
                    
                except Exception as e:
                    continue
            
            print(f"[MockEnv] 加载了 {len(self.buildings)} 个障碍物")
            
        except Exception as e:
            print(f"[MockEnv] 障碍物加载失败: {e}")
    
    def _load_iot_nodes(self):
        """加载IoT节点"""
        nodes_path = 'config/iot_nodes.xml'
        
        try:
            if not os.path.exists(nodes_path):
                raise FileNotFoundError(f"IoT节点文件不存在: {nodes_path}")
            
            tree = ET.parse(nodes_path)
            root = tree.getroot()
            
            for node_elem in root.findall('IoT_Node'):
                try:
                    node_id = int(node_elem.find('id').text)
                    pos_elem = node_elem.find('position')
                    x = float(pos_elem.find('x').text)
                    y = float(pos_elem.find('y').text)
                    z = float(pos_elem.find('z').text)
                    
                    # 为每个节点生成数据量 (10-50 Mbits)
                    data_size = random.uniform(10.0, 50.0)
                    
                    # 创建节点对象
                    node = type('IoTNode', (), {
                        'id': node_id,
                        'position': Loc(x, y, z),
                        'data_size': data_size
                    })()
                    
                    self.iot_nodes.append(node)
                    
                except Exception as e:
                    continue
            
            print(f"[MockEnv] 加载了 {len(self.iot_nodes)} 个IoT节点")
            
        except Exception as e:
            raise RuntimeError(f"IoT节点加载失败: {e}") from e


def perform_global_clustering(env, communication_radius=50.0, max_cluster_size=5, 
                              safety_distance=8.0, hover_height=100.0):
    """对所有IoT节点进行障碍物感知聚类，生成悬停点
    
    Args:
        env: MockEnv实例
        communication_radius: 通信半径（米）
        max_cluster_size: 最大聚类大小
        safety_distance: 安全距离（米）
        hover_height: 悬停高度（米）
        
    Returns:
        tuple: (hover_points, hover_point_info, node_data_map)
            - hover_points: 悬停点列表，每个元素是Loc对象
            - hover_point_info: 悬停点详细信息
            - node_data_map: {node_id: data_size} 节点数据量映射
    """
    print("\n" + "=" * 60)
    print("步骤1：对IoT节点进行障碍物感知聚类")
    print("=" * 60)
    
    # 1. 准备障碍物数据（转换为字典格式）
    obstacles = []
    for building in env.buildings:
        obstacles.append({
            'center': building.position,
            'radius': building.radius,
            'id': f'building_{len(obstacles)}'
        })
    
    print(f"障碍物数量: {len(obstacles)}")
    print(f"IoT节点数量: {len(env.iot_nodes)}")
    
    # 2. 创建聚类器
    clusterer = ObstacleAwareCoverageClustering(
        obstacles=obstacles,
        communication_radius=communication_radius,
        max_cluster_size=max_cluster_size,
        safety_distance=safety_distance,
        hover_height=hover_height,
        enable_rebalancing=False
    )
    
    # 3. 准备节点数据（转换为有position和id属性的对象）
    # 同时收集节点数据量信息
    nodes = []
    node_data_map = {}
    for i, iot_node in enumerate(env.iot_nodes):
        node_obj = type('Node', (), {
            'position': iot_node.position,
            'id': i
        })()
        nodes.append(node_obj)
        
        # 保存节点数据量
        node_data_map[i] = iot_node.data_size
    
    # 4. 执行聚类
    print("\n开始聚类...")
    clusters = clusterer.cluster(nodes)
    
    # 5. 提取悬停点和节点映射
    hover_points = []
    hover_point_info = []  # 保存悬停点的详细信息
    
    for i, cluster in enumerate(clusters):
        hover_point = cluster['hover_point']
        # 设置悬停高度
        hover_point_with_height = Loc(hover_point.x, hover_point.y, hover_height)
        hover_points.append(hover_point_with_height)
        
        # 提取覆盖的节点ID和数据量
        covered_node_ids = [node.id for node in cluster['nodes']]
        total_data_size = sum(node_data_map[node_id] for node_id in covered_node_ids)
        
        hover_point_info.append({
            'id': i,
            'position': {'x': hover_point.x, 'y': hover_point.y, 'z': hover_height},
            'covered_nodes': covered_node_ids,
            'total_data_size': total_data_size  # 该悬停点需要收集的总数据量
        })
        
        print(f"  悬停点{i}: ({hover_point.x:.1f}, {hover_point.y:.1f}, {hover_height:.1f}), "
              f"覆盖节点数: {len(covered_node_ids)}, 节点ID: {covered_node_ids}, "
              f"总数据量: {total_data_size:.1f} Mbits")
    
    print(f"\n聚类完成！生成 {len(hover_points)} 个悬停点")
    return hover_points, hover_point_info, node_data_map


def main():
    """主函数：全局聚类 + 预计算悬停点距离矩阵"""
    
    print("=" * 60)
    print("悬停点距离缓存预计算脚本")
    print("=" * 60)
    
    # 0. 设置随机种子以保证可复现性
    random_seed = 42
    random.seed(random_seed)
    np.random.seed(random_seed)
    print(f"\n随机种子已设置: {random_seed} (保证每次运行结果一致)")
    
    # 1. 配置参数
    obstacle_clearance = 6.0  # 安全距离（米）减小以提高可达性
    speed = 25.0  # UAV速度（m/s）
    cost_metric = 'length'  # 代价度量：'time' 或 'length'
    cache_file = 'config/hover_point_distance_cache.json'  # 输出文件路径
    
    # 聚类参数
    communication_radius = 50.0  # 通信半径（米）增加以提高连通性
    max_cluster_size = 5  # 最大聚类大小
    hover_height = 100.0  # 悬停高度（米）
    
    print(f"\n配置参数:")
    print(f"  安全距离: {obstacle_clearance}m")
    print(f"  UAV速度: {speed}m/s")
    print(f"  代价度量: {cost_metric}")
    print(f"  通信半径: {communication_radius}m")
    print(f"  最大聚类大小: {max_cluster_size}")
    print(f"  悬停高度: {hover_height}m")
    print(f"  缓存文件: {cache_file}")
    
    # 2. 加载环境
    print(f"\n正在加载环境...")
    try:
        env = MockEnv()
    except Exception as e:
        print(f"环境加载失败: {e}")
        return
    
    if len(env.iot_nodes) == 0:
        print("错误: 没有加载到任何IoT节点")
        return
    
    # 3. 执行全局聚类，生成悬停点
    hover_points, hover_point_info, node_data_map = perform_global_clustering(
        env,
        communication_radius=communication_radius,
        max_cluster_size=max_cluster_size,
        safety_distance=obstacle_clearance,
        hover_height=hover_height
    )
    
    if len(hover_points) == 0:
        print("错误: 聚类失败，未生成任何悬停点")
        return
    
    # 4. 创建DistanceOracle
    print("\n" + "=" * 60)
    print("步骤2：计算绕障距离矩阵")
    print("=" * 60)
    
    oracle = DistanceOracle(
        env=env,
        cost_metric=cost_metric,
        obstacle_clearance=obstacle_clearance,
        speed=speed,
        cache_size=100000,  # 大缓存
        debug=False,
        cache_file=cache_file
    )
    # 设置所有悬停点，为单跳拼接法准备
    oracle.set_all_hover_points(hover_points)
    
    # 5. 预计算悬停点对之间的距离
    print(f"\n5.1 计算悬停点之间的距离...")
    # 将悬停点转换为有position属性的对象
    hover_point_objects = []
    for hp in hover_points:
        hp_obj = type('HoverPoint', (), {'position': hp})()
        hover_point_objects.append(hp_obj)
    
    computed = oracle.precompute_node_distances(hover_point_objects)
    
    # 6. 计算UAV起点到所有悬停点的距离
    print(f"\n5.2 计算UAV起点到悬停点的距离...")
    uav_start_position = Loc(500, 500, 100)  # 区域中心
    print(f"  UAV起点: ({uav_start_position.x}, {uav_start_position.y}, {uav_start_position.z})")
    
    start_to_hover_distances = {}
    success_count = 0
    fail_count = 0
    
    for i, hp in enumerate(hover_points):
        try:
            distance = oracle.distance(uav_start_position, hp)
            if distance is not None and distance < float('inf'):
                start_to_hover_distances[i] = distance
                success_count += 1
            else:
                print(f"  警告: 起点到悬停点{i}不可达")
                fail_count += 1
        except Exception as e:
            print(f"  警告: 起点到悬停点{i}计算失败: {e}")
            fail_count += 1
    
    print(f"  成功: {success_count}/{len(hover_points)}, 失败: {fail_count}")
    
    if fail_count > 0:
        print(f"  警告: 有{fail_count}个悬停点从起点不可达，这可能影响分配结果")
    
    # 7. 保存缓存到JSON文件（扩展格式）
    print(f"\n保存缓存...")
    save_extended_cache(oracle, hover_point_info, node_data_map, start_to_hover_distances, 
                       uav_start_position, cache_file)
    
    # 7. 打印统计信息
    print(f"\n" + "=" * 60)
    print("预计算完成!")
    print(f"悬停点数量: {len(hover_points)}")
    print(f"节点对数量: {len(hover_points) * (len(hover_points) - 1) // 2}")
    oracle.print_cache_stats()
    print("=" * 60)
    
    print(f"\n后续使用方法:")
    print(f"1. 悬停点距离矩阵已保存到: {cache_file}")
    print(f"2. UAV分配时会自动加载此文件")
    print(f"3. 如需重新计算，删除该文件即可")
    print(f"4. 如果修改了IoT节点、障碍物或参数，需要重新运行此脚本")


def save_extended_cache(oracle, hover_point_info, node_data_map, start_to_hover_distances, 
                       uav_start_position, cache_file):
    """保存扩展格式的缓存文件（使用ID索引的距离缓存）
    
    新格式：使用 -1 代表起点，悬停点使用整数ID
    距离缓存键格式："-1,0" (起点到悬停点0), "0,1" (悬停点0到悬停点1)
    """
    import json
    try:
        # 准备数据
        data = {
            'config': {
                'obstacle_clearance': oracle.obstacle_clearance,
                'speed': oracle.speed,
                'cost_metric': oracle.cost_metric,
                'map_size': {'width': oracle.env.width, 'length': oracle.env.len} if hasattr(oracle.env, 'width') else None,
                'uav_start_position': {'x': uav_start_position.x, 'y': uav_start_position.y, 'z': uav_start_position.z}
            },
            'hover_points': hover_point_info,  # 悬停点信息（包含total_data_size）
            'node_data_map': node_data_map,  # 节点ID -> 数据量映射
            'distance_cache': {}  # 基于ID的距离缓存
        }
        
        # 1. 构建位置到悬停点ID的映射
        position_to_hp_id = {}
        for hp in hover_point_info:
            hp_id = hp['id']
            pos = hp['position']
            # 使用四舍五入到2位小数作为键
            key = (round(pos['x'], 2), round(pos['y'], 2))
            position_to_hp_id[key] = hp_id
        
        # 2. 转换悬停点之间的距离缓存
        converted_count = 0
        failed_count = 0
        
        for key, value in oracle._cache.items():
            # key = (x1, y1, x2, y2)
            pos1_key = (round(key[0], 2), round(key[1], 2))
            pos2_key = (round(key[2], 2), round(key[3], 2))
            
            hp_id1 = position_to_hp_id.get(pos1_key)
            hp_id2 = position_to_hp_id.get(pos2_key)
            
            if hp_id1 is not None and hp_id2 is not None:
                # 使用更小的ID在前，保证一致性
                if hp_id1 < hp_id2:
                    cache_key = f"{hp_id1},{hp_id2}"
                else:
                    cache_key = f"{hp_id2},{hp_id1}"
                data['distance_cache'][cache_key] = value
                converted_count += 1
            else:
                failed_count += 1
        
        # 3. 添加起点到悬停点的距离（使用 -1 作为起点ID）
        for hp_id, distance in start_to_hover_distances.items():
            cache_key = f"-1,{hp_id}"
            data['distance_cache'][cache_key] = distance
        
        # 确保目录存在
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        
        # 写入文件
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"[扩展缓存] 已保存到 {cache_file}")
        print(f"  悬停点数量: {len(hover_point_info)}")
        print(f"  节点数量: {len(node_data_map)}")
        print(f"  距离缓存格式: 基于ID索引")
        print(f"    - 起点到悬停点: {len(start_to_hover_distances)} 条 (起点ID=-1)")
        print(f"    - 悬停点之间: {converted_count} 条 (成功), {failed_count} 条 (跳过)")
        print(f"    - 总缓存条目: {len(data['distance_cache'])}")
        
    except Exception as e:
        import traceback
        print(f"[扩展缓存] 保存失败: {e}")
        traceback.print_exc()


if __name__ == '__main__':
    main()

