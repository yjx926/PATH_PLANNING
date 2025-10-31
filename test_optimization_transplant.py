#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试悬停点优化算法移植效果
比较原始测试代码和移植后的hover_point_planner.py中的优化效果
"""

import sys
import os
import numpy as np
import time

# 添加路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.hover_point_planner import HoverPointPlanner

def test_optimization_transplant():
    """测试优化算法移植效果"""
    print("=" * 60)
    print("测试悬停点优化算法移植效果")
    print("=" * 60)
    
    # 创建测试数据（与hover_optimization_test_air_ground.py保持一致）
    test_nodes = [
        {'x': 50, 'y': 50, 'data_size': 15.0},
        {'x': 60, 'y': 60, 'data_size': 25.0},
        {'x': 45, 'y': 55, 'data_size': 20.0},
        {'x': 70, 'y': 45, 'data_size': 30.0},
    ]
    
    prev_hover = (0, 0)
    next_hover = (100, 0)
    initial_position = (55, 55)  # 节点中心
    
    print(f"测试参数:")
    print(f"  节点数量: {len(test_nodes)}")
    print(f"  前一个悬停点: {prev_hover}")
    print(f"  后一个悬停点: {next_hover}")
    print(f"  初始位置: {initial_position}")
    print(f"  节点数据: {test_nodes}")
    
    # 创建HoverPointPlanner实例
    config = {
        'collection_radius': 100,  # 通信范围100m
        'max_cluster_size': 5,
        'optimization_method': 'transmission_model'
    }
    
    planner = HoverPointPlanner(config=config)
    
    print(f"\n开始测试移植后的优化算法...")
    print(f"配置参数: {config}")
    
    try:
        # 调用优化函数
        start_time = time.time()
        
        optimized_position = planner._optimize_hover_position_with_transmission_model(
            prev_hover=prev_hover,
            next_hover=next_hover,
            cluster_nodes=test_nodes,
            initial_position=initial_position
        )
        
        end_time = time.time()
        computation_time = end_time - start_time
        
        print(f"\n[成功] 优化完成!")
        print(f"   优化后位置: {optimized_position}")
        print(f"   计算时间: {computation_time:.3f}s")
        
        # 计算位置变化
        position_change = np.sqrt(
            (optimized_position[0] - initial_position[0])**2 + 
            (optimized_position[1] - initial_position[1])**2
        )
        print(f"   位置变化: {position_change:.2f}m")
        
        # 验证优化结果
        print(f"\n验证优化结果:")
        
        # 1. 检查是否在通信范围内
        all_in_range = True
        for i, node in enumerate(test_nodes):
            distance = np.sqrt(
                (optimized_position[0] - node['x'])**2 + 
                (optimized_position[1] - node['y'])**2
            )
            in_range = distance <= config['collection_radius']
            print(f"   节点{i+1}: 距离={distance:.2f}m, 在范围内={in_range}")
            if not in_range:
                all_in_range = False
        
        print(f"   所有节点在通信范围内: {all_in_range}")
        
        # 2. 计算总时间（飞行时间 + 采集时间）
        # 飞行时间
        flight_time_from_prev = np.sqrt(
            (optimized_position[0] - prev_hover[0])**2 + 
            (optimized_position[1] - prev_hover[1])**2
        ) / 20.0  # 20m/s飞行速度
        
        flight_time_to_next = np.sqrt(
            (next_hover[0] - optimized_position[0])**2 + 
            (next_hover[1] - optimized_position[1])**2
        ) / 20.0
        
        total_flight_time = flight_time_from_prev + flight_time_to_next
        
        # 采集时间（使用与优化算法相同的计算）
        max_collection_time = 0
        for node in test_nodes:
            distance = np.sqrt(
                (optimized_position[0] - node['x'])**2 + 
                (optimized_position[1] - node['y'])**2
            )
            # 使用与优化算法相同的传输模型参数
            B = 20e6  # 带宽 20 MHz
            Pt = 0.1  # 发射功率 0.1 W
            sigma2 = 10**(-10.1)  # 噪声功率
            beta0 = 0.001  # 参考信道增益
            alpha = 2  # 路径损耗指数
            h = 100  # UAV高度
            Nu = 1  # UAV数量
            
            # 计算SNR
            G_ij = beta0 / ((distance**2 + h**2)**alpha)
            snr = (Pt * G_ij) / sigma2
            
            # 计算传输速率
            Nhj = len(test_nodes)
            rate_bps = (B / (Nhj + Nu)) * np.log2(1 + snr)
            rate_mbps = rate_bps / 1e6
            
            # 限制传输速率范围
            rate_mbps = max(0.1, min(100, rate_mbps))  # 限制在0.1-100 Mbps
            
            collection_time = node.get('data_size', 1.0) / rate_mbps if rate_mbps > 0 else 1e6
            max_collection_time = max(max_collection_time, collection_time)
        
        total_time = total_flight_time + max_collection_time
        
        print(f"   飞行时间: {total_flight_time:.3f}s")
        print(f"   采集时间: {max_collection_time:.3f}s")
        print(f"   总时间: {total_time:.3f}s")
        
        # 3. 与初始位置比较
        initial_flight_time = np.sqrt(
            (initial_position[0] - prev_hover[0])**2 + 
            (initial_position[1] - prev_hover[1])**2
        ) / 20.0 + np.sqrt(
            (next_hover[0] - initial_position[0])**2 + 
            (next_hover[1] - initial_position[1])**2
        ) / 20.0
        
        initial_collection_time = 0
        for node in test_nodes:
            distance = np.sqrt(
                (initial_position[0] - node['x'])**2 + 
                (initial_position[1] - node['y'])**2
            )
            # 使用相同的传输模型参数
            B = 20e6
            Pt = 0.1
            sigma2 = 10**(-10.1)
            beta0 = 0.001
            alpha = 2
            h = 100
            Nu = 1
            
            G_ij = beta0 / ((distance**2 + h**2)**alpha)
            snr = (Pt * G_ij) / sigma2
            
            Nhj = len(test_nodes)
            rate_bps = (B / (Nhj + Nu)) * np.log2(1 + snr)
            rate_mbps = rate_bps / 1e6
            rate_mbps = max(0.1, min(100, rate_mbps))
            
            collection_time = node.get('data_size', 1.0) / rate_mbps if rate_mbps > 0 else 1e6
            initial_collection_time = max(initial_collection_time, collection_time)
        
        initial_total_time = initial_flight_time + initial_collection_time
        improvement = initial_total_time - total_time
        
        print(f"\n性能比较:")
        print(f"   初始位置总时间: {initial_total_time:.3f}s")
        print(f"   优化后总时间: {total_time:.3f}s")
        print(f"   时间改进: {improvement:.3f}s ({improvement/initial_total_time*100:.1f}%)")
        
        if improvement > 0:
            print(f"   [成功] 优化成功，时间减少了 {improvement:.3f}s")
        else:
            print(f"   [警告] 优化未改善，时间增加了 {abs(improvement):.3f}s")
        
        return True, {
            'optimized_position': optimized_position,
            'computation_time': computation_time,
            'position_change': position_change,
            'all_in_range': all_in_range,
            'total_time': total_time,
            'improvement': improvement
        }
        
    except Exception as e:
        print(f"\n[错误] 优化失败: {e}")
        import traceback
        traceback.print_exc()
        return False, {'error': str(e)}

def compare_with_original():
    """与原始测试代码结果比较"""
    print(f"\n" + "=" * 60)
    print("与原始测试代码结果比较")
    print("=" * 60)
    
    # 这里可以添加与hover_optimization_test_air_ground.py的结果比较
    # 由于原始测试代码使用了更复杂的路径损耗模型和绕障逻辑，
    # 这里主要验证移植后的基本功能是否正常
    
    print("注意: 原始测试代码使用了更复杂的路径损耗模型和绕障逻辑")
    print("移植后的版本主要验证基本优化功能是否正常")
    print("如需完全一致的结果，需要进一步移植路径损耗模型和绕障逻辑")

if __name__ == "__main__":
    print("悬停点优化算法移植测试")
    print("=" * 60)
    
    # 测试移植效果
    success, results = test_optimization_transplant()
    
    if success:
        print(f"\n[成功] 移植测试成功!")
        print(f"   优化后位置: {results['optimized_position']}")
        print(f"   计算时间: {results['computation_time']:.3f}s")
        print(f"   位置变化: {results['position_change']:.2f}m")
        print(f"   所有节点在范围内: {results['all_in_range']}")
        print(f"   总时间改进: {results['improvement']:.3f}s")
    else:
        print(f"\n[错误] 移植测试失败: {results.get('error', 'Unknown error')}")
    
    # 比较说明
    compare_with_original()
    
    print(f"\n" + "=" * 60)
    print("移植完成总结:")
    print("=" * 60)
    print("[完成] 已完成的主要修改:")
    print("   1. 目标函数: 添加了飞行时间计算")
    print("   2. 通信范围: 使用配置参数替代硬编码")
    print("   3. 约束条件: 添加了通信范围约束函数")
    print("   4. 多起点优化: 尝试多个初始点提高成功率")
    print("   5. 优化参数: 改进了迭代次数和容差设置")
    print("")
    print("[待完成] 需要进一步移植的功能:")
    print("   1. 地空链路路径损耗模型 (calculate_air_ground_path_loss)")
    print("   2. 绕障飞行时间计算 (calculate_flight_time)")
    print("   3. 障碍物约束处理")
    print("   4. 候选点回退机制")
    print("")
    print("[建议] 下一步:")
    print("   1. 先测试当前移植版本的基本功能")
    print("   2. 根据实际效果决定是否需要进一步移植复杂模型")
    print("   3. 可以考虑分步骤移植，先确保基本优化功能正常")
