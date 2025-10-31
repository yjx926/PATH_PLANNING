"""
传感器数据接口
包含: 数据管理、系统集成接口
"""

import random
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../BaseClass')
from BaseClass.CalMod import Loc
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    print("警告: numpy不可用，使用基础Python实现")

class SensorNode:
    """传感器节点数据结构"""
    
    def __init__(self, id, position, data_size, is_active=True):
        self.id = id
        # 统一转换为Loc对象
        if isinstance(position, Loc):
            self.position = position
        elif hasattr(position, 'x') and hasattr(position, 'y'):
            self.position = position  # 已经是Loc对象
        else:
            # 元组或列表转换为Loc对象，z坐标默认为100（悬停高度）
            self.position = Loc(position[0], position[1], 100)
        self.data_size = data_size  # 数据量 (MB)
        self.is_active = is_active  # 是否激活
        self.last_collected = None  # 上次采集时间
    
    def to_dict(self):
        """转换为字典格式"""
        return {
            'id': self.id,
            'position': self.position,
            'data_size': self.data_size,
            'is_active': self.is_active,
            'last_collected': self.last_collected
        }
    
    @classmethod
    def from_iot_node(cls, iot_node, data_size=None):
        """从现有IoT节点转换"""
        # 兼容不同的IoT节点数据格式
        if hasattr(iot_node, 'position'):
            position = iot_node.position
        elif hasattr(iot_node, 'x') and hasattr(iot_node, 'y'):
            position = (iot_node.x, iot_node.y)
        else:
            position = (0, 0)
        
        # 获取或生成数据量
        if data_size is None:
            if hasattr(iot_node, 'data_size'):
                data_size = iot_node.data_size
            else:
                data_size = random.uniform(5, 50)  # 默认5-50MB
        
        # 获取ID
        node_id = getattr(iot_node, 'id', getattr(iot_node, 'ID', 0))
        
        return cls(node_id, position, data_size)
    
    def __repr__(self):
        return f"SensorNode(id={self.id}, pos={self.position}, data={self.data_size}MB, active={self.is_active})"

class SensorDataManager:
    """传感器数据管理器"""
    
    def __init__(self):
        self.sensors = []
        self.data_size_distribution = 'uniform'
        self.min_data_size = 5
        self.max_data_size = 50
    
    def extract_sensors_from_env(self, env):
        """从环境中提取传感器信息"""
        sensors = []
        
        # 尝试从环境中获取IoT节点
        if hasattr(env, 'IoT_nodes'):
            iot_nodes = env.IoT_nodes
        elif hasattr(env, 'iot_nodes'):
            iot_nodes = env.iot_nodes
        elif hasattr(env, 'nodes'):
            iot_nodes = env.nodes
        else:
            print("警告: 无法从环境中找到IoT节点")
            return sensors
        
        # 转换IoT节点为传感器节点
        for iot_node in iot_nodes:
            sensor = SensorNode.from_iot_node(iot_node)
            sensors.append(sensor)
        
        print(f"从环境中提取了 {len(sensors)} 个传感器节点")
        self.sensors = sensors
        return sensors
    
    def generate_sensor_data_sizes(self, sensors, distribution='uniform', 
                                 min_size=5, max_size=50):
        """为传感器生成数据量"""
        self.data_size_distribution = distribution
        self.min_data_size = min_size
        self.max_data_size = max_size
        
        for sensor in sensors:
            if distribution == 'uniform':
                sensor.data_size = random.uniform(min_size, max_size)
            elif distribution == 'normal':
                if NUMPY_AVAILABLE:
                    mean = (min_size + max_size) / 2
                    std = (max_size - min_size) / 6
                    sensor.data_size = max(min_size, min(max_size, np.random.normal(mean, std)))
                else:
                    # 简化的正态分布近似
                    sensor.data_size = random.uniform(min_size, max_size)
            elif distribution == 'exponential':
                if NUMPY_AVAILABLE:
                    # 指数分布，大多数传感器数据量较小
                    lambda_param = 1.0 / ((max_size - min_size) / 3)
                    sensor.data_size = min_size + min(max_size - min_size, np.random.exponential(1/lambda_param))
                else:
                    # 简化的指数分布近似
                    sensor.data_size = min_size + random.random() * (max_size - min_size) * 0.3
            else:
                sensor.data_size = random.uniform(min_size, max_size)
        
        print(f"为 {len(sensors)} 个传感器生成数据量 ({distribution}分布, {min_size}-{max_size}MB)")
        
        return sensors
    
    def update_sensor_states(self, sensors, active_probability=1): #修改为1，所有传感器都激活
        """更新传感器激活状态"""
        active_count = 0
        
        for sensor in sensors:
            sensor.is_active = random.random() < active_probability
            if sensor.is_active:
                active_count += 1
        
        print(f"更新传感器状态: {active_count}/{len(sensors)} 个传感器激活")
        
        return sensors
    
    def get_active_sensors(self, sensors=None):
        """获取激活状态的传感器"""
        if sensors is None:
            sensors = self.sensors
        
        active_sensors = [s for s in sensors if s.is_active]
        return active_sensors
    
    def convert_iot_to_sensors(self, iot_nodes):
        """将IoT节点转换为传感器节点"""
        sensors = []
        
        for iot_node in iot_nodes:
            sensor = SensorNode.from_iot_node(iot_node)
            sensors.append(sensor)
        
        # 生成数据量
        self.generate_sensor_data_sizes(sensors)
        
        return sensors
    
    def filter_sensors_by_position(self, sensors, min_x=None, max_x=None, 
                                 min_y=None, max_y=None):
        """按位置过滤传感器"""
        filtered_sensors = []
        
        for sensor in sensors:
            x, y = sensor.position
            
            if min_x is not None and x < min_x:
                continue
            if max_x is not None and x > max_x:
                continue
            if min_y is not None and y < min_y:
                continue
            if max_y is not None and y > max_y:
                continue
            
            filtered_sensors.append(sensor)
        
        return filtered_sensors
    
    def get_sensor_statistics(self, sensors=None):
        """获取传感器统计信息"""
        if sensors is None:
            sensors = self.sensors
        
        if not sensors:
            return {}
        
        total_count = len(sensors)
        active_count = sum(1 for s in sensors if s.is_active)
        
        data_sizes = [s.data_size for s in sensors]
        
        stats = {
            'total_sensors': total_count,
            'active_sensors': active_count,
            'inactive_sensors': total_count - active_count,
            'active_ratio': active_count / total_count if total_count > 0 else 0,
            'data_size_stats': {
                'min': min(data_sizes) if data_sizes else 0,
                'max': max(data_sizes) if data_sizes else 0,
                'mean': sum(data_sizes) / len(data_sizes) if data_sizes else 0,
                'total': sum(data_sizes) if data_sizes else 0
            }
        }
        
        return stats
    
    def print_sensor_info(self, sensors=None, limit=10):
        """打印传感器信息"""
        if sensors is None:
            sensors = self.sensors
        
        print(f"\n=== 传感器信息 (显示前{min(limit, len(sensors))}个) ===")
        
        for i, sensor in enumerate(sensors[:limit]):
            print(f"{i+1:2d}. {sensor}")
        
        if len(sensors) > limit:
            print(f"... 还有 {len(sensors) - limit} 个传感器")
        
        # 显示统计信息
        stats = self.get_sensor_statistics(sensors)
        print(f"\n统计信息:")
        print(f"  总数: {stats['total_sensors']}")
        print(f"  激活: {stats['active_sensors']} ({stats['active_ratio']*100:.1f}%)")
        print(f"  数据量: {stats['data_size_stats']['min']:.1f} - {stats['data_size_stats']['max']:.1f} MB")
        print(f"  平均数据量: {stats['data_size_stats']['mean']:.1f} MB")
        print(f"  总数据量: {stats['data_size_stats']['total']:.1f} MB")
