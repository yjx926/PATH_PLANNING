"""
UE_experience.py - 最小可用版本
用于让代码正常运行的UE类实现
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../BaseClass')
from BaseClass.CalMod import Loc

class UE_experience:
    def __init__(self, param, env=None):
        """
        初始化UE对象
        Args:
            param: 参数字典，包含position等配置
            env: 环境对象引用
        """
        # 基本位置信息
        self.position = param.get('position', Loc(0, 0, 0))
        
        # 唯一标识符
        self.id = param.get('id', id(self))  # 使用传入的id或对象内存地址作为唯一标识
        
        # 能力参数（从配置读取，有默认值）- 必须先定义
        self.F = float(param.get('F', 0.05))  # 计算能力标尺
        self.D = float(param.get('D', 10))    # 数据量标尺
        self.Max_D = float(param.get('D_max', 1000))  # 数据上限
        
        # 数据量属性（用于聚类算法）- 依赖self.D，必须在D定义之后
        self.data_size = float(param.get('data_size', self.D))  # 使用D作为默认数据量
        
        # UE状态标志
        self.flag = 1  # 1=有效，0=无效
        self.Now_covered = 0  # 覆盖状态：0=未覆盖，1=可收集，2=可通信
        self.Is_covered = 0  # 是否被覆盖（用于统计）
        
        # 任务相关属性
        self.D_t = 0.0  # 待传数据量
        self.F_t = 0.0  # 待计算量
        self.trans_rate = 1.0  # 传输速率
        
        # 统计信息
        self.Caculate_wait_time = 0.0  # 等待时间统计（注意原代码中的拼写）
        
        # 环境引用
        self.env = env
        self.uav = param.get('uav', None)  # UAV引用
        
    def run(self):
        """
        每步更新UE状态
        最小实现：不做任何操作
        """
        pass
        
    def trans(self):
        """
        返回本步传输的数据量
        最小实现：返回0
        """
        return 0.0
        
    def Calc_task(self, executed_task_cycle):
        """
        返回本步处理的任务周期数
        Args:
            executed_task_cycle: 执行的任务周期数
        Returns:
            处理的周期数（最小实现：返回0）
        """
        return 0.0
        
    def reset(self):
        """
        重置UE状态（可选方法）
        最小实现：重置基本状态
        """
        self.D_t = 0.0
        self.F_t = 0.0
        self.Now_covered = 0
        self.Is_covered = 0
        self.Caculate_wait_time = 0.0
