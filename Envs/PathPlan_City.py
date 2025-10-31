import datetime
import json
import time
import os
from tkinter import Grid
from BaseClass.BaseEnv import *
from BaseClass.CalMod import *
import torch
import numpy as np
import math
import random
import csv
import threading
import copy
import heapq
# 优化：使用推荐的现代PyTorch tensor创建方法
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")    #使用GPU进行训练

# 创建tensor的现代方法：使用torch.tensor(..., device=device)替代过时的FloatTensor
def create_tensor(data, dtype=torch.float32):
    """创建tensor的统一方法，自动处理设备分配"""
    return torch.tensor(data, dtype=dtype, device=device)
from  torch.autograd import Variable
import csv
import uuid
# use_cuda = torch.cuda.is_available()
# FloatTensor = torch.cuda.FloatTensor if use_cuda else torch.FloatTensor  
# device = torch.device("cuda" if use_cuda else "cpu")    #使用GPU进行训练
from  torch.autograd import Variable
# matplotlib导入
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 设置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 优先使用SimHei，备选DejaVu Sans
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

from DataBase.Connector import MySQLConnector
from PathPlan.VoronoiPlanner import VoronoiPathPlanner
class PathPlan_City(BaseEnv):
    def __init__(self,param:dict) -> None:
        #初始化
        #输入参数：
        #       param   :   初始化参数字典
        super().__init__(param)   #初始化基类
        self.eps=float(None2Value(param.get('eps'),0.1))      #贪心概率
        self.Is_On_Policy=int(param.get('Is_On_Policy'))      #样本采样方式1：在线策略 2：离线策略
        self.param=param
        #威胁描述图层
        self.map=np.zeros((self.len,self.width))   #道路图层
        #房屋建筑
        self.buildings=[]
        threaten_params=param.get('Obstacles')
        threaten_config_dict = None  # 初始化变量
        if threaten_params != None:        
            buildings_param=os.path.normpath(threaten_params.get('buildings'))
            try:
                threaten_config_dict=XML2Dict(buildings_param)    
            except Exception as e:
                print(f"Error loading buildings config: {e}")
                threaten_config_dict = None
        
        self.buildings_param = None  # 初始化变量
        if threaten_config_dict != None:
            self.buildings_param=threaten_config_dict.get('buildings')   
        if self.buildings_param!=None:
            for param_threaten in self.buildings_param["Threaten"] :
                obj_threaten=self.ThreatenFactory.Create_Threaten(param_threaten)
                self.buildings.append(obj_threaten)

        # 读取 IoT 节点（必须成功加载，否则报错）
        self.iot_nodes = []
        iot_nodes_path = None
        
        # 确定IoT节点文件路径
        if 'IoTNodes' in param:
            iot_nodes_path = os.path.normpath(param.get('IoTNodes'))
        if iot_nodes_path is None or not os.path.exists(iot_nodes_path):
            iot_nodes_path = os.path.normpath('./config/iot_nodes.xml')
        
        # 检查文件是否存在
        if not os.path.exists(iot_nodes_path):
            error_msg = f"[IoT Loader] ERROR: IoT节点配置文件不存在: {iot_nodes_path}\n"
            error_msg += f"请运行以下命令生成配置文件:\n"
            error_msg += f"  python utils/generate_iot_nodes.py --num-nodes 60 --map-width 1000 --map-height 1000"
            raise FileNotFoundError(error_msg)
        
        # 尝试加载IoT节点
        try:
            print(f"[IoT Loader] 正在加载IoT节点: {iot_nodes_path}")
            iot_cfg = XML2Dict(iot_nodes_path)
            nodes = iot_cfg.get('iot_nodes')
            
            if not nodes:
                raise ValueError("XML文件中没有找到'iot_nodes'根元素")
            
            if 'IoT_Node' not in nodes:
                raise ValueError("XML文件中没有找到'IoT_Node'节点")
            
            node_list = nodes['IoT_Node']
            if isinstance(node_list, dict):
                node_list = [node_list]
            
            # 解析每个节点
            for i, n in enumerate(node_list):
                try:
                    pos = n.get('position', {})
                    x = float(pos.get('x', 0))
                    y = float(pos.get('y', 0))
                    z = float(pos.get('z', 5.0))
                    self.iot_nodes.append(Loc(x, y, z))
                except Exception as e:
                    raise ValueError(f"解析节点{i}失败: {e}")
            
            print(f"[IoT Loader] 成功加载 {len(self.iot_nodes)} 个IoT节点")
            print(f"[IoT Loader] 前3个节点: {[(n.x, n.y) for n in self.iot_nodes[:3]]}")
            
            # 验证节点数量
            if len(self.iot_nodes) == 0:
                raise ValueError("IoT节点数量为0，无法继续")
                
        except Exception as e:
            error_msg = f"[IoT Loader] ERROR: IoT节点加载失败: {e}\n"
            error_msg += f"文件路径: {iot_nodes_path}\n"
            error_msg += f"请检查XML文件格式是否正确，或运行以下命令验证:\n"
            error_msg += f"  python utils/generate_iot_nodes.py --validate-only\n"
            error_msg += f"或重新生成文件:\n"
            error_msg += f"  python utils/generate_iot_nodes.py --num-nodes 60"
            raise RuntimeError(error_msg) from e

        #根据参数初始化Agent
        self.num_UAV=int(param.get('num_UAV'))  #UAV数目
        
        # 读取分配器配置
        allocator_config = param.get('Allocator', {})
        self._allocator_config = allocator_config
        
        # 加载悬停点缓存（如果存在）
        self.hover_cache = None
        self.hover_allocation = None  # 当前episode的悬停点分配结果
        hover_cache_file = allocator_config.get('hover_cache_file', 'config/hover_point_distance_cache.json')
        
        try:
            from utils.hover_cache_loader import HoverCacheLoader
            self.hover_cache = HoverCacheLoader.load(hover_cache_file, verbose=True)
            print(f"[环境] 成功加载悬停点缓存，悬停点数量: {len(self.hover_cache)}")
        except Exception as e:
            print(f"[环境] 未加载悬停点缓存: {e}")
            print(f"[环境] 将在reset时使用传统的动态聚类方式")
        
        # 创建多UAV分配器
        if self.hover_cache and self.num_UAV > 1:
            from utils.multi_uav_allocator import MultiUAVAllocator
            allocator_strategy = allocator_config.get('allocator_strategy', 'spatial_kmeans')
            workload_balance_lambda = float(allocator_config.get('allocator_workload_balance_lambda', 0.2))
            max_insert_edges = allocator_config.get('allocator_max_insert_edges', 5)
            if max_insert_edges and str(max_insert_edges).lower() != 'none':
                max_insert_edges = int(max_insert_edges)
            else:
                max_insert_edges = None
                
            self.allocator = MultiUAVAllocator(
                num_uavs=self.num_UAV,
                strategy=allocator_strategy,
                random_seed=42,
                debug=False,
                workload_balance_lambda=workload_balance_lambda,
                max_insert_edges=max_insert_edges
            )
            print(f"[环境] 创建多UAV分配器，策略={allocator_strategy}")
        else:
            self.allocator = None

        agents_params=param.get('Agent')
        agents_xml_path=os.path.normpath(agents_params['xml_path_agent'])     
        config_dict=XML2Dict(agents_xml_path)
        uav_params=config_dict.get('Agent')
        for i in range(self.num_UAV):
            uav_params['name']='UAV_'+str(i)
            uav_params['j']=i
            obj_agent=self.AgentFactory.Create_Agent(uav_params,self)
            trainer_xml_path=agents_params['Trainer']
            trainer_xml_path=os.path.normpath(trainer_xml_path.get('Trainer_path'))
            trainer_config_dict=XML2Dict(trainer_xml_path)
            agent_trainer=trainer_config_dict.get('Trainer')
            agent_trainer['name']=obj_agent.name  
            obj_agent.Trainer=self.TrainerFactory.Create_Trainer(agent_trainer)   #创建智能体专属的训练器
            self.Agents.append(obj_agent)
        
        # 设置所有UAV从区域中心出发
        center_position = Loc(0, 0, 100)  # 修改为(-500,-500)-(500,500)坐标系的中心
        print(f"[MultiUAV] 设置所有UAV起始位置: ({center_position.x:.1f}, {center_position.y:.1f}, {center_position.z:.1f})")
        for agent in self.Agents:
            agent.position = center_position
            agent.init_x = center_position.x
            agent.init_y = center_position.y
            print(f"[MultiUAV] UAV {agent.j} 起始位置已设置")
        
        # 初始化Voronoi路径规划器
        self.voronoi_planner = VoronoiPathPlanner(self)
        if len(self.buildings) > 0:
            self.voronoi_planner.generate_voronoi_diagram()
        
        #仿真推演结果读入与录入
        self.result={'success':0,'failed:':0,'meet_threaten':0,'normal':0,'loss':None,'sum_epoch':0,'eps':0.1} 

        #实验数据记录周期
        self.epoch=0
        self.print_loop=int(param.get('print_loop'))

        #是否采用联邦学习
        self.Is_FL=int(param.get('Is_FL'))
        self.FL_Loop=int(param.get('FL_Loop'))

        #多线程优化
        self.threads=[]
        #执行时间统计
        self.executed_time=0
        #数据库连接类
        DB_path=param.get('DB').get("DB_path")  
        DB_xml_path=os.path.normpath(DB_path)
        DB_config_dict=XML2Dict(DB_xml_path)
        SQL_param=DB_config_dict.get('DB')
        self.SQL_connector=MySQLConnector(SQL_param)
        self.Train_info_line= {
            'uuid': '12345',
            'date': '2024-04-02',
            'html_dir': '<html lang="en"></html>',
            'train_score': 0.75,
            'epoch': 10,
            'Is_Scored': 1,
            'train_time': 123.45,
            'path_len': 50.0,
            'score_quality': 3,
            'score_len': 4,
            'score_threaten': 2
        }
    def getEnvJson(self):
        #生成环境的json字符串
        environment=copy.copy(self.buildings_param)
        environment['path']=[]
        environment['epoch']=self.epoch
        for indx,p in enumerate(self.Agents[0].path):
            environment['path'].append(p)
        json_str = json.dumps(environment)  #将房屋参数进行序列化
        return json_str

    def render(self,data=None):
        # 只在特定条件下生成图表（每10个episode或第1个episode）
        if self.epoch % 10 == 0 or self.epoch == 1:
            # 创建2D地图
            self.draw_2d_map(data)
            
            # 保存到数据库（如果需要）
            if self.SQL_connector.connection!=None:
                path_json=self.getEnvJson() 
                data2={
                    'uuid':data['uuid'],
                    'json':path_json  
                }
                self.SQL_connector.insert_data('Train_info',data)  
                self.SQL_connector.insert_data('TrainInfo_Json',data2)  

    def draw_2d_map(self, data=None):
        """使用matplotlib绘制2D地图"""
        # 创建图形和坐标轴
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        # 设置坐标轴范围
        ax.set_xlim(0, 1000)
        ax.set_ylim(0, 1000)
        ax.set_aspect('equal')
        
        # 绘制障碍物（红色圆圈）
        for i, building in enumerate(self.buildings):
            circle = patches.Circle(
                (building.position.x, building.position.y), 
                building._R, 
                color='red', 
                alpha=0.6, 
                # label='Obstacles' if i == 0 else ""  # 使用英文避免字体问题
            )
            ax.add_patch(circle)
        
        # 绘制飞行路径
        for indx, uav in enumerate(self.Agents):
            if len(uav.path) > 1:
                path_x = [point[0] for point in uav.path]
                path_y = [point[1] for point in uav.path]
                ax.plot(path_x, path_y, 'b-', linewidth=2)  # label='Flight Path'  # 使用英文
                ax.scatter(path_x, path_y, c='blue', s=20, alpha=0.7)
                
                # 标记起点和终点
                if len(uav.path) > 0:
                    ax.scatter(path_x[0], path_y[0], c='green', s=100, marker='o')  # label='Start'  # 使用英文
                    ax.scatter(path_x[-1], path_y[-1], c='red', s=100, marker='s')    # label='End'  # 使用英文
            
            # 绘制UE位置
            if hasattr(uav, 'UEs') and len(uav.UEs) > 0:
                # 分类UE：已访问、当前目标、未访问
                visited_ues = []
                unvisited_ues = []
                current_target_ue = None
                
                for i, ue in enumerate(uav.UEs):
                    if not hasattr(ue, 'position'):
                        continue
                        
                    if hasattr(uav, 'current_ue_ptr') and hasattr(uav, 'ue_visit_order'):
                        if uav.current_ue_ptr < len(uav.ue_visit_order):
                            current_ue_idx = uav.ue_visit_order[uav.current_ue_ptr]
                            
                            # 当前目标UE
                            if i == current_ue_idx:
                                current_target_ue = ue
                            # 已访问的UE（在访问顺序中且在当前指针之前）
                            elif i in uav.ue_visit_order[:uav.current_ue_ptr]:
                                visited_ues.append(ue)
                            # 未访问的UE
                            else:
                                unvisited_ues.append(ue)
                        else:
                            # 如果当前指针超出范围，说明所有UE都已访问
                            visited_ues.append(ue)
                    else:
                        # 如果没有访问信息，默认为未访问
                        unvisited_ues.append(ue)
                
                # 绘制未访问的UE（灰色三角形）
                if unvisited_ues:
                    ue_x = [ue.position.x for ue in unvisited_ues]
                    ue_y = [ue.position.y for ue in unvisited_ues]
                    ax.scatter(ue_x, ue_y, c='lightgray', s=60, marker='^', 
                              alpha=0.7, edgecolors='black', linewidth=1)  # label='Unvisited UE'
                
                # 绘制已访问的UE（绿色三角形）
                if visited_ues:
                    ue_x = [ue.position.x for ue in visited_ues]
                    ue_y = [ue.position.y for ue in visited_ues]
                    ax.scatter(ue_x, ue_y, c='limegreen', s=80, marker='^', 
                              alpha=0.8, edgecolors='black', linewidth=1)  # label='Visited UE'
                
            # 绘制悬停点
            if hasattr(uav, 'hover_plan') and len(uav.hover_plan) > 0:
                hover_points_x = []
                hover_points_y = []
                hover_labels = []
                current_target_hover = None
                
                # 找到当前目标悬停点
                if current_target_ue and hasattr(uav, 'current_ue_ptr') and hasattr(uav, 'ue_visit_order'):
                    if uav.current_ue_ptr < len(uav.ue_visit_order):
                        current_ue_idx = uav.ue_visit_order[uav.current_ue_ptr]
                        
                        for hover_data in uav.hover_plan:
                            if current_ue_idx in hover_data['ue_indices']:
                                current_target_hover = hover_data
                                break
                
                for i, hover_data in enumerate(uav.hover_plan):
                    hover_point = hover_data['hover_point']
                    ue_indices = hover_data['ue_indices']
                    
                    hover_points_x.append(hover_point.x)
                    hover_points_y.append(hover_point.y)
                    hover_labels.append(f"H{i}({len(ue_indices)}UEs)")
                
                # 绘制普通悬停点（紫色菱形）
                if hover_points_x:
                    ax.scatter(hover_points_x, hover_points_y, c='purple', s=100, marker='D', 
                              alpha=0.8, edgecolors='white', linewidth=2)  # label='Hover Points'
                
                # 绘制当前目标悬停点（橙色菱形，更大更突出）
                if current_target_hover:
                    target_hover_point = current_target_hover['hover_point']
                    ax.scatter(target_hover_point.x, target_hover_point.y, 
                              c='orange', s=150, marker='D', 
                              alpha=1.0, 
                              edgecolors='black', linewidth=3)  # label='Current Target Hover Point'
                
                # 为每个悬停点添加标签
                for i, (x, y, label) in enumerate(zip(hover_points_x, hover_points_y, hover_labels)):
                    ax.annotate(label, (x, y), xytext=(5, 5), textcoords='offset points',
                               fontsize=8, color='purple', weight='bold',
                               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
                
                # 绘制悬停点到UE的连线
                for hover_data in uav.hover_plan:
                    hover_point = hover_data['hover_point']
                    ue_indices = hover_data['ue_indices']
                    
                    for ue_idx in ue_indices:
                        if ue_idx < len(uav.UEs):
                            ue_pos = uav.UEs[ue_idx].position
                            # 绘制虚线连接悬停点和UE
                            ax.plot([hover_point.x, ue_pos.x], [hover_point.y, ue_pos.y], 
                                   'purple', linestyle='--', alpha=0.5, linewidth=1)
                
                # 绘制悬停点的采集范围圆圈
                collection_radius = float(uav.param.get('R', 50))  # 采集范围
                for hover_data in uav.hover_plan:
                    hover_point = hover_data['hover_point']
                    circle = patches.Circle(
                        (hover_point.x, hover_point.y), 
                        collection_radius, 
                        color='purple', 
                        fill=False,
                        linestyle=':', 
                        alpha=0.3, 
                        linewidth=1
                    )
                    ax.add_patch(circle)
            else:
                # 如果没有悬停点计划，显示当前目标UE（退化模式）
                if current_target_ue:
                    ax.scatter(current_target_ue.position.x, current_target_ue.position.y, 
                              c='orange', s=120, marker='*', 
                              alpha=1.0, 
                              edgecolors='black', linewidth=2)  # label='Current Target UE (Direct Mode)'
        
        # 设置图形属性
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title(f'UAV 2D - Episode {self.epoch}')
        ax.grid(True, alpha=0.3)
        # ax.legend()  # 注释掉图例显示
        
        # 保存图片
        save_path = f'DataBase/experience/episode_{self.epoch:04d}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()  # 关闭图形以释放内存
        
        # 更新data中的路径信息
        if data:
            data['html_dir'] = save_path

    def Threaten_rate(self,p:Loc):
        #根据所给的坐标点返回威胁概率值，需要不同环境模型自定义
        #特殊情况：地图边界
        if p.x<0 or p.x>self.width or p.y <0 or p.y>self.width or p.z <0 or p.z>self.h:
            return 1
        for th in self.buildings:
            if th.check_threaten(p)>0:
                return 1
        return 0
    def Draw_threaten_map(self,h=0):
        #创建完整威胁地图(二维)
        map=np.zeros((self.width,self.len,1))
        for i in range(self.width):
            for j in range(self.len):
                map[i,j,0]=self.Threaten_rate(Loc(i,j,h))
        return map
    def Reset_Thread_UAV(self,uav):
        uav.reset()   #随机重置状态


    #采用多线程优化uav的重置过程
    def Scene_Random_Reset(self):
        # 如果有悬停点缓存，先进行悬停点分配
        if self.hover_cache and self.allocator:
            print(f"\n[Episode Reset] 开始悬停点分配...")
            
            # 获取UAV起始位置
            uav_positions = [uav.position for uav in self.Agents]
            
            # 执行悬停点分配
            try:
                self.hover_allocation = self.allocator.allocate_hover_points(
                    self.hover_cache,
                    uav_positions
                )
                print(f"[Episode Reset] 悬停点分配完成")
                
                # 将分配结果设置到各个UAV
                for uav_id, uav in enumerate(self.Agents):
                    if uav_id in self.hover_allocation:
                        allocation = self.hover_allocation[uav_id]
                        uav.allocated_hover_points = allocation['hover_points']
                        uav.allocated_nodes = allocation['nodes']
                        print(f"[Episode Reset] UAV {uav_id}: "
                              f"{len(allocation['hover_points'])} 悬停点, "
                              f"{len(allocation['nodes'])} 节点")
                    else:
                        uav.allocated_hover_points = []
                        uav.allocated_nodes = []
                        
            except Exception as e:
                print(f"[Episode Reset] 悬停点分配失败: {e}")
                import traceback
                traceback.print_exc()
                # 分配失败，清空分配信息，让UAV使用传统方式
                for uav in self.Agents:
                    uav.allocated_hover_points = None
                    uav.allocated_nodes = None
        
        # 重置所有UAV状态
        self.reset_threads=[]
        for indx,uav in enumerate(self.Agents):
            #普通调用
            uav.reset()   #随机重置状态

            
    def Set_Space_Scale(self,len:int,width:int,h:int):
        #重新设置空间大小
        self.len=len
        self.width=width
        self.h=h

    def Draw_static_map(self):
        pass

    def Check_uav_Done(self):
        #检查环境中的所有智能体是否都进入任务完成状态
        #输出参数：
        #       flag    ：  状态1：所有Agent都完成任务  0：存在Agent没有完成任务
        for agent in self.Agents:
            if not agent.done:
                return False
        return True
    
    def check_threaten(self,p:Loc):
        pass
    
    def check_total_threaten(self,x,y,z):
        try:
            if self.map[int(x),int(y)]>0:
                return 1
            else:
                return 0
        except Exception as e:
            print(e.args)  #输出异常信息
            return 1
    
    def run(self):
        #环境智能体进行决策，并自定义环境中各类元素的状态变更规则
        pass

    def Choose_Action(self,index:int,eps=0.2):
        #epsilon贪心策略选取动作索引
        #输入参数
        #       index   ：  智能体所在Agents集合的索引
        #       eps     ：  eps贪心概率
        #输出参数
        #       action  ：  动作值
        if self.Is_AC==1:
            #actor-critic框架(包括SAC)
            sample = random.random()
            if  sample > eps:
                state = self.Agents[index].state()  #指定智能体的状态值
                tensor_state=create_tensor(np.array(state, dtype=np.float32))
                probs = self.Agents[index].Trainer.actor(tensor_state)
                action_dist = torch.distributions.Categorical(probs)
                action = action_dist.sample()
                return torch.tensor([[action.item()]], device=device) 
            else:
                #随机选取动作
                return torch.tensor([[random.randrange(self.Agents[index].act_num)]], device=device)   #随机选取动作
        elif self.Is_AC==2:  #DDPG算法
            sample = random.random()
            if  sample > eps:
                state = self.Agents[index].state()  #指定智能体的状态值
                tensor_state=create_tensor(np.array(state, dtype=np.float32))
                #state = torch.tensor([state], dtype=torch.float).to(self.device)
                action = self.Agents[index].Trainer.actor(tensor_state).item()
                # 给动作添加噪声，增加探索
                action = action + 0.01* np.random.randn(1)
            else:
                #随机选取动作
                return torch.tensor([random.uniform(-1,1)], device=device)   #随机选取动作
            return action
        elif self.Is_AC==3:  #SAC算法(离散动作空间)
            state = self.Agents[index].state()  #指定智能体的状态值
            tensor_state=create_tensor(np.array(state, dtype=np.float32))
            probs = self.Agents[index].Trainer.actor(tensor_state)
            action_dist = torch.distributions.Categorical(probs)
            action = action_dist.sample()
            return torch.tensor([[action.item()]], device=device) 
        elif self.Is_AC==4:  #SAC算法(连续动作空间)
            state = self.Agents[index].state()  #指定智能体的状态值
            state = torch.tensor([state], dtype=torch.float).to(device)
            action = self.Agents[index].Trainer.actor(state)[0]
            return torch.tensor([[action.item()]], device=device) 
        else:
            #DQN框架类型
            state=self.Agents[index].state()  #指定智能体的状态值
            tensor_state=create_tensor(np.array(state, dtype=np.float32))
            sample = random.random()
            if  sample > eps:
                with torch.no_grad():
                    y=self.Agents[index].Trainer.q_local(Variable(tensor_state))
                    value=y.data.max(0)[1].view(1, 1) 
                    return  value   #根据Q值选择行为
            else:
                #随机选取动作
                return torch.tensor([[random.randrange(self.Agents[index].act_num)]], device=device)   #随机选取动作
    
    #动作选择方法2，将决定动作的权力交给训练器
    def Choose_Action2(self,index:int,eps=0.2):
        #epsilon贪心策略选取动作索引
        #输入参数
        #       index   ：  智能体所在Agents集合的索引
        #       eps     ：  eps贪心概率
        #输出参数
        #       action  ：  动作值
        state = self.Agents[index].state()  #获取状态
        return self.Agents[index].Trainer.get_action(state,eps) #返回动作值
        

    def Evaluation_Action(self,index:int):
        #对指定智能体执行动作后的状态进行评价
        pass
    
    
    def record(self,result):
        #统计训练信息
        data=[]
        pass
    
    def Reset_Result(self,eps_rate):
        #重置统计量
        self.result={'success':0,'lose':0,'meet_threaten':0,'normal':0,'loss':0,'sum_epoch':0,'eps':eps_rate,'score':0,'average_score':0,'step':0}   #返回的推演信息：success-完成任务的智能体数目，failed：失败的智能体数目，meet_threaten-遇到威胁的次数
    
    #线程启用函数（离线策略）
    def run_thread_OffPolicy(self,uav,ind,eps_rate):
        if uav.done:
            return #该智能体已完成任务
        #智能体决策
        state_test=uav.state()                          #当前的状态图
        #action=self.Choose_Action(ind,eps_rate)   #epsilon贪心策略选取动作值
        action=self.Choose_Action2(ind,eps_rate)   #采用新版的动作选择方式
        next_state, reward, done, info= self.Move_Agent(ind,action)  #根据选取的动作改变状态，获取收益
        self.Run_statistics(info)   #对智能体运行信息进行统计
        #存储交互经验（存放tensor版的数据）
        uav.Trainer.Push_Replay(
            (create_tensor(np.array([state_test], dtype=np.float32)), 
            action, 
            create_tensor([[reward]], dtype=torch.float32), 
            create_tensor(np.array([next_state], dtype=np.float32)), 
            create_tensor([[done]], dtype=torch.float32)))

        #将普通格式的数据存放到回放池中
        uav.Trainer.replay_memory.add(state_test, action, reward, next_state, done)
        if  len(uav.Trainer.replay_memory.buffer)>uav.Trainer.Batch_Size:
            b_s, b_a, b_r, b_ns, b_d,idx,weights = uav.Trainer.replay_memory.sample2(uav.Trainer.Batch_Size)
            uav.transition_dict = {'states': b_s, 'actions': b_a, 'next_states': b_ns, 'rewards': b_r, 'dones': b_d,'idx':idx,'weights':weights}
    
    #线程启用函数(在线策略)
    def run_thread_OnPolicy(self,uav,ind,eps_rate):
        if uav.done:
            return #该智能体已完成任务
        #智能体决策
        state=uav.state()                          #当前的状态图
        #action=self.Choose_Action(ind,eps_rate)   #epsilon贪心策略选取动作值
        action=self.Choose_Action2(ind,eps_rate)   #采用第二种动作选择方式
        next_state, reward, done, info= self.Move_Agent(ind,action)  #根据选取的动作改变状态，获取收益
        self.Run_statistics(info)   #对智能体运行信息进行统计
        # uav.transition_dict['states'].append(FloatTensor(np.array([state])))
        # uav.transition_dict['actions'].append(action)
        # uav.transition_dict['next_states'].append(FloatTensor(np.array([next_state])))
        # uav.transition_dict['rewards'].append(FloatTensor([[reward]]))
        # uav.transition_dict['dones'].append(FloatTensor([[done]]))
        #存放非tensor格式数据
        uav.transition_dict['states'].append(state)
        uav.transition_dict['actions'].append(action)
        uav.transition_dict['next_states'].append(next_state)
        uav.transition_dict['rewards'].append(reward)
        uav.transition_dict['dones'].append(done)
                    

    def run_eposide(self,eps_rate=0.1):
        #环境智能体进行决策，并自定义环境中各类元素的状态变更规则
        #对一个任务场景进行推演，直到所有智能体到达终止状态
        #根据自定义规则进行仿真模拟推演
        #返回参数
        #       result    ：  推演结果，dict类型
        
        
        self.Reset_Result(eps_rate)     #重置统计量
        self.Scene_Random_Reset()  #计算机随机生成场景
        self.threads=[]
        
        
        if self.Is_On_Policy==1:
            #在线策略训练，AC类算法训练方式
            for ind,uav in enumerate(self.Agents):
                uav.transition_dict = {'states': [], 'actions': [], 'next_states': [], 'rewards': [], 'dones': []}          
            while(1):
                self.run()          #场景元素进行变更
                for ind,uav in enumerate(self.Agents):
                    #多线程调用
                    thread = threading.Thread(target=self.run_thread_OnPolicy, args=(uav,ind,eps_rate,))  #在线训练
                    self.threads.append(thread) 
                    thread.start()
                # 等待所有线程完成
                for thread in self.threads:
                    thread.join()

                #如果所有智能体完成任务，推出当前推演
                if self.Check_uav_Done():
                    break
            #train_info=self.train_on_policy()   #在线训练,运行完一幕才开始训练
            train_info=self.update()   #在线策略,运行完一幕才开始训练
        else:  
             #离线训练策略
            while(1):
                self.run()          #场景元素进行变更
                for ind,uav in enumerate(self.Agents):
                    #多线程调用
                    uav.transition_dict = {'states': [], 'actions': [], 'next_states': [], 'rewards': [], 'dones': []} #重置
                    self.run_thread_OffPolicy(uav,ind,eps_rate)  #顺序运算
                    #thread = threading.Thread(target=self.run_thread_OffPolicy, args=(uav,ind,eps_rate,))
                    #self.threads.append(thread)
                    #thread.start()

                # 等待所有线程完成
                # for thread in self.threads:
                #     thread.join()
                    
                #train_info=self.train_off_policy()   #执行一个动作训练一次
                train_info=self.update()   #离线策略，执行一个动作训练一次
                #如果所有智能体完成任务，推出当前推演
                if self.Check_uav_Done():
                    break
        self.Train_statistics(train_info)  #统计训练结果，进行格式化保存
        self.epoch+=1   #运行了一个周期
            
        #记录这段训练数据
        if self.epoch%self.print_loop==0:
            for uav in self.Agents:
                uav.record_list()
            
            # 打印Voronoi缓存统计信息
            if hasattr(self, 'voronoi_planner') and self.voronoi_planner is not None:
                self.voronoi_planner.print_cache_stats()
        
        #联邦合并周期
        if self.epoch%self.FL_Loop==0 and self.Is_FL: # and self.epoch<50:
            if self.Is_AC:
                #AC版联邦聚合
                self.Federated_Learning_AC() 
            else:
                #self.Federated_Learning_choice() #选择性聚合
                self.Federated_Learning()   #进行联邦聚合
        data_result=self.generate_train_result()  #将这一轮的训练结果进行统计
        self.render(data_result)  #进行可视化操作，并将之存放入数据库中
        
        
        
        # 将本Episode的真实统计结果写入CSV（使用UAV的CsvWriter）
        try:
            for uav in self.Agents:
                if hasattr(uav, 'CsvWriter') and uav.CsvWriter is not None:
                    # 兼容原表头: [sum_Episode,Episode, Score, Avg.Score, eps-greedy, success, failed, meet_threaten, loss,
                    #             ALL_UEs_D, ALL_UEs_F, energy_cost, task_collect, Energy_Efficent, UE_waiting_time,
                    #             Covered_rate, task_executed, executed_rate, KL, Train_time, Testing_time]
                    sum_Episode = self.result.get('sum_epoch', self.epoch)
                    Episode = self.epoch
                    Score = self.result.get('score', uav.score)
                    AvgScore = self.result.get('average_score', uav.score)
                    epsv = eps_rate
                    success = int(self.result.get('success', 0))
                    failed = int(self.result.get('lose', 0))
                    meet_threaten = int(self.result.get('meet_threaten', 0))
                    loss = float(self.result.get('loss', 0))
                    ALL_UEs_D = 0
                    ALL_UEs_F = 0
                    energy_cost = getattr(uav, 'energy_cost_total', 0)
                    task_collect = getattr(uav, 'task_collect', 0)
                    Energy_Efficent = (task_collect / (energy_cost + 1e-3)) if (energy_cost is not None) else 0
                    UE_waiting_time = 0
                    Covered_rate = 0
                    task_executed = getattr(uav, 'task_executed', 0)
                    executed_rate = (task_executed / (task_collect + 1))
                    KL = getattr(uav, 'sum_KL', [])
                    Train_time = getattr(uav, 'Train_time', 0)
                    Testing_time = getattr(uav, 'Testing_time', 0)

                    uav.CsvWriter.writerow([
                        sum_Episode, Episode, Score, AvgScore, epsv, success, failed, meet_threaten, loss,
                        ALL_UEs_D, ALL_UEs_F, energy_cost, task_collect, Energy_Efficent, UE_waiting_time,
                        Covered_rate, task_executed, executed_rate, KL, Train_time, Testing_time
                    ])
                    try:
                        if hasattr(uav, '_csv_file_handle') and uav._csv_file_handle:
                            uav._csv_file_handle.flush()
                    except Exception:
                        pass
        except Exception as e:
            print(f"[CSV write warn] {e}")
        
        return self.result
    def generate_train_result(self):
        #生成训练的统计结果
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        train_score=self.Agents[0].total_score  #总分
        epoch=self.Agents[0].Train_epoch  #迭代次数
        train_time=time.time()-self.Agents[0].Train_start  #训练时长
        path_len=self.Agents[0].path_len   #当前航线长度
        start2goal=self.Agents[0].start2goal  #起点与终点的距离
        len_Astar=self.Agents[0].len_Astar   #Astar算法的航线长度
        ReachGoal=self.Agents[0].reach_goal  #是否到达目标点
        Train_info_line= {
            'uuid':  str(uuid.uuid4()),  
            'date': current_time,
            'html_dir': '<html lang="en"></html>',
            'train_score': train_score,
            'epoch': epoch,
            'Is_Scored': 0,
            'ReachGoal': 0,
            'train_time': train_time,
            'path_len': path_len,
            'score_quality': 0,
            'score_len': 0,
            'score_threaten': 0,
            'start2goal':start2goal,
            'len_Astar':len_Astar,
            'ReachGoal':ReachGoal,
        }
        return Train_info_line
    def Run_statistics(self,info):
        #对运行结果进行统计
        self.result[info]=self.result[info]+1             #统计运行结果

    def Train_statistics(self,train_info):
        #对训练结果进行统计
        num=len(train_info)
        for index,info in enumerate(train_info):
            if type(info['loss'])!=int:
                self.result['loss']+=info['loss'].item()
            else:
                self.result['loss']+=info['loss']
            self.result['sum_epoch']+=info['sum_epoch']
            self.result['score']+=self.Cal_Score()[0]
            self.result['average_score']+=self.Cal_Score()[1]
            self.result['step']+=self.Agents[index].Step

        #平均
        if num!=0:
            self.result['loss']/=num
            self.result['sum_epoch']/=num
            self.result['score']/=num
            self.result['average_score']/=num
            self.result['step']/=num

    def Cal_Score(self):
        #计算环境中所有智能体的总得分与平均得分
        #返回参数
        #   sum_score       :   总体得分
        #   average_score   :   平均得分
        sum_score=0
        average_score=0
        for agent in self.Agents:
            sum_score+=agent.score
        return sum_score,sum_score/len(self.Agents)
    
    def run_XML_scene(self):
        #环境智能体进行决策，并自定义环境中各类元素的状态变更规则
        #对一个任务场景进行推演，直到所有智能体到达终止状态
        #根据自定义规则进行仿真模拟推演
        #根据XML生成场景
        pass 
    
    
    def Load_Scene_FromXML(self,XML_path="../config/FMEC.xml"):
        #从xml文件中对环境成员进行配置，用于特定场景的强化学习训练或者训练效果测试
        #解析XML文件,从XML文件中解析成dict
        p_dict=XML2Dict(XML_path)
        if p_dict!=None:
            env_dict=p_dict.get('env')
            if env_dict!=None:
                #根据参数初始化Agent
                agents_params=env_dict.get('Agents')
                if agents_params != None:
                    agents=agents_params.get('Agent')
                    for agent_param in agents:
                        obj_agent=self.AgentFactory.Create_Agent(agent_param,self)
                        agent_trainer=agent_param.get('Trainer')
                        if obj_agent != None:
                            agent_trainer['name']=obj_agent.name   #同一名称
                            obj_agent.Trainer=self.TrainerFactory.Create_Trainer(agent_trainer)   #创建智能体专属的训练器
                            self.Agents.append(obj_agent)
                
                #根据参数初始化Threaten
                threaten_params=env_dict.get('buildings')
                if threaten_params != None:
                    buildings=threaten_params.get('Threaten')
                    for threaten_param in buildings:
                        obj_threaten=self.ThreatenFactory.Create_Threaten(threaten_param,self)
                        if obj_threaten != None:
                            self.buildings.append(obj_threaten)
        
                #根据参数初始化训练器
                trainer_params=env_dict.get('Trainer')
                if trainer_params != None:
                    self.Trainer=self.TrainerFactory.Create_Trainer(trainer_params)
    
    def train(self):
        #根据replay_buffer中的数据进行训练
        re=self.Trainer.learn()
        return re
    

    def Federated_Learning_AC(self):
        #AC版联邦聚合
        global_model=copy.deepcopy(self.Agents[0].Trainer.actor)   #复制模型
        for k in global_model.state_dict().keys():
            for ind,uav in enumerate(self.Agents):
                if ind==0:
                    continue
                global_model.state_dict()[k]+=uav.Trainer.actor.state_dict()[k]
            global_model.state_dict()[k]=torch.div(global_model.state_dict()[k], len(self.Agents))   #local平均  
        #为每个uav替换全局模型
        for uav in self.Agents:
            uav.Trainer.replace_param(global_model)


    def Federated_Learning(self):
        #对模型进行聚合
        #self.model_library=[]  #模型库
        # for uav in self.Agents:
        #     self.model_library.append(uav.SPN_param())  #保存所有UAV的参数
        # n=5   #聚合KL散度前5的模型
        #对每个UAV挑选目标SPN
        for uav in self.Agents:
            start=time.time()
            target_SPN=[]
            SPN_KL=[]
            if len(uav.Trainer.replay_memory.buffer)>uav.Trainer.Batch_Size:
                b_s, b_a, b_r, b_ns, b_d = uav.Trainer.replay_memory.sample2(uav.Trainer.Batch_Size)
            else:
                b_s, b_a, b_r, b_ns, b_d = uav.Trainer.replay_memory.sample2(len(uav.Trainer.replay_memory.buffer)-1)
            test_sample = b_s #测试样本
            SelfPolicy=uav.Trainer.get_policy_DFRL(test_sample)  #自身UAV的策略分布
            for target_uav in self.Agents:
                target_policy=target_uav.Trainer.get_policy_DFRL(test_sample)
                #KL_=kl_divergence(target_policy,SelfPolicy)
                KL_=[kl_divergence_FDRL(tp,Sp) for tp,Sp in zip(target_policy,SelfPolicy)]
                KL_=sum(KL_)/len(KL_)    #采样样本的KL散度均值
                target_SPN.append(target_uav.Trainer.SPN_param())
                SPN_KL.append(KL_)
            #SPN_aggregation= heapq.nsmallest(uav.Top_G, SPN_KL) #计算出待聚合的SPN
            sorted_indices = sorted(enumerate(SPN_KL), key=lambda x: x[1], reverse=False)
            SPN_aggregation=[target_SPN[index] for index, value in sorted_indices[:uav.Top_G]]
            with torch.no_grad():
                aggregation_model=copy.deepcopy(uav.Trainer.SPN_param())   #复制自己的模型
                for k in aggregation_model.state_dict().keys():
                    for model in SPN_aggregation:
                        aggregation_model.state_dict()[k]+=model.state_dict()[k]
                    aggregation_model.state_dict()[k].data.copy_(torch.div(aggregation_model.state_dict()[k], len(SPN_aggregation)))   #local平均  
            end=time.time()
            #uav.Update_SPN(aggregation_model)  #直接更新SPN参数(FedAvg)
            uav.Train_time+=(start-end)  #统计服务端的运行时间
            uav.Update_SPN_Soft(aggregation_model)  #软更新SPN参数（双端联邦学习）


    #选择式联邦训练
    def Federated_Learning_choice(self):
        #对模型进行聚合
        mse_loss = torch.nn.MSELoss()   #损失函数
        with torch.no_grad():
            for ind_uav,uav_p in enumerate(self.Agents):
                global_model=copy.deepcopy(uav_p.Trainer.q_local)   #复制模型
                global_model_target=copy.deepcopy(uav_p.Trainer.q_target)   #复制模型
                FL_list=[]  #待聚合的UAV
                test_state=[]   #测试状态集合

                #构造测试状态集合
                transitions=uav_p.Trainer.replay_memory.sample(10)   #采样10个样本
                from collections import namedtuple
                Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))
                batch = Transition(*zip(*transitions))
                states=torch.cat(batch.state)
                q_value=uav_p.Trainer.q_local(states)   #自己状态预估的Q值,作为选择聚合模型的标准


                #迭代所有无人机，选择评分类似的UAV
                for ind,uav in enumerate(self.Agents):
                    if ind==ind_uav:   #不聚合自己的模型
                        continue
                    q_u=uav.Trainer.q_local(states)   #用所给的状态估计Q值
                    loss = mse_loss(q_value, q_u)
                    FL_list.append([ind,loss])  # 添加编号信息和损失信息

                sorted_list = sorted(FL_list, key=lambda x: x[1])   #按损失大小进行排序
                chosed_list=sorted_list[:len(sorted_list) // 2]   #取loss前一半的模型进行聚合

                #进行模型聚合
                for k in global_model.state_dict().keys():
                    for it in chosed_list:
                        global_model.state_dict()[k]+=self.Agents[it[0]].Trainer.q_local.state_dict()[k]
                        global_model_target.state_dict()[k]+=self.Agents[it[0]].Trainer.q_target.state_dict()[k]
                    global_model.state_dict()[k].data.copy_(torch.div(global_model.state_dict()[k], len(chosed_list)+1))   #local平均  
                    global_model_target.state_dict()[k].data.copy_(torch.div(global_model_target.state_dict()[k], len(chosed_list)+1))   #target平均  


                uav_p.Trainer.replace_param(global_model)
                #uav_p.Trainer.replace_target_param(global_model)

    #附带联邦学习的训练
    def train_off_policy_FL(self):
        #离线训练（有经验回放池）
        re=[]
        for uav in self.Agents:
            item=uav.Trainer.learn_off_policy()
            item['score']=uav.score
            item['average_score']=uav.score
            item['step']=uav.Step
            item['energy_cost']=uav.energy_cost_total
            item['task_collect']=uav.task_collect
            item['Energy_Efficent']=uav.task_collect/(uav.energy_cost_total+0.001)
            item['UE_waiting_time']=0
            for ue in uav.UEs:
                item['UE_waiting_time']+=ue.Caculate_wait_time  #统计每一个ue的等待时间
            item['UE_waiting_time']=item['UE_waiting_time']/len(uav.UEs)   #平均等待时间
            uav.infos.append(item) 
            re.append(item)
        
        #联邦学习聚合
        if self.Is_FL:
            #self.Federated_Learning()
            self.Federated_Learning_choice()
        return re

    def train_off_policy(self):
        #离线训练（有经验回放池）
        re=[]
        for uav in self.Agents:
            #串行计算
            item=uav.Trainer.learn_off_policy()
            item['score']=uav.score
            item['average_score']=uav.score
            item['step']=uav.Step

            item['energy_cost']=uav.energy_cost_total
            item['task_collect']=uav.task_collect
            item['Energy_Efficent']=uav.task_collect/(uav.energy_cost_total+0.001)
            item['UE_waiting_time']=0
            item['ALL_UEs_F']=0
            item['ALL_UEs_D']=0
            for ue in uav.UEs:
                item['ALL_UEs_D']+=ue.D_t 
                item['ALL_UEs_F']+=ue.F_t 
                item['UE_waiting_time']+=ue.Caculate_wait_time  #统计每一个ue的等待时间
            item['UE_waiting_time']=item['UE_waiting_time']/len(uav.UEs)   #平均等待时间
            #uav.infos.append(item) 
            re.append(item)
        return re
    
    def train_on_policy(self):
        #在线训练（没有经验回放池）
        re=[]
        for uav in self.Agents:
            item=uav.Trainer.learn_on_policy(uav.transition_dict)
            item['score']=uav.score
            item['average_score']=uav.score
            item['step']=uav.Step

            item['energy_cost']=uav.energy_cost_total
            item['task_collect']=uav.task_collect
            item['Energy_Efficent']=uav.task_collect/(uav.energy_cost_total+0.001)
            item['UE_waiting_time']=0
            for ue in uav.UEs:
                item['UE_waiting_time']+=ue.Caculate_wait_time  #统计每一个ue的等待时间
            item['UE_waiting_time']=item['UE_waiting_time']/len(uav.UEs)   #平均等待时间
            #uav.infos.append(item) 
            re.append(item)
        return re
    
    #通用型更新方法，适用于离线和在线策略
    def update(self):
        #离线训练（有经验回放池）
        re=[]
        for uav in self.Agents:
            #串行计算
            item=uav.Train_nn() #各自训练神经网络
            item['score']=uav.score
            item['average_score']=uav.score
            item['step']=uav.Step

            item['energy_cost']=uav.energy_cost_total
            item['task_collect']=uav.task_collect
            item['Energy_Efficent']=uav.task_collect/(uav.energy_cost_total+0.001)
            item['UE_waiting_time']=0
            for ue in uav.UEs:
                item['UE_waiting_time']+=ue.Caculate_wait_time  #统计每一个ue的等待时间
            item['UE_waiting_time']=item['UE_waiting_time']/(len(uav.UEs)+1)   #平均等待时间
            #uav.infos.append(item) 
            re.append(item)
        return re
    
    
    def store_experience(self,replay):
        #存放经验信息
        self.Trainer.Push_Replay(replay)
    
    def get_env_snapshot(self):
        """
        获取环境快照，用于轨迹记录分析
        
        返回:
            dict: 包含环境状态的字典
        """
        try:
            # 基本地图参数
            snapshot = {
                "map_info": {
                    "length": self.len,
                    "width": self.width,
                    "height": getattr(self, 'height', 50),  # 默认高度
                },
                "timestamp": time.time(),
            }
            
            # 建筑物信息（障碍物）
            buildings_info = []
            if hasattr(self, 'buildings') and self.buildings:
                for building in self.buildings:
                    try:
                        building_data = {
                            "x": float(getattr(building, 'position', getattr(building, 'x', 0))),
                            "y": float(getattr(building, 'position', getattr(building, 'y', 0))),
                            "radius": float(getattr(building, 'r', getattr(building, 'radius', 10))),
                            "type": "circular_obstacle"
                        }
                        # 处理 position 是 Loc 对象的情况
                        if hasattr(building, 'position') and hasattr(building.position, 'x'):
                            building_data["x"] = float(building.position.x)
                            building_data["y"] = float(building.position.y)
                        buildings_info.append(building_data)
                    except Exception as e:
                        # 跳过无法解析的建筑物
                        continue
            snapshot["buildings"] = buildings_info
            
            # IoT节点信息
            iot_info = []
            if hasattr(self, 'iot_nodes') and self.iot_nodes:
                for i, node in enumerate(self.iot_nodes):
                    try:
                        node_data = {
                            "id": i,
                            "x": float(node.x),
                            "y": float(node.y),
                            "z": float(getattr(node, 'z', 5.0))
                        }
                        iot_info.append(node_data)
                    except Exception as e:
                        continue
            snapshot["iot_nodes"] = iot_info
            
            # UAV相关参数（从第一个Agent获取，如果存在）
            uav_params = {}
            if hasattr(self, 'Agents') and len(self.Agents) > 0:
                uav = self.Agents[0]
                try:
                    uav_params = {
                        "R": getattr(uav, 'R', 50),  # 采集范围
                        "R_comm": getattr(uav, 'R_comm', 75),  # 通讯范围  
                        "visit_radius": getattr(uav, 'visit_radius', 30),  # 访问半径
                        "Steering_angle": getattr(uav, 'Steering_angle', 0.26) * 180 / 3.14159,  # 转弯角度（度）
                        "obstacle_clearance": getattr(uav, 'obstacle_clearance', 8),  # 障碍物间距
                        "sub_granularity": getattr(uav, 'sub_granularity', 12),  # 子目标粒度
                        "Max_V": getattr(uav, 'Max_V', 10),  # 最大速度
                        "Min_V": getattr(uav, 'Min_V', 5),   # 最小速度
                    }
                except Exception as e:
                    pass
            snapshot["uav_params"] = uav_params
            
            # 环境算法配置
            algo_config = {
                "voronoi_available": hasattr(self, 'voronoi_planner') and self.voronoi_planner is not None,
                "rrt_available": True,  # RRT通常总是可用的
                "clustering_enabled": True,  # 假设聚类功能启用
            }
            snapshot["algorithm_config"] = algo_config
            
            # 统计信息
            stats = {
                "total_buildings": len(buildings_info),
                "total_iot_nodes": len(iot_info),
                "total_agents": len(getattr(self, 'Agents', [])),
            }
            snapshot["statistics"] = stats
            
            return snapshot
            
        except Exception as e:
            # 返回最小化的快照，确保不会完全失败
            return {
                "map_info": {
                    "length": getattr(self, 'len', 500),
                    "width": getattr(self, 'width', 500),
                    "height": 50,
                },
                "buildings": [],
                "iot_nodes": [],
                "uav_params": {},
                "algorithm_config": {},
                "statistics": {"error": str(e)},
                "timestamp": time.time(),
            }
    
    # === 悬停点规划器接口方法 ===
    
    def get_buildings_for_planner(self):
        """为规划器提供建筑物信息"""
        return self.buildings
    
    def get_sensors_for_planner(self):
        """为规划器提供传感器信息"""
        return getattr(self, 'iot_nodes', [])
    
    def visualize_hover_points(self, hover_points):
        """可视化悬停点（简单实现）"""
        if not hover_points:
            return
        
        try:
            print(f"\n悬停点可视化:")
            for i, hover_point in enumerate(hover_points):
                pos = hover_point.position if hasattr(hover_point, 'position') else hover_point
                sensor_count = len(hover_point.covered_sensors) if hasattr(hover_point, 'covered_sensors') else 0
                print(f"  悬停点 {i+1}: 位置({pos[0]:.1f}, {pos[1]:.1f}) - 覆盖{sensor_count}个传感器")
                
        except Exception as e:
            print(f"可视化悬停点时出错: {e}")
    
    def get_environment_bounds(self):
        """获取环境边界信息"""
        return {
            'min_x': 0,
            'max_x': getattr(self, 'len', 500),
            'min_y': 0,
            'max_y': getattr(self, 'width', 500),
            'height': 50
        }
    
    def is_position_valid(self, position):
        """检查位置是否在环境边界内且不在建筑物内"""
        try:
            x, y = position[:2]
            
            # 检查边界
            bounds = self.get_environment_bounds()
            if not (bounds['min_x'] <= x <= bounds['max_x'] and 
                    bounds['min_y'] <= y <= bounds['max_y']):
                return False
            
            # 检查是否与建筑物冲突
            for building in self.buildings:
                if hasattr(building, 'position') and hasattr(building, '_R'):
                    dist = Eu_Loc_distance(Loc(x, y, 0), building.position)
                    if dist <= building._R:
                        return False
                        
            return True
            
        except Exception:
            return False
    
    def _perform_node_allocation(self, center_position):
        """执行多无人机节点分配（在UAV创建后调用）"""
        try:
            from utils.multi_uav_allocator import MultiUAVAllocator
            from utils.geodesic_distance import DistanceOracle
            
            print(f"[MultiUAV] 开始节点分配: {len(self.iot_nodes)} 个节点分配给 {self.num_UAV} 个UAV")
            
            # 从配置读取分配策略参数
            strategy = self._allocator_config.get('allocator_strategy', 'spatial_kmeans')
            cost_metric = self._allocator_config.get('allocator_cost_metric', 'time')
            workload_balance_lambda = float(self._allocator_config.get('allocator_workload_balance_lambda', 0.2))
            
            # 处理 geodesic_radius_limit（可能是字符串'None'）
            radius_limit_str = self._allocator_config.get('allocator_geodesic_radius_limit', 'None')
            geodesic_radius_limit = None if radius_limit_str == 'None' or radius_limit_str is None else float(radius_limit_str)
            
            # 处理 max_insert_edges
            max_edges_str = self._allocator_config.get('allocator_max_insert_edges', 'None')
            max_insert_edges = None if max_edges_str == 'None' or max_edges_str is None else int(max_edges_str)
            
            debug = self._allocator_config.get('allocator_debug', False)
            
            print(f"[MultiUAV] 分配策略: {strategy}")
            
            # 创建 DistanceOracle（复用，跨episode共享缓存）
            if strategy == 'geodesic_best_insertion':
                if not hasattr(self, 'distance_oracle') or self.distance_oracle is None:
                    # 从配置获取参数，如果没有则从UAV获取
                    obstacle_clearance = float(self._allocator_config.get('allocator_obstacle_clearance', 
                                               getattr(self.Agents[0], 'obstacle_clearance', 8.0)))
                    speed = float(self._allocator_config.get('allocator_speed',
                                  getattr(self.Agents[0], 'Max_V', 10.0)))
                    cache_file = self._allocator_config.get('allocator_distance_cache_file', 
                                                            'config/distance_cache.json')
                    
                    print(f"[MultiUAV] 创建DistanceOracle（将复用）:")
                    print(f"  代价度量: {cost_metric}")
                    print(f"  安全距离: {obstacle_clearance}m")
                    print(f"  飞行速度: {speed}m/s")
                    print(f"  缓存文件: {cache_file}")
                    print(f"  缓存大小: 50000")
                    
                    self.distance_oracle = DistanceOracle(
                        env=self,
                        cost_metric=cost_metric,
                        obstacle_clearance=obstacle_clearance,
                        speed=speed,
                        cache_size=50000,  # 大缓存以支持跨episode复用
                        debug=debug,
                        cache_file=cache_file
                    )
                    print(f"[MultiUAV] DistanceOracle创建完成（预加载缓存: {len(self.distance_oracle._cache)} 条记录）")
                else:
                    print(f"[MultiUAV] 复用现有DistanceOracle（缓存已有 {len(self.distance_oracle._cache)} 条记录）")
            
            # 创建分配器
            allocator = MultiUAVAllocator(
                num_uavs=self.num_UAV,
                strategy=strategy,
                random_seed=42,
                cost_metric=cost_metric,
                workload_balance_lambda=workload_balance_lambda,
                geodesic_radius_limit=geodesic_radius_limit,
                max_insert_edges=max_insert_edges,
                debug=debug
            )
            
            # 计算UAV起始位置
            uav_positions = [center_position for _ in range(self.num_UAV)]
            
            # 执行分配（传入distance_oracle以复用）
            if strategy == 'geodesic_best_insertion':
                self.uav_node_allocation = allocator.allocate_nodes(
                    self.iot_nodes,
                    uav_positions,
                    env=self,
                    distance_oracle=self.distance_oracle  # 复用
                )
            else:
                self.uav_node_allocation = allocator.allocate_nodes(
                    self.iot_nodes,
                    uav_positions
                )
            
            # 打印分配结果
            print(f"[MultiUAV] 节点分配完成:")
            for uav_id, node_indices in self.uav_node_allocation.items():
                print(f"  UAV {uav_id}: {len(node_indices)} 个节点")
                if node_indices:
                    allocated_nodes = [self.iot_nodes[i] for i in node_indices]
                    print(f"    节点位置范围: x=[{min(n.x for n in allocated_nodes):.1f}, {max(n.x for n in allocated_nodes):.1f}], "
                          f"y=[{min(n.y for n in allocated_nodes):.1f}, {max(n.y for n in allocated_nodes):.1f}]")
            
        except Exception as e:
            print(f"[MultiUAV] 节点分配失败: {e}")
            import traceback
            traceback.print_exc()
            # 如果分配失败，抛出异常（禁止回退）
            raise RuntimeError(f"节点分配失败: {e}") from e
