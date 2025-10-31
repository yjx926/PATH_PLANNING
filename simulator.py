'''
Author: younghow 1102708501@qq.com
Date: 2023-10-07 09:57:08
LastEditors: younghow 1102708501@qq.com
LastEditTime: 2023-11-07 10:04:03
FilePath: \\RLGF\\simulator.py
Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
'''
###simulator.py
##功能：所有类别的顶端控制器，实现各类别参数的调控，
##并通过参数的调控生成不同的工厂类
import time
from BaseClass.CalMod import *
from FactoryClass.EnvFactory import *
import sys
import numpy as np
#sys.path.append("E:\younghow\RLGF")
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
root=os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../')
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../config/')
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../Agents') 
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../BaseClass')
import csv 
import datetime
from BaseClass.BaseCNN import *
cur_time=datetime.datetime.now()
cur_time= cur_time.strftime('%m_%d_%Y(%H_%M_%S)')
import random

# 导入轨迹记录器
try:
    from utils.trajectory_logger import TrajectoryLogger
    TRAJECTORY_LOGGING_AVAILABLE = True
except ImportError:
    TRAJECTORY_LOGGING_AVAILABLE = False
    print("[Warning] TrajectoryLogger not available")

# 导入悬停点规划器
try:
    from utils.hover_point_planner import HoverPointPlanner
    from utils.sensor_interface import SensorDataManager
    HOVER_PLANNER_AVAILABLE = True
except ImportError:
    HOVER_PLANNER_AVAILABLE = False
    print("[Warning] HoverPointPlanner not available")
# 设置全局随机种子，可以使用任何整数作为种子值
seed_value = 41  # 这里使用42作为种子值，您可以选择任何整数
random.seed(seed_value)

os.environ['PYTHONHASHSEED'] = str(seed_value)
np.random.seed(seed_value)
torch.manual_seed(seed_value)
torch.cuda.manual_seed(seed_value)
torch.cuda.manual_seed_all(seed_value)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

#设置所有随机数种子
    

class simulator():
    def __init__(self) -> None:
        print("[Debug] Simulator __init__ started")
        #DQN训练相关参数(默认)
        self.TARGET_UPDATE = 10   #Q网络更新周期
        self.num_episodes = 150000  #训练周期长度
        self.print_every = 10 #训练记录周期
        self.min_eps = 0.1   #最小贪心概率
        self.max_eps_episode =1000  #最大贪心次数
        self.EnvFactory=EnvFactory()  #实例化工厂类
        self.epoch=0      #当前训练轮数
        self.env=None           #实例化环境
        self.result_path='logs/score_%s.csv' %cur_time
        self.CsvWriter=None   #csv写入类
        self.Max_score=-9999999999  #记录最高得分
        # 训练过程中的loss历史（每episode一个）
        self.loss_history=[]

        #CUDA配置检测
        import torch
        self.use_cuda = torch.cuda.is_available()
        if self.use_cuda:
            self.device = torch.device("cuda")
            print(f"CUDA enabled: Using {torch.cuda.get_device_name(0)}")
            print(f"CUDA device count: {torch.cuda.device_count()}")
        else:
            self.device = torch.device("cpu")
            print("CUDA not available: Using CPU")

        #仿真模拟控制器信号
        self.stat=1   #1:开始 2：暂停 3：停止

        #自动载入配置文件，进行初始化
        self.Init_From_XML()

        #训练结果记录模块初始化
        self.Init_Record_Mod()

        self.infos=[]   #训练的反馈列表
        #执行时间统计
        self.executed_time=0
        
        # 轨迹记录相关配置（从UAV配置读取）
        self._init_trajectory_logging_config()
        self.current_trajectory_logger = None  # 当前活跃的记录器实例
        

    def Init_Record_Mod(self):
        #初始化训练记录模块
        try:
            file=open(self.result_path,'a+',newline="")
            self.CsvWriter=csv.writer(file)
            self.CsvWriter.writerow(["sum_Episode","Episode"," Score"," Avg.Score","eps-greedy","success","failed","meet_threaten",'loss','step','avg_trainning_time','avg_testing_time','total_time'])
        except Exception as e:
            print(e)
    
    def _init_trajectory_logging_config(self):
        """
        从UAV配置中初始化轨迹记录配置
        """
        # 默认配置
        self.trajectory_logging_enabled = False
        self.target_logging_episode = 1000
        self.trajectory_output_dir = "outputs/trajectory_analysis"
        
        try:
            # 从环境中的第一个UAV获取轨迹记录配置
            if (self.env is not None and 
                hasattr(self.env, 'Agents') and 
                len(self.env.Agents) > 0):
                
                uav = self.env.Agents[0]
                if hasattr(uav, 'logging_enabled'):
                    self.trajectory_logging_enabled = uav.logging_enabled
                    self.target_logging_episode = uav.target_episode
                    self.trajectory_output_dir = uav.trajectory_output_dir
                    
                    print(f"[Trajectory Config] Loaded from UAV: enabled={self.trajectory_logging_enabled}, "
                          f"target_episode={self.target_logging_episode}, output_dir={self.trajectory_output_dir}")
                else:
                    print("[Trajectory Config] UAV trajectory logging attributes not found, using defaults")
            else:
                print("[Trajectory Config] No UAV found, using default configuration")
                
        except Exception as e:
            print(f"[Trajectory Config Error] Failed to load UAV config: {e}, using defaults")
    
    def Init_From_XML(self,XML_path=root+'/config/PathPlan_City.xml'):
        #根据配置文件初始化模拟器参数,根据工厂类生成 env类
        try:
            print(f"Loading configuration from: {XML_path}")
            config_dict=XML2Dict(XML_path)   #解析xml文件
            if config_dict!=None: 
                config_dict=config_dict.get('simulator')
                if config_dict == None:
                    print("Error: 'simulator' section not found in XML config")
                    return None
                    
                self.record_epo=int(config_dict.get('record_epo'))
                self.num_episodes=int(config_dict.get('num_episodes'))
                self.max_eps_episode=float(config_dict.get('max_eps_episode'))
                self.min_eps=float(config_dict.get('min_eps'))
                self.num_episodes=int(config_dict.get('num_episodes'))
                self.TARGET_UPDATE=int(config_dict.get('TARGET_UPDATE'))
                # #记录存放路径
                # if config_dict.get('record_path')!= None:
                #     self.result_path=config_dict.get('record_path')

                #创建环境类
                env_dict=config_dict.get('env')
                if env_dict == None:
                    print("Error: 'env' section not found in XML config")
                    return None
                    
                print("Creating environment with EnvFactory...")
                self.env=self.EnvFactory.Create_Env(env_dict)
                if self.env == None:
                    print("Error: Failed to create environment object")
                    return None
                else:
                    print("Environment created successfully")
                    # 绘制一次环境与UE分布快照 (暂时注释掉，方法不存在)
                    # try:
                    #     self.Plot_Env_UEs(out_path='logs/ue_map.png', show=False)
                    # except Exception as e:
                    #     print(f"[Plot UE warn] {e}")
        except Exception as e:
            print(f"Error in Init_From_XML: {e}")
            print(f"Exception details: {e.args}")
            return None

    def StartAndTrain(self,flag=0):
        #开始仿真模拟，并同步进行训练
        #输入参数：
        #       flag    ：      训练方式，0：随机重置环境   1：根据配置文件配置
        
        # 检查环境是否成功创建
        if self.env is None:
            print("Error: Environment not initialized. Cannot start training.")
            return
            
        # while self.epoch<self.num_episodes:
        #     if self.stat==2:
        #         continue   #暂停
        #     elif self.stat==3:
        #         return      #停止训练与模拟
        #     elif self.stat==1:
        #         if flag==0:
        #             self.epoch+=1
        #             eps_rate=self.epsilon_annealing()       #获取贪心概率
        #             info=self.env.run_eposide(eps_rate)   #计算机随机生成场景进行训练
        #             self.epoch+=1
        #             self.record(info)   #将记录写入文件中
        #             if self.epoch%self.print_every==0:
        #                 #在控制台输出并保存训练信息
        #                 print(info)
        #                 self.record(info)
        #         else:
        #             self.env.run_XML_scene()   #根据现有的场景进行训练

        #带进度条的训练
        for i in range(10):
            with tqdm(total=int(self.num_episodes / 10), desc='Iteration %d' % i) as pbar:
                for i_episode in range(int(self.num_episodes / 10)):
                    if self.stat==2:
                        continue   #暂停
                    elif self.stat==3: 
                        return      #停止训练与模拟
                    elif self.stat==1: 
                        if flag==0:
                            self.epoch+=1
                            
                            # 轨迹记录逻辑：检查是否为目标周期
                            self._handle_trajectory_logging(self.epoch)
                            
                            # 悬停点规划逻辑：初始化和规划
                            self._handle_hover_point_planning(self.epoch)
                            
                            eps_rate=self.epsilon_annealing()       #获取贪心概率
                            epside_start=time.time()
                            info=self.env.run_eposide(eps_rate)   #计算机随机生成场景进行训练
                            epside_end=time.time()
                            self.executed_time+=(epside_end-epside_start)
                            self.infos.append(info)    #添加反馈列表
                            
                            # 轨迹记录清理：episode结束后处理
                            self._finalize_trajectory_logging(self.epoch)
                            if self.Max_score<info['average_score']:
                                self.Max_score=info['average_score']
                            self.record_list()  #对缓存列表进行统计
                            # 记录本episode的loss到内存
                            try:
                                loss_ep = info.get('loss', 0)
                                if not isinstance(loss_ep, (int, float)):
                                    loss_ep = float(loss_ep)
                                self.loss_history.append(loss_ep)
                            except Exception:
                                self.loss_history.append(0.0)
                        else:
                            self.env.run_XML_scene()   #根据现有的场景进行训练


                        # loss=0
                        # if type(info['loss'])!=int:
                        #     loss=info['loss'].item()
                        #更新进度条
                        if (i_episode + 1) % 2 == 0:
                            pbar.set_postfix({
                                'episode': '%d' % (self.num_episodes / 10 * i + i_episode + 1),
                                'MAX return': '%.3f' % self.Max_score,
                                'return': '%.3f' % info['average_score'],
                                'loss': '%.3f' % info['loss'],
                                'steps': '%.0f' % info['step'],
                                'success': '%d' % info['success']
                            })
                        pbar.update(1)

        # 训练完成后绘制loss曲线（不依赖CSV）
        try:
            self.Plot_Loss()
        except Exception as e:
            print(f"[Plot warn] {e}")

    def epsilon_annealing(self):
        #返回贪心概率
        slope = (self.min_eps - 1.0) / (self.max_eps_episode+0.1)
        ret_eps = max(slope * self.epoch + 1.0, self.min_eps)
        return ret_eps        

    def Update_target(self):
        #更新双网络结构的网络参数
        if self.env is not None and hasattr(self.env, 'Trainer'):
            self.env.Trainer.hard_update()
        else:
            print("Warning: Environment or Trainer not available for target update")

    def record_list(self):
        sum_epoch=score=average_score=eps=success=lose=meet_threaten=loss=step=0
        # list_len=len(self.infos)
        # if self.infos!=[]:
        #     for line in self.infos:
        #         sum_epoch+=line['sum_epoch']
        #         score+=line['score']
        #         average_score+=line['average_score']  
        #         eps+=line['eps']
        #         success+=line['success']
        #         lose+=line['lose']
        #         meet_threaten+=line['meet_threaten']
        #         loss+=abs(line['loss'])   #loss的绝对值
        #         # step+=line['step']
        #         step+=0
        #     self.CsvWriter.writerow([sum_epoch/list_len,self.epoch,score/list_len,average_score/list_len,eps/list_len,success/list_len,lose/list_len,meet_threaten/list_len,loss/list_len,step/list_len])
        self.infos=[]  #清空列表
        traing_time=0
        testing_time=0
        # 检查环境是否初始化
        if self.env is None or not hasattr(self.env, 'Agents') or len(self.env.Agents) == 0:
            print("Warning: Environment or Agents not properly initialized")
            traing_time = 0
            testing_time = 0
        else:
            for uav in self.env.Agents:
                if hasattr(uav, 'Train_time'):
                    traing_time+=uav.Train_time
                if hasattr(uav, 'Testing_time'):
                    testing_time+=uav.Testing_time
            if len(self.env.Agents) > 0:
                traing_time=traing_time/len(self.env.Agents)
                testing_time=testing_time/len(self.env.Agents)
        self.CsvWriter.writerow([sum_epoch,self.epoch,score,average_score,eps,success,lose,meet_threaten,loss,step,traing_time,testing_time,self.executed_time])

    def record(self,info=None):
        #将运行结果进行记录
        if info!=None:
            self.CsvWriter.writerow([info['sum_epoch'],self.epoch,info['score'],info['average_score'],info['eps'],info['success'],info['lose'],info['meet_threaten'],info['loss']])

    def Sim(self):
        #根据场景配置文件进行仿真模拟
        pass
    def Reset_Env(self):
        #随机重置训练环境
        pass 
    def Reset_Env_XML(self):
        #根据XML重置训练环境
        pass
    #设置单次训练批量大小 
    def Set_Batch_Size(self,bath_size): 
        self.BATCH_SIZE=bath_size
    #设置DQN的折扣率
    def Set_Gamma(self, gamma):
        self.gamma = gamma
    #设置训练学习率
    def Set_Learning_Rate(self, learning_rate):
        self.LEARNING_RATE = learning_rate
    #设置target网络更新周期
    def Set_Target_Update(self, target_update):
        self.TARGET_UPDATE = target_update
    #设置训练周期长度
    def Set_Num_Episodes(self, num_episodes):
        self.num_episodes = num_episodes
    #设置训练记录周期间隔
    def Set_Print_Every(self, print_every):
        self.print_every = print_every
    #设置最小贪心概率 
    def Set_Min_Eps(self, min_eps):
        self.min_eps = min_eps
    #设置最大贪心次数
    def Set_Max_Eps_Episode(self, max_eps_episode):
        self.max_eps_episode = max_eps_episode
    #设置状态空间大小
    def Set_Space_Dim(self, space_dim):
        self.space_dim = space_dim
    #设置动作空间大小
    def Set_Action_Dim(self, action_dim):
        self.action_dim = action_dim
    
    def _handle_trajectory_logging(self, current_episode):
        """
        处理轨迹记录的启动逻辑
        
        参数:
            current_episode: 当前训练周期号
        """
        if not self.trajectory_logging_enabled or not TRAJECTORY_LOGGING_AVAILABLE:
            return
            
        # 检查是否为目标记录周期
        if current_episode == self.target_logging_episode:
            try:
                print(f"[Trajectory] Starting trajectory logging for episode {current_episode}")
                
                # 创建轨迹记录器
                self.current_trajectory_logger = TrajectoryLogger(
                    self.trajectory_output_dir, 
                    current_episode
                )
                
                # 注入到环境中的所有UAV
                if self.env is not None and hasattr(self.env, 'Agents'):
                    for uav in self.env.Agents:
                        if hasattr(uav, 'attach_logger'):
                            uav.attach_logger(self.current_trajectory_logger)
                            uav.set_current_episode(current_episode)
                            print(f"[Trajectory] Logger attached to UAV {getattr(uav, 'j', 'unknown')}")
                        
            except Exception as e:
                print(f"[Trajectory Error] Failed to start trajectory logging: {e}")
                self.current_trajectory_logger = None
    
    def _finalize_trajectory_logging(self, current_episode):
        """
        处理轨迹记录的清理逻辑
        
        参数:
            current_episode: 当前训练周期号
        """
        if not self.trajectory_logging_enabled or not TRAJECTORY_LOGGING_AVAILABLE:
            return
            
        # 检查是否需要结束记录
        if current_episode == self.target_logging_episode and self.current_trajectory_logger is not None:
            try:
                print(f"[Trajectory] Finalizing trajectory logging for episode {current_episode}")
                
                # 从所有UAV分离记录器
                if self.env is not None and hasattr(self.env, 'Agents'):
                    for uav in self.env.Agents:
                        if hasattr(uav, 'detach_logger'):
                            uav.detach_logger()
                            print(f"[Trajectory] Logger detached from UAV {getattr(uav, 'j', 'unknown')}")
                
                # 清理记录器实例
                self.current_trajectory_logger = None
                print(f"[Trajectory] Trajectory logging completed for episode {current_episode}")
                
            except Exception as e:
                print(f"[Trajectory Error] Failed to finalize trajectory logging: {e}")
                
        
    def Plot_Loss(self):
        if len(self.loss_history)==0:
            print('[Plot] no loss history recorded.')
            return
        os.makedirs('logs', exist_ok=True)
        x = list(range(1, len(self.loss_history)+1))
        plt.figure(figsize=(10,5))
        plt.plot(x, self.loss_history, label='loss', color='tab:red', alpha=0.8)
        plt.xlabel('Episode')
        plt.ylabel('Loss')
        plt.title('Training Loss Curve')
        plt.legend()
        plt.tight_layout()
        ts = datetime.datetime.now().strftime('%m%d_%H%M%S')
        out_path = f'logs/loss_curve_{ts}.png'
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f'[Plot] saved loss curve to {out_path}')

    def _handle_hover_point_planning(self, current_episode):
        """
        处理悬停点规划逻辑
        Args:
            current_episode: 当前训练周期号
        """
        
        if not HOVER_PLANNER_AVAILABLE:
            return
        
        try:
            # 确保所有UAV都初始化了悬停点规划器
            for uav in self.env.Agents:
                if hasattr(uav, 'hover_planning_enabled') and uav.hover_planning_enabled:
                    # 如果规划器未初始化，进行初始化
                    if not hasattr(uav, 'hover_planner') or uav.hover_planner is None:
                        print(f"[HoverPlanning] Initializing hover planner for UAV {getattr(uav, 'j', 'unknown')}")
                        uav.initialize_hover_planner()
                    
                    # 在episode开始时规划悬停点
                    if current_episode == 1 or current_episode % 1000 == 0:  # 每100个episode重新规划一次
                        print(f"[HoverPlanning] Planning hover points for episode {current_episode}")
                        
                        # 使用UE-based规划系统（贪婪聚类 + TSP + 悬停点优化）
                        visit_order_file = f"data/visit_order_uav_{getattr(uav, 'j', 'unknown')}.json"
                        uav.build_ue_visit_order(visit_order_file)
                        
                        print(f"[HoverPlanning] UE-based planning completed for UAV {getattr(uav, 'j', 'unknown')}")
                        
                        # 可视化悬停点（如果有的话）
                        if hasattr(uav, 'hover_plan') and uav.hover_plan:
                            if hasattr(self.env, 'visualize_hover_points'):
                                # 转换hover_plan格式为可视化格式
                                hover_points_for_viz = []
                                for hp_data in uav.hover_plan:
                                    hover_points_for_viz.append({
                                        'position': hp_data['hover_point'],
                                        'covered_sensors': len(hp_data['ue_indices']),
                                        'cluster_id': hp_data['cluster_id']
                                    })
                                self.env.visualize_hover_points(hover_points_for_viz)
                                
        except Exception as e:
            print(f"[HoverPlanning Error] Failed to handle hover point planning: {e}")

if __name__=="__main__":
    try:
        print("[Debug] Starting simulator...")
        sim=simulator()
        print(f"[Debug] Simulator created, env: {sim.env}")
        
        if sim.env is None:
            print("[Error] Environment is None, cannot start training")
            exit(1)
            
        print("[Debug] Starting training...")
        sim.StartAndTrain()
        print("[Debug] Training completed")
    except Exception as e:
        print(f"[Error] Exception in main: {e}")
        import traceback
        traceback.print_exc()