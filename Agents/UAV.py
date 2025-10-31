import time
from BaseClass.BaseAgent import *
from BaseClass.CalMod import *
from BaseClass.BaseCNN import *
from PathPlan.RRT import *
try:
    from PathPlan.VoronoiPlanner import VoronoiPathPlanner
    VORONOI_AVAILABLE = True
except ImportError:
    VORONOI_AVAILABLE = False
from GN import *
import random
import csv
import copy
import os
import json
from typing import List, Dict, Any, Tuple
root=os.path.dirname(os.path.abspath(__file__)) #当前根目录
from  torch.autograd import Variable 
try:
    from utils.hover_point_planner import HoverPointPlanner
    from utils.sensor_interface import SensorDataManager
    HOVER_PLANNER_AVAILABLE = True
except ImportError:
    HOVER_PLANNER_AVAILABLE = False
    print("警告: 悬停点规划模块不可用") 
class UAV(BaseAgent):
    def __init__(self,param:dict,env=None) -> None:
        #初始化
        #输入参数：
        #       param   :   初始化参数字典
        super().__init__(param)   #初始化基类
        #自定义附加参数添加在如下地方：
        self.param=param  #保存初始化参数信息
        #UAV特有属性
        self.name=param.get("name")  #无人机名称
        self.j=param.get("j")  #无人机编号
        self.V_vector=Loc(0,0,0)  #速度矢量
        self.Min_V=int(param.get("Min_V"))   #最小速度
        self.Max_V=int(param.get("Max_V"))   #最大速度
        self.Steering_angle=float(param.get("Steering_angle"))/180*math.pi   #最大转向角
        self.V=self.Calc_V()     #计算速度大小
        #原实验设置
        self.R=int(param.get("R"))+0.5*self.j   #计算范围
        self.R_comm=int(param.get("R_comm"))+0.75*self.j   #通讯范围
        self.ac=int(param.get("Acceration"))+0.25*self.j   #加速度大小
        self.Max_Step=int(param.get("Max_Step"))   #最大步长
        self.Step=0
        self.f_max=float(param.get("f_max"))+0.1*self.j   #时钟频率

        #UAV动作空间
        self.act=[
            [self.ac,0],[self.ac,0.25*math.pi],[self.ac,0.5*math.pi],[self.ac,0.75*math.pi],[self.ac,math.pi],[self.ac,1.25*math.pi],[self.ac,1.5*math.pi],[self.ac,1.75*math.pi] ,
            [0,0],
            [0.5*self.ac,0],[0.5*self.ac,0.25*math.pi],[0.5*self.ac,0.5*math.pi],[0.5*self.ac,0.75*math.pi],[0.5*self.ac,math.pi],[0.5*self.ac,1.25*math.pi],[0.5*self.ac,1.5*math.pi],[0.5*self.ac,1.75*math.pi]      
                ]             
        self.path=[]  #路径点
        self.V_record=[]  #记录速度大小
        self.R_record=[]  #记录奖励大小
        self.Trainer=None
        #读取能耗参数
        Power_param=param.get("Power_param")
        #飞行能耗参数
        Fly_power=Power_param.get("Fly_power")
        self.P_i=float(Fly_power.get("P_i"))
        self.v_0=float(Fly_power.get("v_0"))
        self.d_0=float(Fly_power.get("d_0"))
        self.rho=float(Fly_power.get("rho"))
        self.s=float(Fly_power.get("s"))
        self.A=float(Fly_power.get("A"))+0.03*self.j
        self.P_b=float(Fly_power.get("P_b"))
        self.F_b=float(Fly_power.get("F_b"))
        self.xi=0.8+0.02*self.j   #异构参数
        self.P_fly=self.Calc_Fly_Power()  #计算得到飞行功率
        #通讯能耗
        self.Communication_power=float(Power_param.get("Communication_power"))
        #UEs配置参数
        self.UEs_param=param.get("UEs_param")
        #样本集合
        self.transition_dict= {'states': [], 'actions': [], 'next_states': [], 'rewards': [], 'dones': []}
        self.env=env  #设置所处的环境
        #构建状态图层
        self.Min_dis=self.R  #最小距离障碍物的距离
        #训练数据记录
        self.CsvWriter=None
        self.infos=[]   #训练的反馈列表
        self.Init_Record_Mod()
        #目标点 - 将在运行时动态设置为当前悬停点
        self.goal=None  # 不再使用固定的最终目标点
        #数据收集情况
        self.data_num=0

        #无人机执行UE的任务卸载
        #构造UEs
        self.UEs=[]
        self.Covered_UEs=[]
        self.comm_UEs=[]
        self.num_covered_ue=0    #覆盖的可收集ue数目
        self.num_comm_ue=0    # 通讯范围中的可收集ue数目
        # 如果环境提供了 iot_nodes，则优先使用这些节点作为UE位置
        if hasattr(self.env, 'iot_nodes') and isinstance(self.env.iot_nodes, list) and len(self.env.iot_nodes) > 0:
            # 检查是否有节点分配信息
            if hasattr(self.env, 'uav_node_allocation') and self.env.uav_node_allocation:
                # 使用分配给当前UAV的节点
                allocated_node_indices = self.env.uav_node_allocation.get(self.j, [])
                allocated_nodes = [self.env.iot_nodes[i] for i in allocated_node_indices]
                print(f"[UAV {self.j}] 使用分配的节点: {len(allocated_nodes)} 个节点")
                self.num_UEs = len(allocated_nodes)
                nodes_to_use = allocated_nodes
            else:
                # 没有分配信息，使用所有节点
                print(f"[UAV {self.j}] 使用所有节点: {len(self.env.iot_nodes)} 个节点")
                self.num_UEs = len(self.env.iot_nodes)
                nodes_to_use = self.env.iot_nodes
            
            # 使用节点配置创建UE
            for i in range(self.num_UEs):
                param_ue=copy.copy(self.UEs_param)
                param_ue['uav']=self
                param_ue['position']=nodes_to_use[i]
                # 生成数据量 (10-50 Mbits)
                data_size = random.uniform(10, 50)
                param_ue['data_size'] = data_size
                ue_obj=None
                try:
                    ue_obj=self.env.AgentFactory.Create_Agent(param_ue)
                except Exception as e:
                    ue_obj=None
                if ue_obj is None:
                    class _DummyUE:
                        def __init__(self, pos: Loc, data_size: float = None, ue_id: int = None):
                            self.position = Loc(pos.x, pos.y, 0)
                            self.flag = 0
                            self.Now_covered = 0
                            self.Is_covered = 0
                            self.D_t = 0
                            self.F_t = 0
                            self.trans_rate = 0
                            self.F = 1
                            self.D = 1
                            self.Max_D = 1
                            self.Caculate_wait_time = 0
                            # 添加id属性
                            if ue_id is None:
                                self.id = id(self)  # 使用对象内存地址作为唯一标识
                            else:
                                self.id = ue_id
                            # 添加数据量属性 (10-50 Mbits)
                            if data_size is None:
                                self.data_size = random.uniform(10, 50)  # 10-50 Mbits
                            else:
                                self.data_size = data_size
                        def run(self):
                            return
                        def trans(self):
                            return 0
                        def Calc_task(self, cycles):
                            return 0
                    ue_obj=_DummyUE(param_ue['position'], param_ue.get('data_size'), param_ue.get('id', i))
                self.UEs.append(ue_obj)
        else:
            # IoT节点未加载，无法创建UE
            error_msg = f"[UAV {self.j}] ERROR: 环境中没有IoT节点数据\n"
            error_msg += f"self.env.iot_nodes不存在或为空\n"
            error_msg += f"请确保config/iot_nodes.xml文件存在且格式正确\n"
            error_msg += f"可运行以下命令生成或验证:\n"
            error_msg += f"  python utils/generate_iot_nodes.py --num-nodes 60\n"
            error_msg += f"  python utils/generate_iot_nodes.py --validate-only"
            raise RuntimeError(error_msg)

        self.Closed_UEs=[]   #附近可用的目标ue
        self.energy_cost_total=0   #总消耗能量
        self.task_collect=0  #总收集任务量
        self.task_executed=0  #处理的任务总量
        self.energy_efficient=0  #能效指标
        self.cover_rate=0        #覆盖率指标
        self.ue_waiting_time=0   #累计等待时间指标
        self.sum_KL=[]     #与其他UAV决策模型的KL散度之和，每决策一次就在原基础上增加

        #DSN训练器       
        self.DSNs_param=param.get("DSNs_param")   #DSNs配置参数
        self.step_skill_max=int(self.DSNs_param.get("step_skill_max"))   #单个技能的最大原子动作序列长度
        self.DSN_num=int(self.DSNs_param.get("DSN_num"))
        self.DSN_gamma=float(self.DSNs_param.get("DSN_gamma"))  #技能奖励折扣
        self.DSN_Trainer=[] 
        self.DSNs=[] 
        #self.Load_DSN()  #载入DSN训练器
        #DFRL训练所需参数
        self.DFRL_param=param.get("DFRL_param")   #DFRL配置参数
        self.update_rate=float(self.DFRL_param.get("update_rate"))   #更新率配置参数
        self.Top_G=int(self.DFRL_param.get("Top_G"))   #聚合前G个模型参数
        #技能4所需状态
        self.area_time=np.zeros((1,1,1,25))  #统计在九宫格每个区域的停留时间
        self.area_task=np.zeros((1,1,1,25))  #统计在九宫格每个区域采集任务数目的时间

        #最大覆盖贪心策略
        self.route=[[250,150],[150,150],[150,450],[50,450],[50,50],[450,50],[450,450],[250,450],[250,350],[350,350],[350,150],[250,250]]  #巡逻环路
        self.goal_ind=0
        #其他测试的SPN
        self.SPNs=[]
        #self.Load_SPN()
        #训练时间与测试时间统计
        self.Train_time=0
        self.Testing_time=0
        #每个时隙采用的函数名
        self.update_function_name=param.get("update_function_name")
        self.update_function= getattr(self,self.update_function_name)  
        #状态空间生成的函数
        self.state_function_name=param.get("state_function_name")
        self.state_function= getattr(self,self.state_function_name)
        #用于目标点搜索的参数 - 将在运行时动态设置为当前悬停点
        self.goal=None  # 不再使用固定的最终目标点
        #数据收集情况
        self.data_num=0
        #Astar算法模块
        self.sub_granularity=int(param.get("sub_granularity"))# 子任务粒度

        # 障碍安全间距（m），用于半径膨胀与切线/圆弧绕行
        try:
            self.obstacle_clearance = float(param.get("obstacle_clearance", 8))
        except Exception:
            self.obstacle_clearance = 8.0
        self.map_granularity=int(param.get("map_granularity")) # 任务栅格粒度
        #self.granularity=1 # 粒度调整
        self.Planner=RRTPlanner(self.env)  #RRT算法
        self.sub_goals=[]  #拆分的子目标集合
        self.APF_Enabled=int(param.get("APF_Enabled"))  #是否支持APF方法
        # UE访问任务（依次访问每个UE）
        self.visit_radius = float(param.get('visit_radius', 30))  # 访问UE的判定半径（米），从配置读取
        self.ue_visit_order = []  # UE访问顺序（索引列表）
        self.current_ue_ptr = 0   # 当前访问到的UE索引指针
        #生成子任务 - 延迟到reset时进行，避免初始化时环境未准备好
        # _,path=self.Cal_SubTask(self.goal)
        #训练统计数据，存放到数据库中
        self.total_score=0   #整个任务的得分
        self.Train_start=time.time()  #训练开始的时间
        self.Train_pointcut=time.time()  #统计切点的时间
        self.path_len=0     #当前航线的长度
        self.Train_epoch=0   #当前迭代次数
        self.reach_goal=0  #是否到达目标点
        # 延迟初始化，避免在UAV创建时环境未准备好
        self.start2goal=0  #记录目标点与起点的距离
        self.len_Astar=0    #调用Astar算法得到的航线长度。

        # 节点采集相关属性
        self.iot_nodes = []  # IoT节点列表
        self.clustering_result = []  # 聚类结果
        self.collected_nodes = set()  # 已采集的节点集合
        self.current_cluster_index = 0  # 当前目标聚类索引
        self.collection_enabled = True  # 是否启用节点采集
        self.collection_reward = 10  # 采集节点的奖励值
        self.cluster_completion_reward = 50  # 完成一个聚类的奖励值

        # 轨迹记录相关属性（从配置文件读取）
        trajectory_logging_config = param.get("trajectory_logging", {})
        self.trajectory_logger = None  # 轨迹记录器实例
        self.logging_enabled = trajectory_logging_config.get("enabled", "false").lower() == "true"   # 从配置读取
        self.current_episode = 0       # 当前周期号
        self.target_episode = int(trajectory_logging_config.get("target_episode", 500))     # 从配置读取目标周期
        self.trajectory_output_dir = trajectory_logging_config.get("output_dir", "outputs/trajectory_analysis")  # 从配置读取输出目录
        self._step_counter = 0         # 步骤计数器（用于记录）
        
        # 路径规划方法追踪
        self._last_planning_method = "unknown"  # 记录上次使用的路径规划方法
        self._last_decision_step = 0           # 记录上次决策的步数
        
        # 悬停点规划相关属性（从配置文件读取）
        hover_planning_config = param.get("hover_point_planning", {})
        self.hover_planner = None  # 悬停点规划器实例
        self.hover_planning_enabled = hover_planning_config.get("enabled", "false").lower() == "true"
        self.sensor_data_manager = None  # 传感器数据管理器
        self.current_hover_points = []  # 当前规划的悬停点列表
        self.current_hover_index = 0  # 当前目标悬停点索引
        self.hover_planning_config = hover_planning_config  # 保存规划配置



    
    def _point_to_line_distance(self, point, line_start, line_end):
        """计算点到线段的距离"""
        # 使用点到线段的最短距离公式
        A = point.x - line_start.x
        B = point.y - line_start.y
        C = line_end.x - line_start.x
        D = line_end.y - line_start.y
        
        dot = A * C + B * D
        len_sq = C * C + D * D
        
        if len_sq == 0:
            return math.sqrt(A * A + B * B)
        
        param = dot / len_sq
        
        if param < 0:
            xx = line_start.x
            yy = line_start.y
        elif param > 1:
            xx = line_end.x
            yy = line_end.y
        else:
            xx = line_start.x + param * C
            yy = line_start.y + param * D
        
        dx = point.x - xx
        dy = point.y - yy
        return math.sqrt(dx * dx + dy * dy)


    def Cal_SubTask_Dynamic(self,goal,Loc):
        #动态预测环境下的子任务划分
        pass

    # ================= Tangent-based obstacle avoidance helpers =================
    def _distance(self, a: Loc, b: Loc) -> float:
        try:
            return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2)
        except Exception:
            return 0.0

    def _get_inflated_circles(self):
        circles = []
        try:
            if hasattr(self.env, 'buildings') and self.env.buildings is not None:
                for bd in self.env.buildings:
                    try:
                        # 兼容多种建筑数据结构
                        if hasattr(bd, 'position'):
                            c = bd.position
                        elif hasattr(bd, 'center'):
                            c = bd.center
                        else:
                            c = None

                        r = None
                        for name in ['radius', 'r', '_R', 'R']:
                            if hasattr(bd, name):
                                r = float(getattr(bd, name))
                                break
                        if r is None:
                            continue
                        if c is None:
                            continue
                        circles.append((c, r + self.obstacle_clearance))
                    except Exception:
                        continue
        except Exception:
            pass
        return circles

    def _get_original_circles(self):
        """获取原始障碍物（不膨胀）"""
        circles = []
        try:
            if hasattr(self.env, 'buildings') and self.env.buildings is not None:
                for bd in self.env.buildings:
                    try:
                        # 兼容多种建筑数据结构
                        if hasattr(bd, 'position'):
                            c = bd.position
                        elif hasattr(bd, 'center'):
                            c = bd.center
                        else:
                            c = None

                        r = None
                        for name in ['radius', 'r', '_R', 'R']:
                            if hasattr(bd, name):
                                r = float(getattr(bd, name))
                                break
                        if r is None:
                            continue
                        if c is None:
                            continue
                        circles.append((c, r))  # 使用原始半径，不膨胀
                    except Exception:
                        continue
        except Exception:
            pass
        return circles

    def _line_circle_intersects(self, a: Loc, b: Loc, center: Loc, radius: float) -> bool:
        # 点到线段的最短距离是否小于半径（且垂足在线段上）
        ax, ay, bx, by, cx, cy = a.x, a.y, b.x, b.y, center.x, center.y
        abx, aby = bx-ax, by-ay
        acx, acy = cx-ax, cy-ay
        ab_len2 = abx*abx + aby*aby
        if ab_len2 == 0:
            return self._distance(a, center) < radius
        t = (acx*abx + acy*aby) / ab_len2
        t = max(0.0, min(1.0, t))
        px, py = ax + t*abx, ay + t*aby
        dx, dy = px - cx, py - cy
        return (dx*dx + dy*dy) < (radius*radius)

    def _is_segment_clear(self, a: Loc, b: Loc, circles) -> bool:
        try:
            for (c, r) in circles:
                if self._line_circle_intersects(a, b, c, r):
                    return False
            return True
        except Exception:
            return True

    def _point_circle_tangents(self, p: Loc, center: Loc, radius: float):
        # 返回点p到圆的两切点（点需在圆外）。若无效返回空列表
        dx, dy = p.x - center.x, p.y - center.y
        d2 = dx*dx + dy*dy
        d = math.sqrt(d2)
        if d <= radius + 1e-6:
            return []
        # 角度
        base = math.atan2(dy, dx)
        alpha = math.acos(radius / d)
        t1 = base + alpha
        t2 = base - alpha
        p1 = Loc(center.x + radius*math.cos(t1), center.y + radius*math.sin(t1), 0)
        p2 = Loc(center.x + radius*math.cos(t2), center.y + radius*math.sin(t2), 0)
        return [p1, p2]

    def _angle_of(self, center: Loc, p_on_circle: Loc) -> float:
        return math.atan2(p_on_circle.y - center.y, p_on_circle.x - center.x)

    def _short_arc_points(self, center: Loc, radius: float, a_start: float, a_end: float, step_len: float):
        # 生成从a_start到a_end的短弧（选择角度最小的方向）的路径点
        # 规范化角度差
        def norm_angle(x):
            while x <= -math.pi:
                x += 2*math.pi
            while x > math.pi:
                x -= 2*math.pi
            return x
        da = norm_angle(a_end - a_start)
        arc_len = abs(da) * radius
        n = max(1, int(arc_len / max(1.0, step_len)))
        pts = []
        for i in range(1, n+1):
            t = i / n
            ang = a_start + da * t
            pts.append(Loc(center.x + radius*math.cos(ang), center.y + radius*math.sin(ang), 0))
        return pts

    def _select_main_blocking_circle(self, a: Loc, b: Loc, circles):
        # 选择对直线段阻挡且投影参数t最小的圆
        best = None
        best_t = 1e9
        ax, ay, bx, by = a.x, a.y, b.x, b.y
        abx, aby = bx-ax, by-ay
        ab_len2 = abx*abx + aby*aby
        if ab_len2 == 0:
            return None
        for (c, r) in circles:
            if not self._line_circle_intersects(a, b, c, r):
                continue
            # 投影圆心到线段，取t
            acx, acy = c.x-ax, c.y-ay
            t = (acx*abx + acy*aby) / ab_len2
            if t < best_t:
                best_t = t
                best = (c, r)
        return best

    def _sample_along_segment(self, a: Loc, b: Loc, step_len: float):
        d = self._distance(a, b)
        if d <= 1e-6:
            return []
        n = max(1, int(d / max(1.0, step_len)))
        pts = []
        for i in range(1, n+1):
            t = i / n
            pts.append(Loc(a.x + (b.x-a.x)*t, a.y + (b.y-a.y)*t, 0))
        return pts

    def _tangent_circumvent_path(self, start: Loc, goal: Loc, circles, step_len: float):
        # 返回基于单主障碍的切线+短弧路径（不含起点，含终点），失败返回None
        # circles: 膨胀后的障碍物（用于规划）
        # 获取原始障碍物（用于验证）
        original_circles = self._get_original_circles()
        
        print(f"[切线算法] 开始计算切线路径: 起点({start.x:.1f}, {start.y:.1f}) -> 终点({goal.x:.1f}, {goal.y:.1f})")
        print(f"[切线算法] 膨胀障碍物数量: {len(circles)}, 原始障碍物数量: {len(original_circles)}")
        
        main = self._select_main_blocking_circle(start, goal, circles)
        if main is None:
            print(f"[切线算法] 未找到主阻挡圆")
            return None
        center, radius = main
        print(f"[切线算法] 主阻挡圆: 中心({center.x:.1f}, {center.y:.1f}) 膨胀半径{radius:.1f}")
        
        s_tans = self._point_circle_tangents(start, center, radius)
        g_tans = self._point_circle_tangents(goal, center, radius)
        if len(s_tans) != 2 or len(g_tans) != 2:
            print(f"[切线算法] 切线计算失败: 起点切线{len(s_tans)}个, 终点切线{len(g_tans)}个")
            return None
        print(f"[切线算法] 切线计算成功: 起点切线{len(s_tans)}个, 终点切线{len(g_tans)}个")
        
        # 两侧组合：索引(0->0)与(1->1)作为左右两侧
        candidates = []
        for side in [0, 1]:
            s_pt = s_tans[side]
            g_pt = g_tans[side]
            print(f"[切线算法] 侧{side}: 起点切线({s_pt.x:.1f}, {s_pt.y:.1f}) -> 终点切线({g_pt.x:.1f}, {g_pt.y:.1f})")
            
            # 角度
            a1 = self._angle_of(center, s_pt)
            a2 = self._angle_of(center, g_pt)
            arc_pts = self._short_arc_points(center, radius, a1, a2, step_len)
            path_pts = []
            path_pts += self._sample_along_segment(start, s_pt, step_len)
            path_pts += arc_pts
            path_pts += self._sample_along_segment(g_pt, goal, step_len)
            
            print(f"[切线算法] 侧{side}: 生成路径点 {len(path_pts)} 个 (直线段: {len(self._sample_along_segment(start, s_pt, step_len))}, 圆弧段: {len(arc_pts)}, 直线段: {len(self._sample_along_segment(g_pt, goal, step_len))})")
            
            # 校验不与其它圆相交（使用原始半径进行验证）
            ok = True
            check_pts = [start] + path_pts
            collision_details = []
            collision_count = 0
            total_segments = len(check_pts) - 1
            
            for i in range(len(check_pts)-1):
                seg_a, seg_b = check_pts[i], check_pts[i+1]
                segment_collisions = []
                for j, (c, r) in enumerate(original_circles):  # 使用原始半径验证
                    if self._line_circle_intersects(seg_a, seg_b, c, r):
                        segment_collisions.append(f"障碍物{j}(中心:{c.x:.1f},{c.y:.1f},原始半径:{r:.1f})")
                        collision_count += 1
                        ok = False
                        break
                if segment_collisions:
                    collision_details.append(f"段{i}: ({seg_a.x:.1f},{seg_a.y:.1f})->({seg_b.x:.1f},{seg_b.y:.1f}) 与 {', '.join(segment_collisions)} 相交")
                if not ok:
                    break
            
            if not ok:
                collision_rate = collision_count / total_segments
                print(f"[切线算法] 侧{side}: 路径验证失败 ({collision_count}/{total_segments}段碰撞, {collision_rate:.1%})")
                for detail in collision_details[:3]:  # 只显示前3个碰撞详情
                    print(f"   {detail}")
                if len(collision_details) > 3:
                    print(f"   ... 还有{len(collision_details)-3}个碰撞")
                continue
            else:
                print(f"[切线算法] 侧{side}: 路径验证通过")
            
            # 代价：折线长度估计
            total_len = 0.0
            prev = start
            for p in path_pts:
                total_len += self._distance(prev, p)
                prev = p
            candidates.append((total_len, path_pts))
            print(f"[切线算法] 侧{side}: 路径长度 {total_len:.1f}")
        
        if not candidates:
            print(f"[切线算法] 所有路径验证都失败，无法生成有效路径")
            return None
        
        candidates.sort(key=lambda x: x[0])
        best_path = candidates[0][1]
        print(f"[切线算法] 选择最短路径，长度: {candidates[0][0]:.1f}, 路径点数: {len(best_path)}")
        return best_path

    def Cal_SubTask(self,goal:Loc):
        # 检查goal是否为None
        if goal is None:
                return [], None
        
        # 收集并膨胀圆形障碍
        circles = self._get_inflated_circles()
        step_len = 8.0
        
        # 1) 直线可行：直接按8m采样
        try:
            if self._is_segment_clear(self.position, goal, circles):
                pts = self._sample_along_segment(self.position, goal, step_len)
                pts.append(goal)
                self.sub_goals = pts
                self._last_planning_method = "straight_line"  # 记录规划方法
                return self.sub_goals, None
        except Exception:
            pass

        # 2) 切线绕行（主障碍）
        print(f"[路径规划] 尝试切线绕行...")
        try:
            tangent_pts = self._tangent_circumvent_path(self.position, goal, circles, step_len)
            if tangent_pts is not None and len(tangent_pts) > 0:
                self.sub_goals = tangent_pts
                self._last_planning_method = "tangent_circumvent"  # 记录规划方法
                print(f"[路径规划] 切线绕行成功，生成 {len(tangent_pts)} 个子目标")
                return self.sub_goals, None
            else:
                print(f"[路径规划] 切线绕行失败，返回None或空路径")
        except Exception as e:
            print(f"[路径规划] 切线绕行异常: {e}")
            import traceback
            traceback.print_exc()

        # 3) Voronoi 兜底
        if (hasattr(self.env, 'voronoi_planner') and 
            self.env.voronoi_planner is not None and 
            len(self.env.voronoi_planner.voronoi_nodes) > 0):
            try:
                voronoi_path = self.env.voronoi_planner.find_voronoi_path(self.position, goal)
                if voronoi_path and len(voronoi_path) > 1:
                    self.sub_goals = [cp for cp in voronoi_path]
                    self._last_planning_method = "voronoi"  # 记录规划方法
                    return self.sub_goals, voronoi_path
            except Exception as e:
                pass

        # 4) RRT 最终兜底
        self.Planner.Set_StepSize(self.sub_granularity)
        Path, path_ori = self.Planner.getPath(self.position, goal)
        if Path is None:
            self._last_planning_method = "failed"  # 记录规划失败
            return None, None
        self.sub_goals = [cp for cp in Path]
        self._last_planning_method = "rrt"  # 记录规划方法
        return self.sub_goals, path_ori

    def _generate_safe_ue_position(self):
        """生成不与障碍物和其他UE重叠的位置"""
        max_attempts = 100  # 最大尝试次数
        obstacle_margin = 8   # 与障碍物的安全边距（米）
        ue_margin = 15       # UE之间的最小距离（米）
        
        for attempt in range(max_attempts):
            # 随机生成位置
            x = random.uniform(obstacle_margin, self.env.len - obstacle_margin)
            y = random.uniform(obstacle_margin, self.env.width - obstacle_margin)
            candidate_pos = Loc(x, y, 0)
            
            is_safe = True
            
            # 检查是否与障碍物重叠
            if hasattr(self.env, 'buildings'):
                for building in self.env.buildings:
                    if hasattr(building, 'position') and hasattr(building, '_R'):
                        # 计算到障碍物中心的距离
                        distance = self._horizontal_distance(candidate_pos, building.position)
                        # 如果距离小于障碍物半径+安全边距，则重叠
                        if distance < (building._R + obstacle_margin):
                            is_safe = False
                            break
            
            # 检查是否与已生成的UE太近
            if is_safe and len(self.UEs) > 0:
                for existing_ue in self.UEs:
                    if hasattr(existing_ue, 'position'):
                        distance = self._horizontal_distance(candidate_pos, existing_ue.position)
                        if distance < ue_margin:
                            is_safe = False
                            break
            
            if is_safe:
                return candidate_pos
        
        # 如果尝试多次都失败，返回一个相对安全的位置（地图边缘随机位置）
        # 在地图边缘选择一个位置
        edge = random.choice(['top', 'bottom', 'left', 'right'])
        margin = 20
        if edge == 'top':
            return Loc(random.uniform(margin, self.env.len - margin), self.env.width - margin, 0)
        elif edge == 'bottom':
            return Loc(random.uniform(margin, self.env.len - margin), margin, 0)
        elif edge == 'left':
            return Loc(margin, random.uniform(margin, self.env.width - margin), 0)
        else:  # right
            return Loc(self.env.len - margin, random.uniform(margin, self.env.width - margin), 0)

    def _calculate_path_cost(self, start_pos, end_pos):
        """计算考虑障碍物的路径成本"""
        # 尝试使用Voronoi路径规划器获得精确路径长度
        if hasattr(self.env, 'voronoi_planner') and self.env.voronoi_planner:
            try:
                path = self.env.voronoi_planner.find_voronoi_path(start_pos, end_pos)
                if path and len(path) > 1:
                    path_length = calculate_path_len(path)
                    return path_length
            except Exception as e:
                pass
        
        # 回退方案：使用障碍物惩罚的直线距离估算
        direct_distance =   self._horizontal_distance(start_pos, end_pos)
        
        # 检查直线路径是否穿过障碍物
        obstacle_penalty = 0
        if hasattr(self.env, 'buildings'):
            for building in self.env.buildings:
                if hasattr(building, 'position') and hasattr(building, '_R'):
                    # 检查直线是否与障碍物相交
                    if self._line_intersects_circle(start_pos, end_pos, building.position, building._R):
                        # 如果穿过障碍物，增加惩罚（估算绕行距离）
                        detour_factor = 1.8  # 提高绕行系数，更接近实际
                        obstacle_penalty += building._R * detour_factor
        
        return direct_distance + obstacle_penalty
    
    def _horizontal_distance(self, pos1, pos2):
        """计算两点间的水平距离（忽略高度差）"""
        return math.sqrt((pos1.x - pos2.x)**2 + (pos1.y - pos2.y)**2)
    
    def _line_intersects_circle(self, start, end, circle_center, radius):
        """检查线段是否与圆相交"""
        # 简化版本：检查线段到圆心的最短距离是否小于半径
        # 计算点到线段的距离
        dx = end.x - start.x
        dy = end.y - start.y
        
        if dx == 0 and dy == 0:
            # 起点和终点相同
            return self._horizontal_distance(start, circle_center) <= radius
        
        # 参数化线段：P(t) = start + t*(end-start), t∈[0,1]
        # 找到圆心到线段的最近点
        t = max(0, min(1, ((circle_center.x - start.x) * dx + (circle_center.y - start.y) * dy) / (dx*dx + dy*dy)))
        
        # 计算最近点
        closest_x = start.x + t * dx
        closest_y = start.y + t * dy
        closest_point = Loc(closest_x, closest_y, 0)
        
        # 检查距离是否小于半径
        return self._horizontal_distance(closest_point, circle_center) <= radius

    def _compute_two_circle_intersections(self, p1, p2, R):
        """计算以 p1、p2 为圆心、半径均为 R 的两圆交点（最多两个）。
        返回交点列表 [Loc, Loc] 或空列表。
        """
        x1, y1 = p1.x, p1.y
        x2, y2 = p2.x, p2.y
        dx = x2 - x1
        dy = y2 - y1
        d = math.hypot(dx, dy)
        if d == 0 or d > 2 * R:
            return []
        a = d / 2.0
        h_sq = R * R - a * a
        if h_sq < 0:
            return []
        h = math.sqrt(h_sq)
        mx = (x1 + x2) / 2.0
        my = (y1 + y2) / 2.0
        if d == 0:
            return []
        nx = -dy / d
        ny = dx / d
        ix1 = mx + h * nx
        iy1 = my + h * ny
        ix2 = mx - h * nx
        iy2 = my - h * ny
        return [Loc(ix1, iy1, 0), Loc(ix2, iy2, 0)]

    def _generate_hover_candidates(self, ue_indices, collection_range):
        """生成悬停点候选集合：UE位置 + 两圆交点 + 几何中心。"""
        candidates = []
        for idx in ue_indices:
            candidates.append(self.UEs[idx].position)
        n = len(ue_indices)
        for i in range(n):
            for j in range(i + 1, n):
                p1 = self.UEs[ue_indices[i]].position
                p2 = self.UEs[ue_indices[j]].position
                if self._horizontal_distance(p1, p2) <= 2 * collection_range:
                    pts = self._compute_two_circle_intersections(p1, p2, collection_range)
                    for pt in pts:
                        candidates.append(pt)
        cx = sum(self.UEs[idx].position.x for idx in ue_indices) / len(ue_indices)
        cy = sum(self.UEs[idx].position.y for idx in ue_indices) / len(ue_indices)
        candidates.append(Loc(cx, cy, 0))
        return candidates

    def _cluster_ues(self):
        """基于距离的UE聚类算法（含可行性校验与必要分裂）"""
        collection_range = float(self.param.get('R', 50))
        cluster_threshold = collection_range * 1.5
        initial_clusters = []
        unassigned = set(range(len(self.UEs)))
        
        # UE聚类开始
        
        while unassigned:
            # 智能选择种子：选择距离其他未分配UE最近的UE作为种子
            seed_idx = self._select_optimal_seed(unassigned)
            current_cluster = [seed_idx]
            unassigned.remove(seed_idx)
            
            # 找到所有与种子距离小于阈值的UE
            seed_pos = self.UEs[seed_idx].position
            candidates = list(unassigned)
            
            for candidate_idx in candidates:
                candidate_pos = self.UEs[candidate_idx].position
                distance = self._horizontal_distance(seed_pos, candidate_pos)
                
                if distance <= cluster_threshold:
                    current_cluster.append(candidate_idx)
                    unassigned.remove(candidate_idx)
            
            initial_clusters.append(current_cluster)
            # 聚类完成

        # 可行性校验与必要分裂
        final_clusters = []
        for cluster in initial_clusters:
            hp = self._find_optimal_hover_point(cluster)
            if hp is not None:
                final_clusters.append(cluster)
            else:
                subclusters = self._split_invalid_cluster(cluster)
                final_clusters.extend(subclusters)
        # 聚类分裂完成
        return final_clusters

    def _split_invalid_cluster(self, cluster_indices):
        """
        使用贪心集合覆盖方法分割无法找到有效悬停点的聚类
        
        Args:
            cluster_indices: 无法找到有效悬停点的聚类节点索引列表
            
        Returns:
            List[List[int]]: 分割后的子聚类列表，每个子聚类都保证有有效悬停点
        """
        if len(cluster_indices) <= 1:
            return [cluster_indices]
        
        collection_range = float(self.param.get('R', 50))
        uncovered_nodes = set(cluster_indices)
        subclusters = []
        
        # 开始分裂聚类
        
        while uncovered_nodes:
            # 贪心选择：找到能覆盖最多未覆盖节点的种子
            best_seed = None
            best_coverage = []
            
            for seed_idx in uncovered_nodes:
                seed_pos = self.UEs[seed_idx].position
                coverage = []
                
                # 计算以该种子为中心的潜在覆盖范围
                for node_idx in uncovered_nodes:
                    node_pos = self.UEs[node_idx].position
                    if self._horizontal_distance(seed_pos, node_pos) <= collection_range:
                        coverage.append(node_idx)
                
                # 检查这个覆盖集合是否能找到有效悬停点
                hover_point = self._find_optimal_hover_point(coverage)
                if hover_point is not None and len(coverage) > len(best_coverage):
                    best_seed = seed_idx
                    best_coverage = coverage
            
            if best_seed is not None:
                # 找到有效的子聚类
                subclusters.append(best_coverage)
                uncovered_nodes -= set(best_coverage)
                # 子聚类创建完成
            else:
                # 如果没有找到有效的多节点聚类，则将剩余节点分别作为单独聚类
                for node_idx in list(uncovered_nodes):
                    subclusters.append([node_idx])
                uncovered_nodes.clear()
        
        # 分裂完成
        return subclusters

    def _select_optimal_seed(self, unassigned):
        """智能选择聚类种子：选择有最多邻居的UE作为种子"""
        if len(unassigned) == 1:
            return next(iter(unassigned))
        
        collection_range = float(self.param.get('R', 50))
        cluster_threshold = collection_range * 1.5
        
        best_seed = None
        max_neighbors = -1
        
        for candidate_idx in unassigned:
            candidate_pos = self.UEs[candidate_idx].position
            neighbor_count = 0
            
            # 计算候选种子的邻居数量
            for other_idx in unassigned:
                if other_idx != candidate_idx:
                    other_pos = self.UEs[other_idx].position
                    distance = self._horizontal_distance(candidate_pos, other_pos)
                    if distance <= cluster_threshold:
                        neighbor_count += 1
            
            if neighbor_count > max_neighbors:
                max_neighbors = neighbor_count
                best_seed = candidate_idx
        
        # 如果没有找到有邻居的种子，随机选择一个
        if best_seed is None:
            best_seed = next(iter(unassigned))
        
        # 种子选择完成
        return best_seed

    def _find_optimal_hover_point(self, ue_indices):
        """为UE聚类找到最优悬停点（候选优先 + 网格兜底）"""
        if len(ue_indices) == 1:
            return self.UEs[ue_indices[0]].position
        collection_range = float(self.param.get('R', 50))
        # 先尝试高质量候选
        candidates = self._generate_hover_candidates(ue_indices, collection_range)
        best_hover_point = None
        min_cost = float('inf')
        feasible_cnt = 0
        for pt in candidates:
            if self._is_valid_hover_point(pt, ue_indices, collection_range):
                feasible_cnt += 1
                total_cost = sum(self._horizontal_distance(pt, self.UEs[idx].position) for idx in ue_indices)
                if total_cost < min_cost:
                    min_cost = total_cost
                    best_hover_point = pt
        # 如无可行候选，网格兜底
        if best_hover_point is None:
            center_x = sum(self.UEs[idx].position.x for idx in ue_indices) / len(ue_indices)
            center_y = sum(self.UEs[idx].position.y for idx in ue_indices) / len(ue_indices)
            search_radius = collection_range * 0.8
            step_size = 5
            for dx in range(-int(search_radius), int(search_radius) + 1, step_size):
                for dy in range(-int(search_radius), int(search_radius) + 1, step_size):
                    candidate_x = center_x + dx
                    candidate_y = center_y + dy
                    candidate_point = Loc(candidate_x, candidate_y, 0)
                    if self._is_valid_hover_point(candidate_point, ue_indices, collection_range):
                        total_cost = sum(self._horizontal_distance(candidate_point, self.UEs[idx].position) for idx in ue_indices)
                        if total_cost < min_cost:
                            min_cost = total_cost
                            best_hover_point = candidate_point
        # 悬停点搜索完成
        return best_hover_point

    def _is_valid_hover_point(self, hover_point, ue_indices, collection_range):
        """检查悬停点是否满足所有约束条件"""
        # 约束1: 悬停点到所有UE的距离都要小于采集范围
        for ue_idx in ue_indices:
            ue_pos = self.UEs[ue_idx].position
            distance = self._horizontal_distance(hover_point, ue_pos)
            if distance > collection_range:
                return False
        
        # 约束2: 悬停点到所有UE的连线都不能被障碍物阻挡
        for ue_idx in ue_indices:
            ue_pos = self.UEs[ue_idx].position
            if self._path_blocked_by_obstacles(hover_point, ue_pos):
                return False
        
        # 约束3: 悬停点不能在障碍物内部
        if self._point_inside_obstacle(hover_point):
            return False
        
        return True

    def _path_blocked_by_obstacles(self, start_pos, end_pos):
        """检查两点之间的路径是否被障碍物阻挡"""
        if not hasattr(self.env, 'buildings'):
            return False
            
        for building in self.env.buildings:
            if hasattr(building, 'position') and hasattr(building, '_R'):
                if self._line_intersects_circle(start_pos, end_pos, building.position, building._R):
                    return True
        return False

    def _point_inside_obstacle(self, point):
        """检查点是否在障碍物内部"""
        if not hasattr(self.env, 'buildings'):
            return False
            
        for building in self.env.buildings:
            if hasattr(building, 'position') and hasattr(building, '_R'):
                distance = self._horizontal_distance(point, building.position)
                if distance < building._R:
                    return True
        return False
    
    def _build_visit_order_from_allocated_hover_points(self):
        """基于预分配的悬停点序列构建访问顺序
        
        该方法用于多UAV场景，使用分配器预先计算好的悬停点访问序列。
        悬停点序列已经是排序好的（包含TSP优化），无需再次优化。
        """
        print(f"\n[UAV {self.j}] 构建基于预分配悬停点的访问顺序")
        
        # 从环境获取hover_cache
        if not hasattr(self.env, 'hover_cache') or self.env.hover_cache is None:
            raise RuntimeError("环境中没有hover_cache，无法使用预分配悬停点")
        
        hover_cache = self.env.hover_cache
        
        # allocated_hover_points 是已排序的悬停点ID列表
        hover_point_ids = self.allocated_hover_points
        
        # 构建hover_plan（悬停点访问计划）
        self.hover_plan = []
        self.ue_visit_order = []
        
        for i, hp_id in enumerate(hover_point_ids):
            # 获取悬停点位置
            hp_pos = hover_cache.get_hover_point_position(hp_id)
            if hp_pos is None:
                print(f"  [警告] 悬停点{hp_id}位置未找到，跳过")
                continue
            
            # 获取该悬停点覆盖的节点
            covered_node_ids = hover_cache.get_covered_nodes(hp_id)
            
            # 将节点ID转换为UE索引
            ue_indices = []
            for node_id in covered_node_ids:
                # 在self.UEs中查找对应节点
                for ue_idx, ue in enumerate(self.UEs):
                    # 假设UE对象有id属性或通过位置匹配
                    if hasattr(ue, 'id') and ue.id == node_id:
                        ue_indices.append(ue_idx)
                        break
                    # 如果没有id，通过位置匹配
                    elif hasattr(ue, 'position'):
                        # 从iot_nodes获取node_id对应的位置
                        if hasattr(self.env, 'iot_nodes') and node_id < len(self.env.iot_nodes):
                            node_pos = self.env.iot_nodes[node_id]
                            if (abs(ue.position.x - node_pos.x) < 0.1 and 
                                abs(ue.position.y - node_pos.y) < 0.1):
                                ue_indices.append(ue_idx)
                                break
            
            if not ue_indices:
                print(f"  [警告] 悬停点{hp_id}没有找到对应的UE，跳过")
                continue
            
            # 添加到hover_plan
            self.hover_plan.append({
                'hover_point': hp_pos,
                'ue_indices': ue_indices,
                'cluster_id': i,
                'hover_point_id': hp_id  # 保存原始悬停点ID
            })
            
            # 添加到ue_visit_order
            self.ue_visit_order.extend(ue_indices)
            
            print(f"  悬停点{i}: ID={hp_id}, 位置=({hp_pos.x:.1f}, {hp_pos.y:.1f}), "
                  f"覆盖节点={covered_node_ids}, UE索引={ue_indices}")
        
        # 初始化访问指针
        self.current_ue_ptr = 0
        self.current_hover_idx = 0
        
        print(f"\n[UAV {self.j}] 预分配悬停点访问顺序构建完成:")
        print(f"  悬停点数量: {len(self.hover_plan)}")
        print(f"  总UE数量: {len(self.ue_visit_order)}")
        
        if len(self.hover_plan) == 0:
            raise RuntimeError("预分配悬停点序列为空，无法构建访问顺序")

    def _optimize_hover_point_order(self, hover_points, cluster_info):
        """优化悬停点的访问顺序"""
        if len(hover_points) <= 1:
            return list(range(len(hover_points)))
        
        # Step 1: 计算距离矩阵
        # 计算距离矩阵
        distance_matrix = self._compute_distance_matrix(hover_points)
        
        # Step 2: 使用距离矩阵优化访问顺序
        if len(hover_points) <= 8:
            # 对于小规模问题，尝试2-opt改进的贪心算法
            visit_order = self._tsp_2opt(distance_matrix, start_from_current=True)
        else:
            # 对于大规模问题，使用最近邻算法
            visit_order = self._tsp_nearest_neighbor(distance_matrix, start_from_current=True)
        
        # Step 3: 计算和报告路径改进效果
        if len(visit_order) > 0:
            # 从起始位置开始的总距离
            total_distance = distance_matrix[0][visit_order[0] + 1]  # 起始到第一个悬停点
            # 悬停点之间的距离
            for i in range(len(visit_order)-1):
                total_distance += distance_matrix[visit_order[i] + 1][visit_order[i+1] + 1]
            
            # TSP优化完成
        
        return visit_order

    def _compute_distance_matrix(self, hover_points):
        """计算悬停点之间的距离矩阵"""
        n = len(hover_points)
        start_position = Loc(500, 500, 0)
        all_points = [start_position] + hover_points
        distance_matrix = [[0.0 for _ in range(n+1)] for _ in range(n+1)]
        
        print(f"--- 计算距离矩阵 ---")
        print(f"TSP使用的起始位置: ({start_position.x:.1f}, {start_position.y:.1f})")
        print(f"当前self.position: ({self.position.x:.1f}, {self.position.y:.1f})")
        
        for i in range(n+1):
            for j in range(i+1, n+1):
                if i == j:
                    continue
                
                # 计算点i到点j的路径成本
                distance = self._calculate_path_cost(all_points[i], all_points[j])
                distance_matrix[i][j] = distance
                distance_matrix[j][i] = distance  # 对称矩阵
                
                # 打印距离信息
                point_i_name = "起始" if i == 0 else f"悬停点{i-1}"
                point_j_name = "起始" if j == 0 else f"悬停点{j-1}"
                print(f"{point_i_name} -> {point_j_name}: {distance:.1f}m")
                
        print("--- 距离矩阵计算完成 ---\n")
        return distance_matrix

    def _tsp_nearest_neighbor(self, distance_matrix, start_from_current=True):
        """使用最近邻算法求解TSP"""
        n = len(distance_matrix) - 1  # 悬停点数量（不包括起始位置）
        if n <= 0:
            return []
        
        unvisited = set(range(1, n+1))  # 悬停点索引从1开始
        visit_order = []
        current_idx = 0  # 从起始位置开始
        
        while unvisited:
            min_distance = float('inf')
            nearest_idx = None
            
            for next_idx in unvisited:
                distance = distance_matrix[current_idx][next_idx]
                if distance < min_distance:
                    min_distance = distance
                    nearest_idx = next_idx
            
            visit_order.append(nearest_idx - 1)  # 转换为悬停点索引（0-based）
            unvisited.remove(nearest_idx)
            current_idx = nearest_idx
        
        return visit_order

    def _tsp_2opt(self, distance_matrix, start_from_current=True):
        """使用2-opt算法改进TSP解"""
        # 先获得最近邻的初始解
        initial_order = self._tsp_nearest_neighbor(distance_matrix, start_from_current)
        if len(initial_order) <= 2:
            return initial_order
        
        # 转换为包含起始点的完整路径（用于2-opt计算）
        full_path = [0] + [idx + 1 for idx in initial_order]
        n = len(full_path)
        
        improved = True
        max_iterations = 100
        iteration = 0
        
        while improved and iteration < max_iterations:
            improved = False
            iteration += 1
            
            for i in range(1, n-1):  # 不改变起始点
                for j in range(i+1, n):
                    if j - i == 1:  # 相邻点，跳过
                        continue
                    
                    # 计算当前路径段的距离
                    old_distance = (distance_matrix[full_path[i-1]][full_path[i]] + 
                                  distance_matrix[full_path[j]][full_path[(j+1) % n]])
                    
                    # 计算2-opt交换后的距离
                    new_distance = (distance_matrix[full_path[i-1]][full_path[j]] + 
                                  distance_matrix[full_path[i]][full_path[(j+1) % n]])
                    
                    if new_distance < old_distance:
                        # 执行2-opt交换
                        full_path[i:j+1] = full_path[i:j+1][::-1]
                        improved = True
        
        # 2-opt算法收敛
        
        # 转换回悬停点索引（0-based）
        result = [idx - 1 for idx in full_path[1:]]
        return result

    def _calculate_path_improvement(self):
        """计算路径优化效果"""
        if not hasattr(self, 'hover_plan'):
            return
            
        # 计算基于悬停点的路径长度
        optimized_distance = 0
        pos = self.position
        for hover_data in self.hover_plan:
            hover_pos = hover_data['hover_point']
            optimized_distance += self._horizontal_distance(pos, hover_pos)
            pos = hover_pos
        
        # 计算原始单独访问每个UE的路径长度
        original_distance = 0
        pos = self.position
        for ue_idx in range(len(self.UEs)):
            ue_pos = self.UEs[ue_idx].position
            original_distance += self._horizontal_distance(pos, ue_pos)
            pos = ue_pos
        
        improvement = ((original_distance - optimized_distance) / original_distance * 100) if original_distance > 0 else 0
        

    def build_ue_visit_order(self, visit_order_file: str = None):
        """基于聚类和悬停点的UE访问顺序优化    
        Args:
            visit_order_file: 访问顺序保存/加载文件路径，可选
        """
        import json
        import os
        import time
        
        if len(self.UEs) == 0:
            self.ue_visit_order = []
            self.current_ue_ptr = 0
            return
        
        # 优先级1: 检查是否有预分配的悬停点序列（来自multi-UAV分配器）
        if hasattr(self, 'allocated_hover_points') and self.allocated_hover_points:
            print(f"\n[UAV {self.j}] 使用预分配的悬停点序列")
            print(f"  悬停点数量: {len(self.allocated_hover_points)}")
            
            # 使用预分配的悬停点序列构建访问计划
            self._build_visit_order_from_allocated_hover_points()
            return
            
        # 优先级2: 如果指定了文件且文件存在，尝试加载
        if visit_order_file and os.path.exists(visit_order_file):
            try:
                with open(visit_order_file, 'r', encoding='utf-8') as f:
                    saved_data = json.load(f)
                
                # 恢复数据到self属性
                self.ue_visit_order = saved_data['ue_visit_order']
                self.hover_plan = []
                for hp_data in saved_data['hover_plan']:
                    hover_point = Loc(
                        hp_data['hover_point']['x'],
                        hp_data['hover_point']['y'],
                        hp_data['hover_point']['z']
                    )
                    self.hover_plan.append({
                        'hover_point': hover_point,
                        'ue_indices': hp_data['ue_indices'],
                        'cluster_id': hp_data['cluster_id']
                    })
                
                self.current_ue_ptr = saved_data.get('current_ue_ptr', 0)
                self.current_hover_idx = saved_data.get('current_hover_idx', 0)
                
                print(f"从文件加载访问顺序: {visit_order_file}")
                return
                
            except Exception as e:
                print(f"文件加载失败，使用默认规划: {e}")
        
        # 优先级3: 动态聚类和TSP优化（原有流程）
        print(f"\n[UAV {self.j}] 使用动态聚类+TSP优化")
            
        # Step 1: 聚类 - 使用集成的HoverPointPlanner系统的聚类功能
        print("\n=== Step 1: 聚类 ===")
        
        try:
            if not hasattr(self, 'hover_planner') or self.hover_planner is None:
                raise RuntimeError("hover_planner 未初始化")
            
            print(f"使用集成的悬停点规划系统进行聚类 (方法: {self.hover_planner.clustering_method})")
            print(f"输入UEs数量: {len(self.UEs)}")
            
            # 调用聚类功能
            if self.hover_planner.clustering_method == 'obstacle_aware':
                print("使用障碍物感知聚类算法")
                clusters = self.hover_planner.clusterer.cluster(self.UEs)
                print(f"障碍物感知聚类完成: {len(clusters)} 个聚类")
            else:
                print("使用贪心聚类算法")
                clustered_hover_points = self.hover_planner.greedy_clusterer.cluster_sensors_greedy(self.UEs)
                # 转换为cluster格式
                clusters = []
                for hp in clustered_hover_points:
                    clusters.append({
                        'hover_point': hp.position,
                        'nodes': hp.covered_sensors
                    })
                print(f"贪心聚类完成: {len(clusters)} 个聚类")
            
            if not clusters or len(clusters) == 0:
                raise RuntimeError("聚类结果为空")
            
        except Exception as e:
            import traceback
            error_msg = f"聚类失败: {e}\n{traceback.format_exc()}"
            print(f"[错误] {error_msg}")
            raise RuntimeError(error_msg)
        
        # 转换为后续步骤所需的格式
        hover_points = []
        cluster_info = []
        
        try:
            for i, cluster in enumerate(clusters):
                hover_point = cluster['hover_point']  # Loc对象
                hover_points.append(hover_point)
                
                # 获取UE索引
                ue_indices = []
                for node in cluster['nodes']:
                    if node in self.UEs:
                        ue_indices.append(self.UEs.index(node))
                    else:
                        print(f"[警告] 节点 {node} 不在 self.UEs 中")
                
                if not ue_indices:
                    raise RuntimeError(f"聚类 {i} 没有有效的UE索引")
                
                cluster_info.append({
                    'hover_point': hover_point,
                    'ue_indices': ue_indices,
                    'cluster_id': i
                })
                
                print(f"聚类 {i}: 悬停点=({hover_point.x:.1f}, {hover_point.y:.1f}), UE数量={len(ue_indices)}")
            
            print(f"\n聚类结果: {len(hover_points)} 个悬停点, {len(cluster_info)} 个聚类信息")
            
        except Exception as e:
            import traceback
            error_msg = f"聚类格式转换失败: {e}\n{traceback.format_exc()}"
            print(f"[错误] {error_msg}")
            raise RuntimeError(error_msg)
        
        # Step 2: TSP优化悬停点访问顺序
        print("\n=== Step 2: TSP优化访问顺序 ===")
        
        try:
            if not hover_points or len(hover_points) == 0:
                raise RuntimeError("悬停点列表为空，无法进行TSP优化")
            
            print(f"TSP优化前悬停点位置:")
            for i, hp in enumerate(hover_points):
                print(f"  悬停点{i}: ({hp.x:.1f}, {hp.y:.1f})")
            
            hover_visit_order = self._optimize_hover_point_order(hover_points, cluster_info)
            
            if not hover_visit_order or len(hover_visit_order) == 0:
                raise RuntimeError("TSP优化返回空结果")
            
            print(f"TSP优化结果: {hover_visit_order}")
            
            # 打印优化后的访问顺序
            print(f"TSP优化后访问顺序:")
            print(f"  起始位置: ({self.position.x:.1f}, {self.position.y:.1f})")
            for i, hover_idx in enumerate(hover_visit_order):
                hp = hover_points[hover_idx]
                print(f"  访问顺序{i}: 悬停点{hover_idx} -> ({hp.x:.1f}, {hp.y:.1f})")
            
            print("TSP优化完成\n")
            
        except Exception as e:
            import traceback
            error_msg = f"TSP优化失败: {e}\n{traceback.format_exc()}"
            print(f"[错误] {error_msg}")
            raise RuntimeError(error_msg)
        
        # Step 3: 悬停点位置优化 - 使用传输速率模型优化每个悬停点的位置
        print("\n=== Step 3: 悬停点位置优化 ===")
        optimized_cluster_info = []
        
        for i, cluster_idx in enumerate(hover_visit_order):
            try:
                cluster_data = cluster_info[cluster_idx]
                print(f"\n优化悬停点 {i+1}/{len(hover_visit_order)} (聚类ID: {cluster_idx})")
                
                # 确定前一个和后一个悬停点位置
                if i == 0:
                    prev_hover = (self.position.x, self.position.y)
                    print(f"   前一个悬停点: 起始位置 ({prev_hover[0]:.2f}, {prev_hover[1]:.2f})")
                else:
                    prev_cluster_data = optimized_cluster_info[-1]
                    prev_hover = (prev_cluster_data['hover_point'].x, prev_cluster_data['hover_point'].y)
                    print(f"   前一个悬停点: ({prev_hover[0]:.2f}, {prev_hover[1]:.2f})")
                
                if i == len(hover_visit_order) - 1:
                    next_hover = (self.position.x, self.position.y)
                    print(f"   后一个悬停点: 结束位置 ({next_hover[0]:.2f}, {next_hover[1]:.2f})")
                else:
                    next_idx = hover_visit_order[i+1]
                    next_hp = hover_points[next_idx]
                    next_hover = (next_hp.x, next_hp.y)
                    print(f"   后一个悬停点: ({next_hover[0]:.2f}, {next_hover[1]:.2f})")
                
                # 将传感器转换为节点格式
                cluster_nodes = []
                for ue_idx in cluster_data['ue_indices']:
                    if ue_idx >= len(self.UEs):
                        raise RuntimeError(f"UE索引 {ue_idx} 超出范围 (总数: {len(self.UEs)})")
                    
                    ue = self.UEs[ue_idx]
                    cluster_nodes.append({
                        'x': ue.position.x,
                        'y': ue.position.y,
                        'data_size': getattr(ue, 'data_size', 10.0),
                        'id': ue_idx
                    })
                
                if not cluster_nodes:
                    raise RuntimeError(f"聚类 {cluster_idx} 没有有效的节点数据")
                
                # 打印聚类节点详细信息
                print(f"   聚类节点详情:")
                for j, node in enumerate(cluster_nodes):
                    print(f"     节点{j+1}: ID={node['id']}, 位置=({node['x']:.1f}, {node['y']:.1f}), 数据量={node['data_size']:.1f}MB")
                
                # 打印聚类成员信息
                sensor_ids = [node['id'] for node in cluster_nodes]
                print(f"   聚类成员: {sensor_ids}")
                
                # 使用基于传输速率模型的优化
                initial_position = (cluster_data['hover_point'].x, cluster_data['hover_point'].y)
                print(f"   初始位置: ({initial_position[0]:.2f}, {initial_position[1]:.2f})")
                
                # 调用优化函数
                optimized_position = self.hover_planner._optimize_hover_position_with_transmission_model(
                    prev_hover, 
                    next_hover, 
                    cluster_nodes, 
                    initial_position
                )
                
                if not optimized_position or len(optimized_position) != 2:
                    raise RuntimeError(f"优化函数返回无效结果: {optimized_position}")
                
                # 计算优化前后的采集时间对比
                initial_time = self.hover_planner._calculate_collection_time_with_transmission_model(
                    initial_position, cluster_nodes
                )
                optimized_time = self.hover_planner._calculate_collection_time_with_transmission_model(
                    optimized_position, cluster_nodes
                )
                
                # 计算位置变化距离
                import numpy as np
                position_change = np.sqrt(
                    (optimized_position[0] - cluster_data['hover_point'].x)**2 + 
                    (optimized_position[1] - cluster_data['hover_point'].y)**2
                )
                
                # 计算改进幅度
                improvement_percent = ((initial_time - optimized_time) / initial_time * 100) if initial_time > 0 else 0
                
                # 打印优化结果对比
                print(f"   优化结果对比:")
                print(f"     位置变化:")
                print(f"       优化前: ({cluster_data['hover_point'].x:.2f}, {cluster_data['hover_point'].y:.2f})")
                print(f"       优化后: ({optimized_position[0]:.2f}, {optimized_position[1]:.2f})")
                print(f"       移动距离: {position_change:.2f}m")
                print(f"     采集时间对比:")
                print(f"       优化前: {initial_time:.3f}s")
                print(f"       优化后: {optimized_time:.3f}s")
                print(f"       改进幅度: {improvement_percent:.1f}%")
                
                # 保存优化后的悬停点信息
                optimized_cluster_info.append({
                    'hover_point': Loc(optimized_position[0], optimized_position[1], cluster_data['hover_point'].z),
                    'ue_indices': cluster_data['ue_indices'],
                    'cluster_id': cluster_data['cluster_id'],
                    'collection_time': optimized_time
                })
                
            except Exception as e:
                import traceback
                error_msg = f"悬停点 {i+1} (聚类ID: {cluster_idx}) 优化失败: {e}\n{traceback.format_exc()}"
                print(f"[错误] {error_msg}")
                raise RuntimeError(error_msg)
        
        print(f"\n悬停点位置优化完成，共优化 {len(optimized_cluster_info)} 个悬停点")
        
        # Step 4: 构建最终的UE访问顺序
        print("\n=== Step 4: 构建最终访问顺序 ===")
        
        try:
            self.ue_visit_order = []
            self.hover_plan = []
            
            # 直接遍历optimized_cluster_info（已经是按TSP优化后的顺序）
            for i, cluster_data in enumerate(optimized_cluster_info):
                self.hover_plan.append({
                    'hover_point': cluster_data['hover_point'],
                    'ue_indices': cluster_data['ue_indices'],
                    'cluster_id': i  # 使用访问顺序编号
                })
                # 直接添加聚类内所有UE到访问顺序
                self.ue_visit_order.extend(cluster_data['ue_indices'])
            
            self.current_ue_ptr = 0
            self.current_hover_idx = 0
            
            print(f"最终访问顺序构建完成")
            print(f"  总悬停点数: {len(self.hover_plan)}")
            print(f"  总UE访问数: {len(self.ue_visit_order)}")
            
        except Exception as e:
            import traceback
            error_msg = f"构建最终访问顺序失败: {e}\n{traceback.format_exc()}"
            print(f"[错误] {error_msg}")
            raise RuntimeError(error_msg)
        
        # UE聚类和悬停点规划完成
        
        # 如果指定了文件，保存结果
        if visit_order_file:
            try:
                # 准备保存的数据
                save_data = {
                    'ue_visit_order': self.ue_visit_order,
                    'hover_plan': [
                        {
                            'hover_point': {
                                'x': hp['hover_point'].x,
                                'y': hp['hover_point'].y,
                                'z': hp['hover_point'].z
                            },
                            'ue_indices': hp['ue_indices'],
                            'cluster_id': hp['cluster_id']
                        }
                        for hp in self.hover_plan
                    ],
                    'current_ue_ptr': self.current_ue_ptr,
                    'current_hover_idx': self.current_hover_idx,
                    'metadata': {
                        'total_ues': len(self.UEs),
                        'total_hover_points': len(self.hover_plan),
                        'timestamp': time.time()
                    }
                }
                
                # 确保目录存在
                os.makedirs(os.path.dirname(visit_order_file), exist_ok=True)
                
                # 保存文件
                with open(visit_order_file, 'w', encoding='utf-8') as f:
                    json.dump(save_data, f, indent=2, ensure_ascii=False)
                
                print(f"访问顺序已保存到: {visit_order_file}")
                
            except Exception as e:
                print(f"保存访问顺序失败: {e}")
        
        # 计算路径优化效果
        self._calculate_path_improvement()

    def _optimize_cluster_internal_order(self, ue_indices, hover_point):
        """优化聚类内部的UE访问顺序"""
        if len(ue_indices) <= 1:
            return ue_indices
        
        # 按照UE到悬停点的距离排序（从近到远）
        ue_distances = []
        for ue_idx in ue_indices:
            ue_pos = self.UEs[ue_idx].position
            distance = self._horizontal_distance(hover_point, ue_pos)
            ue_distances.append((distance, ue_idx))
        
        # 按距离排序
        ue_distances.sort(key=lambda x: x[0])
        optimized_order = [ue_idx for _, ue_idx in ue_distances]
        
        return optimized_order

    def plan_to_current_ue(self):
        # 基于悬停点为当前目标UE生成子目标路径
        if self.current_ue_ptr >= len(self.ue_visit_order):
            # 指针越界
            return False
        
        # 检查是否有悬停点计划
        if hasattr(self, 'hover_plan') and len(self.hover_plan) > 0:
            return self._plan_to_hover_point()
        else:
            # 退化为直接访问UE的模式
            return self._plan_to_ue_directly()
    
    def _plan_to_hover_point(self):
        """规划到悬停点的路径"""
        # 找到当前UE所属的悬停点
        current_ue_idx = self.ue_visit_order[self.current_ue_ptr]
        
        # 找到包含当前UE的悬停点
        target_hover_data = None
        for hover_data in self.hover_plan:
            if current_ue_idx in hover_data['ue_indices']:
                target_hover_data = hover_data
                break
        
        if target_hover_data is None:
            # 未找到悬停点，退化为直接访问
            return self._plan_to_ue_directly()
        
        target_pos = target_hover_data['hover_point']
        
        # 使用RRT规划到悬停点的路径
        sub, path_ori = self.Cal_SubTask(target_pos)
        if sub is None or len(sub) == 0:
            # 路径规划失败，使用直接路径
            self.sub_goals = [target_pos]
        else:
            self.sub_goals = sub
        
        print(f"规划到悬停点: ({target_pos.x:.1f}, {target_pos.y:.1f}) - 服务UE: {target_hover_data['ue_indices']}")
        return True
    
    def _plan_to_ue_directly(self):
        """直接规划到UE位置的路径（退化模式）"""
        try:
            target_ue_idx = self.ue_visit_order[self.current_ue_ptr]
            target_pos = self.UEs[target_ue_idx].position
        except Exception as e:
            # 获取目标失败
            return False
        
        # 使用RRT规划到目标UE的路径
        sub, path_ori = self.Cal_SubTask(target_pos)
        if sub is None or len(sub) == 0:
            # 路径规划失败，使用直接路径
            self.sub_goals = [target_pos]
        else:
            self.sub_goals = sub
        
        print(f"直接规划到UE {target_ue_idx}: ({target_pos.x:.1f}, {target_pos.y:.1f})")
        return True
    
    def _get_current_target_position(self):
        """获取当前目标位置（悬停点或UE位置）"""
        if self.current_ue_ptr >= len(self.ue_visit_order):
            return self.position  # 默认返回当前位置
        
        current_ue_idx = self.ue_visit_order[self.current_ue_ptr]
        
        # 如果有悬停点计划，优先使用悬停点位置
        if hasattr(self, 'hover_plan') and len(self.hover_plan) > 0:
            for hover_data in self.hover_plan:
                if current_ue_idx in hover_data['ue_indices']:
                    return hover_data['hover_point']
        
        # 退化为UE位置
        try:
            return self.UEs[current_ue_idx].position
        except Exception:
            return self.position
    
    def _get_current_hover_point(self):
        """获取当前悬停点作为目标点"""
        if hasattr(self, 'hover_plan') and len(self.hover_plan) > 0:
            # 找到当前UE所属的悬停点
            current_ue_idx = self.ue_visit_order[self.current_ue_ptr]
            for hover_data in self.hover_plan:
                if current_ue_idx in hover_data['ue_indices']:
                    return hover_data['hover_point']
        
        # 如果没有悬停点计划，返回当前UE位置
        if self.current_ue_ptr < len(self.ue_visit_order):
            current_ue_idx = self.ue_visit_order[self.current_ue_ptr]
            return self.UEs[current_ue_idx].position
        
        return self.position
    
    #载入测试用的SPN
    def Load_SPN(self):
        directory_path = root+"/.."+'/Mod/'  #存放DSN模型的路径
        file_list = os.listdir(directory_path)
        pth_files = [file for file in file_list if file.endswith(".pth") and file.startswith("actor")]
        pth_files=sorted(pth_files, key=lambda x: int(x.split('.')[0].split('_')[3]))  #按文件名进行排序
        param={'w':87,'hiden_dim':128,'output':9}
        for dict_file in pth_files:
            model=PolicyNet_SAC(param)
            state_dict=torch.load(directory_path+'/'+dict_file)
            model.load_state_dict(state_dict['model'])
            self.SPNs.append(copy.copy(model))

    def Calc_Fly_Power(self):
        #计算飞行功率
        self.V=self.Calc_V() 
        induced=self.P_i*math.sqrt(math.sqrt(1+(self.V**4)/(4*(self.v_0**4)))-(self.V**2)/(2*(self.v_0**2)))
        parasite=0.5*self.d_0*self.rho*self.s*self.A*(self.V**3)
        blade=self.xi*self.P_b*(1+3*(self.V**2)/(self.F_b**2))
        return induced+parasite+blade 
    def Calc_V(self):
        #根据速度向量计算速度大小
        V=Eu_Loc_distance(Loc(0,0,0),self.V_vector)
        if V>self.Max_V:  #自动调整速度
            self.V_vector.x=self.V_vector.x*(self.Max_V/V)
            self.V_vector.y=self.V_vector.y*(self.Max_V/V)
            V=self.Max_V
        return V
    def Set_Env(self,env):
        #设置所属环境类
        self.env=env
    
    #载入DSN
    def Load_DSN(self):
        #只载入模型
        self.DSNs=[] 
        DSN_path=root+"/.."+'/Mod/DSNs/DSN_'  #存放DSN模型的路径
        for i in range(self.DSN_num): 
            path=DSN_path+str(i+1)+'.pth'
            mod=torch.load(path).to(device)
            self.DSNs.append(mod)
  
    #初始化记录模块
    def Init_Record_Mod(self):
        #初始化训练记录模块
        import datetime
        cur_time=datetime.datetime.now()
        cur_time= cur_time.strftime('%m_%d_%Y(%H_%M_%S)')
        path='logs/%s_%s.csv' %(self.name,cur_time)
        file=open(path,'a+',newline="")
        self._csv_file_handle = file
        self.CsvWriter=csv.writer(file)
        self.CsvWriter.writerow(["sum_Episode","Episode"," Score"," Avg.Score","eps-greedy","success","failed","meet_threaten","loss","ALL_UEs_D","ALL_UEs_F","energy_cost","task_collect","Energy_Efficent","UE_waiting_time","Covered_rate","task_executed","executed_rate","KL","Train_time","Testing_time"])

    #记录训练数据
    def record_list(self):
        ALL_UEs_D=ALL_UEs_F=executed_rate=task_executed=Covered_rate=sum_epoch=score=average_score=eps=success=lose=meet_threaten=loss=step=energy_cost=task_collect=UE_waiting_time=Energy_Efficent=0
        list_len=len(self.infos)
        avg_KL=[]
        
        sum_epoch=self.Trainer.epoch
        score=self.score
        average_score=self.score
        loss+=0   #loss的绝对值          
        #无人机采集UE任务所需数据
        for ue in self.UEs:
            ALL_UEs_D+=ue.D_t 
            ALL_UEs_F+=ue.F_t 
            UE_waiting_time=ue.Caculate_wait_time  #统计每一个ue的等待时间

        energy_cost=self.energy_cost_total
        task_collect=self.task_collect
        Energy_Efficent=self.task_collect/(self.energy_cost_total+0.001)
        Covered_rate=len([UE for UE in self.UEs  if UE.Is_covered==1])/(len(self.UEs)+1)
        task_executed=self.task_executed
        executed_rate=(task_executed/(task_collect+1))
        if len(avg_KL)==0:
            avg_KL=[x /self.Max_Step for x in self.sum_KL]    #计算平均KL散度
        else:
            avg_KL=list(map(lambda x, y: x + y, self.sum_KL, [x /self.Max_Step for x in self.sum_KL] ))
        self.CsvWriter.writerow([sum_epoch,self.Trainer.epoch,score,average_score,eps,success,lose,meet_threaten,loss,ALL_UEs_D,ALL_UEs_F,energy_cost,task_collect,Energy_Efficent,UE_waiting_time,Covered_rate,task_executed,executed_rate,[x  for x in avg_KL],self.Train_time,self.Testing_time])
            #self.CsvWriter.flush()
        self.infos=[]  #清空列表

    def update(self,action):
        #根据反射机制返回目标动作
        try:
            result = self.update_function(action) #根据反射执行动作
            if result is None:
                # 更新函数返回None
                return 0.0, True, 'error'  # 返回安全的默认值
            return result
        except Exception as e:
            # 更新异常
            return 0.0, True, 'error'
    
    def state(self):
        #根据模块调用对应的状态空间构建向量
        # function = getattr(self,self.state_function_name)  
        # return function() #根据反射执行动作
        return self.state_function()
    
    def Train_nn(self):
        start=time.time()
        #训练神经网络
        re=self.Trainer.update(self.transition_dict)
        end=time.time()
        self.Train_time+=(end-start)  #统计训练神经网络的时间
        return re

    # def reset(self):
    #     self.Step=0
    #     self.score=0
    #     self.done=False
    #     self.path=[] 
    #     self.V_record=[]  #记录速度大小
    #     self.R_record=[]  #记录奖励大小
    #     self.position=Loc(int(self.param.get("position").get('x')),int(self.param.get("position").get('y')),int(self.param.get("position").get('z')))  #初始化在空间中的位置
    #     self.V_vector=Loc(0,0,0)  #速度矢量
    #     self.V=self.Calc_V()     #计算速度大小
    #     self.infos=[]   #训练的反馈列表
    #     #数据收集情况
    #     self.data_num=0
    #     #目标点
    #     self.goal=Loc(75,65,0)
    #     seta=random.uniform(0,2*math.pi)
    #     self.goal=Loc(self.position.x+30*math.cos(seta),self.position.y+30*math.sin(seta),0)  #随机生成距离30m的终点
    #     self.P_fly=self.Calc_Fly_Power()  #计算得到飞行功率
    #     #构造UEs
    #     self.UEs=[]
    #     self.Covered_UEs=[]
    #     self.comm_UEs=[]
    #     self.num_covered_ue=0    #覆盖的可收集ue数目
    #     self.num_comm_ue=0    # 通讯范围中的可收集ue数目
    #     self.num_UEs=int(self.UEs_param.get('UES_num'))
    #     for i in range(self.num_UEs):
    #         param_ue=copy.copy(self.UEs_param)
    #         param_ue['uav']=self
    #         param_ue['position']=Loc(random.uniform(0,self.env.len),random.uniform(0,self.env.width),0)   #设置坐标
    #         self.UEs.append(self.env.AgentFactory.Create_Agent(param_ue))

    #     self.Closed_UEs=[]   #附近可用的目标ue
    #     self.energy_cost_total=0   #总消耗能量
    #     self.task_collect=0  #总收集任务量
    #     self.task_executed=0  #处理的任务总量
    #     self.energy_efficient=0  #能效指标
    #     self.cover_rate=0        #覆盖率指标
    #     self.ue_waiting_time=0   #累计等待时间指标
    #     self.sum_KL=[]        #累积KL散度值
    #     #技能4所需状态
    #     self.area_time=np.zeros((1,1,1,25))  #统计在九宫格每个区域的停留时间
    #     self.area_task=np.zeros((1,1,1,25))  #统计在九宫格每个区域采集任务数目的时间
    #     #最大覆盖贪心策略
    #     self.goal_ind=0
    #     #训练时间与测试时间统计
    #     # self.Train_time=0
    #     # self.Testing_time=0
    def reset(self,option=None):
        if option=="local reset":
            #局部重置
            self.Step=0
            self.score=0
            self.V=self.Calc_V()     #计算速度大小
        else:
            #全局重置
            self.Step=0
            self.score=0
            self.done=False
            self.path=[] 
            self.V_record=[]  #记录速度大小
            self.R_record=[]  #记录奖励大小
            #根据配置文件生成起点坐标
            #self.position=Loc(int(self.param.get("position").get('x')),int(self.param.get("position").get('y')),int(self.param.get("position").get('z')))  #初始化在空间中的位置
            self.V_vector=Loc(5,3,0)  #速度矢量
            seta=random.uniform(0,2*math.pi)   #随机初始化速度方向
            self.V_dir=seta   #速度方向
            self.V_vector.x=self.Max_V*math.cos(seta)
            self.V_vector.y=self.Max_V*math.sin(seta)  #初始速度大小为Min_V
            self.V=self.Calc_V()     #计算速度大小
            self.infos=[]   #训练的反馈列表
            #数据收集情况
            self.data_num=0
            #起点重置
            # x=random.uniform(10,490)
            # y=random.uniform(1,10)
            # self.position=Loc(x,y,0)
            self.position=Loc(500,500,0)   #固定起点(2D: z=0)
            # 记录起点到轨迹，确保至少有一个点可视化
            try:
                self.path.append([self.position.x,self.position.y])
            except Exception:
                pass
            # 以UE为子目标：构建访问顺序并规划到首个UE
            # 使用文件保存/加载访问顺序
            visit_order_file = f"data/visit_order_uav_{getattr(self, 'j', 'unknown')}.json"
            self.build_ue_visit_order(visit_order_file)
            planned = self.plan_to_current_ue()
            if not planned:
                # 退化处理：若规划失败则保持当前子目标为空
                pass
            
            # 设置当前目标点（悬停点或UE位置）
            current_hover_point = self._get_current_hover_point()
            if current_hover_point is not None:
                self.goal = current_hover_point
            elif len(self.UEs) > 0 and self.current_ue_ptr < len(self.ue_visit_order):
                # 如果没有悬停点，使用当前UE位置
                target_ue_idx = self.ue_visit_order[self.current_ue_ptr]
                self.goal = self.UEs[target_ue_idx].position
            else:
                # 最后的退化处理：使用当前位置
                self.goal = self.position
            # 调试打印当前目标UE
            try:
                if len(self.UEs) > 0 and self.current_ue_ptr < len(self.UEs):
                    t_idx = self.ue_visit_order[self.current_ue_ptr]
                    t_pos = self.UEs[t_idx].position
                    # 目标初始化完成
            except Exception:
                pass
            #记录子任务路径
            # with open('path_subtask.csv', 'w', newline='') as csvfile:
            #     csvwriter = csv.writer(csvfile)
            #     for data in self.sub_goals:  # 假设有10次迭代
            #         csvwriter.writerow([data.x,data.y,data.z])
            #训练统计数据，存放到数据库中
            self.total_score=0   #整个任务的得分
            # self.Train_start=time.time()  #训练开始的时间
            # self.Train_pointcut=time.time()  #统计切点的时间
            self.path_len=0     #当前航线的长度
            # self.Train_epoch=0   #当前迭代次数
            self.reach_goal=0  #是否到达目标点
            self.start2goal=self._horizontal_distance(self.position,self.goal)  #记录目标点与起点的距离
            # 若存在子目标路径，估计路径长度；否则置0
            try:
                self.len_Astar=calculate_path_len(self.sub_goals) if len(self.sub_goals)>0 else 0
            except Exception:
                self.len_Astar=0
            
            # 轨迹记录：开始记录（仅在记录模式下）
            self._start_logging_if_active()
    #选取动作
    def get_action(self,state,eps):
        start=time.time()
        action=self.Trainer.get_action(state,eps)
        end=time.time()
        self.Testing_time+=(end-start)  #统计测试时间
        return action
    def is_in_building(self,position):
        return False
    def Set_Max_Step(self,n:int):
        #设置任务的最大步长
        self.max_step=n

    def Set_State_Map(self,L:int,W:int,H:int):
        #设置状态图层形状
        #L图层长度，W图层宽度，H图层厚度
        self.state_map=np.zeros((1,H,L,W))

    def Set_Actions(self,Action_Dic):
        #通过设定好的动作集合初始化智能体的动作空间
        #Action_Dic为动作空间字典，包含了对应动作编号下的坐标（或姿态）变更规则
        #例如actions={'L':Loc(0,-1,0),'R':Loc(0,1,0),'U':Loc(1,0,0),'L':Loc(-1,0,0)}
        self.Actions=Action_Dic
    
    def Observation(self,env):
        #该函数实现环境状态感知，使智能体能感知到环境类中的部分或全部成员
        pass
    #直接更新SPN参数
    def Update_SPN(self,aggregation_model):
        self.Trainer.Replace_Model(aggregation_model)  #直接替换模型
    #双端联邦更新
    def Update_SPN_Soft(self,aggregation_model):
        #统计时间
        start=time.time()
        #先进行软更新
        self.Trainer.DFRL_sotf(aggregation_model,self.update_rate)   #DRFL算法软更新参数
        #进行自适应训练,只进行1次
        if len(self.Trainer.replay_memory.buffer)>self.Trainer.Batch_Size:
            b_s, b_a, b_r, b_ns, b_d = self.Trainer.replay_memory.sample2(self.Trainer.Batch_Size)
        else:
            b_s, b_a, b_r, b_ns, b_d = self.Trainer.replay_memory.sample2(10)
        sample = {'states': b_s, 'actions': b_a, 'next_states': b_ns, 'rewards': b_r, 'dones': b_d}  #测试样本
        states = torch.tensor(sample['states'],dtype=torch.float).to(device)
        actions = torch.tensor(sample['actions'],dtype=torch.float).view(-1, 1).to(device)
        rewards = torch.tensor(sample['rewards'], dtype=torch.float).view(-1, 1).to(device)
        next_states = torch.tensor(sample['next_states'], dtype=torch.float).to(device)
        dones = torch.tensor(sample['dones'],dtype=torch.float).view(-1, 1).to(device)
        # 更新两个Q网络
        td_target = self.Trainer.calc_target(rewards, next_states, dones)
        critic_1_q_values = self.Trainer.critic_1(states).gather(1, actions.long())
        critic_2_q_values = self.Trainer.critic_2(states).gather(1, actions.long())
        # 更新策略网络
        probs = aggregation_model(states)
        log_probs = torch.log(probs + 1e-8)
        #更新actor网络
        entropy = -torch.sum(probs * log_probs, dim=1, keepdim=True)  #
        q1_value = self.Trainer.critic_1(states)
        q2_value = self.Trainer.critic_2(states)
        min_qvalue = torch.sum(probs * torch.min(q1_value, q2_value),
                            dim=1,
                            keepdim=True)  # 直接根据概率计算期望
        actor_loss = torch.mean(-self.Trainer.log_alpha.exp().to(device) * entropy - min_qvalue)
        self.Trainer.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.Trainer.actor_optimizer.step()
        end=time.time()
        self.Train_time+=(end-start)


    # ██████╗  █████╗ ███╗   ██╗██████╗  ██████╗ ███╗   ███╗
    # ██╔══██╗██╔══██╗████╗  ██║██╔══██╗██╔═══██╗████╗ ████║
    # ██████╔╝███████║██╔██╗ ██║██║  ██║██║   ██║██╔████╔██║
    # ██╔══██╗██╔══██║██║╚██╗██║██║  ██║██║   ██║██║╚██╔╝██║
    # ██║  ██║██║  ██║██║ ╚████║██████╔╝╚██████╔╝██║ ╚═╝ ██║
    # ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═══╝╚═════╝  ╚═════╝ ╚═╝     ╚═╝
    #随机选择动作
    # def update(self,action):
    #     global_r=0  #全局任务奖励
    #     self.Step+=1    #全局步长统计
    #     action=random.randint(0,10)   #随机选取动作
    #     act=self.act[action]  #获取动作，得到加速度的大小与方向
    #     #速度变更
    #     self.V_vector.x=self.V_vector.x+act[0]*math.cos(act[1])
    #     self.V_vector.y=self.V_vector.y+act[0]*math.sin(act[1])
    #     self.V=self.Calc_V()   #计算速度大小,并自适应调整
    #     self.P_fly=self.Calc_Fly_Power()  #计算得到飞行功率
    #     sum_power=self.P_fly+self.Communication_power   #计算总功率
    #     #判断相对位移
    #     self.position.x+=self.V_vector.x   #变更x坐标
    #     self.position.y+=self.V_vector.y    #变更y坐标
    #     self.path.append([self.position.x,self.position.y,self.V])
    #     self.V_record.append(self.V)
    #     #更新UE任务卸载部分的状态
    #     if self.position.x>=self.env.len:
    #         self.position.x=self.env.len-1
    #         self.V_vector.x=(-self.V_vector.x)  #速度反转
    #         global_r-=5
    #     if self.position.x<0:
    #         self.position.x=0
    #         self.V_vector.x=(-self.V_vector.x)  #速度反转
    #         global_r-=5
    #     if self.position.y>=self.env.width:
    #         self.position.y=self.env.width-1
    #         self.V_vector.y=(-self.V_vector.y)  #速度反转
    #         global_r-=5
    #     if self.position.y<0:
    #         self.position.y=0
    #         self.V_vector.y=(-self.V_vector.y)  #速度反转
    #         global_r-=5
    #     #UE运行
    #     for ue in self.UEs:
    #         ue.run()
    #     #self.Closed_UEs = sorted(self.UEs , key=lambda ue: ue.dis2uav) #按距离大小排序
    #     self.Covered_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==1]   #筛选出可收集的
    #     self.comm_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==2]   #筛选出可通讯的ue
    #     self.num_covered_ue=len(self.Covered_UEs)  #统计同时覆盖的UE数目，平均分配计算资源
    #     self.num_comm_ue=len(self.comm_UEs)
    #     #更新状态
    #     global_r+=(-0.005)*sum_power   #能量消耗惩罚
    #     self.energy_cost_total+=sum_power  #统计消耗的能量(焦耳 J)
    #     #统计25宫格的区域信息
    #     old_area_task=copy.copy(self.area_task)  #上一时刻的区域停留时间
    #     ind_x=int(self.position.x/100)   #x区域号
    #     ind_y=int(self.position.y/100)   #y区域号
    #     ind=ind_y*5+ind_x
    #     self.area_time[0,0,0,ind]+=1     #增加停留时间
    #     #无人机采集数据
    #     cpu_rate=0   #cpu利用率
    #     for ue in self.Covered_UEs:
    #         if ue.Now_covered==1:  #判断可收集UE
    #             #收集任务
    #             task=ue.trans()  #上传的任务量
    #             self.task_collect+=task     #收集的任务数目              
    #             #计算处理
    #             executed_task_cycle=self.f_max/self.num_covered_ue  #分配cpu周期数
    #             calcuated_task=ue.Calc_task(executed_task_cycle)   #真实处理的任务数目（周期数）
    #             cpu_rate+=calcuated_task              #统计cpu利用率
    #             calcuated_task=calcuated_task/ue.F*ue.D       #转换成KB
    #             self.task_executed+=calcuated_task     #统计处理过的任务数目
    #             self.area_task[0,0,0,ind]+=calcuated_task    #增加区域计算过的任务数目     
    #             global_r+=(0.03*calcuated_task*(1+0*self.task_executed))
    #             #所有累积任务都处理完毕,获得额外奖励
    #             if (ue.D_t<=ue.D and ue.F_t<=ue.F) or (ue.F_t==ue.D_t/ue.D*ue.F and ue.D_t<ue.Max_D*0.1):
    #                 ue.reset()
    #     #覆盖惩罚
    #     sum_d=len([UE for UE in self.UEs if UE.Is_covered==0])   #统计没有被覆盖到的UEs数目
    #     global_r-=((sum_d/50)**2)  #未被覆盖的UE越多，惩罚越大
    #     #最大化cpu利用率
    #     global_r-=((self.f_max-cpu_rate))**2/5
    #     #UE待处理任务的惩罚
    #     # sum_F=len([UE.F_t for UE in self.UEs])   #统计所有UEs的待处理任务
    #     # global_r-=((sum_F/50)**2)  #未被覆盖的UE越多，惩罚越大
    #     global_r=global_r*5

    #     self.R_record.append(global_r)  #记录奖励大小
    #     if self.Step>=self.Max_Step:
    #         self.done=True
    #         self.score+=global_r
    #         with open('path.csv', 'w', newline='') as csvfile:
    #             csvwriter = csv.writer(csvfile)
    #             for data in self.path:  # 假设有10次迭代
    #                 csvwriter.writerow(data)
    #         return global_r,True,'success'
    #     else:
    #         self.score+=global_r
    #         return global_r,False,'normal' 
                                                        
    #  ██████╗ ██████╗ ███████╗███████╗██████╗ ██╗   ██╗
    # ██╔════╝ ██╔══██╗██╔════╝██╔════╝██╔══██╗╚██╗ ██╔╝
    # ██║  ███╗██████╔╝█████╗  █████╗  ██║  ██║ ╚████╔╝ 
    # ██║   ██║██╔══██╗██╔══╝  ██╔══╝  ██║  ██║  ╚██╔╝  
    # ╚██████╔╝██║  ██║███████╗███████╗██████╔╝   ██║   
    #  ╚═════╝ ╚═╝  ╚═╝╚══════╝╚══════╝╚═════╝    ╚═╝                                                 
    #最大覆盖贪心策略
    # def update(self,action):
    #     global_r=0  #全局任务奖励
    #     self.Step+=1    #全局步长统计

    #     min_dis=99999
    #     min_act=0
    #     for tri_ind in range(9):
    #         act=self.act[tri_ind]  
    #         dx=self.V_vector.x+act[0]*math.cos(act[1])
    #         dy=self.V_vector.y+act[0]*math.sin(act[1])
    #         #判断相对位移
    #         px=self.position.x+dx   #变更x坐标
    #         py=self.position.y+dy   #变更y坐标标
    #         if Eu_Loc_distance(Loc(px,py,0),Loc(self.route[self.goal_ind][0],self.route[self.goal_ind][1],0))<min_dis:
    #             min_dis=Eu_Loc_distance(Loc(px,py,0),Loc(self.route[self.goal_ind][0],self.route[self.goal_ind][1],0))
    #             min_act=tri_ind
    #     act=self.act[min_act]  
    #     self.V_vector.x=self.V_vector.x+act[0]*math.cos(act[1])
    #     self.V_vector.y=self.V_vector.y+act[0]*math.sin(act[1])
    #     self.V=self.Calc_V()   #计算速度大小,并自适应调整
    #     self.P_fly=self.Calc_Fly_Power()  #计算得到飞行功率
    #     sum_power=self.P_fly+self.Communication_power   #计算总功率
    #     #判断相对位移
    #     self.position.x+=self.V_vector.x   #变更x坐标
    #     self.position.y+=self.V_vector.y    #变更y坐标标
    #     self.path.append([self.position.x,self.position.y,self.V])
    #     self.V_record.append(self.V)

    #     #如果到达既定目标点，变更目标点
    #     if Eu_Loc_distance(Loc(self.position.x,self.position.y,0),Loc(self.route[self.goal_ind][0],self.route[self.goal_ind][1],0))<=15:
    #         self.goal_ind=(self.goal_ind+1)%(len(self.route))
            
    #     #更新UE任务卸载部分的状态
    #     if self.position.x>=self.env.len:
    #         self.position.x=self.env.len-1
    #         self.V_vector.x=(-self.V_vector.x)  #速度反转
    #         global_r-=10
    #     if self.position.x<0:
    #         self.position.x=0
    #         self.V_vector.x=(-self.V_vector.x)  #速度反转
    #         global_r-=10
    #     if self.position.y>=self.env.width:
    #         self.position.y=self.env.width-1
    #         self.V_vector.y=(-self.V_vector.y)  #速度反转
    #         global_r-=10
    #     if self.position.y<0:
    #         self.position.y=0
    #         self.V_vector.y=(-self.V_vector.y)  #速度反转
    #         global_r-=10
    #     #UE运行
    #     for ue in self.UEs:
    #         ue.run()
    #     #self.Closed_UEs = sorted(self.UEs , key=lambda ue: ue.dis2uav) #按距离大小排序
    #     self.Covered_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==1]   #筛选出可收集的
    #     self.comm_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==2]   #筛选出可通讯的ue
    #     self.num_covered_ue=len(self.Covered_UEs)  #统计同时覆盖的UE数目，平均分配计算资源
    #     self.num_comm_ue=len(self.comm_UEs)
    #     #更新状态
    #     global_r+=(-0.01)*sum_power   #能量消耗惩罚
    #     self.energy_cost_total+=sum_power  #统计消耗的能量(焦耳 J)
    #     #统计25宫格的区域信息
    #     old_area_task=copy.copy(self.area_task)  #上一时刻的区域停留时间
    #     ind_x=int(self.position.x/100)   #x区域号
    #     ind_y=int(self.position.y/100)   #y区域号
    #     ind=ind_y*5+ind_x
    #     self.area_time[0,0,0,ind]+=1     #增加停留时间
    #     #无人机采集数据
    #     for ue in self.Covered_UEs:
    #         if ue.Now_covered==1:  #判断可收集UE
    #             #收集任务
    #             task=ue.trans()  #上传的任务量
    #             self.task_collect+=task     #收集的任务数目              
    #             #计算处理 
    #             executed_task_cycle=self.f_max/self.num_covered_ue  #分配cpu周期数
    #             calcuated_task=ue.Calc_task(executed_task_cycle)   #真实处理的任务数目
    #             calcuated_task=calcuated_task/ue.F*ue.D    #将周期数转换成KB大小
    #             self.task_executed+=calcuated_task     #统计处理过的任务数目
    #             self.area_task[0,0,0,ind]+=calcuated_task    #增加区域计算过的任务数目     
    #             global_r+=(0.01*calcuated_task*(1+0.00001*self.task_executed))
    #             #所有累积任务都处理完毕,获得额外奖励
    #             if (ue.D_t<=ue.D and ue.F_t<=ue.F) or (ue.F_t==ue.D_t/ue.D*ue.F and ue.D_t<ue.Max_D*0.1):
    #                 #global_r+=0.2   #额外奖励
    #                 ue.reset()
    #     #统计所有的UEs(简易版)
    #     sum_d=len([UE for UE in self.UEs if UE.Is_covered==0])   #统计没有被覆盖到的UEs数目
    #     global_r-=((sum_d/50)**2)  #未被覆盖的UE越多，惩罚越大

    #     self.R_record.append(global_r)  #记录奖励大小
    #     if self.Step>=self.Max_Step:
    #         self.done=True
    #         self.score+=global_r
    #         with open('path.csv', 'w', newline='') as csvfile:
    #             csvwriter = csv.writer(csvfile)
    #             for data in self.path:  # 假设有10次迭代
    #                 csvwriter.writerow(data)
    #         return global_r,True,'success'
    #     else:
    #         self.score+=global_r
    #         return global_r,False,'normal'                                                 

    # ███████╗███╗   ███╗███████╗ ██████╗
    # ██╔════╝████╗ ████║██╔════╝██╔════╝
    # █████╗  ██╔████╔██║█████╗  ██║     
    # ██╔══╝  ██║╚██╔╝██║██╔══╝  ██║     
    # ██║     ██║ ╚═╝ ██║███████╗╚██████╗
    # ╚═╝     ╚═╝     ╚═╝╚══════╝ ╚═════╝
    #不使用分层强化学习
    def update_SAC(self,action):
        start_SAC=time.time()   
        global_r=0  #全局任务奖励
        self.Step+=1    #全局步长统计
        act=self.act[action]  #获取动作，得到加速度的大小与方向
        #速度变更
        self.V_vector.x=self.V_vector.x+act[0]*math.cos(act[1])
        self.V_vector.y=self.V_vector.y+act[0]*math.sin(act[1])
        self.V=self.Calc_V()   #计算速度大小,并自适应调整
        self.P_fly=self.Calc_Fly_Power()  #计算得到飞行功率
        sum_power=self.P_fly+self.Communication_power   #计算总功率
        #判断相对位移
        self.position.x+=self.V_vector.x   #变更x坐标
        self.position.y+=self.V_vector.y    #变更y坐标
        self.path.append([self.position.x,self.position.y,self.V])
        self.V_record.append(self.V)
        #更新UE任务卸载部分的状态
        if self.position.x>=self.env.len:
            self.V_vector.x=(-self.V_vector.x)  #速度反转
            self.position.x+=self.V_vector.x   #变更x坐标
            global_r-=1
        if self.position.x<0:
            self.V_vector.x=(-self.V_vector.x)  #速度反转
            self.position.x+=self.V_vector.x   #变更x坐标
            global_r-=1
        if self.position.y>=self.env.width:
            self.V_vector.y=(-self.V_vector.y)  #速度反转
            self.position.y+=self.V_vector.y    #变更y坐标
            global_r-=1
        if self.position.y<0:
            self.V_vector.y=(-self.V_vector.y)  #速度反转
            self.position.y+=self.V_vector.y    #变更y坐标
            global_r-=1
        #UE运行
        for ue in self.UEs:
            ue.run()
        #self.Closed_UEs = sorted(self.UEs , key=lambda ue: ue.dis2uav) #按距离大小排序
        self.Covered_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==1]   #筛选出可收集的
        self.comm_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==2]   #筛选出可通讯的ue
        self.num_covered_ue=len(self.Covered_UEs)  #统计同时覆盖的UE数目，平均分配计算资源
        self.num_comm_ue=len(self.comm_UEs)
        #更新状态
        #global_r+=(-0.01)*sum_power   #能量消耗惩罚
        self.energy_cost_total+=sum_power  #统计消耗的能量(焦耳 J)
        #统计25宫格的区域信息
        old_area_task=copy.copy(self.area_task)  #上一时刻的区域停留时间
        ind_x=int(self.position.x/100)   #x区域号
        ind_y=int(self.position.y/100)   #y区域号
        ind=ind_y*5+ind_x
        self.area_time[0,0,0,ind]+=1     #增加停留时间
        #无人机采集数据
        cpu_rate=0   #cpu利用率
        for ue in self.Covered_UEs:
            if ue.Now_covered==1:  #判断可收集UE
                #收集任务
                task=ue.trans()  #上传的任务量
                self.task_collect+=task     #收集的任务数目              
                #计算处理
                executed_task_cycle=self.f_max/self.num_covered_ue  #分配cpu周期数
                calcuated_task=ue.Calc_task(executed_task_cycle)   #真实处理的任务数目（周期数）
                cpu_rate+=calcuated_task              #统计cpu利用率
                calcuated_task=calcuated_task/ue.F*ue.D       #转换成KB
                self.task_executed+=calcuated_task     #统计处理过的任务数目
                self.area_task[0,0,0,ind]+=calcuated_task    #增加区域计算过的任务数目
                #global_r+=(calcuated_task/sum_power)/10       #奖励为能效值
                #global_r+=(0.01*calcuated_task*(1+0*self.task_executed))
                #所有累积任务都处理完毕,获得额外奖励
                if (ue.D_t<=ue.D and ue.F_t<=ue.F) or (ue.F_t==ue.D_t/ue.D*ue.F and ue.D_t<ue.Max_D*0.1):
                    ue.reset()
        #覆盖惩罚
        sum_d=len([UE for UE in self.UEs if UE.Is_covered==0])   #统计没有被覆盖到的UEs数目
        global_r-=((sum_d/100)**2)  #未被覆盖的UE越多，惩罚越大
        #最大化cpu利用率
        #global_r-=((self.f_max-cpu_rate)*sum_power/100)**2/5
        #UE待处理任务的惩罚
        # sum_F=len([UE.F_t for UE in self.UEs])   #统计所有UEs的待处理任务
        # global_r-=((sum_F/100)**2)  #未被覆盖的UE越多，惩罚越大
        #global_r=global_r*5
        end_SAC=time.time()
        time_SAC=end_SAC-start_SAC
        self.R_record.append(global_r)  #记录奖励大小
        if self.Step>=self.Max_Step:
            self.done=True
            self.score+=global_r
            # with open('path.csv', 'w', newline='') as csvfile:
            #     csvwriter = csv.writer(csvfile)
            #     for data in self.path:  # 假设有10次迭代
            #         csvwriter.writerow(data)
            return global_r,True,'success'
        else:
            self.score+=global_r
            return global_r,False,'normal' 

    # # #简化版状态空间
    def state_SAC(self):
        state_start=time.time()
        #所有技能所需要的状态空间
        self.Min_dis=self.R
        state_map=np.zeros((1,1,1,87))
        state_map[0,0,0,0]=self.Step/150
        state_map[0,0,0,1]=self.position.x/500
        state_map[0,0,0,2]=self.position.y/500
        state_map[0,0,0,3]=self.V_vector.x/20
        state_map[0,0,0,4]=self.V_vector.y/20
        state_map[0,0,0,5]=self.task_executed/10000
        #停留时间（25维度）
        state_map[0,0,0,6:31]=self.area_time[0,0,0,:]/10
        #通讯半径内的UEs信息（28维）
        for ind,ue in enumerate(self.comm_UEs):
            if ind >=7:  #覆盖范围内可收集的ue的信息
                break
            #相对位置
            dx=ue.position.x-self.position.x
            dy=ue.position.y-self.position.y
            state_map[0,0,0,31+4*ind]=dx/100
            state_map[0,0,0,32+4*ind]=dy/100
            state_map[0,0,0,33+4*ind]=ue.F_t/5
            state_map[0,0,0,34+4*ind]=ue.trans_rate/1000
        #覆盖半径内的UEs信息（28维）
        for ind,ue in enumerate(self.Covered_UEs):
            if ind >=7:  #覆盖范围内可收集的ue的信息
                break
            #相对位置
            dx=ue.position.x-self.position.x
            dy=ue.position.y-self.position.y
            state_map[0,0,0,59+3*ind]=dx/100
            state_map[0,0,0,60+3*ind]=dy/100
            state_map[0,0,0,61+3*ind]=ue.F_t/5
            state_map[0,0,0,62+4*ind]=ue.trans_rate/1000
        state_end=time.time()
        time_p=state_end-state_start
        return copy.copy(state_map[0,0,0,:]) 
    #弱化版状态空间          
    # def state(self):
    #     #所有技能所需要的状态空间
    #     self.Min_dis=self.R
    #     state_map=np.zeros((1,1,1,87))
    #     state_map[0,0,0,0]=self.Step/150
    #     state_map[0,0,0,1]=self.position.x/500
    #     state_map[0,0,0,2]=self.position.y/500
    #     state_map[0,0,0,3]=self.V_vector.x/20
    #     state_map[0,0,0,4]=self.V_vector.y/20
    #     state_map[0,0,0,5]=self.task_executed/10000
    #     #停留时间（25维度）
    #     state_map[0,0,0,6:31]=self.area_time[0,0,0,:]/10
    #     #通讯半径内的UEs信息（28维）
    #     for ind,ue in enumerate(self.comm_UEs):
    #         if ind >=7:  #覆盖范围内可收集的ue的信息
    #             break
    #         #相对位置
    #         dx=ue.position.x-self.position.x
    #         dy=ue.position.y-self.position.y
    #         state_map[0,0,0,31+4*ind]=dx/100
    #         state_map[0,0,0,32+4*ind]=dy/100
    #         state_map[0,0,0,33+4*ind]=ue.F_t/5
    #         state_map[0,0,0,34+4*ind]=ue.trans_rate/1000
    #     #覆盖半径内的UEs信息（28维）
    #     for ind,ue in enumerate(self.Covered_UEs):
    #         if ind >=7:  #覆盖范围内可收集的ue的信息
    #             break
    #         #相对位置
    #         dx=ue.position.x-self.position.x
    #         dy=ue.position.y-self.position.y
    #         state_map[0,0,0,59+3*ind]=dx/100
    #         state_map[0,0,0,60+3*ind]=dy/100
    #         state_map[0,0,0,61+3*ind]=ue.F_t/5
    #         state_map[0,0,0,62+4*ind]=ue.trans_rate/1000
    #     return copy.copy(state_map[0,0,0,:])      

    #分层强化学习动作更新
    # ██╗  ██╗██████╗ ██████╗ ██╗     ███╗   ██╗
    # ██║  ██║██╔══██╗██╔══██╗██║     ████╗  ██║
    # ███████║██║  ██║██████╔╝██║     ██╔██╗ ██║
    # ██╔══██║██║  ██║██╔══██╗██║     ██║╚██╗██║
    # ██║  ██║██████╔╝██║  ██║███████╗██║ ╚████║
    # ╚═╝  ╚═╝╚═════╝ ╚═╝  ╚═╝╚══════╝╚═╚═══╝                                     
    def update_SHDRLN(self,action):
        #统计KL散度
        # state_test=self.state()
        # KL_cal=[]
        # SelfPolicy=self.Trainer.get_policy(state_test)
        # random_action=[]
        # # for uav in self.env.Agents:   #分别对所有其他的UAV计算策略的KL散度
        # #     OtherPolicy=uav.Trainer.get_policy(state_test)
        # #     KL_=kl_divergence(OtherPolicy,SelfPolicy)
        # #     KL_cal.append(round(KL_,2))   #保留两位小数
        # # if len(self.sum_KL)==0:
        # #     self.sum_KL=KL_cal
        # # else:
        # #     sum_ = list(map(lambda x, y: x + y, self.sum_KL, KL_cal))
        # #     self.sum_KL=sum_
        # for spn in self.SPNs:   #分别对所有其他的SPNs计算策略的KL散度
        #     state_tensor = torch.tensor([state_test], dtype=torch.float).to(device)
        #     OtherPolicy=spn(state_tensor)
        #     KL_=kl_divergence(OtherPolicy,SelfPolicy)
        #     KL_cal.append(round(KL_,2))   #保留两位小数
        #     action_dist = torch.distributions.Categorical(OtherPolicy)
        #     test_act = action_dist.sample()
        #     random_action.append(test_act)
        # if len(self.sum_KL)==0:
        #     self.sum_KL=KL_cal
        # else:
        #     sum_ = list(map(lambda x, y: x + y, self.sum_KL, KL_cal))
        #     self.sum_KL=sum_
        # # ████████╗███████╗███████╗████████╗
        # # ╚══██╔══╝██╔════╝██╔════╝╚══██╔══╝
        # #     ██║   █████╗  ███████╗   ██║   
        # action=random.choice(random_action) #测试，随机选取一个SPN执行动作,不测试时请删除！！！！！！！！！！！
        # #     ██║   ██╔══╝  ╚════██║   ██║   
        # #     ██║   ███████╗███████║   ██║   
        # #     ╚═╝   ╚══════╝╚══════╝   ╚═╝      

        #action=5 #测试单个DSN的效率
        #action为选择的DSN索引
        start_SHDRLN=time.time()
        r_discount=0  #折扣奖励值之和
        r_real=0     #真实奖励之和
        self.step_skill=0   #动作步长
        #self.path.append(action)  #统计动作
        if action==0:
            #初始化部分
            while True:
                state=self.state_Skill1() #用于技能1的状态值
                state = torch.tensor([state], dtype=torch.float).to(device)
                action_skill1=self.DSNs[0](state).data.max(1)[1].view(1, 1)   #直接通过模型得到输出
                r0,done,_=self.update_Skill(action_skill1)  #执行动作
                r_real=r_real+r0    
                if done:
                    break
        elif action==1:
            #初始化部分
            while True:  
                state=self.state_Skill2() #用于技能1的状态值
                state = torch.tensor([state], dtype=torch.float).to(device)
                action_skill2=self.DSNs[1](state).data.max(1)[1].view(1, 1)   #直接通过模型得到输出
                r0,done,_=self.update_Skill(action_skill2)  #执行动作
                r_real=r_real+r0  #真实获得的奖励值之和
                if done:
                    break
        elif action==2:
        #else:
            #采用默认策略，只进行3步决策
            while True:  
                state=self.state_Skill3() #用于技能1的状态值
                state = torch.tensor([state], dtype=torch.float).to(device)
                action_skill3=self.DSNs[2](state).data.max(1)[1].view(1, 1)   #直接通过模型得到输出
                r0,done,_=self.update_Skill(action_skill3)  #执行动作
                r_real=r_real+r0  #真实获得的奖励值之和
                if done:
                    break
        elif action==3:
            #初始化部分
            while True:  
                state=self.state_Skill4() #用于技能1的状态值
                state = torch.tensor([state], dtype=torch.float).to(device)
                action_skill4=self.DSNs[3](state).data.max(1)[1].view(1, 1)   #直接通过模型得到输出
                r0,done,_=self.update_Skill(action_skill4)  #执行动作
                r_real=r_real+r0  #真实获得的奖励值之和
                if done:
                    break
        elif action==4:
            #初始化部分
            while True:  
                state=self.state_Skill5() #用于技能1的状态值
                state = torch.tensor([state], dtype=torch.float).to(device)
                action_skill5=self.DSNs[4](state).data.max(1)[1].view(1, 1)   #直接通过模型得到输出
                r0,done,_=self.update_Skill(action_skill5)  #执行动作
                r_real=r_real+r0  #真实获得的奖励值之和
                if done:
                    break
        elif action==5:
            #初始化部分
            while True:  
                state=self.state_Skill6() #用于技能1的状态值
                state = torch.tensor([state], dtype=torch.float).to(device)
                action_skill5=self.DSNs[5](state).data.max(1)[1].view(1, 1)   #直接通过模型得到输出
                r0,done,_=self.update_Skill(action_skill5)  #执行动作
                r_real=r_real+r0  #真实获得的奖励值之和
                if done:
                    break
        else:
            #保持神经网络与SAC一致
            while True:  
                state=self.state_Skill6() #用于技能1的状态值
                state = torch.tensor([state], dtype=torch.float).to(device)
                action_skill5=self.DSNs[5](state).data.max(1)[1].view(1, 1)   #直接通过模型得到输出
                r0,done,_=self.update_Skill(action_skill5)  #执行动作
                r_real=r_real+r0  #真实获得的奖励值之和
                if done:
                    break
        end_SHDRLN=time.time()
        time_SHDRLN=end_SHDRLN-start_SHDRLN
        #整体运行超时
        if self.Step>=self.Max_Step:
            self.done=True
            self.score+=r_real
            with open('path.csv', 'w', newline='') as csvfile:
                csvwriter = csv.writer(csvfile)
                for data in self.path:  # 假设有10次迭代
                    csvwriter.writerow(data)
            return r_real,True,'success'
        else:
            self.score+=r_real
            return r_real,False,'normal'
    #SHDRLN整体需要的状态空间    
    def state_SHDRLN(self):
        state_start=time.time()
        #所有技能所需要的状态空间
        state_map=np.zeros((1,1,1,87))
        state_map[0,0,0,0]=self.Step/150
        state_map[0,0,0,1]=self.position.x/500
        state_map[0,0,0,2]=self.position.y/500
        state_map[0,0,0,3]=self.V_vector.x/20
        state_map[0,0,0,4]=self.V_vector.y/20
        state_map[0,0,0,5]=self.task_executed/10000
        state_map[0,0,0,6]=self.task_collect/10000
        #地图的覆盖率情况(25维度)：全局信息
        for ue in self.UEs:
            indx=int(ue.position.x/100)
            indy=int(ue.position.y/100)
            ind=indy*5+indx
            if ue.Is_covered==1:
                state_map[0,0,0,6+ind]+=0.1   #统计每个区域没有覆盖到的UEs数目
        #通讯半径内的UEs信息（15维）
        for ind,ue in enumerate(self.comm_UEs):
            if ind >=5:  #覆盖范围内可收集的ue的信息
                break
            #相对位置
            dx=ue.position.x-self.position.x
            dy=ue.position.y-self.position.y
            state_map[0,0,0,32+3*ind]=dx/100
            state_map[0,0,0,33+3*ind]=dy/100
            state_map[0,0,0,34+3*ind]=ue.F_t/5
        #覆盖半径内的UEs信息（15维）
        for ind,ue in enumerate(self.Covered_UEs):
            if ind >=5:  #覆盖范围内可收集的ue的信息
                break
            #相对位置
            dx=ue.position.x-self.position.x
            dy=ue.position.y-self.position.y
            state_map[0,0,0,47+3*ind]=dx/100
            state_map[0,0,0,48+3*ind]=dy/100
            state_map[0,0,0,49+3*ind]=ue.F_t/5
        #区域停留时间信息（25维）
        state_map[0,0,0,62:]=self.area_time/10
        state_end=time.time()
        time_p=state_end-state_start
        return copy.copy(state_map[0,0,0,:]) 
    #根据不同技能反馈的动作进行决策，是整体状态的更新,所有新增值变更状态都添加到这里
    def update_Skill(self,action):
        start_SHDRLN=time.time()
        #执行技能动作
        global_r=0  #全局任务奖励
        self.Step+=1    #全局步长统计
        self.step_skill+=1 #局部技能步数统计
        act=self.act[action]  #获取动作，得到加速度的大小与方向
        #速度变更
        self.V_vector.x=self.V_vector.x+act[0]*math.cos(act[1])
        self.V_vector.y=self.V_vector.y+act[0]*math.sin(act[1])
        self.V=self.Calc_V()   #计算速度大小,并自适应调整
        self.P_fly=self.Calc_Fly_Power()  #计算得到飞行功率
        sum_power=self.P_fly+self.Communication_power   #计算总功率
        #判断相对位移
        self.position.x+=self.V_vector.x   #变更x坐标
        self.position.y+=self.V_vector.y    #变更y坐标
       # self.path.append(action)
        self.V_record.append(self.V)
        self.path.append([self.position.x,self.position.y,self.V])
        #更新UE任务卸载部分的状态
        if self.position.x>=self.env.len:
            self.position.x=self.env.len-1
            self.V_vector.x=(-self.V_vector.x)  #速度反转
            global_r-=1
        if self.position.x<0:
            self.position.x=0
            self.V_vector.x=(-self.V_vector.x)  #速度反转
            global_r-=1
        if self.position.y>=self.env.width:
            self.position.y=self.env.width-1
            self.V_vector.y=(-self.V_vector.y)  #速度反转
            global_r-=1
        if self.position.y<0:
            self.position.y=0
            self.V_vector.y=(-self.V_vector.y)  #速度反转
            global_r-=1
        #UE运行
        for ue in self.UEs:
            ue.run()
        #self.Closed_UEs = sorted(self.UEs , key=lambda ue: ue.dis2uav) #按距离大小排序
        self.Covered_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==1]   #筛选出可收集的
        self.comm_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==2]   #筛选出可通讯的ue
        self.num_covered_ue=len(self.Covered_UEs)  #统计同时覆盖的UE数目，平均分配计算资源
        self.num_comm_ue=len(self.comm_UEs)
        #更新状态
        global_r+=(-0.01)*sum_power   #能量消耗惩罚
        self.energy_cost_total+=sum_power  #统计消耗的能量(焦耳 J)
        #统计25宫格的区域信息
        old_area_task=copy.copy(self.area_task)  #上一时刻的区域停留时间
        ind_x=int(self.position.x/100)   #x区域号
        ind_y=int(self.position.y/100)   #y区域号
        ind=ind_y*5+ind_x
        self.area_time[0,0,0,ind]+=1     #增加停留时间
        #无人机采集数据
        cpu_rate=0   #cpu利用率
        for ue in self.Covered_UEs:
            if ue.Now_covered==1:  #判断可收集UE
                #收集任务
                task=ue.trans()  #上传的任务量
                self.task_collect+=task     #收集的任务数目              
                #计算处理
                executed_task_cycle=self.f_max/self.num_covered_ue  #分配cpu周期数
                calcuated_task=ue.Calc_task(executed_task_cycle)   #真实处理的任务数目（周期数）
                cpu_rate+=calcuated_task              #统计cpu利用率
                calcuated_task=calcuated_task/ue.F*ue.D       #转换成KB
                self.task_executed+=calcuated_task     #统计处理过的任务数目
                self.area_task[0,0,0,ind]+=calcuated_task    #增加区域计算过的任务数目     
                global_r+=(0.01*calcuated_task*(1+0*self.task_executed))
                #所有累积任务都处理完毕,获得额外奖励
                if (ue.D_t<=ue.D and ue.F_t<=ue.F) or (ue.F_t==ue.D_t/ue.D*ue.F and ue.D_t<ue.Max_D*0.1):
                    ue.reset()
        #覆盖惩罚
        sum_d=len([UE for UE in self.UEs if UE.Is_covered==0])   #统计没有被覆盖到的UEs数目
        #global_r-=((sum_d/50)**2)  #未被覆盖的UE越多，惩罚越大
        #最大化cpu利用率
        #global_r-=((self.f_max-cpu_rate)/self.f_max)**2
        #UE待处理任务的惩罚
        sum_F=len([UE.F_t for UE in self.UEs])   #统计所有UEs的待处理任务
        #global_r-=((sum_F/50)**2)  #未被覆盖的UE越多，惩罚越大
        self.R_record.append(global_r)  #记录奖励大小
        end_SHDRLN=time.time()
        time_SHDRLN=end_SHDRLN-start_SHDRLN
        if self.Step>=self.Max_Step:
            return global_r,True,'success'
        elif self.step_skill>=self.step_skill_max:
            return global_r,True,'success'
        else:
            return global_r,False,'normal' 
           
       

    #技能1                                                                      
    # ███████╗██╗  ██╗██╗██╗     ██╗          ██╗
    # ██╔════╝██║ ██╔╝██║██║     ██║         ███║
    # ███████╗█████╔╝ ██║██║     ██║         ╚██║
    # ╚════██║██╔═██╗ ██║██║     ██║          ██║
    # ███████║██║  ██╗██║███████╗███████╗     ██║
    # ╚══════╝╚═╝  ╚═╝╚═╝╚══════╝╚══════╝     ╚═╝
    #执行技能1：往覆盖UEs数目最大的策略
    # def update(self,action):
    #     global_r=0  #全局任务奖励
    #     self.Step+=1    #全局步长统计
    #     act=self.act[action]  #获取动作，得到加速度的大小与方向
    #     #速度变更
    #     self.V_vector.x=self.V_vector.x+act[0]*math.cos(act[1])
    #     self.V_vector.y=self.V_vector.y+act[0]*math.sin(act[1])
    #     self.V=self.Calc_V()   #计算速度大小,并自适应调整
    #     self.P_fly=self.Calc_Fly_Power()  #计算得到飞行功率
    #     sum_power=self.P_fly+self.Communication_power   #计算总功率
    #     #判断相对位移
    #     self.position.x+=self.V_vector.x   #变更x坐标
    #     self.position.y+=self.V_vector.y    #变更y坐标
    #     self.path.append(action)
    #     self.V_record.append(self.V)
    #     #更新UE任务卸载部分的状态
    #     if self.position.x>=self.env.len:
    #         self.position.x=self.env.len-1
    #         self.V_vector.x=(-self.V_vector.x)  #速度反转
    #         global_r-=10
    #     if self.position.x<0:
    #         self.position.x=0
    #         self.V_vector.x=(-self.V_vector.x)  #速度反转
    #         global_r-=10
    #     if self.position.y>=self.env.width:
    #         self.position.y=self.env.width-1
    #         self.V_vector.y=(-self.V_vector.y)  #速度反转
    #         global_r-=10
    #     if self.position.y<0:
    #         self.position.y=0
    #         self.V_vector.y=(-self.V_vector.y)  #速度反转
    #         global_r-=10
    #     #UE运行
    #     for ue in self.UEs:
    #         ue.run()
    #     #self.Closed_UEs = sorted(self.UEs , key=lambda ue: ue.dis2uav) #按距离大小排序
    #     self.Covered_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==1]   #筛选出可收集的
    #     self.comm_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==2]   #筛选出可通讯的ue
    #     self.num_covered_ue=len(self.Covered_UEs)  #统计同时覆盖的UE数目，平均分配计算资源
    #     self.num_comm_ue=len(self.comm_UEs)
    #     #更新状态
    #     self.energy_cost_total+=sum_power  #统计消耗的能量(焦耳 J)
    #     #统计25宫格的区域信息
    #     old_area_task=copy.copy(self.area_task)  #上一时刻的区域停留时间
    #     ind_x=int(self.position.x/100)   #x区域号
    #     ind_y=int(self.position.y/100)   #y区域号
    #     ind=ind_y*5+ind_x
    #     self.area_time[0,0,0,ind]+=1     #增加停留时间
    #     #无人机采集数据
    #     cpu_rate=0   #cpu利用率
    #     for ue in self.Covered_UEs:
    #         if ue.Now_covered==1:  #判断可收集UE
    #             #收集任务
    #             task=ue.trans()  #上传的任务量
    #             self.task_collect+=task     #收集的任务数目              
    #             #计算处理
    #             executed_task_cycle=self.f_max/self.num_covered_ue  #分配cpu周期数
    #             calcuated_task=ue.Calc_task(executed_task_cycle)   #真实处理的任务数目（周期数）
    #             cpu_rate+=calcuated_task              #统计cpu利用率
    #             calcuated_task=calcuated_task/ue.F*ue.D       #转换成KB
    #             self.task_executed+=calcuated_task     #统计处理过的任务数目
    #             self.area_task[0,0,0,ind]+=calcuated_task    #增加区域计算过的任务数目     
    #             #global_r+=(0.03*calcuated_task*(1+0*self.task_executed))
    #             #所有累积任务都处理完毕,获得额外奖励
    #             if (ue.D_t<=ue.D and ue.F_t<=ue.F) or (ue.F_t==ue.D_t/ue.D*ue.F and ue.D_t<ue.Max_D*0.1):
    #                 ue.reset()
    #     #最大化cpu利用率
    #     global_r+=(self.num_covered_ue-1)   #奖励值为覆盖半径内用户数目-观测半径内的用户
    #     self.R_record.append(global_r)  #记录奖励大小
    #     if self.Step>=self.Max_Step:
    #         self.done=True
    #         self.score+=global_r
    #         return global_r,True,'success'
    #     elif self.Step%5==4:
    #         self.done=False
    #         self.score+=global_r
    #         return global_r,True,'normal'
    #     else:
    #         self.score+=global_r
    #         return global_r,False,'normal' 

    # #skill 1状态空间
    # def state(self):
    def state_Skill1(self):
        #所有技能所需要的状态空间
        self.Min_dis=self.R
        state_map=np.zeros((1,1,1,22))
        state_map[0,0,0,0]=self.V_vector.x/20
        state_map[0,0,0,1]=self.V_vector.y/20
        # state_map[0,0,0,2]=self.position.x/500
        # state_map[0,0,0,3]=self.position.y/500
        #通讯半径内的UEs信息（10维）
        for ind,ue in enumerate(self.comm_UEs):
            if ind >=5:  #覆盖范围内可收集的ue的信息
                break
            #相对位置
            dx=ue.position.x-self.position.x
            dy=ue.position.y-self.position.y
            state_map[0,0,0,2+2*ind]=dx/100
            state_map[0,0,0,3+2*ind]=dy/100
        #覆盖半径内的UEs信息（10维）
        for ind,ue in enumerate(self.Covered_UEs):
            if ind >=5:  #覆盖范围内可收集的ue的信息
                break
            #相对位置
            dx=ue.position.x-self.position.x
            dy=ue.position.y-self.position.y
            state_map[0,0,0,12+2*ind]=dx/100
            state_map[0,0,0,13+2*ind]=dy/100
        return copy.copy(state_map[0,0,0,:])   

                                                                      
    # ███████╗██╗  ██╗██╗██╗     ██╗         ██████╗     
    # ██╔════╝██║ ██╔╝██║██║     ██║         ╚════██╗    
    # ███████╗█████╔╝ ██║██║     ██║          █████╔╝    
    # ╚════██║██╔═██╗ ██║██║     ██║         ██╔═══╝     
    # ███████║██║  ██╗██║███████╗███████╗    ███████╗    
    # ╚══════╝╚═╝  ╚═╝╚═╝╚══════╝╚══════╝    ╚══════╝    
                                                                                                                                       
    #执行技能2：覆盖UEs的数据量最大
    # def update(self,action):
    #     global_r=0  #全局任务奖励
    #     self.Step+=1    #全局步长统计
    #     act=self.act[action]  #获取动作，得到加速度的大小与方向
    #     #速度变更
    #     self.V_vector.x=self.V_vector.x+act[0]*math.cos(act[1])
    #     self.V_vector.y=self.V_vector.y+act[0]*math.sin(act[1])
    #     self.V=self.Calc_V()   #计算速度大小,并自适应调整
    #     self.P_fly=self.Calc_Fly_Power()  #计算得到飞行功率
    #     sum_power=self.P_fly+self.Communication_power   #计算总功率
    #     #判断相对位移
    #     self.position.x+=self.V_vector.x   #变更x坐标
    #     self.position.y+=self.V_vector.y    #变更y坐标
    #     self.path.append(action)
    #     self.V_record.append(self.V)
    #     #更新UE任务卸载部分的状态
    #     if self.position.x>=self.env.len:
    #         self.position.x=self.env.len-1
    #         self.V_vector.x=(-self.V_vector.x)  #速度反转
    #         global_r-=10
    #     if self.position.x<0:
    #         self.position.x=0
    #         self.V_vector.x=(-self.V_vector.x)  #速度反转
    #         global_r-=10
    #     if self.position.y>=self.env.width:
    #         self.position.y=self.env.width-1
    #         self.V_vector.y=(-self.V_vector.y)  #速度反转
    #         global_r-=10
    #     if self.position.y<0:
    #         self.position.y=0
    #         self.V_vector.y=(-self.V_vector.y)  #速度反转
    #         global_r-=10
    #     #UE运行
    #     for ue in self.UEs:
    #         ue.run()
    #     #self.Closed_UEs = sorted(self.UEs , key=lambda ue: ue.dis2uav) #按距离大小排序
    #     self.Covered_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==1]   #筛选出可收集的
    #     self.comm_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==2]   #筛选出可通讯的ue
    #     #最大化覆盖UEs的任务数据量
    #     sum_F=sum([UE.F_t for UE in self.Covered_UEs])
    #     global_r+=(sum_F/5-1)   
        
    #     self.num_covered_ue=len(self.Covered_UEs)  #统计同时覆盖的UE数目，平均分配计算资源
    #     self.num_comm_ue=len(self.comm_UEs)
    #     #更新状态
    #     self.energy_cost_total+=sum_power  #统计消耗的能量(焦耳 J)
    #     #统计25宫格的区域信息
    #     old_area_task=copy.copy(self.area_task)  #上一时刻的区域停留时间
    #     ind_x=int(self.position.x/100)   #x区域号
    #     ind_y=int(self.position.y/100)   #y区域号
    #     ind=ind_y*5+ind_x
    #     self.area_time[0,0,0,ind]+=1     #增加停留时间
    #     #无人机采集数据
    #     cpu_rate=0   #cpu利用率
    #     for ue in self.Covered_UEs:
    #         if ue.Now_covered==1:  #判断可收集UE
    #             #收集任务
    #             task=ue.trans()  #上传的任务量
    #             self.task_collect+=task     #收集的任务数目              
    #             #计算处理
    #             executed_task_cycle=self.f_max/self.num_covered_ue  #分配cpu周期数
    #             calcuated_task=ue.Calc_task(executed_task_cycle)   #真实处理的任务数目（周期数）
    #             cpu_rate+=calcuated_task              #统计cpu利用率
    #             calcuated_task=calcuated_task/ue.F*ue.D       #转换成KB
    #             self.task_executed+=calcuated_task     #统计处理过的任务数目
    #             self.area_task[0,0,0,ind]+=calcuated_task    #增加区域计算过的任务数目     
    #             #global_r+=(0.03*calcuated_task*(1+0*self.task_executed))
    #             #所有累积任务都处理完毕,获得额外奖励
    #             if (ue.D_t<=ue.D and ue.F_t<=ue.F) or (ue.F_t==ue.D_t/ue.D*ue.F and ue.D_t<ue.Max_D*0.1):
    #                 ue.reset()
        
    #     self.R_record.append(global_r)  #记录奖励大小
    #     if self.Step>=self.Max_Step:
    #         self.done=True
    #         self.score+=global_r
    #         return global_r,True,'success'
    #     elif self.Step%5==4:
    #         self.done=False
    #         self.score+=global_r
    #         return global_r,True,'normal'
    #     else:
    #         self.score+=global_r
    #         return global_r,False,'normal' 
        
    # #skill 2状态空间
    def state_Skill2(self):
    #def state(self):
        #所有技能所需要的状态空间
        self.Min_dis=self.R
        state_map=np.zeros((1,1,1,34))
        state_map[0,0,0,0]=self.V_vector.x/20
        state_map[0,0,0,1]=self.V_vector.y/20
        state_map[0,0,0,2]=self.position.x/500
        state_map[0,0,0,3]=self.position.y/500
        #通讯半径内的UEs信息（15维）
        for ind,ue in enumerate(self.comm_UEs):
            if ind >=5:  #覆盖范围内可收集的ue的信息
                break
            #相对位置
            dx=ue.position.x-self.position.x
            dy=ue.position.y-self.position.y
            state_map[0,0,0,4+3*ind]=dx/100
            state_map[0,0,0,5+3*ind]=dy/100
            state_map[0,0,0,6+3*ind]=ue.F_t/5
        #覆盖半径内的UEs信息（15维）
        for ind,ue in enumerate(self.Covered_UEs):
            if ind >=5:  #覆盖范围内可收集的ue的信息
                break
            #相对位置
            dx=ue.position.x-self.position.x
            dy=ue.position.y-self.position.y
            state_map[0,0,0,19+3*ind]=dx/100
            state_map[0,0,0,20+3*ind]=dy/100
            state_map[0,0,0,21+3*ind]=ue.F_t/5
        return copy.copy(state_map[0,0,0,:])   
    
    # ███████╗██╗  ██╗██╗██╗     ██╗         ██████╗ 
    # ██╔════╝██║ ██╔╝██║██║     ██║         ╚════██╗
    # ███████╗█████╔╝ ██║██║     ██║          █████╔╝
    # ╚════██║██╔═██╗ ██║██║     ██║          ╚═══██╗
    # ███████║██║  ██╗██║███████╗███████╗    ██████╔╝
    # ╚══════╝╚═╝  ╚═╝╚═╝╚══════╝╚══════╝    ╚═════╝ 
    #执行技能3：控制速度使能效最大化
    # def update(self,action):
    #     global_r=0  #全局任务奖励
    #     self.Step+=1    #全局步长统计
    #     act=self.act[action]  #获取动作，得到加速度的大小与方向
    #     #速度变更
    #     self.V_vector.x=self.V_vector.x+act[0]*math.cos(act[1])
    #     self.V_vector.y=self.V_vector.y+act[0]*math.sin(act[1])
    #     self.V=self.Calc_V()   #计算速度大小,并自适应调整
    #     self.P_fly=self.Calc_Fly_Power()  #计算得到飞行功率
    #     sum_power=self.P_fly+self.Communication_power   #计算总功率
    #     #判断相对位移
    #     self.position.x+=self.V_vector.x   #变更x坐标
    #     self.position.y+=self.V_vector.y    #变更y坐标
    #     self.path.append(action)
    #     self.V_record.append(self.V)
    #     #更新UE任务卸载部分的状态
    #     if self.position.x>=self.env.len:
    #         self.position.x=self.env.len-1
    #         self.V_vector.x=(-self.V_vector.x)  #速度反转
    #         global_r-=10
    #     if self.position.x<0:
    #         self.position.x=0
    #         self.V_vector.x=(-self.V_vector.x)  #速度反转
    #         global_r-=10
    #     if self.position.y>=self.env.width:
    #         self.position.y=self.env.width-1
    #         self.V_vector.y=(-self.V_vector.y)  #速度反转
    #         global_r-=10
    #     if self.position.y<0:
    #         self.position.y=0
    #         self.V_vector.y=(-self.V_vector.y)  #速度反转
    #         global_r-=10
    #     #UE运行
    #     for ue in self.UEs:
    #         ue.run()
    #     #self.Closed_UEs = sorted(self.UEs , key=lambda ue: ue.dis2uav) #按距离大小排序
    #     self.Covered_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==1]   #筛选出可收集的
    #     self.comm_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==2]   #筛选出可通讯的ue
    #     self.num_covered_ue=len(self.Covered_UEs)  #统计同时覆盖的UE数目，平均分配计算资源
    #     self.num_comm_ue=len(self.comm_UEs)
    #     #更新状态
    #     self.energy_cost_total+=sum_power  #统计消耗的能量(焦耳 J)
    #     #统计25宫格的区域信息
    #     old_area_task=copy.copy(self.area_task)  #上一时刻的区域停留时间
    #     ind_x=int(self.position.x/100)   #x区域号
    #     ind_y=int(self.position.y/100)   #y区域号
    #     ind=ind_y*5+ind_x
    #     self.area_time[0,0,0,ind]+=1     #增加停留时间
    #     #无人机采集数据
    #     cpu_rate=0   #cpu利用率
    #     for ue in self.Covered_UEs:
    #         if ue.Now_covered==1:  #判断可收集UE
    #             #收集任务
    #             task=ue.trans()  #上传的任务量
    #             self.task_collect+=task     #收集的任务数目              
    #             #计算处理
    #             executed_task_cycle=self.f_max/self.num_covered_ue  #分配cpu周期数
    #             calcuated_task=ue.Calc_task(executed_task_cycle)   #真实处理的任务数目（周期数）
    #             cpu_rate+=calcuated_task              #统计cpu利用率
    #             calcuated_task=calcuated_task/ue.F*ue.D       #转换成KB
    #             self.task_executed+=calcuated_task     #统计处理过的任务数目
    #             self.area_task[0,0,0,ind]+=calcuated_task    #增加区域计算过的任务数目     
    #             #global_r+=(0.03*calcuated_task*(1+0*self.task_executed))
    #             #所有累积任务都处理完毕,获得额外奖励
    #             if (ue.D_t<=ue.D and ue.F_t<=ue.F) or (ue.F_t==ue.D_t/ue.D*ue.F and ue.D_t<ue.Max_D*0.1):
    #                 ue.reset()
    #     global_r+=(self.task_executed/(self.energy_cost_total+1))
    #     self.R_record.append(global_r)  #记录奖励大小
    #     if self.Step>=self.Max_Step:
    #         self.done=True
    #         self.score+=global_r
    #         return global_r,True,'success'
    #     elif self.Step%10==9:
    #         self.done=False
    #         self.score+=global_r
    #         return global_r,True,'normal'
    #     else:
    #         self.score+=global_r
    #         return global_r,False,'normal' 
        
    # #skill 3状态空间
    def state_Skill3(self):
    #def state(self):
        #所有技能所需要的状态空间
        self.Min_dis=self.R
        state_map=np.zeros((1,1,1,36))
        state_map[0,0,0,0]=self.V_vector.x/20
        state_map[0,0,0,1]=self.V_vector.y/20
        state_map[0,0,0,2]=self.position.x/500
        state_map[0,0,0,3]=self.position.y/500
        state_map[0,0,0,4]=(self.P_fly+self.Communication_power)/100
        state_map[0,0,0,5]=(self.task_executed)/10000
        #通讯半径内的UEs信息（15维）
        for ind,ue in enumerate(self.comm_UEs):
            if ind >=5:  #覆盖范围内可收集的ue的信息
                break
            #相对位置
            dx=ue.position.x-self.position.x
            dy=ue.position.y-self.position.y
            state_map[0,0,0,6+3*ind]=dx/100
            state_map[0,0,0,7+3*ind]=dy/100
            state_map[0,0,0,8+3*ind]=ue.F_t/5
        #覆盖半径内的UEs信息（15维）
        for ind,ue in enumerate(self.Covered_UEs):
            if ind >=5:  #覆盖范围内可收集的ue的信息
                break
            #相对位置
            dx=ue.position.x-self.position.x
            dy=ue.position.y-self.position.y
            state_map[0,0,0,21+3*ind]=dx/100
            state_map[0,0,0,22+3*ind]=dy/100
            state_map[0,0,0,23+3*ind]=ue.F_t/5
        return copy.copy(state_map[0,0,0,:]) 
    
    # ███████╗██╗  ██╗██╗██╗     ██╗         ██╗  ██╗
    # ██╔════╝██║ ██╔╝██║██║     ██║         ██║  ██║
    # ███████╗█████╔╝ ██║██║     ██║         ███████║
    # ╚════██║██╔═██╗ ██║██║     ██║         ╚════██║
    # ███████║██║  ██╗██║███████╗███████╗         ██║
    # ╚══════╝╚═╝  ╚═╝╚═╝╚══════╝╚══════╝         ╚═╝
    #技能4，全局技能1，覆盖时间均衡
    # def update(self,action):
    #     global_r=0  #全局任务奖励
    #     self.Step+=1    #全局步长统计
    #     act=self.act[action]  #获取动作，得到加速度的大小与方向
    #     #速度变更
    #     self.V_vector.x=self.V_vector.x+act[0]*math.cos(act[1])
    #     self.V_vector.y=self.V_vector.y+act[0]*math.sin(act[1])
    #     self.V=self.Calc_V()   #计算速度大小,并自适应调整
    #     self.P_fly=self.Calc_Fly_Power()  #计算得到飞行功率
    #     sum_power=self.P_fly+self.Communication_power   #计算总功率
    #     #判断相对位移
    #     self.position.x+=self.V_vector.x   #变更x坐标
    #     self.position.y+=self.V_vector.y    #变更y坐标
    #     self.path.append(action)
    #     self.V_record.append(self.V)
    #     #更新UE任务卸载部分的状态
    #     if self.position.x>=self.env.len:
    #         self.position.x=self.env.len-1
    #         self.V_vector.x=(-self.V_vector.x)  #速度反转
    #         global_r-=10
    #     if self.position.x<0:
    #         self.position.x=0
    #         self.V_vector.x=(-self.V_vector.x)  #速度反转
    #         global_r-=10
    #     if self.position.y>=self.env.width:
    #         self.position.y=self.env.width-1
    #         self.V_vector.y=(-self.V_vector.y)  #速度反转
    #         global_r-=10
    #     if self.position.y<0:
    #         self.position.y=0
    #         self.V_vector.y=(-self.V_vector.y)  #速度反转
    #         global_r-=10
    #     #UE运行
    #     for ue in self.UEs:
    #         ue.run()
    #     #self.Closed_UEs = sorted(self.UEs , key=lambda ue: ue.dis2uav) #按距离大小排序
    #     self.Covered_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==1]   #筛选出可收集的
    #     self.comm_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==2]   #筛选出可通讯的ue
    #     self.num_covered_ue=len(self.Covered_UEs)  #统计同时覆盖的UE数目，平均分配计算资源
    #     self.num_comm_ue=len(self.comm_UEs)
    #     #更新状态
    #     self.energy_cost_total+=sum_power  #统计消耗的能量(焦耳 J)
    #     #统计25宫格的区域信息
    #     old_area_task=copy.copy(self.area_task)  #上一时刻的区域停留时间
    #     ind_x=int(self.position.x/100)   #x区域号
    #     ind_y=int(self.position.y/100)   #y区域号
    #     ind=ind_y*5+ind_x
    #     self.area_time[0,0,0,ind]+=1     #增加停留时间
    #     #无人机采集数据
    #     cpu_rate=0   #cpu利用率
    #     for ue in self.Covered_UEs:
    #         if ue.Now_covered==1:  #判断可收集UE
    #             #收集任务
    #             task=ue.trans()  #上传的任务量
    #             self.task_collect+=task     #收集的任务数目              
    #             #计算处理
    #             executed_task_cycle=self.f_max/self.num_covered_ue  #分配cpu周期数
    #             calcuated_task=ue.Calc_task(executed_task_cycle)   #真实处理的任务数目（周期数）
    #             cpu_rate+=calcuated_task              #统计cpu利用率
    #             calcuated_task=calcuated_task/ue.F*ue.D       #转换成KB
    #             self.task_executed+=calcuated_task     #统计处理过的任务数目
    #             self.area_task[0,0,0,ind]+=calcuated_task    #增加区域计算过的任务数目     
    #             #global_r+=(0.03*calcuated_task*(1+0*self.task_executed))
    #             #所有累积任务都处理完毕,获得额外奖励
    #             if (ue.D_t<=ue.D and ue.F_t<=ue.F) or (ue.F_t==ue.D_t/ue.D*ue.F and ue.D_t<ue.Max_D*0.1):
    #                 ue.reset()
    #     global_r-=(self.area_time[0,0,0,ind]/6)**2
    #     self.R_record.append(global_r)  #记录奖励大小
    #     if self.Step>=self.Max_Step:
    #         self.done=True
    #         self.score+=global_r
    #         return global_r,True,'success'
    #     elif self.Step%10==9:
    #         self.done=False
    #         self.score+=global_r
    #         return global_r,True,'normal'
    #     else:
    #         self.score+=global_r
    #         return global_r,False,'normal' 
        
    #skill 4状态空间
    #def state(self):
    def state_Skill4(self):
        #技能4所需状态,状态维度：13
        #将任务空间划分为9宫格，统计九个小区域的停留时长
        state_map=np.zeros((1,1,1,27))
        state_map[0,0,0,0:25]=self.area_time[0,0,0,:]
        state_map[0,0,0,25]=self.position.x/500  #收集的任务数目
        state_map[0,0,0,26]=self.position.y/500   #收集的任务数目
        return copy.copy(state_map[0,0,0,:])

    # ███████╗██╗  ██╗██╗██╗     ██╗         ███████╗
    # ██╔════╝██║ ██╔╝██║██║     ██║         ██╔════╝
    # ███████╗█████╔╝ ██║██║     ██║         ███████╗
    # ╚════██║██╔═██╗ ██║██║     ██║         ╚════██║
    # ███████║██║  ██╗██║███████╗███████╗    ███████║
    # ╚══════╝╚═╝  ╚═╝╚═╝╚══════╝╚══════╝    ╚══════╝                                             
    #技能5，全局覆盖策略2：保证每个区域收集的任务数目保持均匀,目标：所有区域的采集到的任务数目之和最大
    # def update(self,action):
    #     global_r=0  #全局任务奖励
    #     self.Step+=1    #全局步长统计
    #     act=self.act[action]  #获取动作，得到加速度的大小与方向
    #     #速度变更
    #     self.V_vector.x=self.V_vector.x+act[0]*math.cos(act[1])
    #     self.V_vector.y=self.V_vector.y+act[0]*math.sin(act[1])
    #     self.V=self.Calc_V()   #计算速度大小,并自适应调整
    #     self.P_fly=self.Calc_Fly_Power()  #计算得到飞行功率
    #     sum_power=self.P_fly+self.Communication_power   #计算总功率
    #     #判断相对位移
    #     self.position.x+=self.V_vector.x   #变更x坐标
    #     self.position.y+=self.V_vector.y    #变更y坐标
    #     self.path.append(action)
    #     self.V_record.append(self.V)
    #     #更新UE任务卸载部分的状态
    #     if self.position.x>=self.env.len:
    #         self.position.x=self.env.len-1
    #         self.V_vector.x=(-self.V_vector.x)  #速度反转
    #         #global_r-=10
    #     if self.position.x<0:
    #         self.position.x=0
    #         self.V_vector.x=(-self.V_vector.x)  #速度反转
    #         #global_r-=10
    #     if self.position.y>=self.env.width:
    #         self.position.y=self.env.width-1
    #         self.V_vector.y=(-self.V_vector.y)  #速度反转
    #         #global_r-=10
    #     if self.position.y<0:
    #         self.position.y=0
    #         self.V_vector.y=(-self.V_vector.y)  #速度反转
    #         #global_r-=10
    #     #UE运行
    #     sum_UEs_old=len([UE for UE in self.UEs  if UE.Is_covered==0])
    #     for ue in self.UEs:
    #         ue.run()
    #     #self.Closed_UEs = sorted(self.UEs , key=lambda ue: ue.dis2uav) #按距离大小排序
    #     self.Covered_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==1]   #筛选出可收集的
    #     self.comm_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==2]   #筛选出可通讯的ue
    #     self.num_covered_ue=len(self.Covered_UEs)  #统计同时覆盖的UE数目，平均分配计算资源
    #     self.num_comm_ue=len(self.comm_UEs)
    #     #更新状态
    #     self.energy_cost_total+=sum_power  #统计消耗的能量(焦耳 J)
    #     #统计25宫格的区域信息
    #     old_area_task=copy.copy(self.area_task)  #上一时刻的区域停留时间
    #     ind_x=int(self.position.x/100)   #x区域号
    #     ind_y=int(self.position.y/100)   #y区域号
    #     ind=ind_y*5+ind_x
    #     self.area_time[0,0,0,ind]+=1     #增加停留时间
    #     #无人机采集数据
    #     cpu_rate=0   #cpu利用率
    #     for ue in self.Covered_UEs:
    #         if ue.Now_covered==1:  #判断可收集UE
    #             #收集任务
    #             task=ue.trans()  #上传的任务量
    #             self.task_collect+=task     #收集的任务数目              
    #             #计算处理
    #             executed_task_cycle=self.f_max/self.num_covered_ue  #分配cpu周期数
    #             calcuated_task=ue.Calc_task(executed_task_cycle)   #真实处理的任务数目（周期数）
    #             cpu_rate+=calcuated_task              #统计cpu利用率
    #             calcuated_task=calcuated_task/ue.F*ue.D       #转换成KB
    #             self.task_executed+=calcuated_task     #统计处理过的任务数目
    #             self.area_task[0,0,0,ind]+=calcuated_task    #增加区域计算过的任务数目     
    #             #global_r+=(0.03*calcuated_task*(1+0*self.task_executed))
    #             #所有累积任务都处理完毕,获得额外奖励
    #             if (ue.D_t<=ue.D and ue.F_t<=ue.F) or (ue.F_t==ue.D_t/ue.D*ue.F and ue.D_t<ue.Max_D*0.1):
    #                 ue.reset()
    #     #用未被覆盖的用户总数作为惩罚
    #     #sum_UEs_new=len([UE for UE in self.UEs  if UE.Is_covered==0])
    #     sum_area=self.area_time.size-np.count_nonzero(self.area_time)  #运行时间为0的个数
    #     global_r+=(25-2*sum_area)/25
    #     #global_r-=(sum_UEs_new/120)**2
    #     self.R_record.append(global_r)  #记录奖励大小
    #     if self.Step>=self.Max_Step:
    #         self.done=True
    #         global_r+=3*(len([UE for UE in self.UEs  if UE.Is_covered==1])/10)**2  #加上覆盖的UEs数目
    #         self.score+=global_r
    #         return global_r,True,'success'
    #     # elif self.Step%30==9:
    #     #     self.done=False
    #     #     self.score+=global_r
    #     #     return global_r,True,'normal'
    #     else:
    #         self.score+=global_r
    #         return global_r,False,'normal' 
        
    # #skill 5状态空间
    #def state(self):
    def state_Skill5(self):
        #技能5所需状态
        state_map=np.zeros((1,1,1,30))
        self.area_time[self.area_time != 0] = 1   #正则化，将非0元素正则化为1
        state_map[0,0,0,0:25]=self.area_time[0,0,0,:]
        state_map[0,0,0,25]=self.position.x/500  #收集的任务数目
        state_map[0,0,0,26]=self.position.y/500   #收集的任务数目
        state_map[0,0,0,27]=self.V_vector.x/20  #收集的任务数目
        state_map[0,0,0,28]=self.V_vector.y/20   #收集的任务数目
        state_map[0,0,0,29]=len([UE for UE in self.UEs  if UE.Is_covered==1])/100  #覆盖的UEs数目 
        return copy.copy(state_map[0,0,0,:])

    # ███████╗██╗  ██╗██╗██╗     ██╗          ██████╗ 
    # ██╔════╝██║ ██╔╝██║██║     ██║         ██╔════╝ 
    # ███████╗█████╔╝ ██║██║     ██║         ███████╗ 
    # ╚════██║██╔═██╗ ██║██║     ██║         ██╔═══██╗
    # ███████║██║  ██╗██║███████╗███████╗    ╚██████╔╝
    # ╚══════╝╚═╝  ╚═╝╚═╝╚══════╝╚══════╝     ╚═════╝                                            
    #技能6，全局技能，保证覆盖区域的连通性
    # def update(self,action):
    #     global_r=0  #全局任务奖励
    #     self.Step+=1    #全局步长统计
    #     act=self.act[action]  #获取动作，得到加速度的大小与方向
    #     #速度变更
    #     self.V_vector.x=self.V_vector.x+act[0]*math.cos(act[1])
    #     self.V_vector.y=self.V_vector.y+act[0]*math.sin(act[1])
    #     self.V=self.Calc_V()   #计算速度大小,并自适应调整
    #     self.P_fly=self.Calc_Fly_Power()  #计算得到飞行功率
    #     sum_power=self.P_fly+self.Communication_power   #计算总功率
    #     #判断相对位移
    #     self.position.x+=self.V_vector.x   #变更x坐标
    #     self.position.y+=self.V_vector.y    #变更y坐标
    #     self.path.append(action)
    #     self.V_record.append(self.V)
    #     #更新UE任务卸载部分的状态
    #     if self.position.x>=self.env.len:
    #         self.position.x=self.env.len-1
    #         self.V_vector.x=(-self.V_vector.x)  #速度反转
    #         #global_r-=10
    #     if self.position.x<0:
    #         self.position.x=0
    #         self.V_vector.x=(-self.V_vector.x)  #速度反转
    #         #global_r-=10
    #     if self.position.y>=self.env.width:
    #         self.position.y=self.env.width-1
    #         self.V_vector.y=(-self.V_vector.y)  #速度反转
    #         #global_r-=10
    #     if self.position.y<0:
    #         self.position.y=0
    #         self.V_vector.y=(-self.V_vector.y)  #速度反转
    #         #global_r-=10
    #     #UE运行
    #     sum_UEs_old=len([UE for UE in self.UEs  if UE.Is_covered==0])
    #     for ue in self.UEs:
    #         ue.run()
    #     #self.Closed_UEs = sorted(self.UEs , key=lambda ue: ue.dis2uav) #按距离大小排序
    #     self.Covered_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==1]   #筛选出可收集的
    #     self.comm_UEs  = [UE for UE in self.UEs  if UE.flag==1 and UE.Now_covered==2]   #筛选出可通讯的ue
    #     self.num_covered_ue=len(self.Covered_UEs)  #统计同时覆盖的UE数目，平均分配计算资源
    #     self.num_comm_ue=len(self.comm_UEs)
    #     #更新状态
    #     self.energy_cost_total+=sum_power  #统计消耗的能量(焦耳 J)
    #     #统计25宫格的区域信息
    #     ocuppied_area_old=np.count_nonzero(self.area_time)  #统计上一s被占领过的区域数
    #     old_area_task=copy.copy(self.area_task)  #上一时刻的区域停留时间
    #     ind_x=int(self.position.x/100)   #x区域号
    #     ind_y=int(self.position.y/100)   #y区域号
    #     ind=ind_y*5+ind_x
    #     if self.area_time[0,0,0,ind]>=0:
    #         global_r-=0.2    #待在一个区域就会受到惩罚
    #     self.area_time[0,0,0,ind]+=1     #是否停留该区域
    #     ocuppied_area_new=np.count_nonzero(self.area_time)  #统计当前被占领过的区域数
    #     global_r+=3*(ocuppied_area_new-ocuppied_area_old)   #占领区域将有奖励
    #     #设计惩罚，让占领区域周围的未被占领区域尽可能少，当前区域的邻接未占领区域尽可能多
    #     count=0   #占领区域邻接的未被占领区域
    #     for x in range(5):
    #         for y in range(5):
    #             c_ind=y*5+x
    #             if self.area_time[0,0,0,c_ind]==0:
    #                 continue
    #             if x-1>=0 and self.area_time[0,0,0,c_ind-1]==0:
    #                 count+=1
    #             if x+1<=4 and self.area_time[0,0,0,c_ind+1]==0:
    #                 count+=1
    #             if  y-1>=0 and self.area_time[0,0,0,c_ind-5]==0:
    #                 count+=1
    #             if  y+1<=4 and self.area_time[0,0,0,c_ind+5]==0:
    #                 count+=1
    #             if x-1>=0 and y-1>=0 and self.area_time[0,0,0,c_ind-6]==0:
    #                 count+=1
    #             if x+1<=4 and y-1>=0 and self.area_time[0,0,0,c_ind-4]==0:
    #                 count+=1
    #             if x-1>=0 and y+1<=4 and self.area_time[0,0,0,c_ind+4]==0:
    #                 count+=1
    #             if x+1<=4 and y+1<=4 and self.area_time[0,0,0,c_ind+6]==0:
    #                 count+=1
    #     global_r+=(ocuppied_area_new-0.25*count)/5

    #     #无人机采集数据
    #     cpu_rate=0   #cpu利用率
    #     for ue in self.Covered_UEs:
    #         if ue.Now_covered==1:  #判断可收集UE
    #             #收集任务
    #             task=ue.trans()  #上传的任务量
    #             self.task_collect+=task     #收集的任务数目              
    #             #计算处理
    #             executed_task_cycle=self.f_max/self.num_covered_ue  #分配cpu周期数
    #             calcuated_task=ue.Calc_task(executed_task_cycle)   #真实处理的任务数目（周期数）
    #             cpu_rate+=calcuated_task              #统计cpu利用率
    #             calcuated_task=calcuated_task/ue.F*ue.D       #转换成KB
    #             self.task_executed+=calcuated_task     #统计处理过的任务数目
    #             self.area_task[0,0,0,ind]+=calcuated_task    #增加区域计算过的任务数目     
    #             #global_r+=(0.03*calcuated_task*(1+0*self.task_executed))
    #             #所有累积任务都处理完毕,获得额外奖励
    #             if (ue.D_t<=ue.D and ue.F_t<=ue.F) or (ue.F_t==ue.D_t/ue.D*ue.F and ue.D_t<ue.Max_D*0.1):
    #                 ue.reset()
    #     #用未被覆盖的用户总数作为惩罚
    #     #sum_UEs_new=len([UE for UE in self.UEs  if UE.Is_covered==0])
    #     # sum_area=self.area_time.size-np.count_nonzero(self.area_time)  #运行时间为0的个数
    #     # global_r+=(25-2*sum_area)/25
    #     #global_r-=(sum_UEs_new/120)**2
    #     self.R_record.append(global_r)  #记录奖励大小
    #     if self.Step>=self.Max_Step:
    #         self.done=True
    #         #global_r+=3*(len([UE for UE in self.UEs  if UE.Is_covered==1])/10)**2  #加上覆盖的UEs数目
    #         self.score+=global_r
    #         return global_r,True,'success'
    #     elif self.Step%20==19:
    #         self.done=False
    #         self.score+=global_r
    #         return global_r,True,'normal'
    #     else:
    #         self.score+=global_r
    #         return global_r,False,'normal' 

    # #返回技能6的状态空间
    #def state(self):
    def state_Skill6(self):
        #技能6所需状态
        state_map=np.zeros((1,1,1,30))
        self.area_time[self.area_time != 0] = 1   #正则化，将非0元素正则化为1
        state_map[0,0,0,0:25]=self.area_time[0,0,0,:]
        state_map[0,0,0,26]=self.position.x/500  #收集的任务数目
        state_map[0,0,0,27]=self.position.y/500   #收集的任务数目
        state_map[0,0,0,28]=self.V_vector.x/20  #收集的任务数目
        state_map[0,0,0,29]=self.V_vector.y/20   #收集的任务数目
        return copy.copy(state_map[0,0,0,:])                        

    #航线规划
    def update_PathPlan(self,action):
         #额外的判断条件
        # print(f"[DEBUG] update_PathPlan START: Step={self.Step}, sub_goals={len(self.sub_goals)}, action={action}")
        global_r=0  #全局任务奖励
        
        # 轨迹记录：记录每步状态（仅在记录模式下）
        self._log_step_if_active(action, global_r)
        
        # 步骤1：动态设置当前目标点为悬停点
        current_hover_point = self._get_current_hover_point()
        if current_hover_point is not None:
            self.goal = current_hover_point
            # 目标更新到悬停点
        else:
            # 如果没有悬停点，使用当前位置作为目标点（避免None错误）
            self.goal = self.position
        if len(self.sub_goals)==0:
            # 子目标为空：优先检查是否已访问当前UE；否则重新规划当前UE
            try:
                if len(self.UEs) > 0 and self.current_ue_ptr < len(self.UEs):
                    t_idx = self.ue_visit_order[self.current_ue_ptr]
                    # 优先使用悬停点距离判断，退化为UE位置
                    target_pos = self._get_current_target_position()
                    if self._horizontal_distance(self.position, target_pos) < self.visit_radius:
                        # 访问当前UE成功，推进到下一个
                        try:
                            print(f"到达UE {t_idx}: ({target_pos.x:.1f},{target_pos.y:.1f})")
                        except Exception:
                            pass
                        self.current_ue_ptr += 1
                        if self.current_ue_ptr >= len(self.UEs):
                            # 全部UE访问完成
                            self.done=True
                            self.score+=global_r
                            self.total_score+=global_r
                            print(f"🏆 任务完成! 所有UE已访问完毕 (步数: {self.Step})")
                            return global_r,True,'success'
                        # 规划到下一个UE，并继续回合
                        self.reset("local reset")
                        if not self.plan_to_current_ue():
                            # 路径规划失败，终止训练
                            # 规划到下一个UE失败
                            # 规划失败
                            return global_r, True, 'lose'
                        
                        # 更新目标点到新的悬停点或UE
                        current_hover_point = self._get_current_hover_point()
                        if current_hover_point is not None:
                            self.goal = current_hover_point
                            # 目标更新到下一个悬停点
                        elif len(self.UEs) > 0 and self.current_ue_ptr < len(self.ue_visit_order):
                            # 如果没有悬停点，使用当前UE位置
                            target_ue_idx = self.ue_visit_order[self.current_ue_ptr]
                            self.goal = self.UEs[target_ue_idx].position
                            # 目标更新到下一个UE
                        self.score+=global_r
                        self.total_score+=global_r
                        # 下一个UE规划完成
                        return global_r,False,'normal'
                    else:
                        # 未访问到：为当前UE重新规划
                        if not self.plan_to_current_ue():
                            # 路径规划失败，终止训练
                            # 重新规划当前UE失败
                            # 重新规划失败
                            return global_r, True, 'lose'
                        self.score+=global_r
                        self.total_score+=global_r
                        # 当前UE重新规划完成
                        return global_r,False,'normal'
            except Exception as e:
                # 出现异常也不终止回合
                # 异常处理
                pass
        #action: action[0]为转向控制（-1，1），action[1]为速度控制（-1，1）
        self.Step+=1    #全局步长统计
        old_position=copy.copy(self.position)  #复制旧坐标
        
        # 检查子目标是否存在，如果不存在则返回默认值
        if len(self.sub_goals) == 0:
            # 无子目标可用
            return 0.0, False, 'normal'
            
        #速度方向变更
        seta_old=calculate_angle(Loc(0,0,0),self.V_vector)  #计算速度的方位角
        dis_old=self._horizontal_distance(self.position,self.sub_goals[0])
        dis2goal_old=self._horizontal_distance(self.position,self.goal)
        seta_new=seta_old+action[0]*self.Steering_angle   #转向控制
        #速度控制：action[1]从[-1,1]映射到[Min_V, Max_V]
        speed_ratio = (action[1] + 1) / 2  #将[-1,1]映射到[0,1]
        current_speed = self.Min_V + speed_ratio * (self.Max_V - self.Min_V)
        self.V_vector.x=current_speed*math.cos(seta_new)
        self.V_vector.y=current_speed*math.sin(seta_new)
        self.V=self.Calc_V()   #计算新速度
        #坐标变更
        self.position.x+=self.V_vector.x   #变更x坐标
        self.position.y+=self.V_vector.y    #变更y坐标
        
        #计算速度方位和子目标终点方位的差值
        tri_goal=calculate_angle(self.position,self.sub_goals[0])
        tri_V=calculate_angle(Loc(0,0,0),self.V_vector)  #速度的方向
        # 2D版本：移除高度控制，Z坐标固定为0
        self.position.z = 0
        if self.env.Threaten_rate(self.position)==1:
            global_r-=0.1   #如果当前在威胁中，则给予惩罚
            self.position=old_position  #重置坐标
        dis_new=self._horizontal_distance(self.position,self.sub_goals[0])
        dis2goal_new=self._horizontal_distance(self.position,self.goal)
        # 运行期最小化诊断：周期性输出当前UE使用情况
        try:
            if self.Step % 50 == 0:
                ue_idx = None
                ue_pos = None
                if len(self.UEs) > 0 and self.current_ue_ptr < len(self.UEs):
                    ue_idx = self.ue_visit_order[self.current_ue_ptr]
                    up = self.UEs[ue_idx].position
                    ue_pos = (up.x, up.y)
                    dist_to_ue = self._horizontal_distance(self.position, up)
                    print(f"[UE Use] step={self.Step} pos=({self.position.x:.1f},{self.position.y:.1f}) ue_idx={ue_idx} ue=({up.x:.1f},{up.y:.1f}) dist={dist_to_ue:.1f}")
        except Exception:
            pass
        self.path.append([self.position.x,self.position.y])  # 2D版本：移除Z坐标
        self.V_record.append(self._horizontal_distance(self.position,self.sub_goals[0]))

        #奖励值设置
        turn_penalty = -0.13*abs(action[0])  #转向角度越大，惩罚越高
        direction_reward = 0.2*math.cos(abs(tri_goal-tri_V))
        subgoal_reward = 0.4*(dis_old-dis_new)  #靠近子任务目标点的奖励 
        hover_reward = 0.4*(dis2goal_old-dis2goal_new)   #靠近当前悬停点的奖励 
        step_penalty = -0.1  #每走一步就惩罚一次
        
        global_r = turn_penalty + direction_reward + subgoal_reward + hover_reward + step_penalty
    

        # 2D版本：移除Z轴高度差惩罚
        self.R_record.append(global_r)  #记录奖励大小
        #统计当前航线长度,迭代次数
        self.path_len+=self.V
        self.Train_epoch+=1
        

        #动态威胁环境下的模型训练
        if self.APF_Enabled==1:
            try:
                self.Adjust_subgoal()  #调整子目标点，适用于动态环境
                total_force=self.cal_force(self.position)  #计算该目标点的受力向量
                force=Eu_Loc_distance(Loc(0,0,0),total_force)  #计算力的大小
                tri_force=calculate_angle(Loc(0,0,0),total_force)  #计算力的方位角
                global_r+=0.2*force*math.cos(abs(tri_force-tri_V))  #如果速度方向与力的方向一致，加分，否之扣分
            except Exception as e:
                # APF计算异常，不中断训练
                pass

        
        if self.Step>=self.Max_Step:
            self.done=True
            global_r+=(50-self._horizontal_distance(self.position,self.sub_goals[0]))
            self.score+=global_r
            self.total_score+=global_r  #统计总得分
            with open('path.csv', 'w', newline='') as csvfile:
                csvwriter = csv.writer(csvfile)
                for data in self.path:  # 假设有10次迭代
                    csvwriter.writerow(data)
            # 达到最大步数
            return global_r,True,'lose'
        elif self._horizontal_distance(self.position,self.sub_goals[0])<7 or (self._horizontal_distance(self.position,self.goal)<self._horizontal_distance(self.sub_goals[0],self.goal)):
            #到达子目标点或者当前的位置比子目标点更加接近于目标点
            global_r+=(50-self._horizontal_distance(self.position,self.sub_goals[0]))
            # 到达子目标：输出一次并切换
            try:
                sg0 = self.sub_goals[0]
            except Exception:
                pass
            self.sub_goals.pop(0)
            # 子路标耗尽后，检查是否访问到当前UE，否则继续规划下一步
            if len(self.sub_goals)==0:
                # 判断是否已访问当前目标UE
                visited_now = False
                try:
                    if len(self.UEs) > 0 and self.current_ue_ptr < len(self.UEs):
                        t_idx = self.ue_visit_order[self.current_ue_ptr]
                        # 优先使用悬停点距离判断，退化为UE位置
                        target_pos = self._get_current_target_position()
                        if self._horizontal_distance(self.position, target_pos) < self.visit_radius:
                            visited_now = True
                except Exception:
                    visited_now = False
                if visited_now:
                    try:
                        print(f"[UE Visited] step={self.Step} ue_idx={t_idx} target_pos=({target_pos.x:.1f},{target_pos.y:.1f})")
                    except Exception:
                        pass
                    self.current_ue_ptr += 1
                    if self.current_ue_ptr >= len(self.UEs):
                        # 全部UE访问完成
                        self.done=True
                        self.score+=global_r
                        self.total_score+=global_r
                        print(f"🏆 子目标完成后任务完成! (步数: {self.Step})")
                        return global_r,True,'success'
                    # 规划到下一个UE
                    self.reset("local reset")
                    if not self.plan_to_current_ue():
                        # 路径规划失败，终止训练
                        # 子目标完成后规划下一个UE失败
                        # 子目标后规划失败
                        return global_r, True, 'lose'
                    
                    # 更新目标点到新的悬停点或UE
                    current_hover_point = self._get_current_hover_point()
                    if current_hover_point is not None:
                        self.goal = current_hover_point
                        # 目标更新到下一个悬停点
                    elif len(self.UEs) > 0 and self.current_ue_ptr < len(self.ue_visit_order):
                        # 如果没有悬停点，使用当前UE位置
                        target_ue_idx = self.ue_visit_order[self.current_ue_ptr]
                        self.goal = self.UEs[target_ue_idx].position
                        # 目标更新到下一个UE
                    self.score+=global_r
                    self.total_score+=global_r
                    # 下一个UE规划完成
                    return global_r,False,'normal'
                else:
                    # 重新规划当前UE
                    if not self.plan_to_current_ue():
                        # 路径规划失败，终止训练
                        # 子目标完成后重新规划当前UE失败
                        # 子目标后重新规划失败
                        return global_r, True, 'lose'
                    
                    # 更新目标点到当前悬停点或UE
                    current_hover_point = self._get_current_hover_point()
                    if current_hover_point is not None:
                        self.goal = current_hover_point
                        # 目标更新到当前悬停点
                    elif len(self.UEs) > 0 and self.current_ue_ptr < len(self.ue_visit_order):
                        # 如果没有悬停点，使用当前UE位置
                        target_ue_idx = self.ue_visit_order[self.current_ue_ptr]
                        self.goal = self.UEs[target_ue_idx].position
                        # 目标更新到当前UE
                    self.score+=global_r
                    self.total_score+=global_r
                    # 当前UE重新规划完成
                    return global_r,True,'normal'
            else:
                # 还有剩余子目标，继续正常执行
                self.score+=global_r
                self.total_score+=global_r
                # 子目标到达，继续剩余子目标
                return global_r,False,'normal'
        elif self._horizontal_distance(self.position,self.goal)<7:
            #到达当前悬停点（使用水平距离判断）
            print(f"到达悬停点: ({self.goal.x:.1f}, {self.goal.y:.1f})")
            
            # 检查是否完成所有悬停点访问
            if self.current_ue_ptr >= len(self.ue_visit_order):
                # 所有悬停点访问完成
                self.done=True
                global_r+=50  # 任务完成奖励
                global_r+=(self.Max_Step-self.Step)  # 剩余步数奖励
                self.score+=global_r
                self.target_step=self.Step
                self.reach_goal=1  #统计信息，到达目标点
                self.total_score+=global_r  #统计总得分
                with open('path.csv', 'w', newline='') as csvfile:
                    csvwriter = csv.writer(csvfile)
                    for data in self.path:  
                        csvwriter.writerow(data)
                print(f"🏆 任务完成! 所有悬停点已访问完毕 (步数: {self.Step})")
                return global_r,True,'success'
            else:
                # 移动到下一个悬停点
                self.current_ue_ptr += 1
                if not self.plan_to_current_ue():
                    print(f"[Error Fix] Failed to plan to next hover point at step {self.Step}")
                    return global_r, True, 'lose'
                
                # 更新目标点到新的悬停点
                current_hover_point = self._get_current_hover_point()
                if current_hover_point is not None:
                    self.goal = current_hover_point
                    print(f"[DEBUG] Goal updated to next hover point: ({self.goal.x:.1f}, {self.goal.y:.1f})")
                elif len(self.UEs) > 0 and self.current_ue_ptr < len(self.ue_visit_order):
                    # 如果没有悬停点，使用当前UE位置
                    target_ue_idx = self.ue_visit_order[self.current_ue_ptr]
                    self.goal = self.UEs[target_ue_idx].position
                    # 目标更新到下一个UE
                
                global_r += 10  # 悬停点完成奖励
                self.score+=global_r
                self.total_score+=global_r
                print(f"悬停点完成，移动到下一个")
                return global_r,False,'normal'
        else:
            self.score+=global_r
            self.total_score+=global_r  #统计总得分
                            # 正常步骤
            return global_r,False,'normal' 


    def state_PathPlan(self):
        #所有技能所需要的状态空间 - 2D版本，移除Z轴相关维度
        state_map=np.zeros((1,1,1,87))
        state_map[0,0,0,0]=self.Step/100
        if len(self.sub_goals)>=1:
            state_map[0,0,0,1]=(self.sub_goals[0].x-self.position.x)/10
            state_map[0,0,0,2]=(self.sub_goals[0].y-self.position.y)/10
            # 移除维度3: Z轴差值
        state_map[0,0,0,3]=self.V   #速度大小
        state_map[0,0,0,4]=self.V_vector.x
        state_map[0,0,0,5]=self.V_vector.y
        state_map[0,0,0,6]=calculate_angle(Loc(0,0,0),self.V_vector) #速度方向
        #下一个子目标点
        if len(self.sub_goals)>=2:
            state_map[0,0,0,7]=(self.sub_goals[1].x-self.position.x)/10
            state_map[0,0,0,8]=(self.sub_goals[1].y-self.position.y)/10
            # 移除维度10: Z轴差值
        #无人机附近的威胁状况，周围5*5个1m栅格的威胁情况
        for i in range(5):
            for j in range(5):
                dx=(i-2)
                dy=(j-2)
                test_ndoe=Loc(self.position.x+dx,self.position.y+dy,0)  # Z坐标固定为0
                threaten=self.env.Threaten_rate(test_ndoe)
                state_map[0,0,0,9+5*i+j]=threaten
        #无人机附近的威胁状况，周围5*5个5m栅格的威胁情况
        for i in range(5):
            for j in range(5):
                dx=(i-2)
                dy=(j-2)
                test_ndoe=Loc(self.position.x+5*dx,self.position.y+5*dy,0)  # Z坐标固定为0
                threaten=self.env.Threaten_rate(test_ndoe)
                state_map[0,0,0,34+5*i+j]=threaten
        #无人机附近的威胁状况，周围5*5个10m栅格的威胁情况
        for i in range(5):
            for j in range(5):
                dx=(i-2)
                dy=(j-2)
                test_ndoe=Loc(self.position.x+10*dx,self.position.y+10*dy,0)  # Z坐标固定为0
                threaten=self.env.Threaten_rate(test_ndoe)
                state_map[0,0,0,59+5*i+j]=threaten
        #最终终点
        state_map[0,0,0,84]=(self.goal.x-self.position.x)/10
        state_map[0,0,0,85]=(self.goal.y-self.position.y)/10
        # 移除维度88-94: Z轴相关信息和高度信息
        return copy.copy(state_map[0,0,0,:])

    # ==================== 轨迹记录接口方法 ====================
    
    def attach_logger(self, trajectory_logger):
        """
        挂载轨迹记录器实例
        
        参数:
            trajectory_logger: TrajectoryLogger实例
        """
        self.trajectory_logger = trajectory_logger
        self.logging_enabled = trajectory_logger is not None
        
    def detach_logger(self):
        """
        分离轨迹记录器，停止记录
        """
        if self.trajectory_logger is not None:
            try:
                self.trajectory_logger.finalize()
            except Exception:
                pass
        self.trajectory_logger = None
        self.logging_enabled = False
        
    def set_current_episode(self, episode_num):
        """
        设置当前训练周期号
        
        参数:
            episode_num: 当前周期号
        """
        self.current_episode = episode_num
        self._step_counter = 0  # 重置步骤计数器
        
    def is_logging_active(self):
        """
        检查当前是否应该记录轨迹
        
        返回:
            bool: 是否处于记录状态
        """
        return (self.logging_enabled and 
                self.trajectory_logger is not None and 
                (self.target_episode is None or self.current_episode == self.target_episode))
    
    def _start_logging_if_active(self):
        """
        如果处于记录状态，开始轨迹记录并写入环境快照
        """
        if not self.is_logging_active():
            return
            
        try:
            # 启动轨迹记录
            self.trajectory_logger.start_logging()
            
            # 记录环境快照
            if hasattr(self.env, 'get_env_snapshot'):
                env_snapshot = self.env.get_env_snapshot()
                self.trajectory_logger.log_environment(env_snapshot)
            
            print(f"[UAV Trajectory] Started logging for episode {self.current_episode}")
            
        except Exception as e:
            print(f"[UAV Trajectory Error] Failed to start logging: {e}")
    
    def _log_step_if_active(self, action, reward):
        """
        如果处于记录状态，记录当前步骤的状态
        
        参数:
            action: 当前动作
            reward: 当前奖励
        """
        if not self.is_logging_active():
            return
            
        try:
            # 构建步骤记录数据
            step_data = {
                "episode_step": self._step_counter,
                "time": getattr(self, 'current_time', self.Step),
                "action": self._process_action_for_logging(action),
                "uav_x": float(self.position.x),
                "uav_y": float(self.position.y),
                "uav_z": float(getattr(self.position, 'z', 0)),
                "uav_heading_deg": float(getattr(self, 'V_dir', 0) * 180 / 3.14159),
                "uav_speed": float(self.V),
                "reward": float(reward),
            }
            
            # === 悬停点决策相关信息（简化版） ===
            try:
                current_hover = self._get_current_hover_point()
                if current_hover is not None:
                    step_data["current_hover_x"] = float(current_hover.x)
                    step_data["current_hover_y"] = float(current_hover.y)
                    step_data["distance_to_hover_point"] = float(self._horizontal_distance(self.position, current_hover))
                else:
                    step_data["current_hover_x"] = ""
                    step_data["current_hover_y"] = ""
                    step_data["distance_to_hover_point"] = ""
            except Exception:
                step_data["current_hover_x"] = ""
                step_data["current_hover_y"] = ""
                step_data["distance_to_hover_point"] = ""
            
            # === 当前子目标（小目标）===
            try:
                if hasattr(self, 'sub_goals') and len(self.sub_goals) > 0:
                    current_subgoal = self.sub_goals[0]
                    step_data["current_subgoal_x"] = float(current_subgoal.x)
                    step_data["current_subgoal_y"] = float(current_subgoal.y)
                    # 保持原有字段名称兼容性
                    step_data["distance_to_current_subgoal"] = float(self._horizontal_distance(self.position, current_subgoal))
                else:
                    step_data["current_subgoal_x"] = ""
                    step_data["current_subgoal_y"] = ""
                    step_data["distance_to_current_subgoal"] = ""
            except Exception:
                step_data["current_subgoal_x"] = ""
                step_data["current_subgoal_y"] = ""
                step_data["distance_to_current_subgoal"] = ""
            
            # === 覆盖节点信息（简化版）===
            try:
                covered_count = 0
                covered_ids = []
                if hasattr(self, 'UEs'):
                    for i, ue in enumerate(self.UEs):
                        if self._horizontal_distance(self.position, ue.position) <= self.R:
                            covered_count += 1
                            covered_ids.append(i)
                step_data["covered_nodes_count"] = covered_count
                step_data["covered_node_ids"] = covered_ids
            except Exception:
                step_data["covered_nodes_count"] = 0
                step_data["covered_node_ids"] = []
            
            # === 路径规划状态（简化版） ===
            try:
                # 保持原有字段名称 path_mode
                step_data["path_mode"] = getattr(self, '_last_planning_method', "unknown")
                # 新增字段
                step_data["path_planning_method"] = getattr(self, '_last_planning_method', "unknown")
                step_data["subgoal_total_count"] = len(getattr(self, 'sub_goals', []))
            except Exception:
                step_data["path_mode"] = "unknown"
                step_data["path_planning_method"] = "unknown"
                step_data["subgoal_total_count"] = 0
            
            # === 事件标记（简化版） ===
            try:
                event_flags = []
                if len(getattr(self, 'sub_goals', [])) == 0:
                    event_flags.append("no_subgoals")
                if getattr(self, 'done', False):
                    event_flags.append("episode_done")
                step_data["event_flags"] = "|".join(event_flags) if event_flags else ""
            except Exception:
                step_data["event_flags"] = ""
            
            # 记录步骤
            self.trajectory_logger.log_step(step_data)
            
            # 增加步骤计数器
            self._step_counter += 1
            
        except Exception as e:
            # 记录失败不影响训练流程，但要显示详细错误信息
            import traceback
            print(f"[Trajectory Log Warning] Failed to log step: {e}")
            print(f"[Trajectory Log Debug] Full traceback:")
            traceback.print_exc()
            pass
    
    def _get_hover_plan_info(self):
        """获取悬停点规划相关信息"""
        hover_info = {
            "hover_plan_total_count": len(getattr(self, 'hover_plan', [])),
            "hover_plan_current_index": -1,
            "hover_plan_remaining_count": 0,
            "current_hover_cluster_id": "N/A",
            "current_hover_ue_count": 0,
            "current_hover_ue_indices": [],
            "hover_dwell_time": 0,
            "hover_completion_ratio": 0.0
        }
        
        try:
            if hasattr(self, 'hover_plan') and len(self.hover_plan) > 0:
                hover_info["hover_plan_total_count"] = len(self.hover_plan)
                
                # 找到当前悬停点在计划中的索引
                current_hover = self._get_current_hover_point()
                if current_hover is not None:
                    for i, hover_data in enumerate(self.hover_plan):
                        hover_point = hover_data.get('hover_point')
                        if hover_point and abs(hover_point.x - current_hover.x) < 1.0 and abs(hover_point.y - current_hover.y) < 1.0:
                            hover_info["hover_plan_current_index"] = i
                            hover_info["hover_plan_remaining_count"] = len(self.hover_plan) - i - 1
                            hover_info["current_hover_cluster_id"] = str(hover_data.get('cluster_id', 'unknown'))
                            
                            # 当前悬停点服务的UE信息
                            ue_indices = hover_data.get('ue_indices', [])
                            hover_info["current_hover_ue_count"] = len(ue_indices)
                            hover_info["current_hover_ue_indices"] = ue_indices
                            
                            # 计算悬停点完成度（已访问UE数/总UE数）
                            visited_count = 0
                            for ue_idx in ue_indices:
                                if hasattr(self, 'ue_visit_order') and hasattr(self, 'current_ue_ptr'):
                                    if ue_idx in self.ue_visit_order[:self.current_ue_ptr]:
                                        visited_count += 1
                            hover_info["hover_completion_ratio"] = visited_count / len(ue_indices) if len(ue_indices) > 0 else 0.0
                            break
                
                # 计算在当前悬停点的停留时间
                # TODO: 这需要跟踪状态变化，目前简化为0
                hover_info["hover_dwell_time"] = 0
        except Exception:
            pass
            
        return hover_info
    
    def _get_ue_progress_info(self):
        """获取UE访问进度信息"""
        ue_info = {
            "ue_total_count": len(getattr(self, 'UEs', [])),
            "ue_visited_count": 0,
            "ue_remaining_count": 0,
            "current_ue_index": -1,
            "current_ue_ptr": getattr(self, 'current_ue_ptr', 0),
            "ue_visit_progress": 0.0,
            "distance_to_current_ue": "N/A",
            "current_ue_within_range": False
        }
        
        try:
            if hasattr(self, 'UEs') and hasattr(self, 'ue_visit_order'):
                ue_info["ue_total_count"] = len(self.UEs)
                ue_info["ue_visited_count"] = getattr(self, 'current_ue_ptr', 0)
                ue_info["ue_remaining_count"] = len(self.UEs) - ue_info["ue_visited_count"]
                ue_info["ue_visit_progress"] = ue_info["ue_visited_count"] / len(self.UEs) if len(self.UEs) > 0 else 0.0
                
                # 当前目标UE信息
                if self.current_ue_ptr < len(self.ue_visit_order):
                    current_ue_idx = self.ue_visit_order[self.current_ue_ptr]
                    ue_info["current_ue_index"] = current_ue_idx
                    
                    if current_ue_idx < len(self.UEs):
                        current_ue = self.UEs[current_ue_idx]
                        distance = self._horizontal_distance(self.position, current_ue.position)
                        ue_info["distance_to_current_ue"] = float(distance)
                        ue_info["current_ue_within_range"] = distance <= self.R
        except Exception:
            pass
            
        return ue_info
    
    def _get_subgoal_info(self):
        """获取子目标信息"""
        subgoal_info = {
            "current_subgoal_x": "N/A",
            "current_subgoal_y": "N/A",
            "subgoal_total_count": len(getattr(self, 'sub_goals', [])),
            "subgoal_current_index": 0,
            "subgoal_remaining_count": 0,
            "distance_to_current_subgoal": "N/A"
        }
        
        try:
            if hasattr(self, 'sub_goals') and len(self.sub_goals) > 0:
                current_subgoal = self.sub_goals[0]
                subgoal_info["current_subgoal_x"] = float(current_subgoal.x)
                subgoal_info["current_subgoal_y"] = float(current_subgoal.y)
                subgoal_info["subgoal_total_count"] = len(self.sub_goals)
                subgoal_info["subgoal_remaining_count"] = len(self.sub_goals) - 1
                subgoal_info["distance_to_current_subgoal"] = float(self._horizontal_distance(self.position, current_subgoal))
        except Exception:
            pass
            
        return subgoal_info
    
    def _get_coverage_info(self):
        """获取覆盖节点详细信息"""
        coverage_info = {
            "covered_nodes_count": 0,
            "covered_node_ids": [],
            "cumulative_ue_covered": 0,
            "unique_ue_covered": 0,
            "ue_coverage_ratio": 0.0
        }
        
        try:
            # 当前覆盖的UE
            covered_count = 0
            covered_ids = []
            
            if hasattr(self, 'UEs'):
                for i, ue in enumerate(self.UEs):
                    if self._horizontal_distance(self.position, ue.position) <= self.R:
                        covered_count += 1
                        covered_ids.append(i)
                
                coverage_info["covered_nodes_count"] = covered_count
                coverage_info["covered_node_ids"] = covered_ids
                
                # 累计覆盖统计（简化版，基于访问进度）
                if hasattr(self, 'current_ue_ptr'):
                    coverage_info["cumulative_ue_covered"] = max(self.current_ue_ptr, covered_count)
                    coverage_info["unique_ue_covered"] = self.current_ue_ptr
                    coverage_info["ue_coverage_ratio"] = self.current_ue_ptr / len(self.UEs) if len(self.UEs) > 0 else 0.0
        except Exception:
            pass
            
        return coverage_info
    
    def _get_path_planning_info(self):
        """获取路径规划状态信息"""
        path_info = {
            "path_planning_method": "unknown",
            "path_total_length": "N/A", 
            "path_completed_length": "N/A",
            "path_progress_ratio": "N/A"
        }
        
        try:
            # 路径规划方法（从之前的规划调用中获取，目前简化）
            if hasattr(self, '_last_planning_method'):
                path_info["path_planning_method"] = self._last_planning_method
            
            # 路径长度统计（基于已飞行的path）
            if hasattr(self, 'path') and len(self.path) > 1:
                total_length = 0
                for i in range(1, len(self.path)):
                    total_length += self._horizontal_distance(
                        Loc(self.path[i-1][0], self.path[i-1][1], 0),
                        Loc(self.path[i][0], self.path[i][1], 0)
                    )
                path_info["path_total_length"] = float(total_length)
                
                # 已完成长度（简化估算）
                completed_ratio = min(1.0, len(self.path) / max(1, len(self.path)))
                path_info["path_completed_length"] = float(total_length * completed_ratio)
                path_info["path_progress_ratio"] = float(completed_ratio)
        except Exception:
            pass
            
        return path_info
    
    def _get_decision_info(self):
        """获取决策点和事件信息"""
        decision_info = {
            "is_decision_point": False,
            "decision_trigger": "",
            "last_decision_step": getattr(self, '_last_decision_step', 0),
            "steps_since_last_decision": 0,
            "hover_point_changed": False,
            "ue_just_visited": False,
            "cluster_just_completed": False,
            "replanning_triggered": False,
            "event_flags": ""
        }
        
        try:
            current_step = getattr(self, 'Step', 0)
            decision_info["steps_since_last_decision"] = current_step - decision_info["last_decision_step"]
            
            # 事件检测
            event_flags = []
            
            if len(getattr(self, 'sub_goals', [])) == 0:
                event_flags.append("no_subgoals")
                decision_info["replanning_triggered"] = True
                
            if getattr(self, 'done', False):
                event_flags.append("episode_done")
                
            # UE访问事件（简化检测）
            if hasattr(self, 'UEs') and hasattr(self, 'current_ue_ptr'):
                if self.current_ue_ptr < len(getattr(self, 'ue_visit_order', [])):
                    current_ue_idx = self.ue_visit_order[self.current_ue_ptr]
                    if current_ue_idx < len(self.UEs):
                        current_ue = self.UEs[current_ue_idx]
                        if self._horizontal_distance(self.position, current_ue.position) <= self.visit_radius:
                            event_flags.append("near_target_ue")
            
            # 决策点判断
            if len(event_flags) > 0:
                decision_info["is_decision_point"] = True
                decision_info["decision_trigger"] = "|".join(event_flags)
            
            decision_info["event_flags"] = "|".join(event_flags)
        except Exception:
            pass
            
        return decision_info
    
    def _get_efficiency_info(self):
        """获取性能和效率指标"""
        efficiency_info = {
            "collection_efficiency": 0.0,
            "hover_point_efficiency": 0.0,
            "travel_efficiency": 0.0
        }
        
        try:
            current_step = max(1, getattr(self, 'Step', 1))
            
            # 采集效率 = 已访问UE数 / 时间步数
            visited_count = getattr(self, 'current_ue_ptr', 0)
            efficiency_info["collection_efficiency"] = float(visited_count / current_step)
            
            # 悬停点效率 = 总UE数 / 悬停点数
            total_ues = len(getattr(self, 'UEs', []))
            total_hovers = len(getattr(self, 'hover_plan', []))
            if total_hovers > 0:
                efficiency_info["hover_point_efficiency"] = float(total_ues / total_hovers)
            
            # 旅行效率估算（简化）
            if hasattr(self, 'start2goal') and self.start2goal > 0:
                actual_distance = getattr(self, 'path_len', self.start2goal)
                efficiency_info["travel_efficiency"] = float(self.start2goal / max(actual_distance, self.start2goal))
                
        except Exception:
            pass
            
        return efficiency_info
    
    def _get_perception_info(self):
        """获取环境感知状态信息"""
        perception_info = {
            "perceived_nodes_count": 0,
            "perceived_nodes_distances": [],
            "cluster_density": 0.0,
            "obstacle_nearby": False
        }
        
        try:
            # 感知范围内的节点
            perceived_count = 0
            distances = []
            
            if hasattr(self, 'UEs'):
                perception_range = self.R * 1.5  # 感知范围比采集范围稍大
                for ue in self.UEs:
                    distance = self._horizontal_distance(self.position, ue.position)
                    if distance <= perception_range:
                        perceived_count += 1
                        distances.append(float(distance))
                        
            perception_info["perceived_nodes_count"] = perceived_count
            perception_info["perceived_nodes_distances"] = distances
            
            # 聚类密度估算
            if perceived_count > 0:
                avg_distance = sum(distances) / len(distances)
                perception_info["cluster_density"] = float(perceived_count / max(avg_distance, 1.0))
            
            # 障碍物检测（简化）
            if hasattr(self, 'env'):
                nearby_threat = self.env.Threaten_rate(self.position)
                perception_info["obstacle_nearby"] = nearby_threat > 0.1
                
        except Exception:
            pass
            
        return perception_info
    
    def _process_action_for_logging(self, action):
        """处理action参数用于记录，支持不同的数据类型"""
        try:
            if action is None:
                return -1
            elif isinstance(action, (int, float)):
                return int(action)
            elif isinstance(action, (list, tuple)) and len(action) > 0:
                # 如果是列表或元组，取第一个元素
                first_element = action[0]
                if isinstance(first_element, (int, float)):
                    return int(first_element)
                else:
                    return -1
            elif hasattr(action, 'item'):  # 处理tensor或numpy数组
                return int(action.item())
            else:
                return -1
        except Exception:
            return -1
    
    # === 悬停点规划相关方法 ===
    
    def initialize_hover_planner(self):
        """初始化悬停点规划器"""
        if not self.hover_planning_enabled or not HOVER_PLANNER_AVAILABLE:
            print("悬停点规划未启用或模块不可用")
            return
        
        try:
            # 初始化传感器数据管理器
            self.sensor_data_manager = SensorDataManager()
            
            # 获取建筑物信息
            buildings = getattr(self.env, 'buildings', [])
            
            # 从配置构建规划器配置
            planner_config = {
                'max_cluster_size': int(self.hover_planning_config.get('max_cluster_size', 5)),
                'collection_radius': float(self.hover_planning_config.get('collection_radius', 50)),
                'interference_factor': float(self.hover_planning_config.get('interference_factor', 0.7)),
                'base_rate': float(self.hover_planning_config.get('base_rate', 6.167)),
                'distance_penalty': float(self.hover_planning_config.get('distance_penalty', -0.0133)),
                # 新增：聚类方法选择和障碍物感知相关配置
                'clustering_method': self.hover_planning_config.get('clustering_method', 'obstacle_aware'),  # 'greedy' 或 'obstacle_aware'
                'hover_height': float(self.hover_planning_config.get('hover_height', 50.0)),
                'safety_distance': float(self.hover_planning_config.get('safety_distance', 5.0)),
                'enable_rebalancing': self.hover_planning_config.get('enable_rebalancing', 'false').lower() == 'true'
            }
            
            # 初始化悬停点规划器
            self.hover_planner = HoverPointPlanner(buildings, planner_config)
            
            print("悬停点规划器初始化成功")
            print(f"   配置: {planner_config}")
            
        except Exception as e:
            print(f"悬停点规划器初始化失败: {e}")
            self.hover_planning_enabled = False
    
    
    def set_current_hover_target(self):
        """设置当前悬停点为目标"""
        if (self.current_hover_index < len(self.current_hover_points) and 
            self.current_hover_points):
            
            current_hover = self.current_hover_points[self.current_hover_index]
            hover_position = current_hover.position
            
            # 设置目标点
            self.goal = Loc(hover_position[0], hover_position[1], self.position.z)
            
            print(f"设置悬停点目标 {self.current_hover_index+1}/{len(self.current_hover_points)}: {hover_position}")
            print(f"   覆盖传感器: {len(current_hover.covered_sensors)}个")
            
            return True
        return False
    
    def get_next_hover_target(self):
        """获取下一个悬停点目标"""
        if not self.current_hover_points:
            return None
        
        # 检查是否到达当前目标（使用水平距离判断）
        if self.goal and self._horizontal_distance(self.position, self.goal) <= self.visit_radius:
            print(f"到达悬停点 {self.current_hover_index+1}")
            
            # 移动到下一个悬停点
            self.current_hover_index += 1
            
            if self.current_hover_index < len(self.current_hover_points):
                # 设置下一个悬停点
                return self.set_current_hover_target()
            else:
                print("🏁 所有悬停点已完成")
                return False
        
        return True
    
    def get_hover_planning_status(self):
        """获取悬停点规划状态"""
        if not self.hover_planning_enabled:
            return {"status": "disabled"}
        
        status = {
            "status": "enabled",
            "planner_ready": self.hover_planner is not None,
            "total_hover_points": len(self.current_hover_points),
            "current_hover_index": self.current_hover_index,
            "current_target": None
        }
        
        if (self.current_hover_index < len(self.current_hover_points) and 
            self.current_hover_points):
            
            current_hover = self.current_hover_points[self.current_hover_index]
            status["current_target"] = {
                "position": current_hover.position,
                "sensor_count": len(current_hover.covered_sensors),
                "collection_time": current_hover.collection_time
            }
        
        return status
    
    def optimize_hover_points_from_file(self, visit_order_file: str, constraints: Dict[str, Any] = None) -> List[Dict]:
        """
        基于访问顺序文件优化悬停点位置
        
        Args:
            visit_order_file: 访问顺序文件路径
            constraints: 约束条件
            
        Returns:
            优化后的悬停点列表
        """
        print(f"开始基于访问顺序文件优化悬停点: {visit_order_file}")
        
        # 1. 读取访问顺序文件
        if not os.path.exists(visit_order_file):
            print(f"访问顺序文件不存在: {visit_order_file}")
            return []
        
        try:
            with open(visit_order_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            print(f"成功读取访问顺序文件")
        except Exception as e:
            print(f"读取文件失败: {e}")
            return []
        
        # 2. 提取聚类和悬停点信息
        clusters = []
        initial_hover_points = []
        cluster_info = []
        
        for hp_data in data.get('hover_plan', []):
            cluster_id = hp_data['cluster_id']
            ue_indices = hp_data['ue_indices']
            hover_point = hp_data['hover_point']
            
            # 创建悬停点位置对象
            hover_pos = (hover_point['x'], hover_point['y'], hover_point['z'])
            
            clusters.append(ue_indices)
            initial_hover_points.append(hover_pos)
            cluster_info.append({
                'hover_point': hover_pos,
                'ue_indices': ue_indices,
                'cluster_id': cluster_id
            })
        
        print(f"从文件提取到 {len(clusters)} 个聚类")
        
        # 3. 直接使用JSON文件中的顺序，不重新优化
        # 注释掉原来的优化代码: visit_order = self._optimize_hover_point_order(initial_hover_points, cluster_info)
        # 直接使用索引顺序
        visit_order = list(range(len(initial_hover_points)))
        print(f"📋 使用JSON中的原始顺序: {visit_order}")
        
        # 4. 按顺序优化悬停点
        optimized_hover_points = []
        
        for i, hover_idx in enumerate(visit_order):
            print(f"\n优化聚类 {hover_idx} (顺序 {i+1}/{len(visit_order)}):")
            
            # 获取前后悬停点
            prev_hover = (0, 0) if i == 0 else initial_hover_points[visit_order[i-1]]
            next_hover = (0, 0) if i == len(visit_order)-1 else initial_hover_points[visit_order[i+1]]
            
            # 获取当前聚类的传感器
            current_cluster = clusters[hover_idx]
            sensors = [self.UEs[idx] for idx in current_cluster]
            
            print(f"   - 聚类包含 {len(sensors)} 个UE")
            print(f"   - UE索引: {current_cluster}")
            
            # 转换为节点格式
            cluster_nodes = []
            for j, sensor in enumerate(sensors):
                node = {
                    'id': j, 
                    'x': sensor.position.x, 
                    'y': sensor.position.y,
                    'data_size': getattr(sensor, 'data_size', 1.0), 
                    'priority': 1.0
                }
                cluster_nodes.append(node)
            
            # 优化悬停点位置,算法位置
            try:
                x, y, success, metadata = self._optimize_single_hover_point(
                    prev_hover, next_hover, cluster_nodes, constraints
                )
                
                if success:
                    optimized_position = (x, y)
                    print(f"   优化成功: ({x:.2f}, {y:.2f})")
                else:
                    optimized_position = initial_hover_points[hover_idx]
                    print(f"   优化失败，使用初始位置: {optimized_position}")
                    
            except Exception as e:
                print(f"   优化过程出错: {e}")
                optimized_position = initial_hover_points[hover_idx]
                success = False
            
            # 计算采集时间
            try:
                collection_time = self._calculate_collection_time(optimized_position, sensors)
            except Exception as e:
                print(f"   采集时间计算失败: {e}")
                collection_time = 1.0
            
            # 创建悬停点
            hover_point = {
                'position': optimized_position,
                'covered_sensors': sensors,
                'collection_time': collection_time,
                'cluster_id': hover_idx,
                'optimization_success': success
            }
            
            optimized_hover_points.append(hover_point)
        
        print(f"\n🎉 悬停点优化完成!")
        print(f"   - 总聚类数: {len(clusters)}")
        print(f"   - 成功优化: {len([hp for hp in optimized_hover_points if hp['optimization_success']])}")
        
        # 5. 保存优化结果
        self._save_optimization_results(optimized_hover_points, visit_order_file)
        
        return optimized_hover_points    #单点优化
    def _optimize_single_hover_point(
        self, 
        prev_hover: Tuple[float, float], 
        next_hover: Tuple[float, float], 
        cluster_nodes: List[Dict], 
        constraints: Dict[str, Any] = None
    ) -> Tuple[float, float, bool, Dict]:
        """
        优化单个悬停点位置
        
        Args:
            prev_hover: 前一个悬停点位置
            next_hover: 后一个悬停点位置
            cluster_nodes: 聚类节点列表
            constraints: 约束条件
            
        Returns:
            (x, y, success, metadata)
        """
        print(f"UAV优化单个悬停点:")
        print(f"   前一个悬停点: {prev_hover}")
        print(f"   后一个悬停点: {next_hover}")
        print(f"   聚类节点数量: {len(cluster_nodes)}")
        
        try:
            from scipy.optimize import minimize
            import numpy as np
            
            # 传输速率模型参数
            B = 20e6  # 带宽 20 MHz
            Pt = 0.1  # 发射功率 20 dBm = 0.1 W
            sigma2 = 10**(-10.1)  # 噪声功率 -174 dBm/Hz * 20 MHz
            beta0 = 0.001  # 参考信道增益 -30 dB
            alpha = 2  # 路径损耗指数
            h = 100  # 固定UAV高度 100m
            Nu = 1  # AAV数量
            
            print(f"   传输模型参数:")
            print(f"     带宽: {B/1e6:.0f} MHz")
            print(f"     发射功率: {Pt} W")
            print(f"     噪声功率: {sigma2:.2e} W")
            print(f"     参考增益: {beta0}")
            print(f"     路径损耗: {alpha}")
            print(f"     UAV高度: {h}m")
            
            def _calculate_snr(distance):
                """计算信噪比"""
                G_ij = beta0 / ((distance**2 + h**2)**alpha)
                SNR = (Pt * G_ij) / sigma2
                return SNR
            
            def _calculate_transmission_rate(snr, cluster_size):
                """计算传输速率"""
                Nhj = cluster_size
                rate = (B / (Nhj + Nu)) * np.log2(1 + snr)
                return rate
            
            def _is_line_of_sight(hover_pos, node_pos):
                """检查是否有视线连接"""
                try:
                    # 使用项目中的障碍物检查逻辑
                    if not hasattr(self.env, 'buildings'):
                        return True  # 无障碍物约束
                    
                    start_pos = Loc(hover_pos[0], hover_pos[1], h)
                    end_pos = Loc(node_pos[0], node_pos[1], 0)  # 节点在地面
                    
                    # 检查连线是否与任何建筑物相交
                    for building in self.env.buildings:
                        if hasattr(building, 'position') and hasattr(building, '_R'):
                            if _line_intersects_circle(start_pos, end_pos, building.position, building._R):
                                return False
                    return True
                except Exception:
                    return True  # 出错时默认允许
            
            def _is_inside_obstacle(hover_pos):
                """检查悬停点是否在障碍物内部"""
                try:
                    if not hasattr(self.env, 'buildings'):
                        return False  # 无障碍物约束
                    
                    point = Loc(hover_pos[0], hover_pos[1], h)
                    
                    # 检查点是否在任何建筑物内部
                    for building in self.env.buildings:
                        if hasattr(building, 'position') and hasattr(building, '_R'):
                            distance = self._horizontal_distance(point, building.position)
                            if distance < building._R:
                                return True
                    return False
                except Exception:
                    return False  # 出错时默认允许
            
            def _line_intersects_circle(start, end, center, radius):
                """检查线段是否与圆相交"""
                try:
                    # 向量计算
                    dx = end.x - start.x
                    dy = end.y - start.y
                    fx = start.x - center.x
                    fy = start.y - center.y
                    
                    a = dx * dx + dy * dy
                    b = 2 * (fx * dx + fy * dy)
                    c = (fx * fx + fy * fy) - radius * radius
                    
                    discriminant = b * b - 4 * a * c
                    
                    if discriminant < 0:
                        return False
                    
                    discriminant = discriminant ** 0.5
                    
                    t1 = (-b - discriminant) / (2 * a)
                    t2 = (-b + discriminant) / (2 * a)
                    
                    return (0 <= t1 <= 1) or (0 <= t2 <= 1) or (t1 < 0 and t2 > 1)
                except Exception:
                    return False
            
            def calculate_flight_time(start_pos, end_pos, speed=20.0):
                """计算飞行时间 (假设20m/s飞行速度)"""
                if start_pos is None or end_pos is None:
                    return 0.0
                distance = np.sqrt((end_pos[0] - start_pos[0])**2 + (end_pos[1] - start_pos[1])**2)
                return distance / speed
            
            # 目标函数：最小化总时间 (飞行时间 + 采集时间)
            def objective(hover_pos):
                cluster_size = len(cluster_nodes)
                
                print(f"      评估位置: ({hover_pos[0]:.2f}, {hover_pos[1]:.2f})")
                
                # 1. 计算飞行时间
                flight_time_from_prev = calculate_flight_time(prev_hover, hover_pos)
                flight_time_to_next = calculate_flight_time(hover_pos, next_hover)
                total_flight_time = flight_time_from_prev + flight_time_to_next
                
                print(f"         飞行时间: 从上一个点={flight_time_from_prev:.3f}s, 到下一个点={flight_time_to_next:.3f}s, 总计={total_flight_time:.3f}s")
                
                # 2. 计算采集时间
                max_collection_time = 0  # 并行采集，取最大值
                cluster_size = len(cluster_nodes)
                
                for i, node in enumerate(cluster_nodes):
                    # 计算水平距离
                    distance = np.sqrt(
                        (hover_pos[0] - node['x'])**2 + 
                        (hover_pos[1] - node['y'])**2
                    )
                    
                    # 检查通信范围约束
                    total_distance = np.sqrt(distance**2 + h**2)
                    if total_distance > 100:  # 100m通信范围
                        print(f"         节点{i+1}: 超出通信范围 (距离={total_distance:.2f}m)")
                        return 1e6  # 惩罚值
                    
                    # 检查LOS约束
                    if not _is_line_of_sight(hover_pos, (node['x'], node['y'])):
                        print(f"         节点{i+1}: LOS被阻挡")
                        return 1e6  # 惩罚值
                    
                    # 计算SNR和传输速率
                    snr = _calculate_snr(distance)
                    rate = _calculate_transmission_rate(snr, cluster_size)
                    
                    # 计算采集时间
                    data_size = node.get('data_size', 1.0)
                    if rate > 0:
                        collection_time = data_size / rate
                    else:
                        collection_time = 1e6  # 惩罚值
                    
                    # 并行采集，取最大时间
                    max_collection_time = max(max_collection_time, collection_time)
                    print(f"         节点{i+1}: 距离={distance:.2f}m, SNR={snr:.2e}, 速率={rate:.3f}Mbps, 时间={collection_time:.3f}s")
                
                # 3. 总时间 = 飞行时间 + 采集时间
                total_time = total_flight_time + max_collection_time
                print(f"         采集时间(并行): {max_collection_time:.3f}s")
                print(f"         总时间: {total_time:.3f}s (飞行{total_flight_time:.3f}s + 采集{max_collection_time:.3f}s)")
                return total_time
            
            # 约束条件
            constraint_list = []
            
            # 边界约束：x,y ∈ [-500, 500]
            constraint_list.append({
                'type': 'ineq', 
                'fun': lambda x: x[0] + 500  # x >= -500
            })
            constraint_list.append({
                'type': 'ineq', 
                'fun': lambda x: 500 - x[0]  # x <= 500
            })
            constraint_list.append({
                'type': 'ineq', 
                'fun': lambda x: x[1] + 500  # y >= -500
            })
            constraint_list.append({
                'type': 'ineq', 
                'fun': lambda x: 500 - x[1]  # y <= 500
            })
            
            # 障碍物内部约束
            constraint_list.append({
                'type': 'ineq',
                'fun': lambda x: 1 if not _is_inside_obstacle(x) else -1
            })
            
            # 初始点：聚类中心
            center_x = np.mean([node['x'] for node in cluster_nodes])
            center_y = np.mean([node['y'] for node in cluster_nodes])
            
            # 确保初始点在边界内
            center_x = np.clip(center_x, -500, 500)
            center_y = np.clip(center_y, -500, 500)
            
            x0 = np.array([center_x, center_y])
            
            # 优化
            print(f"开始scipy优化...")
            print(f"   初始位置: ({center_x:.2f}, {center_y:.2f})")
            print(f"   约束数量: {len(constraint_list)}")
            
            result = minimize(
                objective, 
                x0, 
                method='SLSQP',
                constraints=constraint_list,
                options={'maxiter': 200}
            )
            
            print(f"优化结果:")
            print(f"   成功: {result.success}")
            print(f"   迭代次数: {result.nit}")
            print(f"   函数评估次数: {result.nfev}")
            print(f"   最终目标值: {result.fun:.6f}")
            print(f"   优化后位置: ({result.x[0]:.2f}, {result.x[1]:.2f})")
            
            if result.success:
                return result.x[0], result.x[1], True, {'iterations': result.nit, 'objective_value': result.fun}
            else:
                print(f"优化失败: {result.message}")
                return center_x, center_y, False, {'error': result.message}
                
        except Exception as e:
            # 回退到聚类中心
            import numpy as np
            center_x = np.mean([node['x'] for node in cluster_nodes])
            center_y = np.mean([node['y'] for node in cluster_nodes])
            center_x = np.clip(center_x, -500, 500)
            center_y = np.clip(center_y, -500, 500)
            return center_x, center_y, False, {'error': str(e)}    
    def _calculate_collection_time(self, position: Tuple[float, float], sensors: List) -> float:
        """
        计算采集时间
        
        Args:
            position: 悬停点位置
            sensors: 传感器列表
            
        Returns:
            采集时间
        """
        try:
            import numpy as np
            
            # 传输速率模型参数
            B = 20e6  # 带宽 20 MHz
            Pt = 0.1  # 发射功率 20 dBm = 0.1 W
            sigma2 = 10**(-10.1)  # 噪声功率 -174 dBm/Hz * 20 MHz
            beta0 = 0.001  # 参考信道增益 -30 dB
            alpha = 2  # 路径损耗指数
            h = 100  # 固定UAV高度 100m
            Nu = 1  # AAV数量
            
            total_collection_time = 0
            cluster_size = len(sensors)
            
            for sensor in sensors:
                # 计算水平距离
                distance = np.sqrt(
                    (position[0] - sensor.position.x)**2 + 
                    (position[1] - sensor.position.y)**2
                )
                
                # 计算信道增益和SNR
                G_ij = beta0 / ((distance**2 + h**2)**alpha)
                SNR = (Pt * G_ij) / sigma2
                
                # 计算传输速率
                rate = (B / (cluster_size + Nu)) * np.log2(1 + SNR)
                
                # 计算采集时间
                data_size = getattr(sensor, 'data_size', 1.0)
                if rate > 0:
                    collection_time = data_size / rate
                else:
                    collection_time = float('inf')
                
                total_collection_time += collection_time
            
            return total_collection_time
        except Exception:
            return 1.0
    
    def _save_optimization_results(self, optimized_hover_points: List[Dict], original_file: str):
        """
        保存优化结果
        
        Args:
            optimized_hover_points: 优化后的悬停点列表
            original_file: 原始访问顺序文件路径
        """
        try:
            output_file = "data/optimized_hover_points.json"
            
            # 确保目录存在
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            
            # 准备保存数据
            save_data = {
                'original_file': original_file,
                'optimization_results': []
            }
            
            for hp in optimized_hover_points:
                save_data['optimization_results'].append({
                    'cluster_id': hp['cluster_id'],
                    'position': {
                        'x': hp['position'][0],
                        'y': hp['position'][1],
                        'z': hp['position'][2] if len(hp['position']) > 2 else 0
                    },
                    'covered_sensors_count': len(hp['covered_sensors']),
                    'collection_time': hp['collection_time'],
                    'optimization_success': hp['optimization_success']
                })
            
            # 保存文件
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, indent=2, ensure_ascii=False)
            
            print(f"优化结果已保存到: {output_file}")
            
        except Exception as e:
            print(f"保存优化结果失败: {e}")

