"""
悬停点规划系统 - 模块化架构
包含: 聚类+悬停点生成、访问顺序优化、位置优化(可选)
支持灵活配置和模块独立控制

作者: AI Assistant
版本: 1.0 (Modular Architecture)
"""

import time
import logging
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod

# 导入现有的基础类
try:
    from BaseClass.CalMod import Loc, Eu_Loc_distance
    LOC_AVAILABLE = True
except ImportError:
    LOC_AVAILABLE = False
    print("警告: BaseClass.CalMod不可用，将使用简化的位置类")

# 如果Loc不可用，创建简化版本
if not LOC_AVAILABLE:
    class Loc:
        def __init__(self, x, y, z=0):
            self.x = float(x)
            self.y = float(y) 
            self.z = float(z)
    
    def Eu_Loc_distance(loc1, loc2):
        return ((loc1.x - loc2.x)**2 + (loc1.y - loc2.y)**2)**0.5


class PlanningStrategy(Enum):
    """规划策略枚举"""
    BASIC = "basic"                    # 基础策略（聚类+生成+顺序）
    ENHANCED = "enhanced"              # 增强策略（基础+位置优化）
    CUSTOM = "custom"                  # 自定义策略组合


class ModuleStatus(Enum):
    """模块状态枚举"""
    ENABLED = "enabled"
    DISABLED = "disabled"
    ERROR = "error"


@dataclass
class PlanningConfig:
    """悬停点规划配置"""
    # 全局策略
    strategy: PlanningStrategy = PlanningStrategy.BASIC
    
    # 聚类和悬停点生成模块配置
    clustering_config: Dict[str, Any] = field(default_factory=lambda: {
        "enabled": True,
        "cluster_threshold_multiplier": 1.5,  # 聚类阈值倍数（相对于通信范围）
        "max_cluster_size": 10,               # 最大聚类大小
        "min_cluster_size": 1,                # 最小聚类大小
        "seed_selection_strategy": "optimal", # 种子选择策略: "optimal", "random", "center"
        "hover_point_generation": {
            "candidate_strategies": ["ue_positions", "geometric_center", "circle_intersections"],
            "grid_search_enabled": True,
            "grid_step_size": 5,
            "search_radius_multiplier": 0.8
        }
    })
    
    # 访问顺序优化模块配置
    visit_order_config: Dict[str, Any] = field(default_factory=lambda: {
        "enabled": True,
        "algorithm": "auto",  # "auto", "nearest_neighbor", "2opt", "genetic"
        "small_problem_threshold": 8,  # 小规模问题阈值
        "optimization_timeout": 30,    # 优化超时时间(秒)
        "improvement_threshold": 0.01  # 改进阈值
    })
    
    # 位置优化模块配置（可选）
    position_optimization_config: Dict[str, Any] = field(default_factory=lambda: {
        "enabled": False,  # 默认禁用
        "optimizer_type": "end_to_end",  # "end_to_end", "local_search", "genetic"
        "max_iterations": 100,
        "timeout_seconds": 30,
        "parallel_processes": 4,
        "objective_weights": {
            "efficiency": 0.4,
            "distance": 0.3,
            "coverage": 0.2,
            "constraint_penalty": 0.1
        }
    })
    
    # 系统级配置
    system_config: Dict[str, Any] = field(default_factory=lambda: {
        "enable_logging": True,
        "log_level": "INFO",
        "enable_performance_monitoring": True,
        "enable_result_comparison": False,
        "fallback_on_error": True
    })


@dataclass 
class PlanningResult:
    """规划结果数据类"""
    # 聚类结果
    clusters: List[List[int]]  # 聚类结果（UE索引列表的列表）
    
    # 悬停点结果
    hover_points: List[Loc]  # 悬停点位置列表
    cluster_hover_mapping: Dict[int, int]  # 聚类到悬停点的映射
    
    # 访问顺序结果
    visit_order: List[int]  # 悬停点访问顺序
    total_distance: float  # 总访问距离
    
    # 执行统计
    execution_time: float  # 总执行时间
    module_times: Dict[str, float]  # 各模块执行时间
    module_status: Dict[str, ModuleStatus]  # 各模块状态
    
    # 性能指标
    performance_metrics: Dict[str, float] = field(default_factory=dict)
    
    # 元数据
    metadata: Dict[str, Any] = field(default_factory=dict)


class PlanningModule(ABC):
    """规划模块抽象基类"""
    
    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        self.config = config
        self.logger = logger or logging.getLogger(self.__class__.__name__)
        self.status = ModuleStatus.ENABLED if config.get("enabled", True) else ModuleStatus.DISABLED
        self.execution_time = 0.0
        
    @abstractmethod
    def execute(self, *args, **kwargs) -> Any:
        """执行模块功能"""
        pass
    
    def is_enabled(self) -> bool:
        """检查模块是否启用"""
        return self.status == ModuleStatus.ENABLED
    
    def get_status(self) -> ModuleStatus:
        """获取模块状态"""
        return self.status
    
    def get_execution_time(self) -> float:
        """获取执行时间"""
        return self.execution_time


class HoverPointPlanningSystem:
    """悬停点规划系统主类"""
    
    def __init__(self, config: PlanningConfig, uav_instance=None):
        """
        初始化悬停点规划系统
        
        Args:
            config: 规划配置
            uav_instance: UAV实例（用于访问UAV的属性和方法）
        """
        self.config = config
        self.uav = uav_instance
        self.logger = self._setup_logger()
        
        # 模块实例
        self.clustering_generation_module = None
        self.visit_order_module = None  
        self.position_optimization_module = None
        
        # 执行统计
        self.last_result: Optional[PlanningResult] = None
        self.planning_history: List[PlanningResult] = []
        
        # 初始化模块
        self._initialize_modules()
        
        self.logger.info(f"悬停点规划系统初始化完成 - 策略: {config.strategy.value}")
    
    def _setup_logger(self) -> logging.Logger:
        """设置日志器"""
        logger = logging.getLogger("HoverPointPlanningSystem")
        
        if self.config.system_config.get("enable_logging", True):
            level = getattr(logging, self.config.system_config.get("log_level", "INFO"))
            logger.setLevel(level)
            
            if not logger.handlers:
                handler = logging.StreamHandler()
                formatter = logging.Formatter(
                    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                )
                handler.setFormatter(formatter)
                logger.addHandler(handler)
        
        return logger
    
    def _initialize_modules(self):
        """初始化各个模块"""
        try:
            # 初始化聚类和悬停点生成模块（总是需要）
            if self.config.clustering_config.get("enabled", True):
                self.clustering_generation_module = ClusteringAndGenerationModule(
                    self.config.clustering_config, self.uav, self.logger
                )
                self.logger.info("聚类和悬停点生成模块初始化成功")
            
            # 初始化访问顺序优化模块
            if self.config.visit_order_config.get("enabled", True):
                self.visit_order_module = VisitOrderOptimizationModule(
                    self.config.visit_order_config, self.uav, self.logger
                )
                self.logger.info("访问顺序优化模块初始化成功")
            
            # 初始化位置优化模块（可选）
            if self.config.position_optimization_config.get("enabled", False):
                self.position_optimization_module = HoverPointPositionOptimizer(
                    self.config.position_optimization_config, self.uav, self.logger
                )
                self.logger.info("位置优化模块初始化成功")
                
        except Exception as e:
            self.logger.error(f"模块初始化失败: {e}")
            if not self.config.system_config.get("fallback_on_error", True):
                raise
    
    def plan_hover_points(self) -> PlanningResult:
        """
        执行完整的悬停点规划流程
        
        Returns:
            PlanningResult: 规划结果
        """
        start_time = time.time()
        
        self.logger.info(f"开始悬停点规划 - 策略: {self.config.strategy.value}")
        
        # 初始化结果结构
        result = PlanningResult(
            clusters=[],
            hover_points=[],
            cluster_hover_mapping={},
            visit_order=[],
            total_distance=0.0,
            execution_time=0.0,
            module_times={},
            module_status={},
            performance_metrics={},
            metadata={"strategy": self.config.strategy.value}
        )
        
        try:
            # 第一阶段：聚类和悬停点生成
            if self.clustering_generation_module and self.clustering_generation_module.is_enabled():
                clusters, hover_points, mapping = self.clustering_generation_module.execute()
                result.clusters = clusters
                result.hover_points = hover_points
                result.cluster_hover_mapping = mapping
                result.module_times["clustering_generation"] = self.clustering_generation_module.get_execution_time()
                result.module_status["clustering_generation"] = self.clustering_generation_module.get_status()
                
                self.logger.info(f"聚类和悬停点生成完成: {len(clusters)}个聚类, {len(hover_points)}个悬停点")
            
            # 第二阶段：访问顺序优化
            if self.visit_order_module and self.visit_order_module.is_enabled() and result.hover_points:
                visit_order, total_distance = self.visit_order_module.execute(
                    result.hover_points, result.clusters
                )
                result.visit_order = visit_order
                result.total_distance = total_distance
                result.module_times["visit_order"] = self.visit_order_module.get_execution_time()
                result.module_status["visit_order"] = self.visit_order_module.get_status()
                
                self.logger.info(f"访问顺序优化完成: 总距离 {total_distance:.2f}")
            
            # 第三阶段：位置优化（可选）
            if (self.position_optimization_module and 
                self.position_optimization_module.is_enabled() and 
                result.hover_points):
                
                optimized_points = self.position_optimization_module.execute(
                    result.hover_points, result.clusters, result.visit_order
                )
                
                if optimized_points:
                    # 更新悬停点位置
                    result.hover_points = optimized_points
                    
                    # 重新计算访问顺序（如果位置发生了变化）
                    if self.visit_order_module and self.visit_order_module.is_enabled():
                        visit_order, total_distance = self.visit_order_module.execute(
                            result.hover_points, result.clusters
                        )
                        result.visit_order = visit_order
                        result.total_distance = total_distance
                
                result.module_times["position_optimization"] = self.position_optimization_module.get_execution_time()
                result.module_status["position_optimization"] = self.position_optimization_module.get_status()
                
                self.logger.info("位置优化完成")
            
            # 计算总执行时间
            result.execution_time = time.time() - start_time
            
            # 计算性能指标
            result.performance_metrics = self._calculate_performance_metrics(result)
            
            # 保存结果
            self.last_result = result
            self.planning_history.append(result)
            
            self.logger.info(f"悬停点规划完成 - 总耗时: {result.execution_time:.3f}s")
            
            return result
            
        except Exception as e:
            self.logger.error(f"悬停点规划失败: {e}")
            result.execution_time = time.time() - start_time
            result.metadata["error"] = str(e)
            
            if self.config.system_config.get("fallback_on_error", True):
                # 尝试使用基础策略
                return self._fallback_planning()
            else:
                raise
    
    def _calculate_performance_metrics(self, result: PlanningResult) -> Dict[str, float]:
        """计算性能指标"""
        metrics = {}
        
        if result.hover_points:
            metrics["num_hover_points"] = len(result.hover_points)
            # 避免除零错误
            if result.clusters:
                metrics["avg_cluster_size"] = sum(len(cluster) for cluster in result.clusters) / len(result.clusters)
            else:
                metrics["avg_cluster_size"] = 0.0
            metrics["total_distance"] = result.total_distance
            
            if result.total_distance > 0:
                metrics["distance_per_hover_point"] = result.total_distance / len(result.hover_points)
        
        # 时间指标
        metrics["total_execution_time"] = result.execution_time
        for module_name, exec_time in result.module_times.items():
            metrics[f"{module_name}_time"] = exec_time
            metrics[f"{module_name}_time_ratio"] = exec_time / result.execution_time if result.execution_time > 0 else 0
        
        return metrics
    
    def _fallback_planning(self) -> PlanningResult:
        """降级规划策略"""
        try:
            self.logger.warning("使用降级规划策略")
        except:
            pass  # 避免日志记录失败
        
        # 创建基础配置，禁用降级机制避免无限递归
        fallback_config = PlanningConfig(strategy=PlanningStrategy.BASIC)
        fallback_config.position_optimization_config["enabled"] = False
        fallback_config.system_config["fallback_on_error"] = False  # 关键：禁用降级避免递归
        
        try:
            # 创建临时系统并执行
            fallback_system = HoverPointPlanningSystem(fallback_config, self.uav)
            return fallback_system.plan_hover_points()
        except Exception as e:
            # 降级也失败，返回空结果
            return PlanningResult(
                clusters=[],
                hover_points=[],
                cluster_hover_mapping={},
                visit_order=[],
                total_distance=0.0,
                execution_time=0.0,
                module_times={},
                module_status={},
                performance_metrics={},
                metadata={
                    "error": f"所有规划策略都失败了: {str(e)}", 
                    "fallback_failed": True
                }
            )
    
    def get_last_result(self) -> Optional[PlanningResult]:
        """获取最后一次规划结果"""
        return self.last_result
    
    def get_planning_history(self) -> List[PlanningResult]:
        """获取规划历史"""
        return self.planning_history.copy()
    
    def update_config(self, new_config: PlanningConfig):
        """更新配置"""
        self.config = new_config
        self._initialize_modules()
        self.logger.info("配置已更新，模块已重新初始化")


# 占位符类，将在后续步骤中实现
class ClusteringAndGenerationModule(PlanningModule):
    """聚类和悬停点生成模块"""
    
    def __init__(self, config: Dict[str, Any], uav_instance, logger: logging.Logger):
        super().__init__(config, logger)
        self.uav = uav_instance
        
        # 从配置中获取参数
        self.cluster_threshold_multiplier = config.get("cluster_threshold_multiplier", 1.5)
        self.max_cluster_size = config.get("max_cluster_size", 10)
        self.min_cluster_size = config.get("min_cluster_size", 1)
        self.seed_selection_strategy = config.get("seed_selection_strategy", "optimal")
        
        # 悬停点生成配置
        hover_gen_config = config.get("hover_point_generation", {})
        self.candidate_strategies = hover_gen_config.get("candidate_strategies", 
            ["ue_positions", "geometric_center", "circle_intersections"])
        self.grid_search_enabled = hover_gen_config.get("grid_search_enabled", True)
        self.grid_step_size = hover_gen_config.get("grid_step_size", 5)
        self.search_radius_multiplier = hover_gen_config.get("search_radius_multiplier", 0.8)
    
    def execute(self) -> Tuple[List[List[int]], List[Loc], Dict[int, int]]:
        """执行聚类和悬停点生成"""
        start_time = time.time()
        
        try:
            if not hasattr(self.uav, 'UEs') or len(self.uav.UEs) == 0:
                self.logger.warning("没有UE可以聚类")
                return [], [], {}
            
            self.logger.info(f"开始聚类和悬停点生成 - UE数量: {len(self.uav.UEs)}")
            
            # 第一步：执行聚类
            clusters = self._cluster_ues()
            self.logger.info(f"聚类完成 - 聚类数量: {len(clusters)}")
            
            # 第二步：为每个聚类生成悬停点
            hover_points = []
            cluster_hover_mapping = {}
            
            for cluster_idx, cluster in enumerate(clusters):
                hover_point = self._find_optimal_hover_point(cluster)
                if hover_point is not None:
                    hover_points.append(hover_point)
                    cluster_hover_mapping[cluster_idx] = len(hover_points) - 1
                    self.logger.debug(f"聚类 {cluster_idx} 悬停点: ({hover_point.x:.1f}, {hover_point.y:.1f})")
                else:
                    self.logger.warning(f"聚类 {cluster_idx} 无法找到有效悬停点")
            
            self.execution_time = time.time() - start_time
            self.logger.info(f"聚类和悬停点生成完成 - 耗时: {self.execution_time:.3f}s, 悬停点数量: {len(hover_points)}")
            
            return clusters, hover_points, cluster_hover_mapping
            
        except Exception as e:
            self.logger.error(f"聚类和悬停点生成失败: {e}")
            self.status = ModuleStatus.ERROR
            self.execution_time = time.time() - start_time
            raise
    
    def _cluster_ues(self) -> List[List[int]]:
        """基于距离的UE聚类算法（含可行性校验与必要分裂）"""
        collection_range = float(self.uav.param.get('R', 50))
        cluster_threshold = collection_range * self.cluster_threshold_multiplier
        initial_clusters = []
        unassigned = set(range(len(self.uav.UEs)))
        
        self.logger.debug(f"聚类参数 - 通信范围: {collection_range}, 聚类阈值: {cluster_threshold}")
        
        # 初始聚类
        while unassigned:
            # 智能选择种子
            seed_idx = self._select_optimal_seed(unassigned, cluster_threshold)
            current_cluster = [seed_idx]
            unassigned.remove(seed_idx)
            
            # 找到所有与种子距离小于阈值的UE
            seed_pos = self.uav.UEs[seed_idx].position
            candidates = list(unassigned)
            
            for candidate_idx in candidates:
                candidate_pos = self.uav.UEs[candidate_idx].position
                distance = Eu_Loc_distance(seed_pos, candidate_pos)
                
                if distance <= cluster_threshold and len(current_cluster) < self.max_cluster_size:
                    current_cluster.append(candidate_idx)
                    unassigned.remove(candidate_idx)
            
            if len(current_cluster) >= self.min_cluster_size:
                initial_clusters.append(current_cluster)
            else:
                # 如果聚类太小，将节点重新标记为未分配
                unassigned.update(current_cluster)
        
        # 可行性校验与必要分裂
        final_clusters = []
        for cluster in initial_clusters:
            hp = self._find_optimal_hover_point(cluster)
            if hp is not None:
                final_clusters.append(cluster)
            else:
                subclusters = self._split_invalid_cluster(cluster, collection_range)
                final_clusters.extend(subclusters)
        
        return final_clusters
    
    def _select_optimal_seed(self, unassigned: set, cluster_threshold: float) -> int:
        """智能选择聚类种子"""
        if len(unassigned) == 1:
            return next(iter(unassigned))
        
        if self.seed_selection_strategy == "random":
            import random
            return random.choice(list(unassigned))
        elif self.seed_selection_strategy == "center":
            # 选择最靠近中心的UE
            if len(unassigned) == 0:
                return next(iter(unassigned)) if unassigned else None
            center_x = sum(self.uav.UEs[idx].position.x for idx in unassigned) / len(unassigned)
            center_y = sum(self.uav.UEs[idx].position.y for idx in unassigned) / len(unassigned)
            center_pos = Loc(center_x, center_y, 0)
            
            best_seed = None
            min_distance = float('inf')
            for candidate_idx in unassigned:
                distance = Eu_Loc_distance(self.uav.UEs[candidate_idx].position, center_pos)
                if distance < min_distance:
                    min_distance = distance
                    best_seed = candidate_idx
            return best_seed
        else:  # "optimal" - 默认策略
            # 选择有最多邻居的UE作为种子
            best_seed = None
            max_neighbors = -1
            
            for candidate_idx in unassigned:
                candidate_pos = self.uav.UEs[candidate_idx].position
                neighbor_count = 0
                
                for other_idx in unassigned:
                    if other_idx != candidate_idx:
                        other_pos = self.uav.UEs[other_idx].position
                        distance = Eu_Loc_distance(candidate_pos, other_pos)
                        if distance <= cluster_threshold:
                            neighbor_count += 1
                
                if neighbor_count > max_neighbors:
                    max_neighbors = neighbor_count
                    best_seed = candidate_idx
            
            return best_seed if best_seed is not None else next(iter(unassigned))
    
    def _split_invalid_cluster(self, cluster_indices: List[int], collection_range: float) -> List[List[int]]:
        """使用贪心集合覆盖方法分割无法找到有效悬停点的聚类"""
        if len(cluster_indices) <= 1:
            return [cluster_indices]
        
        uncovered_nodes = set(cluster_indices)
        subclusters = []
        
        while uncovered_nodes:
            best_seed = None
            best_coverage = []
            
            for seed_idx in uncovered_nodes:
                seed_pos = self.uav.UEs[seed_idx].position
                coverage = []
                
                # 计算以该种子为中心的潜在覆盖范围
                for node_idx in uncovered_nodes:
                    node_pos = self.uav.UEs[node_idx].position
                    if Eu_Loc_distance(seed_pos, node_pos) <= collection_range:
                        coverage.append(node_idx)
                
                # 检查这个覆盖集合是否能找到有效悬停点
                hover_point = self._find_optimal_hover_point(coverage)
                if hover_point is not None and len(coverage) > len(best_coverage):
                    best_seed = seed_idx
                    best_coverage = coverage
            
            if best_seed is not None:
                subclusters.append(best_coverage)
                uncovered_nodes -= set(best_coverage)
            else:
                # 如果没有找到有效的多节点聚类，则将剩余节点分别作为单独聚类
                for node_idx in list(uncovered_nodes):
                    subclusters.append([node_idx])
                uncovered_nodes.clear()
        
        return subclusters
    
    def _find_optimal_hover_point(self, ue_indices: List[int]) -> Optional[Loc]:
        """为UE聚类找到最优悬停点"""
        if len(ue_indices) == 1:
            return self.uav.UEs[ue_indices[0]].position
        
        collection_range = float(self.uav.param.get('R', 50))
        
        # 先尝试高质量候选
        candidates = self._generate_hover_candidates(ue_indices, collection_range)
        best_hover_point = None
        min_cost = float('inf')
        
        for pt in candidates:
            if self._is_valid_hover_point(pt, ue_indices, collection_range):
                total_cost = sum(Eu_Loc_distance(pt, self.uav.UEs[idx].position) for idx in ue_indices)
                if total_cost < min_cost:
                    min_cost = total_cost
                    best_hover_point = pt
        
        # 如果候选点都不可行，使用网格搜索
        if best_hover_point is None and self.grid_search_enabled:
            best_hover_point = self._grid_search_hover_point(ue_indices, collection_range)
        
        return best_hover_point
    
    def _generate_hover_candidates(self, ue_indices: List[int], collection_range: float) -> List[Loc]:
        """生成悬停点候选集合"""
        candidates = []
        
        # 策略1: UE位置
        if "ue_positions" in self.candidate_strategies:
            for idx in ue_indices:
                candidates.append(self.uav.UEs[idx].position)
        
        # 策略2: 几何中心
        if "geometric_center" in self.candidate_strategies and len(ue_indices) > 0:
            cx = sum(self.uav.UEs[idx].position.x for idx in ue_indices) / len(ue_indices)
            cy = sum(self.uav.UEs[idx].position.y for idx in ue_indices) / len(ue_indices)
            candidates.append(Loc(cx, cy, 0))
        
        # 策略3: 两圆交点
        if "circle_intersections" in self.candidate_strategies:
            n = len(ue_indices)
            for i in range(n):
                for j in range(i + 1, n):
                    p1 = self.uav.UEs[ue_indices[i]].position
                    p2 = self.uav.UEs[ue_indices[j]].position
                    if Eu_Loc_distance(p1, p2) <= 2 * collection_range:
                        pts = self._compute_two_circle_intersections(p1, p2, collection_range)
                        candidates.extend(pts)
        
        return candidates
    
    def _compute_two_circle_intersections(self, p1: Loc, p2: Loc, radius: float) -> List[Loc]:
        """计算两个圆的交点"""
        d = Eu_Loc_distance(p1, p2)
        if d > 2 * radius or d == 0:
            return []
        
        # 计算交点
        a = d / 2
        h = (radius**2 - a**2)**0.5 if radius**2 >= a**2 else 0
        
        # 中点
        mx = (p1.x + p2.x) / 2
        my = (p1.y + p2.y) / 2
        
        if h == 0:
            return [Loc(mx, my, 0)]
        
        # 垂直方向
        ux = (p2.y - p1.y) / d
        uy = (p1.x - p2.x) / d
        
        # 两个交点
        x1 = mx + h * ux
        y1 = my + h * uy
        x2 = mx - h * ux
        y2 = my - h * uy
        
        return [Loc(x1, y1, 0), Loc(x2, y2, 0)]
    
    def _grid_search_hover_point(self, ue_indices: List[int], collection_range: float) -> Optional[Loc]:
        """网格搜索悬停点"""
        if len(ue_indices) == 0:
            return None
        center_x = sum(self.uav.UEs[idx].position.x for idx in ue_indices) / len(ue_indices)
        center_y = sum(self.uav.UEs[idx].position.y for idx in ue_indices) / len(ue_indices)
        search_radius = collection_range * self.search_radius_multiplier
        
        best_hover_point = None
        min_cost = float('inf')
        
        for dx in range(-int(search_radius), int(search_radius) + 1, self.grid_step_size):
            for dy in range(-int(search_radius), int(search_radius) + 1, self.grid_step_size):
                candidate_x = center_x + dx
                candidate_y = center_y + dy
                candidate_point = Loc(candidate_x, candidate_y, 0)
                
                if self._is_valid_hover_point(candidate_point, ue_indices, collection_range):
                    total_cost = sum(Eu_Loc_distance(candidate_point, self.uav.UEs[idx].position) 
                                   for idx in ue_indices)
                    if total_cost < min_cost:
                        min_cost = total_cost
                        best_hover_point = candidate_point
        
        return best_hover_point
    
    def _is_valid_hover_point(self, hover_point: Loc, ue_indices: List[int], collection_range: float) -> bool:
        """检查悬停点是否满足所有约束条件"""
        # 约束1: 悬停点到所有UE的距离都要小于采集范围
        for ue_idx in ue_indices:
            ue_pos = self.uav.UEs[ue_idx].position
            distance = Eu_Loc_distance(hover_point, ue_pos)
            if distance > collection_range:
                return False
        
        # 约束2: 悬停点到所有UE的连线都不能被障碍物阻挡
        for ue_idx in ue_indices:
            ue_pos = self.uav.UEs[ue_idx].position
            if self._path_blocked_by_obstacles(hover_point, ue_pos):
                return False
        
        # 约束3: 悬停点不能在障碍物内部
        if self._point_inside_obstacle(hover_point):
            return False
        
        return True
    
    def _path_blocked_by_obstacles(self, start_pos: Loc, end_pos: Loc) -> bool:
        """检查两点之间的路径是否被障碍物阻挡"""
        if not hasattr(self.uav.env, 'buildings'):
            return False
            
        for building in self.uav.env.buildings:
            if hasattr(building, 'position') and hasattr(building, '_R'):
                if self._line_intersects_circle(start_pos, end_pos, building.position, building._R):
                    return True
        return False
    
    def _point_inside_obstacle(self, point: Loc) -> bool:
        """检查点是否在障碍物内部"""
        if not hasattr(self.uav.env, 'buildings'):
            return False
            
        for building in self.uav.env.buildings:
            if hasattr(building, 'position') and hasattr(building, '_R'):
                distance = Eu_Loc_distance(point, building.position)
                if distance < building._R:
                    return True
        return False
    
    def _line_intersects_circle(self, start: Loc, end: Loc, center: Loc, radius: float) -> bool:
        """检查线段是否与圆相交"""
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


class VisitOrderOptimizationModule(PlanningModule):
    """访问顺序优化模块"""
    
    def __init__(self, config: Dict[str, Any], uav_instance, logger: logging.Logger):
        super().__init__(config, logger)
        self.uav = uav_instance
        
        # 从配置中获取参数
        self.algorithm = config.get("algorithm", "auto")
        self.small_problem_threshold = config.get("small_problem_threshold", 8)
        self.optimization_timeout = config.get("optimization_timeout", 30)
        self.improvement_threshold = config.get("improvement_threshold", 0.01)
    
    def execute(self, hover_points: List[Loc], clusters: List[List[int]]) -> Tuple[List[int], float]:
        """执行访问顺序优化"""
        start_time = time.time()
        
        try:
            if len(hover_points) <= 1:
                self.execution_time = time.time() - start_time
                return list(range(len(hover_points))), 0.0
            
            self.logger.info(f"开始访问顺序优化 - 悬停点数量: {len(hover_points)}, 算法: {self.algorithm}")
            
            # 计算距离矩阵
            distance_matrix = self._compute_distance_matrix(hover_points)
            
            # 选择优化算法
            if self.algorithm == "auto":
                if len(hover_points) <= self.small_problem_threshold:
                    visit_order = self._tsp_2opt(distance_matrix)
                    algorithm_used = "2-opt"
                else:
                    visit_order = self._tsp_nearest_neighbor(distance_matrix)
                    algorithm_used = "nearest_neighbor"
            elif self.algorithm == "nearest_neighbor":
                visit_order = self._tsp_nearest_neighbor(distance_matrix)
                algorithm_used = "nearest_neighbor"
            elif self.algorithm == "2opt":
                visit_order = self._tsp_2opt(distance_matrix)
                algorithm_used = "2-opt"
            elif self.algorithm == "genetic":
                visit_order = self._tsp_genetic(distance_matrix)
                algorithm_used = "genetic"
            else:
                # 默认使用最近邻
                visit_order = self._tsp_nearest_neighbor(distance_matrix)
                algorithm_used = "nearest_neighbor"
            
            # 计算总距离
            total_distance = self._calculate_total_distance(distance_matrix, visit_order)
            
            self.execution_time = time.time() - start_time
            self.logger.info(f"访问顺序优化完成 - 算法: {algorithm_used}, 总距离: {total_distance:.2f}, 耗时: {self.execution_time:.3f}s")
            
            return visit_order, total_distance
            
        except Exception as e:
            self.logger.error(f"访问顺序优化失败: {e}")
            self.status = ModuleStatus.ERROR
            self.execution_time = time.time() - start_time
            # 返回默认顺序
            return list(range(len(hover_points))), 0.0
    
    def _compute_distance_matrix(self, hover_points: List[Loc]) -> List[List[float]]:
        """计算悬停点之间的距离矩阵"""
        n = len(hover_points)
        # 添加起始位置作为索引0
        all_points = [self.uav.position] + hover_points
        distance_matrix = [[0.0 for _ in range(n+1)] for _ in range(n+1)]
        
        for i in range(n+1):
            for j in range(i+1, n+1):
                if i == j:
                    continue
                
                # 计算点i到点j的路径成本
                distance = self._calculate_path_cost(all_points[i], all_points[j])
                distance_matrix[i][j] = distance
                distance_matrix[j][i] = distance  # 对称矩阵
        
        return distance_matrix
    
    def _calculate_path_cost(self, point1: Loc, point2: Loc) -> float:
        """计算两点间的路径成本（考虑障碍物等因素）"""
        # 基础欧几里得距离
        base_distance = Eu_Loc_distance(point1, point2)
        
        # 可以在这里添加更复杂的成本计算，比如：
        # - 障碍物绕行成本
        # - 飞行高度变化成本
        # - 能耗成本等
        
        return base_distance
    
    def _tsp_nearest_neighbor(self, distance_matrix: List[List[float]]) -> List[int]:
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
            
            if nearest_idx is not None:
                visit_order.append(nearest_idx - 1)  # 转换为悬停点索引（0-based）
                unvisited.remove(nearest_idx)
                current_idx = nearest_idx
        
        return visit_order
    
    def _tsp_2opt(self, distance_matrix: List[List[float]]) -> List[int]:
        """使用2-opt算法改进TSP解"""
        # 先获得最近邻的初始解
        initial_order = self._tsp_nearest_neighbor(distance_matrix)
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
                        break
                if improved:
                    break
        
        # 转换回悬停点索引（0-based）
        result = [idx - 1 for idx in full_path[1:]]
        return result
    
    def _tsp_genetic(self, distance_matrix: List[List[float]]) -> List[int]:
        """使用遗传算法求解TSP（简化版本）"""
        import random
        
        n = len(distance_matrix) - 1  # 悬停点数量
        if n <= 0:
            return []
        
        # 遗传算法参数
        population_size = min(50, max(10, n * 2))
        generations = min(100, max(20, n * 5))
        mutation_rate = 0.1
        elite_size = max(2, population_size // 10)
        
        # 初始化种群
        population = []
        for _ in range(population_size):
            individual = list(range(n))
            random.shuffle(individual)
            population.append(individual)
        
        # 进化过程
        for generation in range(generations):
            # 评估适应度
            fitness_scores = []
            for individual in population:
                distance = self._calculate_total_distance(distance_matrix, individual)
                fitness_scores.append(1.0 / (1.0 + distance))  # 距离越短，适应度越高
            
            # 选择精英
            sorted_indices = sorted(range(len(fitness_scores)), 
                                  key=lambda i: fitness_scores[i], reverse=True)
            new_population = [population[i] for i in sorted_indices[:elite_size]]
            
            # 生成新个体
            while len(new_population) < population_size:
                # 轮盘赌选择父母
                parent1 = self._roulette_selection(population, fitness_scores)
                parent2 = self._roulette_selection(population, fitness_scores)
                
                # 交叉
                child = self._order_crossover(parent1, parent2)
                
                # 变异
                if random.random() < mutation_rate:
                    child = self._swap_mutation(child)
                
                new_population.append(child)
            
            population = new_population
        
        # 返回最优解
        final_fitness = [1.0 / (1.0 + self._calculate_total_distance(distance_matrix, ind)) 
                        for ind in population]
        best_index = max(range(len(final_fitness)), key=lambda i: final_fitness[i])
        return population[best_index]
    
    def _roulette_selection(self, population: List[List[int]], fitness_scores: List[float]) -> List[int]:
        """轮盘赌选择"""
        import random
        total_fitness = sum(fitness_scores)
        if total_fitness == 0:
            return random.choice(population)
        
        pick = random.uniform(0, total_fitness)
        current = 0
        for i, fitness in enumerate(fitness_scores):
            current += fitness
            if current >= pick:
                return population[i]
        return population[-1]
    
    def _order_crossover(self, parent1: List[int], parent2: List[int]) -> List[int]:
        """顺序交叉算子"""
        import random
        n = len(parent1)
        if n <= 2:
            return parent1[:]
        
        # 选择交叉点
        start = random.randint(0, n-2)
        end = random.randint(start+1, n-1)
        
        # 从parent1复制片段
        child = [-1] * n
        child[start:end+1] = parent1[start:end+1]
        
        # 从parent2填充剩余位置
        remaining = [x for x in parent2 if x not in child]
        j = 0
        for i in range(n):
            if child[i] == -1:
                child[i] = remaining[j]
                j += 1
        
        return child
    
    def _swap_mutation(self, individual: List[int]) -> List[int]:
        """交换变异"""
        import random
        mutated = individual[:]
        if len(mutated) >= 2:
            i, j = random.sample(range(len(mutated)), 2)
            mutated[i], mutated[j] = mutated[j], mutated[i]
        return mutated
    
    def _calculate_total_distance(self, distance_matrix: List[List[float]], visit_order: List[int]) -> float:
        """计算给定访问顺序的总距离"""
        if not visit_order:
            return 0.0
        
        total_distance = 0.0
        
        # 从起始位置到第一个悬停点
        if len(visit_order) > 0:
            total_distance += distance_matrix[0][visit_order[0] + 1]
        
        # 悬停点之间的距离
        for i in range(len(visit_order) - 1):
            total_distance += distance_matrix[visit_order[i] + 1][visit_order[i+1] + 1]
        
        return total_distance


class HoverPointPositionOptimizer(PlanningModule):
    """悬停点位置优化模块"""
    
    def __init__(self, config: Dict[str, Any], uav_instance, logger: logging.Logger):
        super().__init__(config, logger)
        self.uav = uav_instance
        
        # 从配置中获取参数
        self.optimizer_type = config.get("optimizer_type", "end_to_end")
        self.max_iterations = config.get("max_iterations", 100)
        self.timeout_seconds = config.get("timeout_seconds", 30)
        self.parallel_processes = config.get("parallel_processes", 4)
        self.objective_weights = config.get("objective_weights", {
            "efficiency": 0.4,
            "distance": 0.3,
            "coverage": 0.2,
            "constraint_penalty": 0.1
        })
        
        # 初始化端到端优化器（如果可用）
        self.end_to_end_optimizer = None
        self._initialize_end_to_end_optimizer()
    
    def _initialize_end_to_end_optimizer(self):
        """初始化端到端优化器"""
        try:
            from .hover_point_planner import create_end_to_end_optimizer
            
            config = {
                'max_iterations': self.max_iterations,
                'timeout_seconds': self.timeout_seconds,
                'parallel_processes': self.parallel_processes,
                'objective_weights': self.objective_weights
            }
            
            self.end_to_end_optimizer = create_end_to_end_optimizer(config)
            self.logger.info("端到端优化器初始化成功")
            
        except ImportError as e:
            self.logger.warning(f"端到端优化器不可用: {e}")
            self.end_to_end_optimizer = None
        except Exception as e:
            self.logger.error(f"端到端优化器初始化失败: {e}")
            self.end_to_end_optimizer = None
    
    def execute(self, hover_points: List[Loc], clusters: List[List[int]], visit_order: List[int]) -> Optional[List[Loc]]:
        """执行位置优化"""
        start_time = time.time()
        
        try:
            if not hover_points or len(hover_points) == 0:
                self.execution_time = time.time() - start_time
                return None
            
            self.logger.info(f"开始位置优化 - 悬停点数量: {len(hover_points)}, 优化器类型: {self.optimizer_type}")
            
            optimized_points = None
            
            if self.optimizer_type == "end_to_end" and self.end_to_end_optimizer:
                optimized_points = self._optimize_with_end_to_end(hover_points, clusters, visit_order)
            elif self.optimizer_type == "local_search":
                optimized_points = self._optimize_with_local_search(hover_points, clusters)
            elif self.optimizer_type == "genetic":
                optimized_points = self._optimize_with_genetic(hover_points, clusters)
            else:
                self.logger.warning(f"未知的优化器类型: {self.optimizer_type}")
                optimized_points = None
            
            self.execution_time = time.time() - start_time
            
            if optimized_points:
                self.logger.info(f"位置优化完成 - 耗时: {self.execution_time:.3f}s")
                return optimized_points
            else:
                self.logger.warning("位置优化未产生改进结果")
                return None
                
        except Exception as e:
            self.logger.error(f"位置优化失败: {e}")
            self.status = ModuleStatus.ERROR
            self.execution_time = time.time() - start_time
            return None
    
    def _optimize_with_end_to_end(self, hover_points: List[Loc], clusters: List[List[int]], visit_order: List[int]) -> Optional[List[Loc]]:
        """使用端到端优化器优化位置"""
        try:
            from .hover_point_planner import ClusterNode, Obstacle, OptimizationConstraints
            
            optimized_points = []
            
            # 按访问顺序优化每个悬停点
            for i, hover_idx in enumerate(visit_order):
                if hover_idx >= len(hover_points) or hover_idx >= len(clusters):
                    continue
                
                # 获取当前聚类
                current_cluster = clusters[hover_idx]
                if not current_cluster:
                    optimized_points.append(hover_points[hover_idx])
                    continue
                
                # 转换聚类为ClusterNode格式
                cluster_nodes = []
                for ue_idx in current_cluster:
                    if ue_idx < len(self.uav.UEs):
                        ue = self.uav.UEs[ue_idx]
                        node = ClusterNode(
                            node_id=str(ue_idx),
                            position=(float(ue.position.x), float(ue.position.y)),
                            data_volume=float(getattr(ue, 'data_volume', 10.0)),
                            priority=float(getattr(ue, 'priority', 1.0))
                        )
                        cluster_nodes.append(node)
                
                if not cluster_nodes:
                    optimized_points.append(hover_points[hover_idx])
                    continue
                
                # 获取前后悬停点位置
                prev_hover, next_hover = self._get_context_hover_points(
                    hover_points, visit_order, i
                )
                
                # 构建约束条件
                constraints = self._build_optimization_constraints()
                
                # 执行优化
                result = self.end_to_end_optimizer.optimize_hover_point(
                    prev_hover, next_hover, cluster_nodes, constraints
                )
                
                if result.status.value == "success":
                    optimized_point = Loc(result.position[0], result.position[1], 0)
                    optimized_points.append(optimized_point)
                    self.logger.debug(f"悬停点 {hover_idx} 优化成功: ({result.position[0]:.1f}, {result.position[1]:.1f})")
                else:
                    # 优化失败，使用原始点
                    optimized_points.append(hover_points[hover_idx])
                    self.logger.debug(f"悬停点 {hover_idx} 优化失败，使用原始位置")
            
            return optimized_points
            
        except Exception as e:
            self.logger.error(f"端到端优化失败: {e}")
            return None
    
    def _get_context_hover_points(self, hover_points: List[Loc], visit_order: List[int], current_index: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """获取当前悬停点的前后上下文位置"""
        # 前一个悬停点
        if current_index > 0:
            prev_idx = visit_order[current_index - 1]
            prev_hover = (float(hover_points[prev_idx].x), float(hover_points[prev_idx].y))
        else:
            # 使用UAV当前位置
            prev_hover = (float(self.uav.position.x), float(self.uav.position.y))
        
        # 下一个悬停点
        if current_index < len(visit_order) - 1:
            next_idx = visit_order[current_index + 1]
            next_hover = (float(hover_points[next_idx].x), float(hover_points[next_idx].y))
        else:
            # 使用地图中心或合理的默认位置
            if hasattr(self.uav.env, 'map_size'):
                map_center_x = float(self.uav.env.map_size[0]) / 2
                map_center_y = float(self.uav.env.map_size[1]) / 2
                next_hover = (map_center_x, map_center_y)
            else:
                next_hover = (float(self.uav.position.x + 100), float(self.uav.position.y + 100))
        
        return prev_hover, next_hover
    
    def _build_optimization_constraints(self):
        """构建优化约束条件"""
        try:
            from .hover_point_planner import OptimizationConstraints, Obstacle
            
            # 通信范围约束
            communication_range = float(self.uav.param.get('R', 50))
            
            # 构建障碍物列表
            obstacles = []
            if hasattr(self.uav.env, 'buildings') and self.uav.env.buildings is not None:
                for i, building in enumerate(self.uav.env.buildings):
                    try:
                        # 获取障碍物中心位置
                        if hasattr(building, 'position'):
                            center = building.position
                        elif hasattr(building, 'center'):
                            center = building.center
                        else:
                            continue
                        
                        # 获取障碍物半径
                        radius = None
                        for attr_name in ['radius', 'r', '_R', 'R']:
                            if hasattr(building, attr_name):
                                radius = float(getattr(building, attr_name))
                                break
                        
                        if radius is None:
                            continue
                        
                        obstacle = Obstacle(
                            obstacle_id=f"building_{i}",
                            center=(float(center.x), float(center.y)),
                            radius=radius
                        )
                        obstacles.append(obstacle)
                    except Exception as e:
                        continue
            
            # 地图边界
            map_bounds = (0.0, 0.0, 1000.0, 1000.0)  # 默认边界
            if hasattr(self.uav.env, 'map_size'):
                map_bounds = (0.0, 0.0, float(self.uav.env.map_size[0]), float(self.uav.env.map_size[1]))
            
            # 安全距离
            safety_distance = float(getattr(self.uav, 'obstacle_clearance', 8.0))
            
            constraints = OptimizationConstraints(
                communication_range=communication_range,
                obstacles=obstacles,
                map_bounds=map_bounds,
                safety_distance=safety_distance,
                enable_los_constraint=False
            )
            
            return constraints
            
        except ImportError:
            self.logger.error("无法导入优化约束类")
            return None
    
    def _optimize_with_local_search(self, hover_points: List[Loc], clusters: List[List[int]]) -> Optional[List[Loc]]:
        """使用局部搜索优化位置"""
        # 简化的局部搜索实现
        optimized_points = []
        
        for i, (hover_point, cluster) in enumerate(zip(hover_points, clusters)):
            if len(cluster) <= 1:
                optimized_points.append(hover_point)
                continue
            
            best_point = hover_point
            best_cost = self._evaluate_hover_point(hover_point, cluster)
            
            # 在当前位置周围搜索
            search_radius = 20.0
            step_size = 5.0
            
            for dx in range(-int(search_radius), int(search_radius) + 1, int(step_size)):
                for dy in range(-int(search_radius), int(search_radius) + 1, int(step_size)):
                    if dx == 0 and dy == 0:
                        continue
                    
                    candidate_point = Loc(
                        hover_point.x + dx,
                        hover_point.y + dy,
                        hover_point.z
                    )
                    
                    if self._is_valid_position(candidate_point, cluster):
                        cost = self._evaluate_hover_point(candidate_point, cluster)
                        if cost < best_cost:
                            best_cost = cost
                            best_point = candidate_point
            
            optimized_points.append(best_point)
        
        return optimized_points
    
    def _optimize_with_genetic(self, hover_points: List[Loc], clusters: List[List[int]]) -> Optional[List[Loc]]:
        """使用遗传算法优化位置"""
        # 简化的遗传算法实现
        import random
        
        # 只对多节点聚类进行优化
        optimized_points = []
        
        for i, (hover_point, cluster) in enumerate(zip(hover_points, clusters)):
            if len(cluster) <= 1:
                optimized_points.append(hover_point)
                continue
            
            # 遗传算法参数
            population_size = 20
            generations = 50
            mutation_rate = 0.1
            
            # 初始化种群
            population = []
            for _ in range(population_size):
                # 在原点周围生成随机位置
                x = hover_point.x + random.uniform(-30, 30)
                y = hover_point.y + random.uniform(-30, 30)
                individual = Loc(x, y, hover_point.z)
                if self._is_valid_position(individual, cluster):
                    population.append(individual)
            
            # 如果没有有效个体，使用原始点
            if not population:
                optimized_points.append(hover_point)
                continue
            
            # 进化过程
            for generation in range(generations):
                # 评估适应度
                fitness_scores = []
                for individual in population:
                    cost = self._evaluate_hover_point(individual, cluster)
                    fitness_scores.append(1.0 / (1.0 + cost))
                
                # 选择最优个体
                best_idx = max(range(len(fitness_scores)), key=lambda i: fitness_scores[i])
                best_individual = population[best_idx]
                
                # 生成新种群
                new_population = [best_individual]  # 保留最优个体
                
                while len(new_population) < population_size:
                    # 选择父母
                    parent1 = self._tournament_selection(population, fitness_scores)
                    parent2 = self._tournament_selection(population, fitness_scores)
                    
                    # 交叉
                    child = Loc(
                        (parent1.x + parent2.x) / 2,
                        (parent1.y + parent2.y) / 2,
                        hover_point.z
                    )
                    
                    # 变异
                    if random.random() < mutation_rate:
                        child.x += random.uniform(-10, 10)
                        child.y += random.uniform(-10, 10)
                    
                    if self._is_valid_position(child, cluster):
                        new_population.append(child)
                
                population = new_population
            
            # 选择最优解
            final_fitness = [1.0 / (1.0 + self._evaluate_hover_point(ind, cluster)) for ind in population]
            best_index = max(range(len(final_fitness)), key=lambda i: final_fitness[i])
            optimized_points.append(population[best_index])
        
        return optimized_points
    
    def _tournament_selection(self, population: List[Loc], fitness_scores: List[float]) -> Loc:
        """锦标赛选择"""
        import random
        tournament_size = 3
        tournament_indices = random.sample(range(len(population)), min(tournament_size, len(population)))
        best_idx = max(tournament_indices, key=lambda i: fitness_scores[i])
        return population[best_idx]
    
    def _evaluate_hover_point(self, hover_point: Loc, cluster: List[int]) -> float:
        """评估悬停点质量"""
        if not cluster:
            return float('inf')
        
        total_distance = 0.0
        communication_range = float(self.uav.param.get('R', 50))
        penalty = 0.0
        
        for ue_idx in cluster:
            if ue_idx < len(self.uav.UEs):
                ue_pos = self.uav.UEs[ue_idx].position
                distance = Eu_Loc_distance(hover_point, ue_pos)
                total_distance += distance
                
                # 通信范围惩罚
                if distance > communication_range:
                    penalty += (distance - communication_range) * 10
        
        # 障碍物惩罚
        if self._point_inside_obstacle(hover_point):
            penalty += 1000
        
        return total_distance + penalty
    
    def _is_valid_position(self, position: Loc, cluster: List[int]) -> bool:
        """检查位置是否有效"""
        communication_range = float(self.uav.param.get('R', 50))
        
        # 检查通信范围
        for ue_idx in cluster:
            if ue_idx < len(self.uav.UEs):
                ue_pos = self.uav.UEs[ue_idx].position
                distance = Eu_Loc_distance(position, ue_pos)
                if distance > communication_range:
                    return False
        
        # 检查障碍物
        if self._point_inside_obstacle(position):
            return False
        
        return True
    
    def _point_inside_obstacle(self, point: Loc) -> bool:
        """检查点是否在障碍物内部"""
        if not hasattr(self.uav.env, 'buildings'):
            return False
            
        for building in self.uav.env.buildings:
            if hasattr(building, 'position') and hasattr(building, '_R'):
                distance = Eu_Loc_distance(point, building.position)
                if distance < building._R:
                    return True
        return False


# 工厂函数
def create_hover_point_planning_system(
    config: Optional[Dict[str, Any]] = None,
    strategy: PlanningStrategy = PlanningStrategy.BASIC,
    uav_instance=None
) -> HoverPointPlanningSystem:
    """
    创建悬停点规划系统实例
    
    Args:
        config: 配置字典
        strategy: 规划策略
        uav_instance: UAV实例
        
    Returns:
        HoverPointPlanningSystem: 规划系统实例
    """
    if config is None:
        planning_config = PlanningConfig(strategy=strategy)
    else:
        planning_config = PlanningConfig(strategy=strategy)
        # 更新配置
        if "clustering_config" in config:
            planning_config.clustering_config.update(config["clustering_config"])
        if "visit_order_config" in config:
            planning_config.visit_order_config.update(config["visit_order_config"])
        if "position_optimization_config" in config:
            planning_config.position_optimization_config.update(config["position_optimization_config"])
        if "system_config" in config:
            planning_config.system_config.update(config["system_config"])
    
    return HoverPointPlanningSystem(planning_config, uav_instance)


# 便利函数
def plan_hover_points_simple(
    uav_instance,
    enable_position_optimization: bool = False,
    strategy: PlanningStrategy = PlanningStrategy.BASIC
) -> PlanningResult:
    """
    简化的悬停点规划接口
    
    Args:
        uav_instance: UAV实例
        enable_position_optimization: 是否启用位置优化
        strategy: 规划策略
        
    Returns:
        PlanningResult: 规划结果
    """
    config = {
        "position_optimization_config": {
            "enabled": enable_position_optimization
        }
    }
    
    system = create_hover_point_planning_system(config, strategy, uav_instance)
    return system.plan_hover_points()
