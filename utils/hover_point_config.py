"""
悬停点规划系统配置管理模块
支持XML和Python字典配置，提供配置验证和默认值管理

作者: AI Assistant
版本: 1.0
"""

import xml.etree.ElementTree as ET
from typing import Dict, Any, Optional, Union, List
from dataclasses import dataclass, field
import logging
import os


@dataclass
class ConfigValidationResult:
    """配置验证结果"""
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    corrected_config: Optional[Dict[str, Any]] = None


class HoverPointConfigManager:
    """悬停点规划系统配置管理器"""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger("HoverPointConfigManager")
        self._default_config = self._get_default_config()
        self._config_schema = self._get_config_schema()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """获取默认配置"""
        return {
            "strategy": "basic",
            "clustering_config": {
                "enabled": True,
                "cluster_threshold_multiplier": 1.5,
                "max_cluster_size": 10,
                "min_cluster_size": 1,
                "seed_selection_strategy": "optimal",
                "hover_point_generation": {
                    "candidate_strategies": ["ue_positions", "geometric_center", "circle_intersections"],
                    "grid_search_enabled": True,
                    "grid_step_size": 5,
                    "search_radius_multiplier": 0.8
                }
            },
            "visit_order_config": {
                "enabled": True,
                "algorithm": "auto",
                "small_problem_threshold": 8,
                "optimization_timeout": 30,
                "improvement_threshold": 0.01
            },
            "position_optimization_config": {
                "enabled": False,
                "optimizer_type": "end_to_end",
                "max_iterations": 100,
                "timeout_seconds": 30,
                "parallel_processes": 4,
                "objective_weights": {
                    "efficiency": 0.4,
                    "distance": 0.3,
                    "coverage": 0.2,
                    "constraint_penalty": 0.1
                }
            },
            "system_config": {
                "enable_logging": True,
                "log_level": "INFO",
                "enable_performance_monitoring": True,
                "enable_result_comparison": False,
                "fallback_on_error": True
            }
        }
    
    def _get_config_schema(self) -> Dict[str, Any]:
        """获取配置模式定义（用于验证）"""
        return {
            "strategy": {
                "type": "string",
                "allowed_values": ["basic", "enhanced", "custom"],
                "required": False,
                "default": "basic"
            },
            "clustering_config": {
                "type": "dict",
                "required": True,
                "schema": {
                    "enabled": {"type": "bool", "required": False, "default": True},
                    "cluster_threshold_multiplier": {"type": "float", "min": 1.0, "max": 3.0, "default": 1.5},
                    "max_cluster_size": {"type": "int", "min": 1, "max": 50, "default": 10},
                    "min_cluster_size": {"type": "int", "min": 1, "max": 10, "default": 1},
                    "seed_selection_strategy": {
                        "type": "string",
                        "allowed_values": ["optimal", "random", "center"],
                        "default": "optimal"
                    },
                    "hover_point_generation": {
                        "type": "dict",
                        "schema": {
                            "candidate_strategies": {
                                "type": "list",
                                "allowed_items": ["ue_positions", "geometric_center", "circle_intersections"],
                                "default": ["ue_positions", "geometric_center", "circle_intersections"]
                            },
                            "grid_search_enabled": {"type": "bool", "default": True},
                            "grid_step_size": {"type": "int", "min": 1, "max": 20, "default": 5},
                            "search_radius_multiplier": {"type": "float", "min": 0.1, "max": 1.0, "default": 0.8}
                        }
                    }
                }
            },
            "visit_order_config": {
                "type": "dict",
                "required": True,
                "schema": {
                    "enabled": {"type": "bool", "default": True},
                    "algorithm": {
                        "type": "string",
                        "allowed_values": ["auto", "nearest_neighbor", "2opt", "genetic"],
                        "default": "auto"
                    },
                    "small_problem_threshold": {"type": "int", "min": 2, "max": 20, "default": 8},
                    "optimization_timeout": {"type": "int", "min": 5, "max": 300, "default": 30},
                    "improvement_threshold": {"type": "float", "min": 0.001, "max": 0.1, "default": 0.01}
                }
            },
            "position_optimization_config": {
                "type": "dict",
                "required": True,
                "schema": {
                    "enabled": {"type": "bool", "default": False},
                    "optimizer_type": {
                        "type": "string",
                        "allowed_values": ["end_to_end", "local_search", "genetic"],
                        "default": "end_to_end"
                    },
                    "max_iterations": {"type": "int", "min": 10, "max": 1000, "default": 100},
                    "timeout_seconds": {"type": "int", "min": 5, "max": 300, "default": 30},
                    "parallel_processes": {"type": "int", "min": 1, "max": 16, "default": 4},
                    "objective_weights": {
                        "type": "dict",
                        "schema": {
                            "efficiency": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.4},
                            "distance": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.3},
                            "coverage": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.2},
                            "constraint_penalty": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.1}
                        }
                    }
                }
            },
            "system_config": {
                "type": "dict",
                "required": True,
                "schema": {
                    "enable_logging": {"type": "bool", "default": True},
                    "log_level": {
                        "type": "string",
                        "allowed_values": ["DEBUG", "INFO", "WARNING", "ERROR"],
                        "default": "INFO"
                    },
                    "enable_performance_monitoring": {"type": "bool", "default": True},
                    "enable_result_comparison": {"type": "bool", "default": False},
                    "fallback_on_error": {"type": "bool", "default": True}
                }
            }
        }
    
    def load_from_xml(self, xml_path: str) -> Dict[str, Any]:
        """从XML文件加载配置"""
        try:
            if not os.path.exists(xml_path):
                self.logger.error(f"配置文件不存在: {xml_path}")
                return self._default_config.copy()
            
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            config = self._parse_xml_element(root)
            
            # 验证和修正配置
            validation_result = self.validate_config(config)
            if validation_result.is_valid:
                self.logger.info(f"成功从XML文件加载配置: {xml_path}")
                return validation_result.corrected_config or config
            else:
                self.logger.error(f"XML配置验证失败: {validation_result.errors}")
                return self._default_config.copy()
                
        except ET.ParseError as e:
            self.logger.error(f"XML解析错误: {e}")
            return self._default_config.copy()
        except Exception as e:
            self.logger.error(f"加载XML配置失败: {e}")
            return self._default_config.copy()
    
    def _parse_xml_element(self, element: ET.Element) -> Dict[str, Any]:
        """递归解析XML元素"""
        result = {}
        
        # 处理子元素
        for child in element:
            tag = child.tag
            
            # 如果有子元素，递归解析
            if len(child) > 0:
                result[tag] = self._parse_xml_element(child)
            else:
                # 叶子节点，转换类型
                text = child.text.strip() if child.text else ""
                result[tag] = self._convert_xml_value(text, tag)
        
        return result
    
    def _convert_xml_value(self, value: str, tag: str) -> Union[str, int, float, bool, List[str]]:
        """转换XML值到适当的Python类型"""
        if not value:
            return ""
        
        # 布尔值
        if value.lower() in ("true", "false"):
            return value.lower() == "true"
        
        # 列表值（用逗号分隔）
        if tag in ["candidate_strategies"] or "," in value:
            return [item.strip() for item in value.split(",") if item.strip()]
        
        # 数字值
        try:
            if "." in value:
                return float(value)
            else:
                return int(value)
        except ValueError:
            pass
        
        # 字符串值
        return value
    
    def load_from_dict(self, config_dict: Dict[str, Any]) -> Dict[str, Any]:
        """从Python字典加载配置"""
        try:
            # 验证和修正配置
            validation_result = self.validate_config(config_dict)
            if validation_result.is_valid:
                self.logger.info("成功从字典加载配置")
                return validation_result.corrected_config or config_dict
            else:
                self.logger.error(f"字典配置验证失败: {validation_result.errors}")
                # 合并默认配置和用户配置
                merged_config = self._merge_configs(self._default_config, config_dict)
                return merged_config
                
        except Exception as e:
            self.logger.error(f"加载字典配置失败: {e}")
            return self._default_config.copy()
    
    def validate_config(self, config: Dict[str, Any]) -> ConfigValidationResult:
        """验证配置"""
        result = ConfigValidationResult(is_valid=True)
        corrected_config = self._merge_configs(self._default_config, config)
        
        try:
            # 递归验证配置
            self._validate_dict_recursive(
                config, corrected_config, self._config_schema, "", result
            )
            
            # 特殊验证规则
            self._validate_special_rules(corrected_config, result)
            
            result.corrected_config = corrected_config
            
            if result.errors:
                result.is_valid = False
                
        except Exception as e:
            result.is_valid = False
            result.errors.append(f"配置验证异常: {e}")
        
        return result
    
    def _validate_dict_recursive(
        self, 
        config: Dict[str, Any], 
        corrected_config: Dict[str, Any],
        schema: Dict[str, Any], 
        path: str, 
        result: ConfigValidationResult
    ):
        """递归验证字典配置"""
        for key, schema_def in schema.items():
            current_path = f"{path}.{key}" if path else key
            
            # 检查必需字段
            if schema_def.get("required", False) and key not in config:
                result.errors.append(f"缺少必需字段: {current_path}")
                continue
            
            if key not in config:
                continue
            
            value = config[key]
            expected_type = schema_def.get("type")
            
            # 类型验证
            if expected_type == "dict" and isinstance(value, dict):
                if "schema" in schema_def:
                    self._validate_dict_recursive(
                        value, corrected_config[key], schema_def["schema"], current_path, result
                    )
            elif expected_type == "list" and isinstance(value, list):
                self._validate_list(value, schema_def, current_path, result)
            elif expected_type == "string" and isinstance(value, str):
                self._validate_string(value, schema_def, current_path, result)
            elif expected_type == "int" and isinstance(value, int):
                self._validate_numeric(value, schema_def, current_path, result)
            elif expected_type == "float" and isinstance(value, (int, float)):
                self._validate_numeric(float(value), schema_def, current_path, result)
            elif expected_type == "bool" and isinstance(value, bool):
                pass  # 布尔值无需额外验证
            else:
                result.warnings.append(f"字段类型不匹配: {current_path}, 期望 {expected_type}, 实际 {type(value).__name__}")
    
    def _validate_list(self, value: List, schema_def: Dict[str, Any], path: str, result: ConfigValidationResult):
        """验证列表配置"""
        allowed_items = schema_def.get("allowed_items")
        if allowed_items:
            for item in value:
                if item not in allowed_items:
                    result.warnings.append(f"列表项无效: {path}[{item}], 允许的值: {allowed_items}")
    
    def _validate_string(self, value: str, schema_def: Dict[str, Any], path: str, result: ConfigValidationResult):
        """验证字符串配置"""
        allowed_values = schema_def.get("allowed_values")
        if allowed_values and value not in allowed_values:
            result.errors.append(f"字符串值无效: {path}={value}, 允许的值: {allowed_values}")
    
    def _validate_numeric(self, value: Union[int, float], schema_def: Dict[str, Any], path: str, result: ConfigValidationResult):
        """验证数值配置"""
        min_val = schema_def.get("min")
        max_val = schema_def.get("max")
        
        if min_val is not None and value < min_val:
            result.errors.append(f"数值过小: {path}={value}, 最小值: {min_val}")
        
        if max_val is not None and value > max_val:
            result.errors.append(f"数值过大: {path}={value}, 最大值: {max_val}")
    
    def _validate_special_rules(self, config: Dict[str, Any], result: ConfigValidationResult):
        """验证特殊业务规则"""
        # 规则1: 目标函数权重之和应该接近1.0
        weights = config.get("position_optimization_config", {}).get("objective_weights", {})
        if weights:
            total_weight = sum(weights.values())
            if abs(total_weight - 1.0) > 0.1:
                result.warnings.append(f"目标函数权重之和 ({total_weight:.3f}) 偏离1.0较多，建议调整")
        
        # 规则2: 如果启用位置优化，建议启用性能监控
        if (config.get("position_optimization_config", {}).get("enabled", False) and 
            not config.get("system_config", {}).get("enable_performance_monitoring", True)):
            result.warnings.append("启用位置优化时建议同时启用性能监控")
        
        # 规则3: 聚类参数合理性检查
        clustering_config = config.get("clustering_config", {})
        min_cluster_size = clustering_config.get("min_cluster_size", 1)
        max_cluster_size = clustering_config.get("max_cluster_size", 10)
        
        if min_cluster_size > max_cluster_size:
            result.errors.append(f"最小聚类大小 ({min_cluster_size}) 不能大于最大聚类大小 ({max_cluster_size})")
    
    def _merge_configs(self, default_config: Dict[str, Any], user_config: Dict[str, Any]) -> Dict[str, Any]:
        """合并默认配置和用户配置"""
        result = default_config.copy()
        
        for key, value in user_config.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._merge_configs(result[key], value)
            else:
                result[key] = value
        
        return result
    
    def save_to_xml(self, config: Dict[str, Any], xml_path: str) -> bool:
        """保存配置到XML文件"""
        try:
            root = ET.Element("hover_point_planning")
            self._dict_to_xml(config, root)
            
            # 格式化XML
            self._indent_xml(root)
            
            tree = ET.ElementTree(root)
            tree.write(xml_path, encoding="utf-8", xml_declaration=True)
            
            self.logger.info(f"配置已保存到XML文件: {xml_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"保存XML配置失败: {e}")
            return False
    
    def _dict_to_xml(self, data: Dict[str, Any], parent: ET.Element):
        """将字典转换为XML元素"""
        for key, value in data.items():
            child = ET.SubElement(parent, key)
            
            if isinstance(value, dict):
                self._dict_to_xml(value, child)
            elif isinstance(value, list):
                child.text = ", ".join(str(item) for item in value)
            else:
                child.text = str(value)
    
    def _indent_xml(self, elem: ET.Element, level: int = 0):
        """格式化XML缩进"""
        indent = "\n" + level * "  "
        if len(elem):
            if not elem.text or not elem.text.strip():
                elem.text = indent + "  "
            if not elem.tail or not elem.tail.strip():
                elem.tail = indent
            for child in elem:
                self._indent_xml(child, level + 1)
            if not child.tail or not child.tail.strip():
                child.tail = indent
        else:
            if level and (not elem.tail or not elem.tail.strip()):
                elem.tail = indent
    
    def get_default_config(self) -> Dict[str, Any]:
        """获取默认配置的副本"""
        return self._default_config.copy()
    
    def create_config_template(self, output_path: str, format_type: str = "xml") -> bool:
        """创建配置模板文件"""
        try:
            if format_type.lower() == "xml":
                return self.save_to_xml(self._default_config, output_path)
            else:
                self.logger.error(f"不支持的配置格式: {format_type}")
                return False
        except Exception as e:
            self.logger.error(f"创建配置模板失败: {e}")
            return False


# 便利函数
def load_hover_point_config(
    config_source: Union[str, Dict[str, Any]], 
    logger: Optional[logging.Logger] = None
) -> Dict[str, Any]:
    """
    加载悬停点规划配置
    
    Args:
        config_source: 配置源，可以是XML文件路径或配置字典
        logger: 日志器
        
    Returns:
        Dict[str, Any]: 加载的配置
    """
    manager = HoverPointConfigManager(logger)
    
    if isinstance(config_source, str):
        return manager.load_from_xml(config_source)
    elif isinstance(config_source, dict):
        return manager.load_from_dict(config_source)
    else:
        logger.error(f"不支持的配置源类型: {type(config_source)}")
        return manager.get_default_config()


def validate_hover_point_config(
    config: Dict[str, Any], 
    logger: Optional[logging.Logger] = None
) -> ConfigValidationResult:
    """
    验证悬停点规划配置
    
    Args:
        config: 要验证的配置
        logger: 日志器
        
    Returns:
        ConfigValidationResult: 验证结果
    """
    manager = HoverPointConfigManager(logger)
    return manager.validate_config(config)


def create_hover_point_config_template(
    output_path: str, 
    format_type: str = "xml",
    logger: Optional[logging.Logger] = None
) -> bool:
    """
    创建悬停点规划配置模板
    
    Args:
        output_path: 输出文件路径
        format_type: 配置格式类型
        logger: 日志器
        
    Returns:
        bool: 是否创建成功
    """
    manager = HoverPointConfigManager(logger)
    return manager.create_config_template(output_path, format_type)
