"""
空间几何工具和约束检查
包含: 几何计算、视线检查、障碍物约束
"""

import math
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../BaseClass')
from BaseClass.CalMod import Loc
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

class SpatialUtils:
    """几何计算工具集"""
    
    @staticmethod
    def euclidean_distance(pos1, pos2):
        """计算欧几里得距离"""
        # 处理Loc对象
        if hasattr(pos1, 'x') and hasattr(pos1, 'y'):
            x1, y1 = pos1.x, pos1.y
        else:
            x1, y1 = pos1[0], pos1[1]
            
        if hasattr(pos2, 'x') and hasattr(pos2, 'y'):
            x2, y2 = pos2.x, pos2.y
        else:
            x2, y2 = pos2[0], pos2[1]
            
        return math.sqrt((x1 - x2)**2 + (y1 - y2)**2)
    
    @staticmethod  
    def calculate_geometric_centroid(positions):
        """计算几何质心，返回Loc对象"""
        if not positions:
            return Loc(0, 0, 100)
        
        total_x = 0
        total_y = 0
        
        for pos in positions:
            # 处理Loc对象
            if hasattr(pos, 'x') and hasattr(pos, 'y'):
                total_x += pos.x
                total_y += pos.y
            else:
                total_x += pos[0]
                total_y += pos[1]
        
        centroid_x = total_x / len(positions)
        centroid_y = total_y / len(positions)
        
        # 返回Loc对象，z坐标为100（悬停高度）
        return Loc(centroid_x, centroid_y, 100)
    
    @staticmethod
    def circles_intersection(circles):
        """计算多个圆的交集"""
        if len(circles) < 2:
            return circles[0] if circles else None
        elif len(circles) == 2:
            return SpatialUtils.two_circles_intersection(circles[0], circles[1])
        else:
            # 递归计算多个圆的交集
            result = SpatialUtils.two_circles_intersection(circles[0], circles[1])
            for i in range(2, len(circles)):
                if result is None:
                    return None
                result = SpatialUtils.intersection_with_circle(result, circles[i])
            return result
    
    @staticmethod
    def two_circles_intersection(circle1, circle2):
        """计算两个圆的交集区域"""
        c1_x, c1_y = circle1['center']
        c2_x, c2_y = circle2['center']
        r1, r2 = circle1['radius'], circle2['radius']
        
        distance = SpatialUtils.euclidean_distance(circle1['center'], circle2['center'])
        
        # 无交集的情况
        if distance >= r1 + r2:  # 相离
            return None
        if distance <= abs(r1 - r2):  # 内含
            # 小圆完全在大圆内，交集就是小圆
            if r1 <= r2:
                return circle1
            else:
                return circle2
        
        # 有交集的情况 - 简化为重叠区域的近似矩形
        min_x = max(c1_x - r1, c2_x - r2)
        max_x = min(c1_x + r1, c2_x + r2)
        min_y = max(c1_y - r1, c2_y - r2)
        max_y = min(c1_y + r1, c2_y + r2)
        
        if min_x >= max_x or min_y >= max_y:
            return None
        
        # 返回简化的重叠区域描述
        return {
            'type': 'intersection',
            'bounds': {
                'min_x': min_x, 'max_x': max_x,
                'min_y': min_y, 'max_y': max_y
            },
            'original_circles': [circle1, circle2]
        }
    
    @staticmethod
    def intersection_with_circle(region, circle):
        """计算区域与圆的交集"""
        if region is None:
            return None
        
        if region.get('type') == 'intersection':
            # 简化处理：检查圆心是否在区域内，并调整边界
            bounds = region['bounds']
            cx, cy = circle['center']
            r = circle['radius']
            
            # 调整边界
            new_min_x = max(bounds['min_x'], cx - r)
            new_max_x = min(bounds['max_x'], cx + r)
            new_min_y = max(bounds['min_y'], cy - r)
            new_max_y = min(bounds['max_y'], cy + r)
            
            if new_min_x >= new_max_x or new_min_y >= new_max_y:
                return None
            
            return {
                'type': 'intersection',
                'bounds': {
                    'min_x': new_min_x, 'max_x': new_max_x,
                    'min_y': new_min_y, 'max_y': new_max_y
                },
                'original_circles': region['original_circles'] + [circle]
            }
        else:
            # 单个圆的情况
            return SpatialUtils.two_circles_intersection(region, circle)
    
    @staticmethod
    def point_in_circle(point, circle_center, radius):
        """判断点是否在圆内"""
        distance = SpatialUtils.euclidean_distance(point, circle_center)
        return distance <= radius
    
    @staticmethod
    def point_in_all_circles(point, circles):
        """检查点是否在所有圆内"""
        for circle in circles:
            if not SpatialUtils.point_in_circle(point, circle['center'], circle['radius']):
                return False
        return True
    
    @staticmethod
    def generate_grid_candidates(bounds, grid_size=10):
        """在给定边界内生成网格候选点"""
        candidates = []
        
        x = bounds['min_x']
        while x <= bounds['max_x']:
            y = bounds['min_y']
            while y <= bounds['max_y']:
                candidates.append((x, y))
                y += grid_size
            x += grid_size
        
        return candidates

class LOSChecker:
    """视线和障碍物检查器"""
    
    def __init__(self, buildings):
        self.buildings = buildings or []
    
    def check_line_of_sight(self, pos1, pos2):
        """检查两点间视线是否被建筑物遮挡"""
        if not self.buildings:
            return True  # 无建筑物约束
        
        # 检查连线是否与任何建筑物相交
        for building in self.buildings:
            if self.line_intersects_building(pos1, pos2, building):
                return False
        
        return True
    
    def is_valid_hover_point(self, position):
        """检查位置是否不在建筑物内"""
        for building in self.buildings:
            if self.point_in_building(position, building):
                return False
        return True
    
    def point_in_building(self, position, building):
        """检查点是否在建筑物内"""
        if hasattr(building, 'center') and hasattr(building, 'size'):
            bx, by = building.center
            bw, bh = building.size
            
            # 检查点是否在矩形建筑物内
            if (abs(position[0] - bx) < bw/2 and 
                abs(position[1] - by) < bh/2):
                return True
        elif hasattr(building, 'x') and hasattr(building, 'y'):
            # 兼容其他建筑物数据格式
            bx, by = building.x, building.y
            bw = getattr(building, 'width', 20)
            bh = getattr(building, 'height', 20)
            
            if (abs(position[0] - bx) < bw/2 and 
                abs(position[1] - by) < bh/2):
                return True
        
        return False
    
    def line_intersects_building(self, pos1, pos2, building):
        """检查线段是否与建筑物相交"""
        # 简化的线段与矩形相交检测
        if hasattr(building, 'center') and hasattr(building, 'size'):
            bx, by = building.center
            bw, bh = building.size
        elif hasattr(building, 'x') and hasattr(building, 'y'):
            bx, by = building.x, building.y
            bw = getattr(building, 'width', 20)
            bh = getattr(building, 'height', 20)
        else:
            return False
        
        # 建筑物边界
        left = bx - bw/2
        right = bx + bw/2
        bottom = by - bh/2
        top = by + bh/2
        
        x1, y1 = pos1
        x2, y2 = pos2
        
        # 检查线段端点是否在矩形内
        if (left <= x1 <= right and bottom <= y1 <= top) or \
           (left <= x2 <= right and bottom <= y2 <= top):
            return True
        
        # 简化的相交检测 - 检查线段是否与矩形边界相交
        # 这里使用基本的边界框检测，实际项目中可以用更精确的算法
        min_x, max_x = min(x1, x2), max(x1, x2)
        min_y, max_y = min(y1, y2), max(y1, y2)
        
        # 检查边界框是否与建筑物重叠
        if (max_x < left or min_x > right or 
            max_y < bottom or min_y > top):
            return False
        
        # 更精确的相交检测可以在这里实现
        # 暂时返回True表示可能相交
        return True
