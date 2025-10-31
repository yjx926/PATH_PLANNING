"""
IoT节点XML文件生成器
用于生成正确格式的IoT节点配置文件
仅仅用于在无障碍物场景下生成IoT节点配置文件
"""

import random
import xml.etree.ElementTree as ET
from xml.dom import minidom
import os


def generate_iot_nodes_xml(num_nodes=60, map_width=1000, map_height=1000, 
                           z_height=5.0, output_path='config/iot_nodes.xml',
                           random_seed=42):
    """
    生成IoT节点XML配置文件
    
    Args:
        num_nodes: 节点数量
        map_width: 地图宽度
        map_height: 地图高度
        z_height: 节点高度（默认5.0米）
        output_path: 输出文件路径
        random_seed: 随机种子，确保可重现
    """
    print(f"=== 生成IoT节点XML文件 ===")
    print(f"节点数量: {num_nodes}")
    print(f"地图范围: {map_width}x{map_height}")
    print(f"节点高度: {z_height}m")
    print(f"输出路径: {output_path}")
    
    # 设置随机种子
    random.seed(random_seed)
    
    # 创建根元素
    root = ET.Element('iot_nodes')
    
    # 添加注释
    comment = ET.Comment(f' Generated {num_nodes} IoT nodes for {map_width}x{map_height} map ')
    root.append(comment)
    
    # 生成节点
    for i in range(1, num_nodes + 1):
        # 随机生成位置
        x = round(random.uniform(50, map_width - 50), 2)
        y = round(random.uniform(50, map_height - 50), 2)
        z = z_height
        
        # 创建IoT_Node元素
        iot_node = ET.SubElement(root, 'IoT_Node')
        
        # 添加ID
        node_id = ET.SubElement(iot_node, 'id')
        node_id.text = str(i)
        
        # 添加position
        position = ET.SubElement(iot_node, 'position')
        
        # 添加坐标
        x_elem = ET.SubElement(position, 'x')
        x_elem.text = str(x)
        
        y_elem = ET.SubElement(position, 'y')
        y_elem.text = str(y)
        
        z_elem = ET.SubElement(position, 'z')
        z_elem.text = str(z)
    
    # 转换为字符串并美化格式
    xml_str = ET.tostring(root, encoding='utf-8')
    dom = minidom.parseString(xml_str)
    pretty_xml = dom.toprettyxml(indent='    ', encoding='utf-8')
    
    # 移除多余的空行
    lines = pretty_xml.decode('utf-8').split('\n')
    lines = [line for line in lines if line.strip()]
    pretty_xml = '\n'.join(lines)
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    # 写入文件
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(pretty_xml)
    
    print(f"成功生成 {num_nodes} 个IoT节点")
    print(f"文件保存到: {output_path}")
    
    # 验证XML格式
    try:
        ET.parse(output_path)
        print("XML格式验证通过")
        return True
    except Exception as e:
        print(f"ERROR: XML格式验证失败: {e}")
        return False


def validate_iot_nodes_xml(xml_path='config/iot_nodes.xml'):
    """
    验证IoT节点XML文件格式
    
    Args:
        xml_path: XML文件路径
    
    Returns:
        bool: 验证是否通过
    """
    print(f"\n=== 验证IoT节点XML文件 ===")
    print(f"文件路径: {xml_path}")
    
    if not os.path.exists(xml_path):
        print(f"ERROR: 文件不存在: {xml_path}")
        return False
    
    try:
        # 解析XML文件
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # 检查根元素
        if root.tag != 'iot_nodes':
            print(f"ERROR: 根元素错误: {root.tag} (应为 iot_nodes)")
            return False
        
        # 检查节点
        nodes = root.findall('IoT_Node')
        if not nodes:
            print("ERROR: 没有找到IoT_Node节点")
            return False
        
        print(f"找到 {len(nodes)} 个IoT节点")
        
        # 验证每个节点
        for i, node in enumerate(nodes):
            node_id = node.find('id')
            position = node.find('position')
            
            if node_id is None:
                print(f"ERROR: 节点{i} 缺少id元素")
                return False
            
            if position is None:
                print(f"ERROR: 节点{i} 缺少position元素")
                return False
            
            x = position.find('x')
            y = position.find('y')
            z = position.find('z')
            
            if x is None or y is None or z is None:
                print(f"ERROR: 节点{i} 缺少坐标元素")
                return False
            
            # 验证坐标值
            try:
                x_val = float(x.text)
                y_val = float(y.text)
                z_val = float(z.text)
            except (ValueError, TypeError) as e:
                print(f"ERROR: 节点{i} 坐标值无效: {e}")
                return False
        
        print("XML格式验证通过")
        print(f"节点统计:")
        print(f"  总节点数: {len(nodes)}")
        
        # 统计坐标范围
        x_coords = []
        y_coords = []
        for node in nodes:
            pos = node.find('position')
            x_coords.append(float(pos.find('x').text))
            y_coords.append(float(pos.find('y').text))
        
        print(f"  X范围: [{min(x_coords):.2f}, {max(x_coords):.2f}]")
        print(f"  Y范围: [{min(y_coords):.2f}, {max(y_coords):.2f}]")
        
        return True
        
    except ET.ParseError as e:
        print(f"ERROR: XML解析错误: {e}")
        return False
    except Exception as e:
        print(f"ERROR: 验证失败: {e}")
        return False


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='IoT节点XML文件生成器')
    parser.add_argument('--num-nodes', type=int, default=60, help='节点数量')
    parser.add_argument('--map-width', type=int, default=1000, help='地图宽度')
    parser.add_argument('--map-height', type=int, default=1000, help='地图高度')
    parser.add_argument('--output', default='config/iot_nodes.xml', help='输出文件路径')
    parser.add_argument('--validate-only', action='store_true', help='仅验证现有文件')
    parser.add_argument('--random-seed', type=int, default=42, help='随机种子')
    
    args = parser.parse_args()
    
    if args.validate_only:
        # 仅验证
        success = validate_iot_nodes_xml(args.output)
        exit(0 if success else 1)
    else:
        # 生成文件
        success = generate_iot_nodes_xml(
            num_nodes=args.num_nodes,
            map_width=args.map_width,
            map_height=args.map_height,
            output_path=args.output,
            random_seed=args.random_seed
        )
        exit(0 if success else 1)


if __name__ == '__main__':
    main()

