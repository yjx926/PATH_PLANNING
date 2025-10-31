import random, math, xml.etree.ElementTree as ET
from pathlib import Path

def load_buildings(xml_path: str):
    text = Path(xml_path).read_text(encoding='utf-8')
    root = ET.fromstring(text)
    buildings = []
    for th in root.findall('Threaten'):
        pos = th.find('position')
        x = float(pos.find('x').text)
        y = float(pos.find('y').text)
        r = float(th.find('_R').text)
        buildings.append((x, y, r))
    return buildings

def generate_nodes(n=30, bounds=(20.0, 980.0, 20.0, 980.0), min_clear=10.0, seed=42):
    random.seed(seed)
    xmin, xmax, ymin, ymax = bounds
    buildings = load_buildings('config/buildings.xml')
    nodes = []
    tries = 0
    max_tries = 200000
    while len(nodes) < n and tries < max_tries:
        tries += 1
        x = random.uniform(xmin, xmax)
        y = random.uniform(ymin, ymax)
        ok = True
        for (bx, by, br) in buildings:
            if math.hypot(x - bx, y - by) < (br + min_clear):
                ok = False
                break
        if ok:
            nodes.append((x, y))
    if len(nodes) < n:
        raise RuntimeError(f'Only placed {len(nodes)} of {n} nodes after {tries} tries')
    return nodes

def write_iot_nodes(nodes, out_path='config/iot_nodes.xml'):
    parts = ["<?xml version='1.0' encoding='utf-8'?>", "<iot_nodes>"]
    for i, (x, y) in enumerate(nodes, start=1):
        parts.append(f"<IoT_Node><id>{i}</id><position><x>{x}</x><y>{y}</y><z>5.0</z></position></IoT_Node>")
    parts.append("</iot_nodes>")
    Path(out_path).write_text(''.join(parts), encoding='utf-8')

if __name__ == '__main__':
    nodes = generate_nodes(n=30, bounds=(20.0, 980.0, 20.0, 980.0), min_clear=10.0, seed=73)
    write_iot_nodes(nodes)
    print('Wrote', len(nodes), 'nodes to config/iot_nodes.xml')
