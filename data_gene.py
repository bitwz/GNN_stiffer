import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
import json
import pandas as pd
from datetime import datetime


class StiffenedPanelGenerator:
    """5×5 Stiffened Panel Generator with 2 Rib Types"""

    def __init__(self, grid_size=5, rib_types=None, rib_sections=None):
        """
        Args:
            grid_size: 网格大小（默认5×5）
            rib_types: 筋条类型定义
            rib_sections: 筋条截面尺寸 {1: (width, height), 2: (width, height)}
        """
        self.grid_size = grid_size
        self.num_nodes = grid_size * grid_size

        # 定义两种筋条类型
        if rib_types is None:
            self.rib_types = {
                1: {"name": "Type2", "color": "#4ECDC4"}, # 青色
                2: {"name": "Type1", "color": "#FF6B6B"}  # 红色
            }
        else:
            self.rib_types = rib_types

        # 筋条截面尺寸 (宽度, 高度) mm
        if rib_sections is None:
            self.rib_sections = {
                1: (2, 3),  # Type1: 2mm x 2mm
                2: (2, 9)  # Type2: 3mm x 6mm
            }
        else:
            self.rib_sections = rib_sections

        # 设计维度: 4方向 × 4位置 × 2种类型
        self.design_dims = (4, 4, 2)

        # 设计列表（将在generate_designs中填充）
        self.designs = []

        # 质量数据列表
        self.mass_data = []

        # 预计算筋条长度 (基于标准化的1单位长度)
        self._precompute_rib_lengths()

    def _precompute_rib_lengths(self):
        """预计算所有可能筋条的长度（标准化长度）"""
        grid = self.grid_size

        # 筋条长度字典 {方向: {位置: 长度}}
        self.rib_lengths = {
            'H': {},  # 水平
            'V': {},  # 垂直
            'DA': {},  # 对角线A
            'DB': {}  # 对角线B
        }

        # 水平筋条长度 (所有行都一样，长度=4个间距)
        for row_idx in range(4):
            self.rib_lengths['H'][row_idx] = 4.0  # 4个网格间距

        # 垂直筋条长度
        for col_idx in range(4):
            self.rib_lengths['V'][col_idx] = 4.0

        # 对角线A筋条长度
        # 位置0: 主对角线 (从(0,0)到(4,4)) - 4√2
        self.rib_lengths['DA'][0] = 4 * np.sqrt(2)

        # 位置1: 两条短对角线
        # (0,1)到(3,4): 3√2, (3,0)到(4,1): 1√2
        self.rib_lengths['DA'][1] = [3 * np.sqrt(2), 1 * np.sqrt(2)]

        # 位置2: 两条短对角线
        # (0,2)到(2,4): 2√2, (2,0)到(4,2): 2√2
        self.rib_lengths['DA'][2] = [2 * np.sqrt(2), 2 * np.sqrt(2)]

        # 位置3: 两条短对角线
        # (0,3)到(1,4): 1√2, (1,0)到(4,3): 3√2
        self.rib_lengths['DA'][3] = [1 * np.sqrt(2), 3 * np.sqrt(2)]

        # 对角线B筋条长度
        # 位置0: 主反对角线 (从(0,4)到(4,0)) - 4√2
        self.rib_lengths['DB'][0] = 4 * np.sqrt(2)

        # 位置1: 两条短对角线
        # (0,3)到(3,0): 3√2, (3,4)到(4,3): 1√2
        self.rib_lengths['DB'][1] = [3 * np.sqrt(2), 1 * np.sqrt(2)]

        # 位置2: 两条短对角线
        # (0,2)到(2,0): 2√2, (2,4)到(4,2): 2√2
        self.rib_lengths['DB'][2] = [2 * np.sqrt(2), 2 * np.sqrt(2)]

        # 位置3: 两条短对角线
        # (0,1)到(1,0): 1√2, (1,4)到(4,1): 3√2
        self.rib_lengths['DB'][3] = [1 * np.sqrt(2), 3 * np.sqrt(2)]

    def generate_designs(self, num_designs=100, min_ribs=4, max_ribs=8, random_seed=42):
        """生成设计配置

        Args:
            num_designs: 需要生成的设计数量
            min_ribs: 最小筋条数量
            max_ribs: 最大筋条数量
            random_seed: 随机种子
        """
        # 设置随机种子
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)

        designs = []
        design_set = set()

        print(f"\n{'=' * 60}")
        print(f"Generating {num_designs} unique designs")
        print(f"Rib count range: {min_ribs}-{max_ribs}")
        print(f"Rib types: 2 (Type1, Type2)")
        print(f"Random seed: {random_seed}")
        print(f"{'=' * 60}")

        # 总可能组合数
        total_combinations = 3 ** 16  # 16个位置，每个位置3种状态
        print(f"Total possible layouts: {total_combinations:,} combinations")
        print(f"Constrained to {min_ribs}-{max_ribs} ribs: ~19M combinations")

        # 最大尝试次数
        max_attempts = num_designs * 100
        attempt_count = 0
        stats = {k: 0 for k in range(min_ribs, max_ribs + 1)}

        while len(designs) < num_designs and attempt_count < max_attempts:
            attempt_count += 1

            # 随机选择筋条数量
            num_ribs = np.random.randint(min_ribs, max_ribs + 1)

            # 初始化设计张量
            design = torch.zeros(4, 4, 2)

            # 随机选择筋条位置
            all_positions = [(i, j) for i in range(4) for j in range(4)]
            selected_positions = np.random.choice(len(all_positions), num_ribs, replace=False)

            # 为每个选中的位置随机分配类型
            for pos_idx in selected_positions:
                i, j = all_positions[pos_idx]
                rib_type = np.random.choice([1, 2])
                if rib_type == 1:
                    design[i, j, 0] = 1
                else:
                    design[i, j, 1] = 1

            # 验证筋条数量
            actual_ribs = int(design.sum().item())
            if actual_ribs != num_ribs:
                continue

            # 检查唯一性
            design_str = ''.join(str(int(x)) for x in design.flatten())

            if design_str not in design_set:
                design_set.add(design_str)
                designs.append((f"D{len(designs):04d}", design))
                stats[actual_ribs] += 1

            if len(designs) % 20 == 0 and len(designs) > 0:
                print(f"  Progress: {len(designs)}/{num_designs} designs")

        # 输出统计信息
        print(f"\nGeneration completed after {attempt_count} attempts")
        print(f"Success rate: {len(designs) / attempt_count * 100:.2f}%")
        print(f"\nRib count distribution:")
        for k, count in stats.items():
            percentage = (count / len(designs)) * 100 if designs else 0
            print(f"  {k:2d} ribs: {count:4d} designs ({percentage:5.1f}%)")

        if len(designs) < num_designs:
            print(f"\n⚠️ Warning: Only generated {len(designs)}/{num_designs} designs")
            print(f"   Try increasing max_attempts or reducing constraints")

        self.designs = designs
        return designs

    def calculate_rib_mass_from_design(self, design_tensor, panel_size, density):
        """根据设计矩阵计算所有筋条的质量

        Args:
            design_tensor: 设计张量 [4, 4, 2]
            panel_size: 面板实际尺寸(mm)
            density: 材料密度(g/cm³)

        Returns:
            dict: 包含所有筋条的质量信息
        """
        # 缩放因子：将标准化长度转换为实际长度
        scale = panel_size / (self.grid_size - 1)  # 每个网格间距的实际长度

        total_mass = 0
        rib_details = []
        type_masses = {1: 0, 2: 0}
        type_counts = {1: 0, 2: 0}

        # 方向映射
        dir_names = ['H', 'V', 'DA', 'DB']

        # 遍历所有可能的筋条位置
        for dir_idx in range(4):  # 4个方向
            dir_name = dir_names[dir_idx]
            for pos_idx in range(4):  # 每个方向4个位置
                # 检查该位置是否有筋条
                if design_tensor[dir_idx, pos_idx].sum().item() > 0:
                    # 确定筋条类型
                    if design_tensor[dir_idx, pos_idx, 0] == 1:
                        rib_type = 1
                    else:
                        rib_type = 2

                    # 获取筋条长度
                    if dir_name in ['H', 'V']:
                        # 水平或垂直筋条，每个位置对应一根筋条
                        length_norm = self.rib_lengths[dir_name][pos_idx]
                        length_actual = length_norm * scale

                        # 计算质量
                        width, height = self.rib_sections[rib_type]
                        volume = length_actual * width * height  # mm³
                        volume_cm3 = volume / 1000  # cm³
                        mass = volume_cm3 * density  # g

                        total_mass += mass
                        type_masses[rib_type] += mass
                        type_counts[rib_type] += 1

                        rib_details.append({
                            'direction': dir_name,
                            'position': pos_idx,
                            'type': rib_type,
                            'length_mm': round(length_actual, 2),
                            'mass_g': round(mass, 3)
                        })

                    else:  # 对角线筋条，每个位置可能对应1或2根筋条
                        lengths_norm = self.rib_lengths[dir_name][pos_idx]
                        if isinstance(lengths_norm, list):
                            # 有两根筋条
                            for i, length_norm in enumerate(lengths_norm):
                                length_actual = length_norm * scale

                                width, height = self.rib_sections[rib_type]
                                volume = length_actual * width * height
                                volume_cm3 = volume / 1000
                                mass = volume_cm3 * density

                                total_mass += mass
                                type_masses[rib_type] += mass
                                type_counts[rib_type] += 1

                                rib_details.append({
                                    'direction': f"{dir_name}_{i + 1}",
                                    'position': pos_idx,
                                    'type': rib_type,
                                    'length_mm': round(length_actual, 2),
                                    'mass_g': round(mass, 3)
                                })
                        else:
                            # 只有一根筋条
                            length_actual = lengths_norm * scale

                            width, height = self.rib_sections[rib_type]
                            volume = length_actual * width * height
                            volume_cm3 = volume / 1000
                            mass = volume_cm3 * density

                            total_mass += mass
                            type_masses[rib_type] += mass
                            type_counts[rib_type] += 1

                            rib_details.append({
                                'direction': dir_name,
                                'position': pos_idx,
                                'type': rib_type,
                                'length_mm': round(length_actual, 2),
                                'mass_g': round(mass, 3)
                            })

        return {
            'total_mass_g': round(total_mass, 3),
            'total_mass_kg': round(total_mass / 1000, 6),
            'type1_mass_g': round(type_masses[1], 3),
            'type2_mass_g': round(type_masses[2], 3),
            'type1_count': type_counts[1],
            'type2_count': type_counts[2],
            'total_ribs': len(rib_details),
            'rib_details': rib_details,
            'rib_masses': [r['mass_g'] for r in rib_details]
        }

    def calculate_panel_mass(self, design_tensor, panel_size, density):
        """计算整个面板的质量（调用新的计算方法）"""
        return self.calculate_rib_mass_from_design(design_tensor, panel_size, density)

    def generate_mass_data(self, panel_size, density):
        """为所有设计生成质量数据

        Args:
            panel_size: 面板尺寸(mm)
            density: 材料密度(g/cm³)

        Returns:
            pd.DataFrame: 包含所有设计质量信息的DataFrame
        """
        print(f"\n{'=' * 60}")
        print(f"Calculating mass for {len(self.designs)} designs")
        print(f"Panel size: {panel_size}mm")
        print(f"Grid spacing: {panel_size / (self.grid_size - 1):.2f}mm")
        print(f"Density: {density} g/cm³")
        print(f"Rib sections: Type1: {self.rib_sections[1]}mm, Type2: {self.rib_sections[2]}mm")
        print(f"{'=' * 60}")

        mass_data = []

        for i, (name, design) in enumerate(self.designs):
            mass_info = self.calculate_panel_mass(design, panel_size, density)

            # 创建数据行
            data_row = {
                'design_id': name,
                'design_index': i,
                'total_ribs': mass_info['total_ribs'],
                'type1_count': mass_info['type1_count'],
                'type2_count': mass_info['type2_count'],
                'type1_mass_g': mass_info['type1_mass_g'],
                'type2_mass_g': mass_info['type2_mass_g'],
                'total_mass_g': mass_info['total_mass_g'],
                'total_mass_kg': mass_info['total_mass_kg'],
                'panel_size_mm': panel_size,
                'grid_spacing_mm': round(panel_size / (self.grid_size - 1), 2),
                'density_g_per_cm3': density,
                'type1_section': f"{self.rib_sections[1][0]}x{self.rib_sections[1][1]}",
                'type2_section': f"{self.rib_sections[2][0]}x{self.rib_sections[2][1]}"
            }

            # 添加单个筋条质量（作为额外列）
            for j, rib_mass in enumerate(mass_info['rib_masses']):
                data_row[f'rib_{j:02d}_mass_g'] = rib_mass

            mass_data.append(data_row)

            if (i + 1) % 20 == 0:
                print(f"  Processed {i + 1}/{len(self.designs)} designs")

        self.mass_data = mass_data
        df = pd.DataFrame(mass_data)

        # 打印统计信息
        print(f"\nMass Statistics:")
        print(f"  Min mass: {df['total_mass_g'].min():.3f} g ({df.loc[df['total_mass_g'].idxmin(), 'design_id']})")
        print(f"  Max mass: {df['total_mass_g'].max():.3f} g ({df.loc[df['total_mass_g'].idxmax(), 'design_id']})")
        print(f"  Mean mass: {df['total_mass_g'].mean():.3f} g")
        print(f"  Std mass: {df['total_mass_g'].std():.3f} g")

        return df

    def save_mass_csv(self, output_path, panel_size, density):
        """保存质量数据到CSV文件（只保留design_id和total_mass_g）

        Args:
            output_path: 输出文件路径
            panel_size: 面板尺寸(mm)
            density: 材料密度(g/cm³)

        Returns:
            str: 保存的文件路径
        """
        df = self.generate_mass_data(panel_size, density)

        # 只保留design_id和total_mass_g两列
        df_simple = df[['design_id', 'total_mass_g']].copy()

        # 可以重命名列名使其更清晰
        df_simple = df_simple.rename(columns={
            'design_id': 'design_id',
            'total_mass_g': 'mass_g'
        })

        # 保存到CSV
        df_simple.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"\n✓ Mass data saved to: {output_path}")
        print(f"  Columns: design_id, mass_g")
        print(f"  Total designs: {len(df_simple)}")

        return output_path

    def _get_rib_connections_with_types(self, design_tensor):
        """获取筋条连接关系和类型"""
        connections = []
        grid = self.grid_size

        # HORIZONTAL RIBS
        for row_idx in range(4):
            rib_exists = design_tensor[0, row_idx].sum().item() > 0
            if rib_exists:
                rib_type = 1 if design_tensor[0, row_idx, 0] == 1 else 2
                start_node = row_idx * grid + 0
                end_node = row_idx * grid + (grid - 1)
                connections.append(('H', start_node, end_node, row_idx, rib_type))

        # VERTICAL RIBS
        for col_idx in range(4):
            rib_exists = design_tensor[1, col_idx].sum().item() > 0
            if rib_exists:
                rib_type = 1 if design_tensor[1, col_idx, 0] == 1 else 2
                start_node = 0 * grid + col_idx
                end_node = (grid - 1) * grid + col_idx
                connections.append(('V', start_node, end_node, col_idx, rib_type))

        # DIAGONAL A RIBS
        diagA_map = {
            0: [(0, 0, 4, 4)],
            1: [(0, 1, 3, 4), (3, 0, 4, 1)],
            2: [(0, 2, 2, 4), (2, 0, 4, 2)],
            3: [(0, 3, 1, 4), (1, 0, 4, 3)],
        }

        for pos_idx in range(4):
            rib_exists = design_tensor[2, pos_idx].sum().item() > 0
            if rib_exists:
                rib_type = 1 if design_tensor[2, pos_idx, 0] == 1 else 2
                for start_r, start_c, end_r, end_c in diagA_map[pos_idx]:
                    start_node = start_r * grid + start_c
                    end_node = end_r * grid + end_c
                    connections.append(('DA', start_node, end_node, pos_idx, rib_type))

        # DIAGONAL B RIBS
        diagB_map = {
            0: [(0, 4, 4, 0)],
            1: [(0, 3, 3, 0), (3, 4, 4, 3)],
            2: [(0, 2, 2, 0), (2, 4, 4, 2)],
            3: [(0, 1, 1, 0), (1, 4, 4, 1)],
        }

        for pos_idx in range(4):
            rib_exists = design_tensor[3, pos_idx].sum().item() > 0
            if rib_exists:
                rib_type = 1 if design_tensor[3, pos_idx, 0] == 1 else 2
                for start_r, start_c, end_r, end_c in diagB_map[pos_idx]:
                    start_node = start_r * grid + start_c
                    end_node = end_r * grid + end_c
                    connections.append(('DB', start_node, end_node, pos_idx, rib_type))

        return connections

    def design_to_graph(self, design_tensor, design_id=0, design_name=""):
        """将设计转换为GNN图格式"""
        # 节点特征
        node_features = []
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                norm_x = c / (self.grid_size - 1)
                norm_y = r / (self.grid_size - 1)
                is_boundary = 1.0 if (r == 0 or r == self.grid_size - 1 or
                                      c == 0 or c == self.grid_size - 1) else 0.0
                node_features.append([norm_x, norm_y, is_boundary])

        x = torch.tensor(node_features, dtype=torch.float32)

        # 边数据
        connections = self._get_rib_connections_with_types(design_tensor)

        edge_index_list = []
        edge_attr_list = []

        for rib_dir, src, dst, pos_idx, rib_type_num in connections:
            edge_index_list.append([src, dst])

            # 边属性：[is_H, is_V, is_DA, is_DB, length, pos_idx, rib_type]
            attr = [0.0, 0.0, 0.0, 0.0, 1.0, float(pos_idx), float(rib_type_num)]

            # 获取起点和终点的坐标
            start_x, start_y = node_features[src][0], node_features[src][1]
            end_x, end_y = node_features[dst][0], node_features[dst][1]

            if rib_dir == 'H':
                attr[0] = 1.0  # is_H
                attr[4] = abs(end_x - start_x)  # 水平长度
            elif rib_dir == 'V':
                attr[1] = 1.0  # is_V
                attr[4] = abs(end_y - start_y)  # 垂直长度
            elif rib_dir == 'DA':
                attr[2] = 1.0  # is_DA
                # 对角线长度 = sqrt((end_x - start_x)^2 + (end_y - start_y)^2)
                attr[4] = np.sqrt((end_x - start_x) ** 2 + (end_y - start_y) ** 2)
            elif rib_dir == 'DB':
                attr[3] = 1.0  # is_DB
                # 对角线长度 = sqrt((end_x - start_x)^2 + (end_y - start_y)^2)
                attr[4] = np.sqrt((end_x - start_x) ** 2 + (end_y - start_y) ** 2)

            edge_attr_list.append(attr)

        # 转换为张量
        if edge_index_list:
            edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr_list, dtype=torch.float32)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 7), dtype=torch.float32)

        # 统计各类型筋条数量
        type_counts = {1: 0, 2: 0}
        for _, _, _, _, rib_type_num in connections:
            type_counts[rib_type_num] += 1

        return {
            'x': x,
            'edge_index': edge_index,
            'edge_attr': edge_attr,
            'design_vector': design_tensor.flatten(),
            'design_id': design_id,
            'design_name': design_name,
            'num_nodes': self.num_nodes,
            'num_edges': len(connections),
            'type_counts': type_counts,
            'y': torch.tensor([0.0])
        }

    def visualize_design(self, design_tensor, design_name, panel_size=1000, save_path=None, show_plot=False):
        """可视化设计"""
        # 节点坐标
        node_positions = []
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                x = c * panel_size / (self.grid_size - 1)
                y = r * panel_size / (self.grid_size - 1)
                node_positions.append((x, y))

        # 设置图形
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.set_aspect('equal')

        # 背景和范围
        ax.set_facecolor('#F8F9FA')
        margin = panel_size * 0.05
        ax.set_xlim(-margin, panel_size + margin)
        ax.set_ylim(-margin, panel_size + margin)
        ax.invert_yaxis()

        # 绘制方形边界
        square = Rectangle((0, 0), panel_size, panel_size,
                           linewidth=2, edgecolor='#6C757D', facecolor='none', alpha=0.5)
        ax.add_patch(square)

        # 获取连接
        connections = self._get_rib_connections_with_types(design_tensor)

        # 线宽
        line_width = panel_size * 0.015

        # 绘制所有筋条
        for rib_dir, src, dst, pos_idx, rib_type in connections:
            src_x, src_y = node_positions[src]
            dst_x, dst_y = node_positions[dst]
            color = self.rib_types[rib_type]["color"]

            ax.plot([src_x, dst_x], [src_y, dst_y],
                    color=color, linewidth=line_width,
                    solid_capstyle='round', alpha=0.8)

        # 绘制节点
        node_radius = panel_size * 0.012
        for i, (x, y) in enumerate(node_positions):
            r, c = divmod(i, self.grid_size)
            is_boundary = (r == 0 or r == self.grid_size - 1 or
                           c == 0 or c == self.grid_size - 1)
            node_color = '#2C3E50' if is_boundary else '#6C757D'

            ax.add_patch(plt.Circle((x, y), node_radius,
                                    color=node_color, zorder=10))

            # 节点编号
            ax.text(x, y, str(i), ha='center', va='center',
                    fontsize=8, color='white', weight='bold')

        ax.axis('off')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()

        if show_plot:
            plt.show()

        return fig, node_positions

    def _design_to_abaqus_json(self, design_tensor, design_id, design_name, panel_size=110.0):
        """转换为ABAQUS JSON格式"""
        connections = self._get_rib_connections_with_types(design_tensor)
        grid = self.grid_size

        # 节点实际坐标
        node_coords_actual = []
        for r in range(grid):
            for c in range(grid):
                x = (c / (grid - 1) - 0.5) * panel_size
                y = (r / (grid - 1) - 0.5) * panel_size
                z = 0.0
                node_coords_actual.append([float(x), float(y), float(z)])

        # ABAQUS数据
        abaqus_data = {
            'design_id': design_id,
            'design_name': design_name,
            'abaqus_model_name': f'Panel_{design_id:04d}',
            'panel_size_mm': panel_size,
            'grid_size': grid,
            'num_nodes': len(node_coords_actual),
            'num_edges': len(connections),
            'node_coordinates': node_coords_actual,
            'rib_definitions': [],
            'rib_connections': [],
            'rib_summary': {
                'total_ribs': len(connections),
                'type_1_count': 0,
                'type_2_count': 0
            }
        }

        for i, (rib_dir, src, dst, pos_idx, rib_type) in enumerate(connections):
            length = self._calculate_rib_length(rib_dir, src, dst, panel_size)

            rib_info = {
                'rib_id': i,
                'rib_direction': rib_dir,
                'start_node': int(src),
                'end_node': int(dst),
                'position_index': int(pos_idx),
                'rib_type': int(rib_type),
                'length_mm': float(length)
            }
            abaqus_data['rib_definitions'].append(rib_info)
            abaqus_data['rib_connections'].append([int(src), int(dst)])

            if rib_type == 1:
                abaqus_data['rib_summary']['type_1_count'] += 1
            else:
                abaqus_data['rib_summary']['type_2_count'] += 1

        abaqus_data['metadata'] = {
            'note': 'Generated for ABAQUS automation with 2 rib types.',
            'rib_types': {
                1: 'Type 1 (e.g., Material A)',
                2: 'Type 2 (e.g., Material B)'
            },
            'rib_sections': {
                1: f"{self.rib_sections[1][0]}x{self.rib_sections[1][1]} mm",
                2: f"{self.rib_sections[2][0]}x{self.rib_sections[2][1]} mm"
            },
            'periodic_boundary': True,
            'node_layout': 'boundary_grid',
            'corresponding_gnn_file': f'graph_{design_id:04d}.pt'
        }

        return abaqus_data

    def _calculate_rib_length(self, rib_dir, src, dst, panel_size):
        """计算筋条长度"""
        grid = self.grid_size

        src_row = src // grid
        src_col = src % grid
        dst_row = dst // grid
        dst_col = dst % grid

        x_spacing = panel_size / (grid - 1)
        y_spacing = panel_size / (grid - 1)

        if rib_dir in ['H', 'V']:
            dx = abs(dst_col - src_col) * x_spacing
            dy = abs(dst_row - src_row) * y_spacing
            return float(dx + dy)
        else:
            dx = abs(dst_col - src_col) * x_spacing
            dy = abs(dst_row - src_row) * y_spacing
            return float(np.sqrt(dx ** 2 + dy ** 2))

    def generate_all(self, output_dir, panel_size=1000, abaqus_panel_size=110.0,
                     mass_panel_size=100.0, density=7.8):
        """生成所有输出

        Args:
            output_dir: 输出目录
            panel_size: 可视化面板大小（像素）
            abaqus_panel_size: ABAQUS模型中的实际面板尺寸(mm)
            mass_panel_size: 质量计算用的面板尺寸(mm)
            density: 材料密度(g/cm³)
        """
        base = Path(output_dir)
        base.mkdir(parents=True, exist_ok=True)

        # 生成可视化
        vis_dir = base / 'visualizations'
        vis_dir.mkdir(parents=True, exist_ok=True)
        print("\nGenerating design visualizations...")

        for i, (name, design) in enumerate(self.designs):
            save_path = vis_dir / f"design_{i:03d}_{name}.png"
            self.visualize_design(design, name, panel_size=panel_size, save_path=save_path)

            if i == 0:
                # 保存第一个设计的详细信息
                connections = self._get_rib_connections_with_types(design)
                conn_file = vis_dir / f"connections_example.txt"
                with open(conn_file, 'w') as f:
                    f.write(f"Design: {name}\n")
                    f.write(f"Total ribs: {len(connections)}\n")
                    f.write(f"Type 1: {sum(1 for c in connections if c[4] == 1)}\n")
                    f.write(f"Type 2: {sum(1 for c in connections if c[4] == 2)}\n\n")
                    for conn in connections:
                        rib_dir, src, dst, pos_idx, rib_type = conn
                        f.write(f"{rib_dir}: Node {src} -> Node {dst} (type={rib_type})\n")

            if (i + 1) % 20 == 0:
                print(f"  Generated {i + 1}/{len(self.designs)} visualizations")

        # 生成GNN数据集和ABAQUS JSON
        data_dir = base / 'gnn_dataset'
        data_dir.mkdir(parents=True, exist_ok=True)

        abaqus_json_dir = data_dir / 'abaqus_json'
        abaqus_json_dir.mkdir(parents=True, exist_ok=True)

        print("\nGenerating GNN dataset and ABAQUS JSON files...")
        all_graphs = []

        for i, (name, design) in enumerate(self.designs):
            # GNN图数据
            graph = self.design_to_graph(design, i, name)
            gnn_file = data_dir / f"graph_{i:04d}.pt"
            torch.save(graph, gnn_file)
            all_graphs.append(graph)

            # ABAQUS JSON数据
            abaqus_data = self._design_to_abaqus_json(design, i, name, panel_size=abaqus_panel_size)
            json_file = abaqus_json_dir / f"graph_{i:04d}.json"
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(abaqus_data, f, indent=2, ensure_ascii=False)

            if (i + 1) % 20 == 0:
                print(f"  Processed {i + 1}/{len(self.designs)} designs")

        # 保存完整数据集
        torch.save({
            'graphs': all_graphs,
            'designs': [(n, d.numpy()) for n, d in self.designs],
            'grid_size': self.grid_size,
            'design_dims': self.design_dims,
            'rib_types': {1: 'Type1', 2: 'Type2'},
            'rib_sections': self.rib_sections,
            'node_layout': 'boundary_grid'
        }, data_dir / "complete_dataset.pt")

        # 创建索引
        self._create_abaqus_index(abaqus_json_dir)

        # 生成质量数据CSV
        csv_path = base / f"mass_data_{len(self.designs)}designs.csv"
        self.save_mass_csv(csv_path, mass_panel_size, density)

        print(f"\n{'=' * 60}")
        print("✓ Generation Complete!")
        print(f"{'=' * 60}")
        print(f"Output directory: {base.absolute()}")
        print(f"Visualizations: {vis_dir}/")
        print(f"GNN Dataset: {data_dir}/")
        print(f"ABAQUS JSON: {abaqus_json_dir}/")
        print(f"Mass CSV: {csv_path}")

        return vis_dir, data_dir, abaqus_json_dir, csv_path

    def _create_abaqus_index(self, json_dir):
        """创建索引文件"""
        index_data = []
        for json_file in sorted(json_dir.glob('graph_*.json')):
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                index_data.append({
                    'file': json_file.name,
                    'design_id': data['design_id'],
                    'design_name': data['design_name'],
                    'rib_summary': data['rib_summary'],
                    'num_edges': data['num_edges'],
                    'num_nodes': data['num_nodes']
                })

        index_file = json_dir / '_index.json'
        with open(index_file, 'w', encoding='utf-8') as f:
            json.dump(index_data, f, indent=2, ensure_ascii=False)
        print(f"  Created index file: {index_file}")


def main():
    """主函数 - 所有配置变量都集中在这里"""

    # ==================== 配置参数 ====================

    # 1. 输出配置
    OUTPUT_DIR = './new_20000'  # 输出目录

    # 2. 数据集配置
    NUM_DESIGNS = 20000  # 生成的设计数量
    MIN_RIBS = 4  # 最小筋条数量
    MAX_RIBS = 8  # 最大筋条数量
    RANDOM_SEED = 21  # 随机种子（保证可重复性）

    # 3. 可视化配置
    VIS_PANEL_SIZE = 1000  # 可视化面板大小（像素）
    SHOW_TEST_PLOT = True  # 是否显示测试图

    # 4. ABAQUS配置
    ABAQUS_PANEL_SIZE = 110.0  # ABAQUS模型中的实际面板尺寸(mm)

    # 5. 质量计算配置
    MASS_PANEL_SIZE = 110.0  # 质量计算用的面板尺寸(mm)
    MATERIAL_DENSITY = 7.8  # 材料密度(g/cm³)

    # 6. 筋条截面尺寸配置 (宽度, 高度) 单位：mm
    RIB_SECTIONS = {
        1: (2, 3),  # Type1: 2mm x 9mm
        2: (2, 9)  # Type2: 2mm x 3mm
    }

    # 7. 测试设计配置
    TEST_DESIGN = {
        'H': [(1, 1)],  # (位置, 类型) - 水平方向，位置1，类型1
        'V': [(2, 2)],  # 垂直方向，位置2，类型2
        'DA': [(0, 1)],  # 对角线A，位置0，类型1
        'DB': [(1, 2)]  # 对角线B，位置1，类型2
    }

    # ==================== 运行程序 ====================

    print("=" * 60)
    print("STIFFENED PANEL GENERATOR - 2 RIB TYPES")
    print("=" * 60)
    print("\nCurrent Configuration:")
    print(f"  Output directory: {OUTPUT_DIR}")
    print(f"  Number of designs: {NUM_DESIGNS}")
    print(f"  Rib count range: {MIN_RIBS}-{MAX_RIBS}")
    print(f"  Random seed: {RANDOM_SEED}")
    print(f"\nRib Sections:")
    print(f"  Type 1: {RIB_SECTIONS[1][0]}mm x {RIB_SECTIONS[1][1]}mm")
    print(f"  Type 2: {RIB_SECTIONS[2][0]}mm x {RIB_SECTIONS[2][1]}mm")
    print(f"  Density: {MATERIAL_DENSITY} g/cm³")
    print("=" * 60)

    # 创建生成器（传入筋条截面尺寸）
    generator = StiffenedPanelGenerator(rib_sections=RIB_SECTIONS)

    # 测试一个特定设计
    print("\n" + "=" * 60)
    print("Testing with a specific design...")
    print("=" * 60)

    test_design = torch.zeros(4, 4, 2)
    for dir_name, specs in TEST_DESIGN.items():
        for pos, rib_type in specs:
            if dir_name == 'H':
                test_design[0, pos, rib_type - 1] = 1
            elif dir_name == 'V':
                test_design[1, pos, rib_type - 1] = 1
            elif dir_name == 'DA':
                test_design[2, pos, rib_type - 1] = 1
            elif dir_name == 'DB':
                test_design[3, pos, rib_type - 1] = 1

    # 计算测试设计的质量
    test_mass = generator.calculate_panel_mass(test_design, MASS_PANEL_SIZE, MATERIAL_DENSITY)
    print(f"\nTest Design Mass:")
    print(f"  Total mass: {test_mass['total_mass_g']:.3f} g ({test_mass['total_mass_kg']:.6f} kg)")
    print(f"  Type 1 mass: {test_mass['type1_mass_g']:.3f} g ({test_mass['type1_count']} ribs)")
    print(f"  Type 2 mass: {test_mass['type2_mass_g']:.3f} g ({test_mass['type2_count']} ribs)")

    # 打印详细筋条信息
    print(f"\nRib Details:")
    for i, rib in enumerate(test_mass['rib_details']):
        print(f"  Rib {i}: {rib['direction']} pos={rib['position']}, type={rib['type']}, "
              f"length={rib['length_mm']:.2f}mm, mass={rib['mass_g']:.3f}g")

    generator.visualize_design(test_design, "Test Design",
                               show_plot=SHOW_TEST_PLOT)

    # 生成所有设计
    generator.generate_designs(
        num_designs=NUM_DESIGNS,
        min_ribs=MIN_RIBS,
        max_ribs=MAX_RIBS,
        random_seed=RANDOM_SEED
    )

    # 生成所有输出文件（包括质量CSV）
    vis_dir, data_dir, abaqus_dir, csv_path = generator.generate_all(
        output_dir=OUTPUT_DIR,
        panel_size=VIS_PANEL_SIZE,
        abaqus_panel_size=ABAQUS_PANEL_SIZE,
        mass_panel_size=MASS_PANEL_SIZE,
        density=MATERIAL_DENSITY
    )

    # 输出总结
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print('=' * 60)
    print("1. 两种筋条类型:")
    print("   Type 1: 红色 (#FF6B6B)")
    print("   Type 2: 青色 (#4ECDC4)")

    print("\n2. 筋条截面尺寸:")
    print(f"   Type 1: {RIB_SECTIONS[1][0]}mm x {RIB_SECTIONS[1][1]}mm")
    print(f"   Type 2: {RIB_SECTIONS[2][0]}mm x {RIB_SECTIONS[2][1]}mm")
    print(f"   材料密度: {MATERIAL_DENSITY} g/cm³")

    print("\n3. 设计张量维度: 4×4×2")
    print("   - 第一维: 方向 (H, V, DA, DB)")
    print("   - 第二维: 位置 (0-3)")
    print("   - 第三维: 类型 [type1, type2] 的one-hot编码")

    print("\n4. 边属性:")
    print("   [is_H, is_V, is_DA, is_DB, length, pos_idx, rib_type]")

    print(f"\n5. 质量数据已保存到: {csv_path}")
    print(f"   包含每个设计的详细质量信息")

    print(f"\n6. 输出文件保存在: {Path(OUTPUT_DIR).absolute()}")


if __name__ == "__main__":
    main()