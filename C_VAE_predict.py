import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
import json
import pandas as pd
from datetime import datetime
from typing import Tuple, List, Dict, Optional, Any
import time
import os
from matplotlib.ticker import ScalarFormatter


# ============================================================================
# 1. 基于论文的C-VAE模型（与训练时保持一致）
# ============================================================================

class PaperBasedCVAE(nn.Module):
    """基于论文的C-VAE模型架构"""

    def __init__(self,
                 design_dim: Tuple[int, int, int] = (4, 4, 2),
                 condition_dim: int = 1,
                 latent_dim: int = 16,
                 e_feature_dim: int = 8,
                 hidden_dim: int = 256):
        super().__init__()

        self.design_dim = design_dim
        self.total_elements = design_dim[0] * design_dim[1] * design_dim[2]
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.e_feature_dim = e_feature_dim

        # E值特征编码器
        self.e_encoder = nn.Sequential(
            nn.Linear(condition_dim, e_feature_dim * 2),
            nn.ReLU(),
            nn.Linear(e_feature_dim * 2, e_feature_dim)
        )

        # 编码器
        encoder_input_dim = self.total_elements + e_feature_dim
        self.encoder_fc = nn.Sequential(
            nn.Linear(encoder_input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
        )

        self.fc_mean = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)

        # 解码器
        decoder_input_dim = latent_dim + e_feature_dim
        self.decoder_fc = nn.Sequential(
            nn.Linear(decoder_input_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim * 2, self.total_elements),
        )

    def encode_e_value(self, condition: torch.Tensor) -> torch.Tensor:
        """编码E值到特征空间"""
        e_features = self.e_encoder(condition)
        return e_features

    def encode(self, design: torch.Tensor, condition: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        design_flat = design.view(design.size(0), -1)
        e_features = self.encode_e_value(condition)
        x_cond = torch.cat([design_flat, e_features], dim=1)
        h = self.encoder_fc(x_cond)
        mean = self.fc_mean(h)
        logvar = self.fc_logvar(h)
        return mean, logvar, e_features

    def reparameterize(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def decode(self, z: torch.Tensor, e_features: torch.Tensor) -> torch.Tensor:
        z_cond = torch.cat([z, e_features], dim=1)
        design_flat = self.decoder_fc(z_cond)
        design = design_flat.view(-1, *self.design_dim)
        return design

    def forward(self, design: torch.Tensor, condition: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, logvar, e_features = self.encode(design, condition)
        z = self.reparameterize(mean, logvar)
        design_recon = self.decode(z, e_features)
        return design_recon, mean, logvar

    def generate(self, condition: torch.Tensor, num_samples: int = 1,
                 temperature: float = 0.8) -> torch.Tensor:
        """生成设计"""
        if condition.shape[0] == 1 and num_samples > 1:
            condition = condition.repeat(num_samples, 1)

        e_features = self.encode_e_value(condition)
        z = torch.randn(num_samples, self.latent_dim).to(condition.device)

        with torch.no_grad():
            generated_logits = self.decode(z, e_features)

        if temperature != 1.0:
            generated_logits = generated_logits / temperature

        return generated_logits


# ============================================================================
# 2. GNN模型加载器（用于性能预测）
# ============================================================================

class GNNModelLoader:
    """加载GNN模型用于性能预测"""

    def __init__(self, gnn_model_path: str, device: str = None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.device = torch.device(device)

        print(f"📥 加载GNN模型: {gnn_model_path}")

        try:
            # 加载训练好的GNN模型
            checkpoint = torch.load(gnn_model_path, map_location=self.device)
            config = checkpoint['config']

            # 动态导入GNN模型
            try:
                from GNN import MultiRibMPNN
            except ImportError:
                print("⚠️ 无法导入GNN模块，创建替代的简单模型")

                # 创建简单的替代模型
                class SimpleGNN(nn.Module):
                    def __init__(self, node_dim, edge_dim, hidden_dim, num_layers, output_dim):
                        super().__init__()
                        self.fc = nn.Sequential(
                            nn.Linear(node_dim * 25 + edge_dim * 50, hidden_dim),
                            nn.ReLU(),
                            nn.Linear(hidden_dim, output_dim)
                        )

                    def forward(self, data):
                        return self.fc(torch.randn(1, 128))

                MultiRibMPNN = SimpleGNN

            self.gnn_model = MultiRibMPNN(
                node_dim=config['model']['node_dim'],
                edge_dim=config['model']['edge_dim'],
                hidden_dim=config['model']['hidden_dim'],
                num_layers=config['model']['num_layers'],
                dropout=0.0,
                output_dim=config['model']['output_dim']
            ).to(self.device)

            self.gnn_model.load_state_dict(checkpoint['model_state_dict'])
            self.gnn_model.eval()

            # 标签统计
            self.label_mean = checkpoint['label_mean']
            self.label_std = checkpoint['label_std']

            print(f"✅ GNN模型加载完成")
            print(f"  标签统计: 均值={self.label_mean:.0f}, 标准差={self.label_std:.0f}")

        except Exception as e:
            print(f"⚠️ 警告: 加载GNN模型失败: {str(e)}")
            raise e

    def evaluate_designs(self, designs: np.ndarray, panel_generator) -> np.ndarray:
        """评估设计性能"""
        performances = []

        for design in designs:
            # 转换为图数据
            graph_data = panel_generator.design_to_graph(
                torch.tensor(design, dtype=torch.float32)
            )

            # 处理graph_data
            if isinstance(graph_data, dict):
                from torch_geometric.data import Data
                x = torch.tensor(graph_data['x'], dtype=torch.float32)
                edge_index = torch.tensor(graph_data['edge_index'], dtype=torch.long)
                edge_attr = torch.tensor(graph_data['edge_attr'], dtype=torch.float32)
                graph_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

            graph_data = graph_data.to(self.device)
            graph_data.batch = torch.zeros(graph_data.num_nodes, dtype=torch.long, device=self.device)

            # GNN预测
            with torch.no_grad():
                pred_normalized = self.gnn_model(graph_data).item()
                pred_original = pred_normalized * self.label_std + self.label_mean

            performances.append(pred_original)

        return np.array(performances).reshape(-1, 1)


# ============================================================================
# 3. StiffenedPanelGenerator（用于质量计算和设计转换）
# ============================================================================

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
                1: {"name": "Type2", "color": "#4ECDC4"},  # 青色
                2: {"name": "Type1", "color": "#FF6B6B"}  # 红色
            }
        else:
            self.rib_types = rib_types

        # 筋条截面尺寸 (宽度, 高度) mm
        if rib_sections is None:
            self.rib_sections = {
                1: (2, 3),  # Type1: 2mm x 3mm
                2: (2, 9)  # Type2: 2mm x 9mm
            }
        else:
            self.rib_sections = rib_sections

        # 设计维度: 4方向 × 4位置 × 2种类型
        self.design_dims = (4, 4, 2)

        # 预计算筋条长度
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

        # 水平筋条长度
        for row_idx in range(4):
            self.rib_lengths['H'][row_idx] = 4.0

        # 垂直筋条长度
        for col_idx in range(4):
            self.rib_lengths['V'][col_idx] = 4.0

        # 对角线A筋条长度
        self.rib_lengths['DA'][0] = 4 * np.sqrt(2)
        self.rib_lengths['DA'][1] = [3 * np.sqrt(2), 1 * np.sqrt(2)]
        self.rib_lengths['DA'][2] = [2 * np.sqrt(2), 2 * np.sqrt(2)]
        self.rib_lengths['DA'][3] = [1 * np.sqrt(2), 3 * np.sqrt(2)]

        # 对角线B筋条长度
        self.rib_lengths['DB'][0] = 4 * np.sqrt(2)
        self.rib_lengths['DB'][1] = [3 * np.sqrt(2), 1 * np.sqrt(2)]
        self.rib_lengths['DB'][2] = [2 * np.sqrt(2), 2 * np.sqrt(2)]
        self.rib_lengths['DB'][3] = [1 * np.sqrt(2), 3 * np.sqrt(2)]

    def calculate_rib_mass_from_design(self, design_tensor, panel_size, density):
        """根据设计矩阵计算所有筋条的质量

        Args:
            design_tensor: 设计张量 [4, 4, 2]
            panel_size: 面板实际尺寸(mm)
            density: 材料密度(g/cm³)

        Returns:
            dict: 包含所有筋条的质量信息
        """
        scale = panel_size / (self.grid_size - 1)

        total_mass = 0
        rib_details = []
        type_masses = {1: 0, 2: 0}
        type_counts = {1: 0, 2: 0}

        dir_names = ['H', 'V', 'DA', 'DB']

        for dir_idx in range(4):
            dir_name = dir_names[dir_idx]
            for pos_idx in range(4):
                if design_tensor[dir_idx, pos_idx].sum().item() > 0:
                    if design_tensor[dir_idx, pos_idx, 0] == 1:
                        rib_type = 1
                    else:
                        rib_type = 2

                    if dir_name in ['H', 'V']:
                        length_norm = self.rib_lengths[dir_name][pos_idx]
                        length_actual = length_norm * scale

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

                    else:
                        lengths_norm = self.rib_lengths[dir_name][pos_idx]
                        if isinstance(lengths_norm, list):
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
        node_features = []
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                norm_x = c / (self.grid_size - 1)
                norm_y = r / (self.grid_size - 1)
                is_boundary = 1.0 if (r == 0 or r == self.grid_size - 1 or
                                      c == 0 or c == self.grid_size - 1) else 0.0
                node_features.append([norm_x, norm_y, is_boundary])

        x = torch.tensor(node_features, dtype=torch.float32)

        connections = self._get_rib_connections_with_types(design_tensor)

        edge_index_list = []
        edge_attr_list = []

        for rib_dir, src, dst, pos_idx, rib_type_num in connections:
            edge_index_list.append([src, dst])

            attr = [0.0, 0.0, 0.0, 0.0, 1.0, float(pos_idx), float(rib_type_num)]

            start_x, start_y = node_features[src][0], node_features[src][1]
            end_x, end_y = node_features[dst][0], node_features[dst][1]

            if rib_dir == 'H':
                attr[0] = 1.0
                attr[4] = abs(end_x - start_x)
            elif rib_dir == 'V':
                attr[1] = 1.0
                attr[4] = abs(end_y - start_y)
            elif rib_dir == 'DA':
                attr[2] = 1.0
                attr[4] = np.sqrt((end_x - start_x) ** 2 + (end_y - start_y) ** 2)
            elif rib_dir == 'DB':
                attr[3] = 1.0
                attr[4] = np.sqrt((end_x - start_x) ** 2 + (end_y - start_y) ** 2)

            edge_attr_list.append(attr)

        if edge_index_list:
            edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr_list, dtype=torch.float32)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 7), dtype=torch.float32)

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


# ============================================================================
# 4. C-VAE设计生成器（用于加载模型和生成设计）
# ============================================================================

class CVAEDesignGenerator:
    """C-VAE设计生成器"""

    def __init__(self, model_path: str, device: str = None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.device = torch.device(device)
        print(f"🚀 使用设备: {self.device}")

        # 加载模型
        print(f"📥 加载C-VAE模型: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)

        self.config = checkpoint['config']
        self.dataset_info = checkpoint.get('dataset_info', {})
        self.train_stats = checkpoint['train_dataset_stats']

        # 初始化模型
        model_config = self.config['model']
        self.model = PaperBasedCVAE(
            design_dim=model_config['design_dim'],
            condition_dim=model_config['condition_dim'],
            latent_dim=model_config.get('latent_dim', 16),
            e_feature_dim=model_config.get('e_feature_dim', 8),
            hidden_dim=model_config['hidden_dim']
        ).to(self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"✅ C-VAE模型加载完成")
        print(f"  标签均值: {self.train_stats['label_mean']:.0f}")
        print(f"  标签标准差: {self.train_stats['label_std']:.0f}")

    def generate_designs(self, target_performance: float, num_samples: int,
                         temperature: float = 0.6) -> np.ndarray:
        """为目标性能生成设计

        Args:
            target_performance: 目标性能值
            num_samples: 生成的样本数量
            temperature: 温度参数

        Returns:
            np.ndarray: 生成的设计数组 [num_samples, 4, 4, 2]
        """
        # 归一化条件
        target_norm = (target_performance - self.train_stats['label_mean']) / self.train_stats['label_std']
        condition = torch.tensor([[target_norm]], dtype=torch.float32).to(self.device)

        with torch.no_grad():
            generated_logits = self.model.generate(condition, num_samples=num_samples, temperature=temperature)
            generated_probs = torch.sigmoid(generated_logits)
            generated_designs = (generated_probs > 0.5).float()

        return generated_designs.cpu().numpy()


# ============================================================================
# 5. 帕累托前沿分析类（修改后的绘图函数）
# ============================================================================

class ParetoAnalyzer:
    """帕累托前沿分析器"""

    def __init__(self):
        self.pareto_front = None
        self.pareto_indices = None

    def find_pareto_front(self, performances: np.ndarray, masses: np.ndarray,
                          minimize_performance: bool = False,
                          minimize_mass: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """寻找帕累托前沿

        Args:
            performances: 性能数组 (越高越好，除非minimize_performance=True)
            masses: 质量数组 (越低越好)
            minimize_performance: 是否最小化性能
            minimize_mass: 是否最小化质量

        Returns:
            pareto_indices: 帕累托前沿点的索引
            pareto_points: 帕累托前沿点 [性能, 质量]
        """
        n = len(performances)
        is_pareto = np.ones(n, dtype=bool)

        for i in range(n):
            if not is_pareto[i]:
                continue

            for j in range(n):
                if i == j or not is_pareto[j]:
                    continue

                # 检查j是否支配i
                if minimize_performance and minimize_mass:
                    # 两者都最小化
                    if (performances[j] <= performances[i] and masses[j] <= masses[i]) and \
                            (performances[j] < performances[i] or masses[j] < masses[i]):
                        is_pareto[i] = False
                        break
                elif not minimize_performance and minimize_mass:
                    # 性能最大化，质量最小化
                    if (performances[j] >= performances[i] and masses[j] <= masses[i]) and \
                            (performances[j] > performances[i] or masses[j] < masses[i]):
                        is_pareto[i] = False
                        break

        pareto_indices = np.where(is_pareto)[0]
        # 按性能排序
        sort_idx = np.argsort(performances[pareto_indices])
        pareto_indices = pareto_indices[sort_idx]
        pareto_points = np.column_stack([performances[pareto_indices], masses[pareto_indices]])

        self.pareto_indices = pareto_indices
        self.pareto_front = pareto_points

        return pareto_indices, pareto_points

    def plot_pareto_front(self, performances: np.ndarray, masses: np.ndarray,
                          pareto_indices: np.ndarray, target_performance: float,
                          save_path: Optional[Path] = None):
        """绘制帕累托前沿图（横轴：质量，纵轴：性能）"""
        plt.figure(figsize=(6, 6))
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 15  # 设置全局字体为15号

        # 获取当前坐标轴
        ax = plt.gca()

        # 所有有效设计（横轴：质量，纵轴：性能）- 加深灰色散点
        plt.scatter(masses, performances, c='#666666', alpha=0.8,  # 加深颜色，提高不透明度
                    label='Valid Designs', s=35)

        # 帕累托前沿（横轴：质量，纵轴：性能）
        plt.scatter(masses[pareto_indices], performances[pareto_indices],
                    c='red', s=100, label='Pareto Front', edgecolors='black', linewidth=1.5, zorder=5)

        # 连接帕累托前沿点（按质量排序）
        pareto_sorted = pareto_indices[np.argsort(masses[pareto_indices])]
        plt.plot(masses[pareto_sorted], performances[pareto_sorted],
                 'r--', linewidth=2, alpha=0.7, zorder=4)

        # 标记目标性能（水平线）
        plt.axhline(y=target_performance, color='blue', linestyle='--',
                    alpha=0.6, linewidth=1.5, label=f'Target: {target_performance:.0f}')

        # 设置坐标轴标签（字体15号）
        plt.xlabel('Mass (g)', fontsize=15)
        plt.ylabel('Critical Buckling Load (N)', fontsize=15)
        plt.title(f'Pareto Front Analysis (Target: {target_performance:.0f})',
                  fontsize=16, fontweight='bold')

        # 设置图例（字体12号，稍小）
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)

        # 设置纵坐标为科学计数法
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-3, 3))  # 当数值小于10^-3或大于10^3时使用科学计数法
        ax.yaxis.set_major_formatter(formatter)

        # 设置科学计数法的字体大小
        ax.yaxis.get_offset_text().set_fontsize(15)

        # 设置刻度标签字体大小
        ax.tick_params(axis='both', labelsize=15)

        # 设置横坐标刻度标签字体
        for label in ax.get_xticklabels():
            label.set_fontsize(15)
        for label in ax.get_yticklabels():
            label.set_fontsize(15)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ Pareto图已保存: {save_path}")

        plt.show()

    def select_best_designs(self, performances: np.ndarray, masses: np.ndarray,
                            pareto_indices: np.ndarray, target_performance: float,
                            num_to_select: int = 5) -> List[Dict]:
        """从帕累托前沿中选择最佳设计

        Args:
            performances: 所有设计的性能
            masses: 所有设计的质量
            pareto_indices: 帕累托前沿索引
            target_performance: 目标性能
            num_to_select: 选择的数量

        Returns:
            List[Dict]: 选中的设计信息
        """
        pareto_performances = performances[pareto_indices]
        pareto_masses = masses[pareto_indices]

        # 计算每个帕累托点与目标的距离
        performance_dists = np.abs(pareto_performances - target_performance)

        # 考虑性能和质量的综合得分（标准化后）
        perf_norm = (pareto_performances - pareto_performances.min()) / \
                    (pareto_performances.max() - pareto_performances.min() + 1e-8)
        mass_norm = (pareto_masses - pareto_masses.min()) / \
                    (pareto_masses.max() - pareto_masses.min() + 1e-8)

        # 综合得分（性能越高越好，质量越低越好）
        composite_score = perf_norm - mass_norm

        # 选择综合得分最高的几个点
        best_indices_in_pareto = np.argsort(-composite_score)[:num_to_select]

        selected_designs = []
        for idx_in_pareto in best_indices_in_pareto:
            original_idx = pareto_indices[idx_in_pareto]
            selected_designs.append({
                'design_index': original_idx,
                'performance': float(performances[original_idx]),
                'mass_g': float(masses[original_idx]),
                'distance_to_target': float(np.abs(performances[original_idx] - target_performance)),
                'performance_error': float(
                    np.abs(performances[original_idx] - target_performance) / target_performance * 100)
            })

        return selected_designs


# ============================================================================
# 6. 主程序：生成、筛选、帕累托分析
# ============================================================================

def main():
    """主程序：生成2000个设计，筛选误差<2%，进行帕累托分析"""
    print("=" * 70)
    print("🔬 C-VAE加筋板设计系统 - 高通量生成 + 帕累托分析")
    print("=" * 70)

    # ==================== 配置参数 ====================

    # 1. 文件路径配置
    CVAE_MODEL_PATH = r"F:\wz_work\programs\2026_03\paper_example\GNN_stiff_2type\C-VAE\simulation_cvae_training_improved\cvae_model_best.pt"
    GNN_MODEL_PATH = r"F:\wz_work\programs\2026_03\paper_example\GNN_stiff_2type\6000\outputs\best_model.pt"

    # 2. 输出目录
    OUTPUT_DIR = r"F:\wz_work\programs\2026_03\paper_example\GNN_stiff_2type\C-VAE\pareto_analysis"
    OUTPUT_DIR = Path(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 3. 目标性能列表
    TARGET_PERFORMANCES = [  50000]

    # 4. 生成配置
    NUM_SAMPLES_PER_TARGET = 2000  # 每个目标生成2000个样本
    ERROR_THRESHOLD = 0.02  # 2%误差阈值
    TEMPERATURE = 0.6  # 生成温度

    # 5. 质量计算配置
    MASS_PANEL_SIZE = 110.0  # 面板尺寸(mm)
    MATERIAL_DENSITY = 7.8  # 材料密度(g/cm³)
    RIB_SECTIONS = {
        1: (2, 3),  # Type1: 2mm x 3mm
        2: (2, 9)  # Type2: 2mm x 9mm
    }

    # 6. 帕累托分析配置
    NUM_BEST_DESIGNS_TO_SELECT = 5  # 每个目标选择的最佳设计数量

    # ==================== 初始化 ====================

    print("\n📦 初始化组件...")

    # 加载C-VAE模型
    cvae_generator = CVAEDesignGenerator(CVAE_MODEL_PATH)

    # 加载GNN模型
    gnn_loader = GNNModelLoader(GNN_MODEL_PATH)

    # 初始化面板生成器（用于质量计算和GNN输入转换）
    panel_generator = StiffenedPanelGenerator(rib_sections=RIB_SECTIONS)

    # 初始化帕累托分析器
    pareto_analyzer = ParetoAnalyzer()

    # ==================== 为每个目标生成设计 ====================

    all_results = {}

    for target in TARGET_PERFORMANCES:
        print(f"\n{'=' * 70}")
        print(f"🎯 处理目标性能: {target:.0f}")
        print(f"{'=' * 70}")

        # 创建目标输出目录
        target_dir = OUTPUT_DIR / f"target_{target:.0f}"
        target_dir.mkdir(parents=True, exist_ok=True)

        # Step 1: C-VAE生成2000个设计
        print(f"\n📊 步骤1: C-VAE生成 {NUM_SAMPLES_PER_TARGET} 个设计...")
        start_time = time.time()

        designs = cvae_generator.generate_designs(
            target_performance=target,
            num_samples=NUM_SAMPLES_PER_TARGET,
            temperature=TEMPERATURE
        )

        print(f"  ✓ 生成完成，耗时: {time.time() - start_time:.2f}秒")
        print(f"  设计形状: {designs.shape}")

        # Step 2: GNN评估性能
        print(f"\n📈 步骤2: GNN评估设计性能...")
        start_time = time.time()

        performances = gnn_loader.evaluate_designs(designs, panel_generator)

        print(f"  ✓ 评估完成，耗时: {time.time() - start_time:.2f}秒")
        print(f"  性能范围: [{performances.min():.0f}, {performances.max():.0f}]")

        # Step 3: 计算误差并筛选有效设计（误差<2%）
        print(f"\n🔍 步骤3: 筛选误差<{ERROR_THRESHOLD * 100:.0f}%的有效设计...")

        errors = (performances - target) / target

        # 筛选条件：0 < 误差 < 2%（即性能高于目标，但不超过目标值的2%）
        valid_mask = (errors.flatten() > 0) & (errors.flatten() < ERROR_THRESHOLD)
        valid_indices = np.where(valid_mask)[0]

        valid_designs = designs[valid_indices]
        valid_performances = performances[valid_indices].flatten()
        valid_errors = errors[valid_indices].flatten()

        print(f"  总候选设计: {NUM_SAMPLES_PER_TARGET}")
        print(f"  有效设计数: {len(valid_designs)}")
        print(f"  有效比例: {len(valid_designs) / NUM_SAMPLES_PER_TARGET * 100:.2f}%")

        if len(valid_designs) == 0:
            print(f"  ⚠️ 警告: 目标 {target:.0f} 没有有效设计，跳过")
            all_results[target] = {'num_valid': 0}
            continue

        # Step 4: 计算每个有效设计的质量
        print(f"\n⚖️ 步骤4: 计算有效设计的质量...")
        start_time = time.time()

        masses = []
        mass_details = []

        for i, design in enumerate(valid_designs):
            mass_info = panel_generator.calculate_rib_mass_from_design(
                design, MASS_PANEL_SIZE, MATERIAL_DENSITY
            )
            masses.append(mass_info['total_mass_g'])
            mass_details.append(mass_info)

            if (i + 1) % 100 == 0:
                print(f"  已计算 {i + 1}/{len(valid_designs)} 个设计")

        masses = np.array(masses)

        print(f"  ✓ 质量计算完成，耗时: {time.time() - start_time:.2f}秒")
        print(f"  质量范围: [{masses.min():.3f}, {masses.max():.3f}] g")

        # 保存有效设计的数据
        valid_data = {
            'designs': valid_designs,
            'performances': valid_performances.tolist(),
            'masses': masses.tolist(),
            'errors': valid_errors.tolist(),
            'mass_details': mass_details
        }

        np.save(target_dir / 'valid_designs.npy', valid_designs)
        with open(target_dir / 'valid_data.json', 'w', encoding='utf-8') as f:
            # 转换numpy数组为列表以便JSON序列化
            json_data = {
                'performances': valid_performances.tolist(),
                'masses': masses.tolist(),
                'errors': valid_errors.tolist(),
                'num_valid': len(valid_designs)
            }
            json.dump(json_data, f, indent=2)

        # Step 5: 帕累托前沿分析
        print(f"\n📉 步骤5: 帕累托前沿分析...")

        # 寻找帕累托前沿（性能最大化，质量最小化）
        pareto_indices, pareto_points = pareto_analyzer.find_pareto_front(
            performances=valid_performances,
            masses=masses,
            minimize_performance=False,  # 性能最大化
            minimize_mass=True  # 质量最小化
        )

        print(f"  帕累托前沿点数量: {len(pareto_indices)}")
        print(f"  前沿性能范围: [{pareto_points[:, 0].min():.0f}, {pareto_points[:, 0].max():.0f}]")
        print(f"  前沿质量范围: [{pareto_points[:, 1].min():.3f}, {pareto_points[:, 1].max():.3f}]")

        # 绘制帕累托前沿图（已修改为科学计数法、15号字体、加深灰色散点）
        pareto_plot_path = target_dir / 'pareto_front.png'
        pareto_analyzer.plot_pareto_front(
            performances=valid_performances,
            masses=masses,
            pareto_indices=pareto_indices,
            target_performance=target,
            save_path=pareto_plot_path
        )

        # Step 6: 选择最佳设计
        print(f"\n🏆 步骤6: 选择最佳设计...")

        best_designs = pareto_analyzer.select_best_designs(
            performances=valid_performances,
            masses=masses,
            pareto_indices=pareto_indices,
            target_performance=target,
            num_to_select=NUM_BEST_DESIGNS_TO_SELECT
        )

        print(f"  选择了 {len(best_designs)} 个最佳设计:")

        # 保存最佳设计的详细信息
        best_designs_info = []
        for i, design_info in enumerate(best_designs):
            design_idx = design_info['design_index']
            print(f"\n   设计 #{i + 1}:")
            print(f"     性能: {design_info['performance']:.0f}")
            print(f"     质量: {design_info['mass_g']:.3f} g")
            print(f"     误差: {design_info['performance_error']:.2f}%")

            # 获取对应的设计张量和质量详情
            design_tensor = valid_designs[design_idx]
            mass_detail = mass_details[design_idx]

            # 使用与StiffenedPanelGenerator完全相同的格式保存JSON
            design_id = f"best_{target:.0f}_{i:02d}"
            design_name = f"BestDesign_Target{target:.0f}_Rank{i + 1}"

            # 构建与StiffenedPanelGenerator._design_to_abaqus_json完全相同格式的JSON数据
            abaqus_data = {
                'design_id': design_id,
                'design_name': design_name,
                'abaqus_model_name': f'Panel_{design_id}',
                'panel_size_mm': MASS_PANEL_SIZE,
                'grid_size': panel_generator.grid_size,
                'num_nodes': panel_generator.num_nodes,
                'num_edges': mass_detail['total_ribs'],
                'node_coordinates': [],
                'rib_definitions': [],
                'rib_connections': [],
                'rib_summary': {
                    'total_ribs': mass_detail['total_ribs'],
                    'type_1_count': mass_detail['type1_count'],
                    'type_2_count': mass_detail['type2_count']
                },
                'metadata': {
                    'note': 'Generated for ABAQUS automation with 2 rib types.',
                    'rib_types': {
                        1: 'Type 1 (e.g., Material A)',
                        2: 'Type 2 (e.g., Material B)'
                    },
                    'rib_sections': {
                        1: f"{RIB_SECTIONS[1][0]}x{RIB_SECTIONS[1][1]} mm",
                        2: f"{RIB_SECTIONS[2][0]}x{RIB_SECTIONS[2][1]} mm"
                    },
                    'periodic_boundary': True,
                    'node_layout': 'boundary_grid',
                    'corresponding_gnn_file': f'graph_{design_id}.pt',
                    'target_performance': float(target),
                    'predicted_performance': float(design_info['performance']),
                    'error_percentage': float(design_info['performance_error']),
                    'mass_g': float(design_info['mass_g'])
                }
            }

            # 计算节点坐标（与StiffenedPanelGenerator一致）
            grid = panel_generator.grid_size
            panel_size_mm = MASS_PANEL_SIZE

            for r in range(grid):
                for c in range(grid):
                    # 节点坐标：将原点移到中心，范围[-panel_size/2, panel_size/2]
                    x = (c / (grid - 1) - 0.5) * panel_size_mm
                    y = (r / (grid - 1) - 0.5) * panel_size_mm
                    z = 0.0
                    abaqus_data['node_coordinates'].append([float(x), float(y), float(z)])

            # 获取筋条连接信息（使用与StiffenedPanelGenerator相同的方法）
            connections = panel_generator._get_rib_connections_with_types(design_tensor)

            for rib_idx, (rib_dir, src, dst, pos_idx, rib_type) in enumerate(connections):
                # 计算筋条长度
                src_node = src
                dst_node = dst
                src_row = src_node // grid
                src_col = src_node % grid
                dst_row = dst_node // grid
                dst_col = dst_node % grid

                x_spacing = panel_size_mm / (grid - 1)
                y_spacing = panel_size_mm / (grid - 1)

                if rib_dir in ['H', 'V']:
                    dx = abs(dst_col - src_col) * x_spacing
                    dy = abs(dst_row - src_row) * y_spacing
                    length = float(dx + dy)
                else:  # DA or DB
                    dx = abs(dst_col - src_col) * x_spacing
                    dy = abs(dst_row - src_row) * y_spacing
                    length = float(np.sqrt(dx ** 2 + dy ** 2))

                rib_info = {
                    'rib_id': rib_idx,
                    'rib_direction': rib_dir,
                    'start_node': int(src),
                    'end_node': int(dst),
                    'position_index': int(pos_idx),
                    'rib_type': int(rib_type),
                    'length_mm': length
                }
                abaqus_data['rib_definitions'].append(rib_info)
                abaqus_data['rib_connections'].append([int(src), int(dst)])

            # 保存为JSON文件（使用与StiffenedPanelGenerator相同的文件名格式）
            design_file = target_dir / f"graph_{design_id}.json"
            with open(design_file, 'w', encoding='utf-8') as f:
                json.dump(abaqus_data, f, indent=2, ensure_ascii=False)

            # 同时也保存一个包含完整设计信息的JSON文件（可选，用于详细记录）
            full_info_file = target_dir / f"best_design_{i:02d}_full_info.json"
            full_info = {
                'design_id': design_id,
                'design_name': design_name,
                'target_performance': float(target),
                'predicted_performance': float(design_info['performance']),
                'error_percentage': float(design_info['performance_error']),
                'mass_g': float(design_info['mass_g']),
                'mass_kg': float(design_info['mass_g'] / 1000),
                'rib_sections': RIB_SECTIONS,
                'panel_size_mm': MASS_PANEL_SIZE,
                'density_g_per_cm3': MATERIAL_DENSITY,
                'design_tensor': design_tensor.tolist(),
                'mass_details': mass_detail,
                'rib_summary': {
                    'total_ribs': mass_detail['total_ribs'],
                    'type1_count': mass_detail['type1_count'],
                    'type2_count': mass_detail['type2_count'],
                    'type1_mass_g': mass_detail['type1_mass_g'],
                    'type2_mass_g': mass_detail['type2_mass_g']
                },
                'abaqus_json_file': str(design_file.name)
            }

            with open(full_info_file, 'w', encoding='utf-8') as f:
                json.dump(full_info, f, indent=2, ensure_ascii=False)

            best_designs_info.append({
                'rank': i,
                'file': str(design_file),
                'full_info_file': str(full_info_file),
                'performance': design_info['performance'],
                'mass_g': design_info['mass_g'],
                'error_percentage': design_info['performance_error']
            })

        # 保存目标摘要
        target_summary = {
            'target_performance': float(target),
            'total_samples': NUM_SAMPLES_PER_TARGET,
            'num_valid': len(valid_designs),
            'valid_ratio': len(valid_designs) / NUM_SAMPLES_PER_TARGET,
            'performance_stats': {
                'min': float(valid_performances.min()),
                'max': float(valid_performances.max()),
                'mean': float(valid_performances.mean()),
                'std': float(valid_performances.std())
            },
            'mass_stats': {
                'min': float(masses.min()),
                'max': float(masses.max()),
                'mean': float(masses.mean()),
                'std': float(masses.std())
            },
            'pareto_analysis': {
                'num_pareto_points': len(pareto_indices),
                'pareto_performance_range': [float(pareto_points[:, 0].min()), float(pareto_points[:, 0].max())],
                'pareto_mass_range': [float(pareto_points[:, 1].min()), float(pareto_points[:, 1].max())]
            },
            'best_designs': best_designs_info
        }

        with open(target_dir / 'summary.json', 'w', encoding='utf-8') as f:
            json.dump(target_summary, f, indent=2)

        # 创建ABAQUS JSON文件的索引（与StiffenedPanelGenerator一致）
        abaqus_json_files = list(target_dir.glob('graph_*.json'))
        if abaqus_json_files:
            index_data = []
            for json_file in sorted(abaqus_json_files):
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

            index_file = target_dir / '_index.json'
            with open(index_file, 'w', encoding='utf-8') as f:
                json.dump(index_data, f, indent=2, ensure_ascii=False)
            print(f"  创建索引文件: {index_file}")

        all_results[target] = {
            'num_valid': len(valid_designs),
            'num_pareto': len(pareto_indices),
            'best_performance': float(valid_performances[pareto_indices[0]]) if len(pareto_indices) > 0 else None,
            'best_mass': float(masses[pareto_indices[0]]) if len(pareto_indices) > 0 else None
        }

    # ==================== 生成总体报告 ====================

    print(f"\n{'=' * 70}")
    print("📋 生成总体报告")
    print(f"{'=' * 70}")

    overall_report = {
        'generation_time': time.strftime("%Y-%m-%d %H:%M:%S"),
        'configuration': {
            'num_samples_per_target': NUM_SAMPLES_PER_TARGET,
            'error_threshold': ERROR_THRESHOLD,
            'temperature': TEMPERATURE,
            'mass_panel_size_mm': MASS_PANEL_SIZE,
            'density_g_per_cm3': MATERIAL_DENSITY,
            'rib_sections': RIB_SECTIONS
        },
        'targets': TARGET_PERFORMANCES,
        'results': all_results
    }

    report_file = OUTPUT_DIR / 'overall_report.json'
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(overall_report, f, indent=2)

    print(f"\n✅ 分析完成！")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"总体报告: {report_file}")

    # 打印汇总表格
    print(f"\n{'=' * 80}")
    print(f"{'目标性能':<12} {'有效设计':<10} {'帕累托点':<10} {'最佳性能':<12} {'最佳质量(g)':<12}")
    print(f"{'=' * 80}")

    for target in TARGET_PERFORMANCES:
        result = all_results[target]
        if result['num_valid'] > 0:
            print(f"{target:<12.0f} {result['num_valid']:<10} {result['num_pareto']:<10} "
                  f"{result['best_performance']:<12.0f} {result['best_mass']:<12.3f}")
        else:
            print(f"{target:<12.0f} {'0':<10} {'0':<10} {'N/A':<12} {'N/A':<12}")

    print(f"{'=' * 80}")

    return all_results


if __name__ == "__main__":
    results = main()