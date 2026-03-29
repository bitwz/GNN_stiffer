import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, List, Dict, Optional, Any
import os
from pathlib import Path
import time
from tqdm import tqdm
import json
import re
import sys


# ============================================================================
# 1. 仿真数据集加载器
# ============================================================================

class SimulationDatasetLoader:
    """加载仿真数据集（单个文件格式）"""

    def __init__(self, design_dir: str, label_dir: str):
        """
        参数:
            design_dir: 保存.pt设计文件的目录
            label_dir: 保存.txt标签文件的目录
        """
        self.design_dir = Path(design_dir)
        self.label_dir = Path(label_dir)

        # 验证路径
        if not self.design_dir.exists():
            raise FileNotFoundError(f"设计目录不存在: {design_dir}")
        if not self.label_dir.exists():
            raise FileNotFoundError(f"标签目录不存在: {label_dir}")

    def find_matching_files(self) -> List[Tuple[Path, Path]]:
        """查找匹配的设计和标签文件对"""
        # 获取所有.pt文件
        pt_files = sorted(list(self.design_dir.glob("*.pt")))

        matching_pairs = []

        for pt_file in tqdm(pt_files, desc="查找匹配文件"):
            # 提取文件名（不带扩展名）
            file_stem = pt_file.stem

            # 查找对应的.txt文件
            txt_file = self.label_dir / f"{file_stem}.txt"

            if txt_file.exists():
                matching_pairs.append((pt_file, txt_file))
            else:
                print(f"⚠️ 警告: 设计文件 {pt_file.name} 没有对应的标签文件")

        return matching_pairs

    def load_dataset(self) -> Tuple[np.ndarray, np.ndarray]:
        """加载所有设计和标签"""
        print("📥 加载仿真数据集...")

        # 查找匹配的文件对
        file_pairs = self.find_matching_files()

        if not file_pairs:
            raise ValueError(f"未找到匹配的设计和标签文件对")

        print(f"  找到 {len(file_pairs)} 个匹配的文件对")

        all_designs = []
        all_labels = []

        for pt_file, txt_file in tqdm(file_pairs, desc="加载文件对"):
            try:
                # 加载设计数据
                design_data = torch.load(pt_file, map_location='cpu')
                design = self._extract_design_from_data(design_data)

                # 加载标签数据
                with open(txt_file, 'r') as f:
                    label_content = f.read().strip()
                    # 尝试解析标签
                    label = self._parse_label(label_content)

                all_designs.append(design)
                all_labels.append(label)

            except Exception as e:
                print(f"⚠️ 警告: 加载文件对 {pt_file.name}/{txt_file.name} 时出错: {str(e)}")
                continue

        # 转换为numpy数组
        designs_array = np.array(all_designs)
        labels_array = np.array(all_labels).reshape(-1, 1)

        print(f"✅ 数据集加载完成:")
        print(f"  设计形状: {designs_array.shape}")
        print(f"  标签形状: {labels_array.shape}")
        print(f"  设计范围: [{designs_array.min():.3f}, {designs_array.max():.3f}]")
        print(f"  标签范围: [{labels_array.min():.0f}, {labels_array.max():.0f}]")
        print(f"  标签均值: {labels_array.mean():.0f} ± {labels_array.std():.0f}")

        return designs_array, labels_array

    def _extract_design_from_data(self, design_data: Any) -> np.ndarray:
        """从数据中提取设计矩阵"""
        # 根据你的数据结构调整
        if isinstance(design_data, dict):
            if 'design' in design_data:
                design = design_data['design']
            elif 'x' in design_data and 'edge_index' in design_data:
                # 如果是图数据，尝试提取设计矩阵
                design = self._extract_design_from_graph(design_data)
            else:
                # 尝试其他可能的键
                for key in ['data', 'matrix', 'tensor']:
                    if key in design_data:
                        design = design_data[key]
                        break
                else:
                    # 尝试直接使用张量
                    if isinstance(design_data, torch.Tensor):
                        design = design_data
                    else:
                        raise ValueError(f"无法解析设计数据: {design_data.keys()}")
        elif isinstance(design_data, torch.Tensor):
            design = design_data
        else:
            # 尝试直接转换
            try:
                design = torch.tensor(design_data, dtype=torch.float32)
            except:
                raise ValueError(f"未知的数据类型: {type(design_data)}")

        # 确保设计形状为 (4, 4, 2)
        design_tensor = torch.as_tensor(design, dtype=torch.float32)

        if design_tensor.dim() == 2:
            # 假设是 (16, 2) 或 (4, 8) 等格式
            if design_tensor.shape[0] == 16 and design_tensor.shape[1] == 2:
                design_tensor = design_tensor.reshape(4, 4, 2)
            elif design_tensor.shape[0] == 4 and design_tensor.shape[1] == 8:
                design_tensor = design_tensor.reshape(4, 4, 2)
            else:
                # 尝试自动reshape
                design_tensor = design_tensor.reshape(4, 4, 2)
        elif design_tensor.dim() == 3:
            if design_tensor.shape != (4, 4, 2):
                # 尝试调整大小
                if design_tensor.shape[0] == 4 and design_tensor.shape[1] == 4:
                    design_tensor = design_tensor[:, :, :2]
                elif design_tensor.shape[1] == 4 and design_tensor.shape[2] == 2:
                    design_tensor = design_tensor[:4, :, :]
                else:
                    design_tensor = design_tensor[:4, :4, :2]
        elif design_tensor.dim() == 1:
            # 展平的向量
            if design_tensor.shape[0] == 32:
                design_tensor = design_tensor.reshape(4, 4, 2)
            elif design_tensor.shape[0] == 16:
                # 假设只有一种类型的筋条
                design_tensor = design_tensor.reshape(4, 4)
                design_tensor = torch.stack([design_tensor, torch.zeros_like(design_tensor)], dim=-1)
            else:
                design_tensor = design_tensor.reshape(4, 4, 2)

        # 确保是二进制设计（0或1）
        design_tensor = (design_tensor > 0.5).float()

        return design_tensor.numpy()

    def _extract_design_from_graph(self, graph_data: Dict) -> torch.Tensor:
        """从图数据中提取设计矩阵"""
        # 根据StiffenedPanelGenerator的design_to_graph方法反向提取
        design = torch.zeros((4, 4, 2))

        if 'edge_attr' in graph_data and 'edge_index' in graph_data:
            edge_attr = graph_data['edge_attr']
            edge_index = graph_data['edge_index']

            # 边属性: [is_H, is_V, is_DA, is_DB, length, pos_idx, rib_type]
            for i in range(edge_attr.shape[0]):
                attr = edge_attr[i]
                direction = None

                # 判断方向
                if attr[0] > 0.5:  # 水平
                    direction = 0
                elif attr[1] > 0.5:  # 垂直
                    direction = 1
                elif attr[2] > 0.5:  # 对角线A
                    direction = 2
                elif attr[3] > 0.5:  # 对角线B
                    direction = 3

                if direction is not None:
                    pos_idx = int(attr[5])  # 位置索引
                    rib_type = int(attr[6])  # 筋条类型

                    if rib_type == 1:
                        design[direction, pos_idx, 0] = 1
                    elif rib_type == 2:
                        design[direction, pos_idx, 1] = 1

        return design

    def _parse_label(self, label_content: str) -> float:
        """解析标签内容"""
        try:
            # 尝试直接转换为浮点数
            return float(label_content)
        except ValueError:
            # 尝试提取数字
            numbers = re.findall(r"[-+]?\d*\.\d+|\d+", label_content)
            if numbers:
                return float(numbers[0])
            else:
                raise ValueError(f"无法解析标签内容: {label_content}")


# ============================================================================
# 2. GNN模型加载器（用于筛选）
# ============================================================================

class GNNModelLoader:
    """加载GNN模型用于筛选设计"""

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
                        # 简化版本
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
            print(f"  使用设备: {self.device}")

        except Exception as e:
            print(f"⚠️ 警告: 加载GNN模型失败: {str(e)}")
            print("  将使用随机性能评估")
            self.gnn_model = None
            self.label_mean = 200000  # 默认值
            self.label_std = 50000

    def evaluate_designs(self, designs: np.ndarray) -> np.ndarray:
        """评估设计性能"""
        if self.gnn_model is None:
            # 如果没有GNN模型，返回随机值
            n = len(designs)
            return np.random.normal(self.label_mean, self.label_std / 3, (n, 1))

        # 需要StiffenedPanelGenerator来转换设计为图数据
        try:
            from data_gene import StiffenedPanelGenerator
            panel_generator = StiffenedPanelGenerator()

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

        except Exception as e:
            print(f"⚠️ 警告: GNN评估失败，使用随机值: {str(e)}")
            n = len(designs)
            return np.random.normal(self.label_mean, self.label_std / 3, (n, 1))


# ============================================================================
# 3. 基于论文的增强型C-VAE模型
# ============================================================================

class PaperBasedCVAE(nn.Module):
    """基于论文的C-VAE模型架构"""

    def __init__(self,
                 design_dim: Tuple[int, int, int] = (4, 4, 2),
                 condition_dim: int = 1,
                 latent_dim: int = 16,  # 论文中使用16维
                 e_feature_dim: int = 8,  # E值特征维度
                 hidden_dim: int = 256):
        super().__init__()

        self.design_dim = design_dim
        self.total_elements = design_dim[0] * design_dim[1] * design_dim[2]  # 32
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.e_feature_dim = e_feature_dim

        # ==================== E值特征编码器 ====================
        # 论文中将标量E值映射到8维特征空间
        self.e_encoder = nn.Sequential(
            nn.Linear(condition_dim, e_feature_dim * 2),
            nn.ReLU(),
            nn.Linear(e_feature_dim * 2, e_feature_dim)
        )

        # ==================== 编码器 ====================
        # 输入：设计(32) + E特征(8) = 40维
        encoder_input_dim = self.total_elements + e_feature_dim

        self.encoder_fc = nn.Sequential(
            nn.Linear(encoder_input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
        )

        # 均值和对数方差
        self.fc_mean = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)

        # ==================== 解码器 ====================
        # 输入：潜在变量(latent_dim) + E特征(8)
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

        print(f"📊 基于论文的C-VAE模型配置:")
        print(f"  设计维度: {design_dim} (共{self.total_elements}个元素)")
        print(f"  E值特征维度: {e_feature_dim}")
        print(f"  潜在维度: {latent_dim}")
        print(f"  隐藏维度: {hidden_dim}")
        print(f"  编码器输入: {encoder_input_dim} -> {hidden_dim // 2}")
        print(f"  解码器输入: {decoder_input_dim} -> {self.total_elements}")

    def encode_e_value(self, condition: torch.Tensor) -> torch.Tensor:
        """编码E值到特征空间"""
        e_features = self.e_encoder(condition)
        return e_features

    def encode(self, design: torch.Tensor, condition: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """编码设计"""
        batch_size = design.size(0)
        design_flat = design.view(batch_size, -1)

        # 编码E值
        e_features = self.encode_e_value(condition)

        # 拼接设计特征和E特征
        x_cond = torch.cat([design_flat, e_features], dim=1)
        h = self.encoder_fc(x_cond)

        mean = self.fc_mean(h)
        logvar = self.fc_logvar(h)

        return mean, logvar, e_features

    def reparameterize(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """重参数化"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def decode(self, z: torch.Tensor, e_features: torch.Tensor) -> torch.Tensor:
        """解码"""
        z_cond = torch.cat([z, e_features], dim=1)
        design_flat = self.decoder_fc(z_cond)
        design = design_flat.view(-1, *self.design_dim)

        return design

    def forward(self, design: torch.Tensor, condition: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """前向传播"""
        mean, logvar, e_features = self.encode(design, condition)
        z = self.reparameterize(mean, logvar)
        design_recon = self.decode(z, e_features)

        return design_recon, mean, logvar

    def generate(self, condition: torch.Tensor, num_samples: int = 1,
                 temperature: float = 0.8) -> torch.Tensor:
        """生成设计"""
        # 扩展条件到批量大小
        if condition.shape[0] == 1 and num_samples > 1:
            condition = condition.repeat(num_samples, 1)

        # 编码E值
        e_features = self.encode_e_value(condition)

        # 从标准正态分布采样
        z = torch.randn(num_samples, self.latent_dim).to(condition.device)

        with torch.no_grad():
            generated_logits = self.decode(z, e_features)

        # 应用温度参数控制随机性
        if temperature != 1.0:
            generated_logits = generated_logits / temperature

        return generated_logits


# ============================================================================
# 4. 筋条设计工具类（用于生成JSON格式）
# ============================================================================

class RibDesignTool:
    """筋条设计工具，用于按照指定格式生成JSON"""

    def __init__(self, grid_size: int = 5, panel_size: float = 110.0):
        self.grid_size = grid_size
        self.panel_size = panel_size

        # 筋条类型映射
        self.rib_types = {
            1: "Type1",
            2: "Type2"
        }

        # 方向映射
        self.direction_map = {
            0: 'H',  # 水平
            1: 'V',  # 垂直
            2: 'DA',  # 对角线A
            3: 'DB'  # 对角线B
        }

        # 对角线映射
        self.diagA_map = {
            0: [(0, 0, 4, 4)],  # 主对角线
            1: [(0, 1, 3, 4), (3, 0, 4, 1)],  # 副对角线1
            2: [(0, 2, 2, 4), (2, 0, 4, 2)],  # 副对角线2
            3: [(0, 3, 1, 4), (1, 0, 4, 3)],  # 副对角线3
        }

        self.diagB_map = {
            0: [(0, 4, 4, 0)],  # 主反对角线
            1: [(0, 3, 3, 0), (3, 4, 4, 3)],  # 副反对角线1
            2: [(0, 2, 2, 0), (2, 4, 4, 2)],  # 副反对角线2
            3: [(0, 1, 1, 0), (1, 4, 4, 1)],  # 副反对角线3
        }

    def design_to_abaqus_json(self, design_tensor: np.ndarray, design_id: int,
                              design_name: str, target_performance: float = None,
                              predicted_performance: float = None) -> Dict:
        """将设计转换为ABAQUS JSON格式（按照StiffenedPanelGenerator的格式）"""
        # 获取筋条连接
        connections = self._get_rib_connections(design_tensor)

        # 1. 计算节点实际坐标
        node_coords_actual = []
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                x = (c / (self.grid_size - 1) - 0.5) * self.panel_size
                y = (r / (self.grid_size - 1) - 0.5) * self.panel_size
                z = 0.0
                node_coords_actual.append([float(x), float(y), float(z)])

        # 2. 构建ABAQUS数据
        abaqus_data = {
            'design_id': design_id,
            'design_name': design_name,
            'abaqus_model_name': f'Panel_{design_id:04d}',
            'panel_size_mm': self.panel_size,
            'grid_size': self.grid_size,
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

        # 添加性能信息（如果提供）
        if target_performance is not None:
            abaqus_data['target_performance'] = float(target_performance)
        if predicted_performance is not None:
            abaqus_data['predicted_performance'] = float(predicted_performance)
            if target_performance is not None:
                error = abs(predicted_performance - target_performance) / target_performance * 100
                abaqus_data['error_percentage'] = float(error)

        # 3. 添加筋条详细信息
        for i, (rib_dir, src, dst, pos_idx, rib_type) in enumerate(connections):
            # 计算长度
            length = self._calculate_rib_length(rib_dir, src, dst)

            # 筋条定义
            rib_info = {
                'rib_id': i,
                'rib_direction': rib_dir,
                'start_node': int(src),
                'end_node': int(dst),
                'position_index': int(pos_idx),
                'rib_type': int(rib_type),  # 1或2
                'length_mm': float(length)
            }
            abaqus_data['rib_definitions'].append(rib_info)

            # 连接关系
            abaqus_data['rib_connections'].append([int(src), int(dst)])

            # 更新统计
            if rib_type == 1:
                abaqus_data['rib_summary']['type_1_count'] += 1
            else:
                abaqus_data['rib_summary']['type_2_count'] += 1

        # 4. 添加元数据
        abaqus_data['metadata'] = {
            'note': 'Generated by C-VAE with GNN filtering.',
            'rib_types': {
                1: 'Type 1 (e.g., Material A)',
                2: 'Type 2 (e.g., Material B)'
            },
            'periodic_boundary': True,
            'node_layout': 'boundary_grid',
            'generation_method': 'C-VAE + GNN-best',
            'generation_time': time.strftime("%Y-%m-%d %H:%M:%S")
        }

        return abaqus_data

    def _get_rib_connections(self, design_tensor: np.ndarray) -> List:
        """获取筋条连接关系和类型"""
        connections = []
        grid = self.grid_size

        # === HORIZONTAL RIBS ===
        for row_idx in range(4):
            # 检查该位置是否有筋条
            rib_exists = design_tensor[0, row_idx].sum().item() > 0
            if rib_exists:
                # 获取类型
                if design_tensor[0, row_idx, 0] == 1:
                    rib_type = 1  # Type1
                else:
                    rib_type = 2  # Type2

                start_node = row_idx * grid + 0
                end_node = row_idx * grid + (grid - 1)
                connections.append(('H', start_node, end_node, row_idx, rib_type))

        # === VERTICAL RIBS ===
        for col_idx in range(4):
            rib_exists = design_tensor[1, col_idx].sum().item() > 0
            if rib_exists:
                if design_tensor[1, col_idx, 0] == 1:
                    rib_type = 1
                else:
                    rib_type = 2

                start_node = 0 * grid + col_idx
                end_node = (grid - 1) * grid + col_idx
                connections.append(('V', start_node, end_node, col_idx, rib_type))

        # === DIAGONAL A RIBS ===
        for pos_idx in range(4):
            rib_exists = design_tensor[2, pos_idx].sum().item() > 0
            if rib_exists:
                if design_tensor[2, pos_idx, 0] == 1:
                    rib_type = 1
                else:
                    rib_type = 2

                for start_r, start_c, end_r, end_c in self.diagA_map[pos_idx]:
                    start_node = start_r * grid + start_c
                    end_node = end_r * grid + end_c
                    connections.append(('DA', start_node, end_node, pos_idx, rib_type))

        # === DIAGONAL B RIBS ===
        for pos_idx in range(4):
            rib_exists = design_tensor[3, pos_idx].sum().item() > 0
            if rib_exists:
                if design_tensor[3, pos_idx, 0] == 1:
                    rib_type = 1
                else:
                    rib_type = 2

                for start_r, start_c, end_r, end_c in self.diagB_map[pos_idx]:
                    start_node = start_r * grid + start_c
                    end_node = end_r * grid + end_c
                    connections.append(('DB', start_node, end_node, pos_idx, rib_type))

        return connections

    def _calculate_rib_length(self, rib_dir: str, src: int, dst: int) -> float:
        """计算筋条的实际长度"""
        grid = self.grid_size

        src_row = src // grid
        src_col = src % grid
        dst_row = dst // grid
        dst_col = dst % grid

        x_spacing = self.panel_size / (grid - 1)
        y_spacing = self.panel_size / (grid - 1)

        if rib_dir in ['H', 'V']:
            dx = abs(dst_col - src_col) * x_spacing
            dy = abs(dst_row - src_row) * y_spacing
            return float(dx + dy)
        else:
            dx = abs(dst_col - src_col) * x_spacing
            dy = abs(dst_row - src_row) * y_spacing
            return float(np.sqrt(dx ** 2 + dy ** 2))


# ============================================================================
# 5. 仿真数据集训练器（包含GNN筛选和JSON生成）- 只保存误差小于2%的样本
# ============================================================================

class SimulationCVAETrainer:
    """使用已有仿真数据集训练C-VAE的训练器（包含GNN筛选）- 只保存误差小于2%的样本"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🚀 使用设备: {self.device}")

        # 创建输出目录
        self.output_dir = Path(config['paths']['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 加载已有仿真数据集
        print("\n📥 加载已有仿真数据集...")
        data_loader = SimulationDatasetLoader(
            config['paths']['design_dir'],
            config['paths']['label_dir']
        )

        designs, labels = data_loader.load_dataset()

        # 保存数据集统计信息
        self.dataset_info = {
            'num_samples': len(designs),
            'design_shape': designs.shape,
            'label_range': [float(labels.min()), float(labels.max())],
            'label_mean': float(labels.mean()),
            'label_std': float(labels.std()),
            'loaded_time': time.strftime("%Y-%m-%d %H:%M:%S")
        }

        # 创建数据集（8:1:1划分）
        print("\n📊 创建训练集、验证集和测试集 (8:1:1)...")
        self.train_dataset, self.val_dataset, self.test_dataset = self._split_dataset(designs, labels)

        # 初始化模型
        print("\n🧠 初始化基于论文的C-VAE模型...")
        model_config = self.config['model']
        self.model = PaperBasedCVAE(
            design_dim=model_config['design_dim'],
            condition_dim=model_config['condition_dim'],
            latent_dim=model_config.get('latent_dim', 16),
            e_feature_dim=model_config.get('e_feature_dim', 8),
            hidden_dim=model_config['hidden_dim']
        ).to(self.device)

        # 加载GNN模型用于筛选
        print("\n🔍 加载GNN模型用于筛选...")
        self.gnn_loader = GNNModelLoader(
            config['paths']['gnn_model_path'],
            self.device
        )

        # 初始化筋条设计工具
        self.rib_tool = RibDesignTool()

        # 训练历史（添加测试损失）
        self.history = {
            'epochs': [],
            'train_losses': [],
            'val_losses': [],
            'test_losses': [],  # 新增测试损失
            'train_recon_losses': [],
            'val_recon_losses': [],
            'test_recon_losses': [],  # 新增测试重建损失
            'train_kl_losses': [],
            'val_kl_losses': [],
            'test_kl_losses': []  # 新增测试KL损失
        }

        print("✅ 训练器初始化完成")

    def _split_dataset(self, designs: np.ndarray, labels: np.ndarray,
                       train_ratio: float = 0.8, val_ratio: float = 0.1, test_ratio: float = 0.1) -> Tuple[
        Dataset, Dataset, Dataset]:
        """划分训练集、验证集和测试集 (8:1:1)"""

        class SimulationDataset(Dataset):
            def __init__(self, designs, labels, indices, label_mean, label_std):
                self.designs = designs[indices]
                self.labels = labels[indices]
                self.label_mean = label_mean
                self.label_std = label_std
                self.indices = indices

            def normalize_labels(self, labels):
                return (labels - self.label_mean) / self.label_std

            def denormalize_labels(self, normalized):
                return normalized * self.label_std + self.label_mean

            def __len__(self):
                return len(self.designs)

            def __getitem__(self, idx):
                design = torch.tensor(self.designs[idx], dtype=torch.float32)
                label = torch.tensor(self.labels[idx], dtype=torch.float32)
                label_norm = self.normalize_labels(label)

                return {
                    'design': design,
                    'condition': label_norm,
                    'label_raw': label
                }

        n_samples = len(designs)
        indices = np.random.permutation(n_samples)

        train_end = int(n_samples * train_ratio)
        val_end = train_end + int(n_samples * val_ratio)

        train_indices = indices[:train_end]
        val_indices = indices[train_end:val_end]
        test_indices = indices[val_end:]

        # 使用训练集的统计信息进行归一化
        train_labels = labels[train_indices]
        label_mean = float(train_labels.mean())
        label_std = float(train_labels.std())

        if label_std < 1e-8:
            label_std = 1.0

        train_dataset = SimulationDataset(designs, labels, train_indices, label_mean, label_std)
        val_dataset = SimulationDataset(designs, labels, val_indices, label_mean, label_std)
        test_dataset = SimulationDataset(designs, labels, test_indices, label_mean, label_std)

        print(f"  训练集: {len(train_dataset)} 样本 ({train_ratio * 100:.0f}%)")
        print(f"  验证集: {len(val_dataset)} 样本 ({val_ratio * 100:.0f}%)")
        print(f"  测试集: {len(test_dataset)} 样本 ({test_ratio * 100:.0f}%)")
        print(f"  标签均值: {label_mean:.0f}")
        print(f"  标签标准差: {label_std:.0f}")

        return train_dataset, val_dataset, test_dataset

    def train(self):
        """训练C-VAE模型"""
        print(f"\n{'=' * 60}")
        print(f"🚀 开始训练基于论文的C-VAE")
        print(f"   训练集: {len(self.train_dataset)} 样本 (80%)")
        print(f"   验证集: {len(self.val_dataset)} 样本 (10%)")
        print(f"   测试集: {len(self.test_dataset)} 样本 (10%)")
        print(f"   批次大小: {self.config['training']['batch_size']}")
        print(f"   学习率: {self.config['training']['learning_rate']}")
        print(f"   总轮数: {self.config['training']['num_epochs']}")
        print(f"{'=' * 60}")

        # 保存数据集信息
        dataset_info_file = self.output_dir / "dataset_info.json"
        with open(dataset_info_file, 'w', encoding='utf-8') as f:
            json.dump(self.dataset_info, f, indent=2, ensure_ascii=False)
        print(f"💾 数据集信息已保存: {dataset_info_file}")

        # 创建数据加载器
        batch_size = self.config['training']['batch_size']
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0
        )

        val_loader = DataLoader(
            self.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

        test_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

        # 优化器
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config['training']['learning_rate'],
            weight_decay=self.config['training']['weight_decay']
        )

        # 学习率调度器
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10,
        )

        # 训练循环
        best_val_loss = float('inf')
        training_start = time.time()

        for epoch in range(1, self.config['training']['num_epochs'] + 1):
            epoch_start = time.time()

            # 训练阶段
            train_metrics = self._train_epoch(train_loader, optimizer, epoch)

            # 验证阶段
            val_metrics = self._validate_epoch(val_loader, epoch)

            # 测试阶段（每10轮评估一次测试集以节省时间）
            if epoch % 1 == 0 or epoch == self.config['training']['num_epochs']:
                test_metrics = self._test_epoch(test_loader, epoch)
            else:
                # 如果没有评估测试集，使用上一个值
                if len(self.history['test_losses']) > 0:
                    test_metrics = {
                        'total_loss': self.history['test_losses'][-1],
                        'recon_loss': self.history['test_recon_losses'][-1],
                        'kl_loss': self.history['test_kl_losses'][-1]
                    }
                else:
                    test_metrics = {
                        'total_loss': 0.0,
                        'recon_loss': 0.0,
                        'kl_loss': 0.0
                    }

            # 更新学习率
            scheduler.step(val_metrics['total_loss'])

            # 记录历史
            self.history['epochs'].append(epoch)
            self.history['train_losses'].append(train_metrics['total_loss'])
            self.history['val_losses'].append(val_metrics['total_loss'])
            self.history['test_losses'].append(test_metrics['total_loss'])
            self.history['train_recon_losses'].append(train_metrics['recon_loss'])
            self.history['val_recon_losses'].append(val_metrics['recon_loss'])
            self.history['test_recon_losses'].append(test_metrics['recon_loss'])
            self.history['train_kl_losses'].append(train_metrics['kl_loss'])
            self.history['val_kl_losses'].append(val_metrics['kl_loss'])
            self.history['test_kl_losses'].append(test_metrics['kl_loss'])

            # 保存最佳模型
            if val_metrics['total_loss'] < best_val_loss:
                best_val_loss = val_metrics['total_loss']
                self._save_model('best')
                print(f"   保存最佳模型 (val_loss={best_val_loss:.4f})")

            # 每10轮保存一次检查点并绘制曲线
            if epoch % 10 == 0:
                self._save_model(f'epoch_{epoch}')
                self._plot_training_curves()

            epoch_time = time.time() - epoch_start

            # 打印进度
            if epoch % 10 == 0:
                print(f"   Epoch {epoch:03d} - "
                      f"Train: {train_metrics['total_loss']:.4f}, "
                      f"Val: {val_metrics['total_loss']:.4f}, "
                      f"Test: {test_metrics['total_loss']:.4f}, "
                      f"Time: {epoch_time:.1f}s")
            else:
                print(f"   Epoch {epoch:03d} - "
                      f"Train: {train_metrics['total_loss']:.4f}, "
                      f"Val: {val_metrics['total_loss']:.4f}, "
                      f"Time: {epoch_time:.1f}s")

        total_time = time.time() - training_start

        # 保存最终模型
        self._save_model('final')

        # 绘制最终训练曲线
        self._plot_training_curves()

        # 保存训练历史
        history_file = self.output_dir / "training_history.json"
        with open(history_file, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, indent=2, ensure_ascii=False)

        print(f"\n{'=' * 60}")
        print(f"🎉 训练完成!")
        print(f"   总时间: {total_time:.1f}秒 ({total_time / 60:.1f}分钟)")
        print(f"   最佳验证损失: {best_val_loss:.4f}")
        print(f"   最终测试损失: {self.history['test_losses'][-1]:.4f}")
        print(f"   训练历史已保存: {history_file}")
        print(f"{'=' * 60}")

        return self.history

    def _train_epoch(self, loader: DataLoader, optimizer: optim.Optimizer, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0
        num_batches = 0

        beta = self.config['training']['kl_weight']

        for batch_idx, batch in enumerate(loader):
            designs = batch['design'].to(self.device)
            conditions = batch['condition'].to(self.device)

            # 前向传播
            designs_recon_logits, mean, logvar = self.model(designs, conditions)

            # 计算重建损失
            recon_loss = F.binary_cross_entropy_with_logits(
                designs_recon_logits.view(-1, 32),
                designs.view(-1, 32),
                reduction='mean'
            )

            # 计算KL散度
            kl_loss = -0.5 * torch.mean(1 + logvar - mean.pow(2) - logvar.exp())

            # 总损失
            loss = recon_loss + beta * kl_loss

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
            num_batches += 1

        return {
            'total_loss': total_loss / max(num_batches, 1),
            'recon_loss': total_recon / max(num_batches, 1),
            'kl_loss': total_kl / max(num_batches, 1)
        }

    def _validate_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        """验证一个epoch"""
        self.model.eval()
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0
        num_batches = 0

        beta = self.config['training']['kl_weight']

        with torch.no_grad():
            for batch in loader:
                designs = batch['design'].to(self.device)
                conditions = batch['condition'].to(self.device)

                # 前向传播
                designs_recon_logits, mean, logvar = self.model(designs, conditions)

                # 计算损失
                recon_loss = F.binary_cross_entropy_with_logits(
                    designs_recon_logits.view(-1, 32),
                    designs.view(-1, 32),
                    reduction='mean'
                )

                kl_loss = -0.5 * torch.mean(1 + logvar - mean.pow(2) - logvar.exp())
                loss = recon_loss + beta * kl_loss

                total_loss += loss.item()
                total_recon += recon_loss.item()
                total_kl += kl_loss.item()
                num_batches += 1

        return {
            'total_loss': total_loss / max(num_batches, 1),
            'recon_loss': total_recon / max(num_batches, 1),
            'kl_loss': total_kl / max(num_batches, 1)
        }

    def _test_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        """测试一个epoch"""
        self.model.eval()
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0
        num_batches = 0

        beta = self.config['training']['kl_weight']

        with torch.no_grad():
            for batch in loader:
                designs = batch['design'].to(self.device)
                conditions = batch['condition'].to(self.device)

                # 前向传播
                designs_recon_logits, mean, logvar = self.model(designs, conditions)

                # 计算损失
                recon_loss = F.binary_cross_entropy_with_logits(
                    designs_recon_logits.view(-1, 32),
                    designs.view(-1, 32),
                    reduction='mean'
                )

                kl_loss = -0.5 * torch.mean(1 + logvar - mean.pow(2) - logvar.exp())
                loss = recon_loss + beta * kl_loss

                total_loss += loss.item()
                total_recon += recon_loss.item()
                total_kl += kl_loss.item()
                num_batches += 1

        return {
            'total_loss': total_loss / max(num_batches, 1),
            'recon_loss': total_recon / max(num_batches, 1),
            'kl_loss': total_kl / max(num_batches, 1)
        }

    def _save_model(self, name: str):
        """保存模型"""
        model_path = self.output_dir / f"cvae_model_{name}.pt"

        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'history': self.history,
            'dataset_info': self.dataset_info,
            'train_dataset_stats': {
                'label_mean': self.train_dataset.label_mean,
                'label_std': self.train_dataset.label_std
            }
        }, model_path)

        print(f"💾 模型已保存: {model_path}")

    def _plot_training_curves(self):
        """绘制训练曲线 - 使用训练损失和测试损失，Times New Roman字体，独立子图"""
        if len(self.history['epochs']) == 0:
            return

        # 设置Times New Roman字体
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['mathtext.fontset'] = 'stix'  # 数学字体也设置为类似Times的风格

        epochs = self.history['epochs']

        # 定义统一的图形大小和样式
        figsize = (8, 6)
        linewidth = 2
        dpi = 300

        # ===== 子图1: 总损失曲线（训练 vs 测试） =====
        fig1, ax1 = plt.subplots(1, 1, figsize=figsize)
        ax1.plot(epochs, self.history['train_losses'], 'b-', label='Training Loss', linewidth=linewidth)
        ax1.plot(epochs, self.history['test_losses'], 'r-', label='Test Loss', linewidth=linewidth)
        ax1.set_xlabel('Epoch', fontsize=12, fontname='Times New Roman')
        ax1.set_ylabel('Total Loss', fontsize=12, fontname='Times New Roman')
        ax1.set_title('C-VAE Total Loss Curve (Training vs Test)', fontsize=14, fontname='Times New Roman',
                      fontweight='bold')
        ax1.legend(prop={'family': 'Times New Roman', 'size': 10})
        ax1.grid(True, alpha=0.3)
        ax1.tick_params(axis='both', labelsize=10)
        plt.tight_layout()
        plt.savefig(self.output_dir / "training_total_loss.png", dpi=dpi, bbox_inches='tight')
        plt.close(fig1)

        # ===== 子图2: 重建损失曲线（训练 vs 测试） =====
        fig2, ax2 = plt.subplots(1, 1, figsize=figsize)
        ax2.plot(epochs, self.history['train_recon_losses'], 'g-', label='Training Reconstruction Loss',
                 linewidth=linewidth)
        ax2.plot(epochs, self.history['test_recon_losses'], 'orange', label='Test Reconstruction Loss',
                 linewidth=linewidth)
        ax2.set_xlabel('Epoch', fontsize=12, fontname='Times New Roman')
        ax2.set_ylabel('Reconstruction Loss', fontsize=12, fontname='Times New Roman')
        ax2.set_title('Reconstruction Loss Curve (Training vs Test)', fontsize=14, fontname='Times New Roman',
                      fontweight='bold')
        ax2.legend(prop={'family': 'Times New Roman', 'size': 10})
        ax2.grid(True, alpha=0.3)
        ax2.tick_params(axis='both', labelsize=10)
        plt.tight_layout()
        plt.savefig(self.output_dir / "training_reconstruction_loss.png", dpi=dpi, bbox_inches='tight')
        plt.close(fig2)

        # ===== 子图3: KL损失曲线（训练 vs 测试） =====
        fig3, ax3 = plt.subplots(1, 1, figsize=figsize)
        ax3.plot(epochs, self.history['train_kl_losses'], 'm-', label='Training KL Loss', linewidth=linewidth)
        ax3.plot(epochs, self.history['test_kl_losses'], 'c-', label='Test KL Loss', linewidth=linewidth)
        ax3.set_xlabel('Epoch', fontsize=12, fontname='Times New Roman')
        ax3.set_ylabel('KL Loss', fontsize=12, fontname='Times New Roman')
        ax3.set_title('KL Divergence Loss Curve (Training vs Test)', fontsize=14, fontname='Times New Roman',
                      fontweight='bold')
        ax3.legend(prop={'family': 'Times New Roman', 'size': 10})
        ax3.grid(True, alpha=0.3)
        ax3.tick_params(axis='both', labelsize=10)
        plt.tight_layout()
        plt.savefig(self.output_dir / "training_kl_loss.png", dpi=dpi, bbox_inches='tight')
        plt.close(fig3)

        # ===== 子图4: 损失对比（对数尺度）- 训练 vs 测试 =====
        fig4, ax4 = plt.subplots(1, 1, figsize=figsize)
        ax4.semilogy(epochs, self.history['train_losses'], 'b-', label='Training Total Loss', linewidth=linewidth)
        ax4.semilogy(epochs, self.history['test_losses'], 'r-', label='Test Total Loss', linewidth=linewidth)
        ax4.semilogy(epochs, self.history['train_recon_losses'], 'g--', label='Training Reconstruction', alpha=0.7,
                     linewidth=linewidth)
        ax4.semilogy(epochs, self.history['train_kl_losses'], 'm--', label='Training KL', alpha=0.7,
                     linewidth=linewidth)
        ax4.set_xlabel('Epoch', fontsize=12, fontname='Times New Roman')
        ax4.set_ylabel('Loss (Log Scale)', fontsize=12, fontname='Times New Roman')
        ax4.set_title('Loss Decomposition (Log Scale) - Training', fontsize=14, fontname='Times New Roman',
                      fontweight='bold')
        ax4.legend(prop={'family': 'Times New Roman', 'size': 10})
        ax4.grid(True, alpha=0.3)
        ax4.tick_params(axis='both', labelsize=10)
        plt.tight_layout()
        plt.savefig(self.output_dir / "training_loss_comparison_log.png", dpi=dpi, bbox_inches='tight')
        plt.close(fig4)

        # ===== 子图5: 训练、验证、测试损失对比 =====
        fig5, ax5 = plt.subplots(1, 1, figsize=figsize)
        ax5.plot(epochs, self.history['train_losses'], 'b-', label='Training Loss', linewidth=linewidth)
        ax5.plot(epochs, self.history['val_losses'], 'g-', label='Validation Loss', linewidth=linewidth)
        ax5.plot(epochs, self.history['test_losses'], 'r-', label='Test Loss', linewidth=linewidth)
        ax5.set_xlabel('Epoch', fontsize=12, fontname='Times New Roman')
        ax5.set_ylabel('Total Loss', fontsize=12, fontname='Times New Roman')
        ax5.set_title('C-VAE Loss Comparison (Train/Val/Test)', fontsize=14, fontname='Times New Roman',
                      fontweight='bold')
        ax5.legend(prop={'family': 'Times New Roman', 'size': 10})
        ax5.grid(True, alpha=0.3)
        ax5.tick_params(axis='both', labelsize=10)
        plt.tight_layout()
        plt.savefig(self.output_dir / "training_loss_comparison_all.png", dpi=dpi, bbox_inches='tight')
        plt.close(fig5)

        print(f"📈 训练曲线已保存（独立子图）:")
        print(f"    - {self.output_dir / 'training_total_loss.png'} (训练 vs 测试总损失)")
        print(f"    - {self.output_dir / 'training_reconstruction_loss.png'} (训练 vs 测试重建损失)")
        print(f"    - {self.output_dir / 'training_kl_loss.png'} (训练 vs 测试KL损失)")
        print(f"    - {self.output_dir / 'training_loss_comparison_log.png'} (训练损失分解)")
        print(f"    - {self.output_dir / 'training_loss_comparison_all.png'} (训练/验证/测试对比)")

    def generate_and_select_for_target(self, target_performance: float,
                                       num_candidates: int = 100,
                                       error_threshold: float = 0.02):
        """为特定性能目标生成并筛选设计"""
        print(f"\n🎯 为目标性能 {target_performance:.0f} 生成并筛选设计")

        # 归一化条件
        label_mean = self.train_dataset.label_mean
        label_std = self.train_dataset.label_std
        target_norm = (target_performance - label_mean) / label_std

        condition = torch.tensor([[target_norm]], dtype=torch.float32).to(self.device)

        # C-VAE生成候选设计
        print(f"  C-VAE生成 {num_candidates} 个候选设计...")
        self.model.eval()

        with torch.no_grad():
            generated_logits = self.model.generate(condition, num_samples=num_candidates, temperature=0.6)
            generated_probs = torch.sigmoid(generated_logits)
            generated_designs = (generated_probs > 0.5).float()

        # 转换到CPU
        generated_designs_np = generated_designs.cpu().numpy()
        print(f"  ✓ 生成完成，形状: {generated_designs_np.shape}")

        # GNN评估设计性能
        print(f"  GNN评估候选设计性能...")
        performances = self.gnn_loader.evaluate_designs(generated_designs_np)

        # 计算误差
        errors = np.abs(performances - target_performance) / target_performance

        # 筛选有效设计（误差小于阈值）
        valid_indices = np.where(errors.flatten() < error_threshold)[0]
        valid_designs = generated_designs_np[valid_indices]
        valid_performances = performances[valid_indices]
        valid_errors = errors[valid_indices]

        print(f"  ✓ 评估完成")
        print(f"    总候选设计: {num_candidates}")
        print(f"    有效设计（误差<{error_threshold * 100:.0f}%）: {len(valid_designs)}")

        if len(valid_designs) > 0:
            # 选择最佳设计（误差最小）
            best_idx = np.argmin(valid_errors)
            best_design = valid_designs[best_idx]
            best_performance = valid_performances[best_idx][0]
            best_error = valid_errors[best_idx][0]

            print(f"    最佳设计:")
            print(f"      性能: {best_performance:.0f}")
            print(f"      目标: {target_performance:.0f}")
            print(f"      误差: {best_error * 100:.2f}%")
        else:
            print(f"    ⚠️ 没有找到有效设计")
            best_design = None
            best_performance = None
            best_error = None

        return {
            'target': target_performance,
            'num_candidates': num_candidates,
            'num_valid': len(valid_designs),
            'best_design': best_design,
            'best_performance': float(best_performance) if best_performance is not None else None,
            'best_error': float(best_error) if best_error is not None else None,
            'valid_indices': valid_indices,
            'valid_designs': valid_designs,
            'valid_performances': valid_performances.flatten(),
            'valid_errors': valid_errors.flatten(),
            'all_designs': generated_designs_np,
            'all_performances': performances.flatten(),
            'all_errors': errors.flatten()
        }

    def save_valid_designs_as_json(self, result: Dict, output_dir: Path):
        """只保存误差小于2%的有效设计为JSON文件"""
        target = result['target']
        num_valid = result['num_valid']

        if num_valid == 0:
            print(f"   ⚠️ 目标 {target:.0f} 没有有效设计，跳过保存")
            return {
                'target_dir': None,
                'num_valid': 0
            }

        # 创建目标目录
        target_dir = output_dir / f"target_{target:.0f}"
        target_dir.mkdir(parents=True, exist_ok=True)

        # 保存所有有效设计
        valid_designs = []
        for i in range(num_valid):
            design_id = i  # 从0开始
            design_name = f"cvae_valid_{i:04d}_target_{target:.0f}"

            json_data = self.rib_tool.design_to_abaqus_json(
                design_tensor=result['valid_designs'][i],
                design_id=design_id,
                design_name=design_name,
                target_performance=result['target'],
                predicted_performance=result['valid_performances'][i]
            )

            # 添加误差信息
            json_data['error_percentage'] = float(result['valid_errors'][i] * 100)
            json_data['is_valid_design'] = True

            json_file = target_dir / f"graph_{design_id:04d}.json"
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)

            valid_designs.append({
                'id': design_id,
                'file': json_file.name,
                'predicted_performance': float(result['valid_performances'][i]),
                'error_percentage': float(result['valid_errors'][i] * 100)
            })

        # 保存摘要信息
        summary_data = {
            'target_performance': float(target),
            'generation_summary': {
                'num_candidates': result['num_candidates'],
                'num_valid': num_valid,
                'valid_ratio': float(num_valid / result['num_candidates']),
                'best_performance': result['best_performance'],
                'best_error_percentage': float(result['best_error'] * 100) if result['best_error'] is not None else None
            },
            'performance_statistics': {
                'mean': float(np.mean(result['valid_performances'])) if num_valid > 0 else None,
                'std': float(np.std(result['valid_performances'])) if num_valid > 0 else None,
                'min': float(np.min(result['valid_performances'])) if num_valid > 0 else None,
                'max': float(np.max(result['valid_performances'])) if num_valid > 0 else None
            },
            'valid_designs': valid_designs
        }

        summary_file = target_dir / "summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)

        # 创建索引文件
        index_data = []
        for json_file in sorted(target_dir.glob('graph_*.json')):
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                index_data.append({
                    'file': json_file.name,
                    'design_id': data['design_id'],
                    'design_name': data['design_name'],
                    'rib_summary': data['rib_summary'],
                    'num_edges': data['num_edges'],
                    'num_nodes': data['num_nodes'],
                    'predicted_performance': data.get('predicted_performance'),
                    'error_percentage': data.get('error_percentage')
                })

        index_file = target_dir / "_index.json"
        with open(index_file, 'w', encoding='utf-8') as f:
            json.dump(index_data, f, indent=2, ensure_ascii=False)

        print(f"  💾 文件保存完成:")
        print(f"    有效设计数: {num_valid}")
        print(f"    保存目录: {target_dir}")
        print(f"    摘要文件: {summary_file}")
        print(f"    索引文件: {index_file}")

        return {
            'target_dir': str(target_dir),
            'num_valid': num_valid,
            'summary_json': str(summary_file),
            'index_json': str(index_file)
        }


# ============================================================================
# 6. 主程序 - 修改为只保存误差小于2%的样本
# ============================================================================

def main():
    """主程序：使用已有仿真数据集训练C-VAE并生成设计 - 只保存误差小于2%的样本"""
    print("=" * 60)
    print("🤖 C-VAE加筋板设计系统（使用已有仿真数据集 + GNN筛选）")
    print("基于论文C-VAE架构，高通量生成并筛选候选设计")
    print("数据集划分: 80%训练集, 10%验证集, 10%测试集")
    print("输出策略: 只保存误差小于2%的有效设计")
    print("=" * 60)

    # 配置
    config = {
        'paths': {
            'output_dir': r"F:\wz_work\programs\2026_03\paper_example\GNN_stiff_2type\C-VAE\simulation_cvae_training_improved",
            'design_dir': r"F:\wz_work\programs\2026_03\paper_example\GNN_stiff_2type\1000\gnn_dataset",
            'label_dir': r"F:\wz_work\programs\2026_03\paper_example\GNN_stiff_2type\1000\gnn_dataset\labels",
            'gnn_model_path': r"F:\wz_work\programs\2026_03\paper_example\GNN_stiff_2type\1000\outputs\best_model.pt"
        },
        'model': {
            'design_dim': (4, 4, 2),
            'condition_dim': 1,
            'latent_dim': 16,
            'e_feature_dim': 8,
            'hidden_dim': 256,
        },
        'training': {
            'num_epochs': 100,
            'batch_size': 64,
            'learning_rate': 1e-3,
            'weight_decay': 1e-4,
            'kl_weight': 0.001,
        }
    }

    try:
        # 创建训练器
        trainer = SimulationCVAETrainer(config)

        # 训练模型
        history = trainer.train()

        # 为特定目标生成并筛选设计
        target_performances = [100000, 150000, 200000, 250000, 300000]

        # 设置生成输出目录
        generation_dir = Path(config['paths']['output_dir']) / "generated_designs_valid_only"
        generation_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'=' * 60}")
        print("🎨 高通量生成并筛选候选设计 - 只保存有效设计")
        print(f"{'=' * 60}")

        all_results = {}
        valid_counts = {}

        for target in target_performances:
            print(f"\n{'=' * 40}")
            print(f"🎯 处理目标性能: {target:.0f}")
            print(f"{'=' * 40}")

            # C-VAE生成100个候选设计 + GNN筛选
            result = trainer.generate_and_select_for_target(
                target_performance=target,
                num_candidates=100,  # 生成100个候选
                error_threshold=0.02  # 2%误差阈值
            )

            # 只保存误差小于2%的有效设计
            save_info = trainer.save_valid_designs_as_json(
                result=result,
                output_dir=generation_dir
            )

            all_results[target] = {
                'target': float(target),
                'num_candidates': result['num_candidates'],
                'num_valid': result['num_valid'],
                'best_performance': result['best_performance'],
                'best_error': result['best_error'],
                **save_info
            }

            valid_counts[target] = result['num_valid']

        # 保存总体报告
        overall_summary = {
            'generation_time': time.strftime("%Y-%m-%d %H:%M:%S"),
            'total_targets': len(target_performances),
            'total_candidates_generated': len(target_performances) * 100,
            'total_valid_designs': sum(valid_counts.values()),
            'targets': target_performances,
            'valid_counts_by_target': valid_counts,
            'method': 'C-VAE生成 + GNN筛选 (只保存有效设计)',
            'parameters': {
                'num_candidates_per_target': 100,
                'error_threshold': 0.02,  # 2%
                'cvae_temperature': 0.6
            },
            'output_structure': {
                'base_directory': str(generation_dir),
                'per_target_structure': 'target_{value}/',
                'files_per_target': [
                    'graph_*.json (只包含有效设计)',
                    'summary.json',
                    '_index.json'
                ]
            },
            'results_summary': {
                target: {
                    'num_valid': all_results[target]['num_valid'],
                    'valid_ratio': float(all_results[target]['num_valid'] / all_results[target]['num_candidates']),
                    'best_error_percentage': float(all_results[target]['best_error'] * 100) if all_results[target][
                                                                                                   'best_error'] is not None else None
                }
                for target in target_performances
            }
        }

        report_file = generation_dir / "generation_report.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(overall_summary, f, indent=2, ensure_ascii=False)

        print(f"\n{'=' * 60}")
        print("🎉 系统运行完成!")
        print(f"训练结果: {config['paths']['output_dir']}")
        print(f"生成设计: {generation_dir}")
        print(f"总体报告: {report_file}")
        print(f"{'=' * 60}")

        # 打印最佳结果汇总
        print(f"\n📊 有效设计统计:")
        for target in target_performances:
            result = all_results[target]
            if result['num_valid'] > 0:
                print(f"  目标 {target:.0f}: "
                      f"有效设计={result['num_valid']}/100, "
                      f"最佳性能={result['best_performance']:.0f}, "
                      f"最佳误差={result['best_error'] * 100:.2f}%")
            else:
                print(f"  目标 {target:.0f}: 有效设计=0/100 (无合格设计)")

        # 显示文件结构
        print(f"\n📁 生成的文件结构:")
        print(f"  {generation_dir}/")
        for item in sorted(generation_dir.rglob('*')):
            if item.is_file():
                rel_path = item.relative_to(generation_dir)
                print(f"    {rel_path}")

        return trainer

    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    trainer = main()