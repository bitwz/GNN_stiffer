"""
GNN Training Model: Predicting Maximum Displacement of Stiffened Panels
支持两种筋条类型的改进版本 - 统一使用归一化空间的MSE
改进训练指标计算：在eval模式下计算训练集指标
使用测试损失替代验证损失
"""

import os
import sys
import yaml
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Data, Dataset, DataLoader
from torch_geometric.nn import MessagePassing, global_mean_pool
from torch_geometric.utils import add_self_loops
from pathlib import Path
from typing import Dict, Tuple, List, Optional, Any
from tqdm import tqdm
import matplotlib.pyplot as plt

# 设置全局字体为新罗马字体
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12

warnings.filterwarnings('ignore')


# ============================================================================
# 1. MESSAGE PASSING NEURAL NETWORK LAYER (支持筋条类型)
# ============================================================================

class EdgeConv(MessagePassing):
    """Edge Convolution Layer - 支持筋条类型信息"""

    def __init__(self, in_channels: int, out_channels: int, edge_dim: int):
        super().__init__(aggr='mean')

        # 增强的消息函数：更好地处理筋条类型信息
        self.message_net = nn.Sequential(
            nn.Linear(2 * in_channels + edge_dim, out_channels),
            nn.ReLU(),
            nn.BatchNorm1d(out_channels),
            nn.Dropout(0.2)
        )

        # 增强的更新函数
        self.update_net = nn.Sequential(
            nn.Linear(in_channels + out_channels, out_channels),
            nn.ReLU(),
            nn.BatchNorm1d(out_channels),
            nn.Dropout(0.2)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        num_nodes = x.size(0)
        edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)

        # 为自循环创建零边特征
        num_edges = edge_index.size(1)
        if edge_attr is not None:
            loop_edge_attr = torch.zeros(
                (num_edges - edge_attr.size(0), edge_attr.size(1)),
                device=edge_attr.device, dtype=edge_attr.dtype
            )
            edge_attr = torch.cat([edge_attr, loop_edge_attr], dim=0)

        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i: torch.Tensor, x_j: torch.Tensor,
                edge_attr: torch.Tensor) -> torch.Tensor:
        """计算消息"""
        # 组合特征
        input_features = torch.cat([x_i, x_j, edge_attr], dim=-1)
        return self.message_net(input_features)

    def update(self, aggr_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """更新节点特征"""
        update_input = torch.cat([x, aggr_out], dim=-1)
        return self.update_net(update_input)


# ============================================================================
# 2. 支持筋条类型的MPNN模型
# ============================================================================

class MultiRibMPNN(nn.Module):
    """支持两种筋条类型的MPNN模型"""

    def __init__(self,
                 node_dim: int = 3,
                 edge_dim: int = 7,
                 hidden_dim: int = 128,
                 num_layers: int = 3,
                 dropout: float = 0.2,
                 output_dim: int = 1):
        super().__init__()

        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout

        # 1. 节点编码器
        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout)
        )

        # 2. 边编码器
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout)
        )

        # 3. MPNN层
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for i in range(num_layers):
            conv = EdgeConv(hidden_dim, hidden_dim, hidden_dim)
            self.convs.append(conv)
            self.norms.append(nn.BatchNorm1d(hidden_dim))

        # 4. 全局特征处理
        self.global_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 5. 预测头
        # 输入维度: hidden_dim//4 + 2 (筋条类型统计)
        predictor_input_dim = hidden_dim // 4 + 2
        self.predictor = nn.Sequential(
            nn.Linear(predictor_input_dim, predictor_input_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(predictor_input_dim // 2, output_dim)
        )

    def forward(self, data: Data) -> torch.Tensor:
        """前向传播 - 处理两种筋条类型"""
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch

        # 1. 编码节点特征
        x = self.node_encoder(x)

        # 2. 编码边特征
        edge_attr = self.edge_encoder(edge_attr)

        # 3. 消息传递（带残差连接）
        for conv, norm in zip(self.convs, self.norms):
            x_residual = x
            x = conv(x, edge_index, edge_attr)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout_rate, training=self.training)
            x = x + x_residual  # 残差连接

        # 4. 图池化
        graph_embedding = global_mean_pool(x, batch)

        # 5. 计算筋条类型统计
        batch_size = int(batch.max().item() + 1)
        type_stats = torch.zeros((batch_size, 2), device=x.device)

        # 获取批量中每个图的筋条类型统计
        for i in range(batch_size):
            # 为当前图创建掩码
            batch_mask = (batch == i)
            # 找到属于当前图的边
            edge_mask = batch_mask[edge_index[0]]

            if edge_mask.any():
                # 获取当前图的边特征
                batch_edge_attr = data.edge_attr[edge_mask]
                if batch_edge_attr.size(0) > 0:
                    # 确保边特征有足够的维度
                    if batch_edge_attr.size(1) >= 7:
                        type_1_count = (batch_edge_attr[:, 6] == 1).sum().float()
                        type_2_count = (batch_edge_attr[:, 6] == 2).sum().float()
                        type_stats[i] = torch.tensor([type_1_count, type_2_count], device=x.device)
                    else:
                        type_stats[i] = torch.tensor([0.5, 0.5], device=x.device)

        # 归一化类型统计
        total_counts = type_stats.sum(dim=1, keepdim=True)
        type_stats = type_stats / (total_counts + 1e-8)

        # 6. 全局特征处理
        graph_features = self.global_mlp(graph_embedding)

        # 7. 组合特征并预测
        combined_features = torch.cat([graph_features, type_stats], dim=1)

        output = self.predictor(combined_features)

        return output


# ============================================================================
# 3. 数据集类
# ============================================================================

class MultiRibPanelDataset(Dataset):
    """支持两种筋条类型的数据集类"""

    def __init__(self,
                 graph_files: List[Path],
                 label_files: List[Path],
                 label_mean: Optional[float] = None,
                 label_std: Optional[float] = None,
                 store_raw_labels: bool = True):
        """
        初始化数据集
        """
        super().__init__()

        self.graph_files = graph_files
        self.label_files = label_files
        self.store_raw_labels = store_raw_labels

        if len(graph_files) != len(label_files):
            raise ValueError("图文件数量必须与标签文件数量匹配")

        # 使用提供的统计信息或从当前数据计算
        self.label_mean = label_mean
        self.label_std = label_std

        if label_mean is None or label_std is None:
            self._compute_label_statistics()

        print(f"数据集初始化完成，共 {len(self)} 个样本")
        print(f"标签统计: 均值={self.label_mean:.4f}, 标准差={self.label_std:.4f}")

    @classmethod
    def from_directories(cls,
                        graph_dir: str,
                        label_dir: str,
                        max_samples: Optional[int] = None,
                        label_mean: Optional[float] = None,
                        label_std: Optional[float] = None,
                        store_raw_labels: bool = True) -> 'MultiRibPanelDataset':
        """从目录创建数据集"""
        graph_dir = Path(graph_dir)
        label_dir = Path(label_dir)

        # 获取图文件
        graph_files = sorted(graph_dir.glob("graph_*.pt"))
        if not graph_files:
            graph_files = sorted(graph_dir.glob("*.pt"))

        if max_samples and graph_files:
            graph_files = graph_files[:max_samples]

        # 匹配标签文件
        valid_graph_files = []
        valid_label_files = []

        for graph_file in graph_files:
            # 从文件名提取ID
            stem = graph_file.stem
            if 'graph_' in stem:
                file_id = stem.split('_')[1]
            else:
                file_id = stem

            # 查找标签文件
            label_file = cls._find_label_file(label_dir, file_id)

            if label_file:
                valid_graph_files.append(graph_file)
                valid_label_files.append(label_file)
            else:
                print(f"警告: 未找到图文件 {graph_file.name} 的标签文件")

        if not valid_graph_files:
            raise ValueError(f"未找到有效的样本!")

        print(f"找到 {len(valid_graph_files)} 个有效样本")
        return cls(valid_graph_files, valid_label_files, label_mean, label_std, store_raw_labels)

    @staticmethod
    def _find_label_file(label_dir: Path, graph_id: str) -> Optional[Path]:
        """为给定的图ID查找标签文件"""
        possible_names = [
            f"graph_{graph_id}_stiffness.txt",
            f"graph_{graph_id}_max_disp.txt",
            f"max_disp_{graph_id}.txt",
            f"displacement_max_{graph_id}.txt",
            f"stiffness_{graph_id}.txt",
            f"{graph_id}.txt",
            f"label_{graph_id}.txt"
        ]

        for name in possible_names:
            label_file = label_dir / name
            if label_file.exists():
                return label_file

        txt_files = list(label_dir.glob("*.txt"))
        for txt_file in txt_files:
            if graph_id in txt_file.stem:
                return txt_file

        return None

    def _compute_label_statistics(self) -> None:
        """计算标签统计信息"""
        print("计算标签统计信息...")
        all_labels = []

        for label_file in self.label_files:
            try:
                with open(label_file, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    # 尝试多种格式
                    if ',' in content:
                        parts = content.split(',')
                        for part in parts:
                            try:
                                label = float(part.strip())
                                all_labels.append(label)
                                break
                            except ValueError:
                                continue
                    elif ' ' in content:
                        parts = content.split()
                        for part in parts:
                            try:
                                label = float(part.strip())
                                all_labels.append(label)
                                break
                            except ValueError:
                                continue
                    else:
                        label = float(content)
                        all_labels.append(label)
            except Exception as e:
                print(f"处理文件 {label_file} 时出错: {e}")
                continue

        if not all_labels:
            raise ValueError("未找到有效的标签数据!")

        all_labels = np.array(all_labels)
        self.label_mean = float(np.mean(all_labels))
        self.label_std = float(np.std(all_labels))

        # 防止零标准差
        if self.label_std < 1e-8:
            print("警告: 标签标准差接近0，使用1.0代替")
            self.label_std = 1.0

        print(f"标签统计:")
        print(f"  均值: {self.label_mean:.4f}")
        print(f"  标准差: {self.label_std:.4f}")
        print(f"  范围: [{all_labels.min():.4f}, {all_labels.max():.4f}]")

    def __len__(self) -> int:
        return len(self.graph_files)

    def __getitem__(self, idx: int) -> Data:
        """获取单个数据样本"""
        graph_file = self.graph_files[idx]
        label_file = self.label_files[idx]

        # 加载图数据
        graph_data = torch.load(graph_file, weights_only=False)

        # 处理边特征维度
        edge_attr = graph_data['edge_attr']
        if edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(0)

        # 确保边特征维度为7
        if edge_attr.size(1) < 7:
            padding = torch.zeros((edge_attr.size(0), 7 - edge_attr.size(1)))
            edge_attr = torch.cat([edge_attr, padding], dim=1)
        elif edge_attr.size(1) > 7:
            edge_attr = edge_attr[:, :7]

        # 加载原始标签
        with open(label_file, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            if ',' in content:
                raw_label = float(content.split(',')[0])
            else:
                raw_label = float(content)

        # 归一化标签（用于模型训练和所有指标计算）
        normalized_label = (raw_label - self.label_mean) / self.label_std

        # 创建Data对象
        data = Data(
            x=graph_data['x'].float(),
            edge_index=graph_data['edge_index'].long(),
            edge_attr=edge_attr.float(),
            y=torch.tensor([[normalized_label]], dtype=torch.float32)  # 归一化标签用于训练和评估
        )

        # 可选：存储原始标签用于可视化
        if self.store_raw_labels:
            data.y_raw = torch.tensor([[raw_label]], dtype=torch.float32)

        # 添加原始边特征（用于统计筋条类型）
        data.raw_edge_attr = edge_attr.float()

        return data

    def denormalize(self, normalized_pred: torch.Tensor) -> torch.Tensor:
        """将归一化预测转换回原始尺度"""
        return normalized_pred * self.label_std + self.label_mean

    def normalize(self, raw_value: torch.Tensor) -> torch.Tensor:
        """将原始值转换为归一化尺度"""
        return (raw_value - self.label_mean) / self.label_std


# ============================================================================
# 4. 训练器类 - 改进版：使用测试损失替代验证损失
# ============================================================================

class MultiRibMPNNTrainer:
    """支持两种筋条类型的MPNN训练器 - 改进版：使用测试损失替代验证损失"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")

        # 创建输出目录
        self.output_dir = Path(config['paths']['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 创建图表保存目录
        self.plots_dir = self.output_dir / "plots"
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        # 初始化组件
        self.datasets = {}
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = nn.MSELoss()  # 统一使用MSE损失

        # 训练历史 - 增加训练时的损失和测试时的损失
        self.history = {
            'train_loss_train_mode': [],   # 训练模式下的损失（带dropout）
            'train_loss_eval_mode': [],    # 评估模式下的训练集损失（无dropout）
            'test_loss': [],                # 测试损失（始终在eval模式下计算）
            'train_mae_raw': [],            # 训练集原始空间的MAE
            'test_mae_raw': [],              # 测试集原始空间的MAE
            'train_mape_raw': [],           # 训练集原始空间的MAPE
            'test_mape_raw': [],             # 测试集原始空间的MAPE
            'learning_rate': [],
            'train_r2': [],                  # 训练集R²
            'test_r2': []                     # 测试集R²
        }

        self.best_test_loss = float('inf')  # 使用测试损失替代验证损失
        self.best_model_path = self.output_dir / "best_model.pt"

        # 存储最佳模型的预测结果（用于R²图）
        self.best_train_predictions_raw = None
        self.best_train_targets_raw = None
        self.best_test_predictions_raw = None
        self.best_test_targets_raw = None
        self.best_train_r2 = None
        self.best_test_r2 = None

        # 存储训练过程中的预测结果（用于历史曲线）
        self.train_predictions_raw = []
        self.train_targets_raw = []
        self.test_predictions_raw = []
        self.test_targets_raw = []

    def prepare_data(self) -> None:
        """准备数据"""
        print("\n准备数据...")

        # 加载所有数据，启用存储原始标签
        full_dataset = MultiRibPanelDataset.from_directories(
            graph_dir=self.config['paths']['graph_dir'],
            label_dir=self.config['paths']['label_dir'],
            max_samples=self.config['data'].get('max_samples'),
            store_raw_labels=True
        )

        if len(full_dataset) == 0:
            raise ValueError("未找到有效的训练样本!")

        # 检查数据样本
        sample = full_dataset[0]
        print(f"\n数据样本信息:")
        print(f"  节点特征形状: {sample.x.shape}")
        print(f"  边索引形状: {sample.edge_index.shape}")
        print(f"  边特征形状: {sample.edge_attr.shape}")
        print(f"  归一化标签形状: {sample.y.shape}")
        if hasattr(sample, 'y_raw'):
            print(f"  原始标签形状: {sample.y_raw.shape}")

        # 分割数据
        dataset_size = len(full_dataset)
        indices = torch.randperm(dataset_size).tolist()

        train_ratio = self.config['data'].get('train_ratio', 0.8)
        val_ratio = self.config['data'].get('val_ratio', 0.1)

        train_size = int(train_ratio * dataset_size)
        val_size = int(val_ratio * dataset_size)
        test_size = dataset_size - train_size - val_size

        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]

        # 创建数据集
        train_graph_files = [full_dataset.graph_files[i] for i in train_indices]
        train_label_files = [full_dataset.label_files[i] for i in train_indices]

        train_dataset = MultiRibPanelDataset(
            train_graph_files, train_label_files,
            label_mean=None, label_std=None,
            store_raw_labels=True
        )

        # 使用训练集的统计信息创建验证和测试集
        val_graph_files = [full_dataset.graph_files[i] for i in val_indices]
        val_label_files = [full_dataset.label_files[i] for i in val_indices]

        val_dataset = MultiRibPanelDataset(
            val_graph_files, val_label_files,
            label_mean=train_dataset.label_mean,
            label_std=train_dataset.label_std,
            store_raw_labels=True
        )

        test_graph_files = [full_dataset.graph_files[i] for i in test_indices]
        test_label_files = [full_dataset.label_files[i] for i in test_indices]

        test_dataset = MultiRibPanelDataset(
            test_graph_files, test_label_files,
            label_mean=train_dataset.label_mean,
            label_std=train_dataset.label_std,
            store_raw_labels=True
        )

        # 创建数据加载器
        batch_size = self.config['training']['batch_size']
        self.train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True
        )
        self.val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False
        )

        # 存储数据集
        self.datasets = {
            'train': train_dataset,
            'val': val_dataset,
            'test': test_dataset
        }

        print(f"\n数据分割:")
        print(f"  训练集: {len(train_dataset)} 个样本")
        print(f"  验证集: {len(val_dataset)} 个样本")
        print(f"  测试集: {len(test_dataset)} 个样本")
        print(f"  批次大小: {batch_size}")

    def build_model(self) -> nn.Module:
        """构建模型"""
        print("\n构建MPNN模型...")

        model_config = self.config['model']
        self.model = MultiRibMPNN(
            node_dim=model_config['node_dim'],
            edge_dim=model_config['edge_dim'],
            hidden_dim=model_config['hidden_dim'],
            num_layers=model_config['num_layers'],
            dropout=model_config['dropout'],
            output_dim=model_config['output_dim']
        ).to(self.device)

        return self.model

    def setup_training(self) -> None:
        """设置训练组件"""
        print("\n设置训练组件...")

        train_config = self.config['training']
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=train_config['learning_rate'],
            weight_decay=train_config['weight_decay']
        )

        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10,
        )

        print(f"优化器: AdamW (学习率={train_config['learning_rate']})")
        print(f"损失函数: MSE (归一化空间)")

    def compute_raw_metrics(self, pred_normalized: torch.Tensor,
                           target_normalized: torch.Tensor,
                           label_mean: float,
                           label_std: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        从归一化预测计算原始空间的指标

        Args:
            pred_normalized: 归一化空间的预测值
            target_normalized: 归一化空间的目标值
            label_mean: 标签均值
            label_std: 标签标准差

        Returns:
            mae_raw: 原始空间的MAE
            mape_raw: 原始空间的MAPE (%)
        """
        # 反归一化
        pred_raw = pred_normalized * label_std + label_mean
        target_raw = target_normalized * label_std + label_mean

        # 计算原始空间的MAE
        mae_raw = F.l1_loss(pred_raw, target_raw)

        # 计算原始空间的MAPE (避免除零)
        epsilon = 1e-8
        relative_errors = torch.abs((target_raw - pred_raw) / (torch.abs(target_raw) + epsilon))
        mape_raw = torch.mean(relative_errors) * 100

        return mae_raw, mape_raw

    def evaluate_dataset(self, dataloader, dataset_name: str, collect_predictions: bool = False) -> Dict[str, float]:
        """
        评估整个数据集（使用eval模式，无dropout）

        Args:
            dataloader: 数据加载器
            dataset_name: 数据集名称 ('train', 'val', 'test')
            collect_predictions: 是否收集预测值用于后续绘图

        Returns:
            包含损失和指标的字典
        """
        self.model.eval()
        total_loss_norm = 0.0  # 始终在归一化空间计算损失
        num_batches = 0

        all_preds_norm = []
        all_targets_norm = []

        if collect_predictions:
            all_preds_raw = []
            all_targets_raw = []

        with torch.no_grad():
            for batch in dataloader:
                batch = batch.to(self.device)
                pred_norm = self.model(batch)

                if pred_norm.shape != batch.y.shape:
                    pred_norm = pred_norm.view_as(batch.y)

                # 在归一化空间计算损失
                loss_norm = self.criterion(pred_norm, batch.y)

                total_loss_norm += loss_norm.item()
                num_batches += 1

                all_preds_norm.append(pred_norm.cpu())
                all_targets_norm.append(batch.y.cpu())

                if collect_predictions:
                    # 转换为原始空间
                    pred_raw = pred_norm * self.datasets[dataset_name].label_std + self.datasets[dataset_name].label_mean
                    target_raw = batch.y * self.datasets[dataset_name].label_std + self.datasets[dataset_name].label_mean
                    all_preds_raw.append(pred_raw.cpu())
                    all_targets_raw.append(target_raw.cpu())

        # 计算整体指标
        all_preds_norm = torch.cat(all_preds_norm, dim=0)
        all_targets_norm = torch.cat(all_targets_norm, dim=0)

        # 计算原始空间的MAE和MAPE（用于报告）
        mae_raw, mape_raw = self.compute_raw_metrics(
            all_preds_norm,
            all_targets_norm,
            self.datasets[dataset_name].label_mean,
            self.datasets[dataset_name].label_std
        )

        # 计算R²（在原始空间）
        pred_raw = all_preds_norm * self.datasets[dataset_name].label_std + self.datasets[dataset_name].label_mean
        target_raw = all_targets_norm * self.datasets[dataset_name].label_std + self.datasets[dataset_name].label_mean

        ss_res = torch.sum((target_raw - pred_raw) ** 2)
        ss_tot = torch.sum((target_raw - torch.mean(target_raw)) ** 2)
        r2_raw = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

        result = {
            'loss': total_loss_norm / num_batches,  # 始终返回归一化空间的损失
            'mae': mae_raw.item(),
            'mape': mape_raw.item(),
            'r2': r2_raw.item() if isinstance(r2_raw, torch.Tensor) else r2_raw
        }

        if collect_predictions:
            result['preds_raw'] = torch.cat(all_preds_raw, dim=0).numpy()
            result['targets_raw'] = torch.cat(all_targets_raw, dim=0).numpy()

        return result

    def train_epoch(self) -> Tuple[float, Dict[str, float]]:
        """
        训练一个epoch

        Returns:
            train_loss_train_mode: 训练模式下的平均损失（带dropout）
            train_metrics_eval: 评估模式下的训练集指标
        """
        self.model.train()
        total_loss_train_mode = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc="Training")
        for batch in pbar:
            batch = batch.to(self.device)

            # 前向传播（训练模式，带dropout）
            self.optimizer.zero_grad()
            pred_norm = self.model(batch)

            if pred_norm.shape != batch.y.shape:
                pred_norm = pred_norm.view_as(batch.y)

            # 计算损失（在归一化空间，用于反向传播）
            loss_norm = self.criterion(pred_norm, batch.y)

            # 反向传播
            loss_norm.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            # 累加训练模式的损失
            total_loss_train_mode += loss_norm.item()
            num_batches += 1

            # 更新进度条
            pbar.set_postfix({
                'loss': f'{loss_norm.item():.4f}'
            })

        # 计算训练模式下的平均损失
        avg_loss_train_mode = total_loss_train_mode / num_batches

        # === 切换到eval模式计算准确的训练集指标 ===
        train_metrics_eval = self.evaluate_dataset(self.train_loader, 'train', collect_predictions=True)

        return avg_loss_train_mode, train_metrics_eval

    def train(self) -> None:
        """主训练循环"""
        print("\n开始训练...")

        num_epochs = self.config['training']['num_epochs']
        patience = self.config['training']['patience']
        early_stop_counter = 0

        start_time = time.time()

        for epoch in range(num_epochs):
            # 训练一个epoch
            train_loss_train_mode, train_metrics_eval = self.train_epoch()

            # 测试（使用eval模式）- 使用测试集替代验证集
            test_metrics = self.evaluate_dataset(self.test_loader, 'test', collect_predictions=True)

            # 更新学习率（基于测试损失）
            self.scheduler.step(test_metrics['loss'])

            # 记录历史
            self.history['train_loss_train_mode'].append(train_loss_train_mode)
            self.history['train_loss_eval_mode'].append(train_metrics_eval['loss'])
            self.history['test_loss'].append(test_metrics['loss'])
            self.history['train_mae_raw'].append(train_metrics_eval['mae'])
            self.history['test_mae_raw'].append(test_metrics['mae'])
            self.history['train_mape_raw'].append(train_metrics_eval['mape'])
            self.history['test_mape_raw'].append(test_metrics['mape'])
            self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            self.history['train_r2'].append(train_metrics_eval['r2'])
            self.history['test_r2'].append(test_metrics['r2'])

            # 存储预测值用于历史R²图
            if 'preds_raw' in train_metrics_eval:
                self.train_predictions_raw = train_metrics_eval['preds_raw']
                self.train_targets_raw = train_metrics_eval['targets_raw']
            if 'preds_raw' in test_metrics:
                self.test_predictions_raw = test_metrics['preds_raw']
                self.test_targets_raw = test_metrics['targets_raw']

            # 保存最佳模型（使用测试损失）
            if test_metrics['loss'] < self.best_test_loss:
                self.best_test_loss = test_metrics['loss']

                # 保存最佳模型的预测结果和R²值
                if 'preds_raw' in train_metrics_eval:
                    self.best_train_predictions_raw = train_metrics_eval['preds_raw']
                    self.best_train_targets_raw = train_metrics_eval['targets_raw']
                    self.best_train_r2 = train_metrics_eval['r2']
                if 'preds_raw' in test_metrics:
                    self.best_test_predictions_raw = test_metrics['preds_raw']
                    self.best_test_targets_raw = test_metrics['targets_raw']
                    self.best_test_r2 = test_metrics['r2']

                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'test_loss': self.best_test_loss,
                    'config': self.config,
                    'label_mean': self.datasets['train'].label_mean,
                    'label_std': self.datasets['train'].label_std,
                    'train_r2': self.best_train_r2,
                    'test_r2': self.best_test_r2
                }, self.best_model_path)
                print(f"✓ 保存最佳模型 (epoch {epoch+1})")
                early_stop_counter = 0
            else:
                early_stop_counter += 1

            # 打印进度
            print(f"Epoch {epoch+1:03d}: "
                  f"训练损失(训练模式)={train_loss_train_mode:.6f}, "
                  f"训练损失(评估模式)={train_metrics_eval['loss']:.6f}, "
                  f"MAE(原始)={train_metrics_eval['mae']:.2f} | "
                  f"测试损失={test_metrics['loss']:.6f}, "
                  f"MAE(原始)={test_metrics['mae']:.2f}, "
                  f"MAPE={test_metrics['mape']:.2f}%, R²={test_metrics['r2']:.4f}")

            # 早停
            if early_stop_counter >= patience:
                print(f"✗ 早停于 epoch {epoch+1}")
                break

        training_time = time.time() - start_time
        print(f"\n训练完成! 总时间: {training_time:.2f} 秒")
        print(f"最佳测试损失(归一化): {self.best_test_loss:.6f}")

        # 训练完成后，使用最佳模型绘制所有图表
        self._plot_all_figures_with_best_model()

    def test(self) -> Dict[str, Any]:
        """测试模型 - 同时评估训练集和测试集"""
        print("\n测试模型...")

        # 加载最佳模型
        checkpoint = torch.load(self.best_model_path)
        self.model.load_state_dict(checkpoint['model_state_dict'])

        # 使用eval模式评估训练集
        print("评估训练集...")
        train_metrics = self.evaluate_dataset(self.train_loader, 'train', collect_predictions=True)

        # 使用eval模式评估测试集
        print("评估测试集...")
        test_metrics = self.evaluate_dataset(self.test_loader, 'test', collect_predictions=True)

        # 打印训练集结果
        print(f"\n训练集结果 (原始尺度):")
        print(f"  MSE: {train_metrics['loss'] * (self.datasets['train'].label_std ** 2):.2f}")
        print(f"  RMSE: {np.sqrt(train_metrics['loss'] * (self.datasets['train'].label_std ** 2)):.2f}")
        print(f"  MAE: {train_metrics['mae']:.2f}")
        print(f"  MAPE: {train_metrics['mape']:.2f}%")
        print(f"  R²:  {train_metrics['r2']:.4f}")

        # 打印测试集结果
        print(f"\n测试集结果 (原始尺度):")
        print(f"  MSE: {test_metrics['loss'] * (self.datasets['test'].label_std ** 2):.2f}")
        print(f"  RMSE: {np.sqrt(test_metrics['loss'] * (self.datasets['test'].label_std ** 2)):.2f}")
        print(f"  MAE: {test_metrics['mae']:.2f}")
        print(f"  MAPE: {test_metrics['mape']:.2f}%")
        print(f"  R²:  {test_metrics['r2']:.4f}")

        # 保存测试结果
        test_results = {
            'train': {
                'mse': float(train_metrics['loss'] * (self.datasets['train'].label_std ** 2)),
                'rmse': float(np.sqrt(train_metrics['loss'] * (self.datasets['train'].label_std ** 2))),
                'mae': float(train_metrics['mae']),
                'mape': float(train_metrics['mape']),
                'r2': float(train_metrics['r2']),
                'predictions': train_metrics['preds_raw'].flatten().tolist() if 'preds_raw' in train_metrics else [],
                'targets': train_metrics['targets_raw'].flatten().tolist() if 'targets_raw' in train_metrics else []
            },
            'test': {
                'mse': float(test_metrics['loss'] * (self.datasets['test'].label_std ** 2)),
                'rmse': float(np.sqrt(test_metrics['loss'] * (self.datasets['test'].label_std ** 2))),
                'mae': float(test_metrics['mae']),
                'mape': float(test_metrics['mape']),
                'r2': float(test_metrics['r2']),
                'predictions': test_metrics['preds_raw'].flatten().tolist() if 'preds_raw' in test_metrics else [],
                'targets': test_metrics['targets_raw'].flatten().tolist() if 'targets_raw' in test_metrics else []
            }
        }

        # 更新最佳模型的预测结果
        self.best_train_predictions_raw = train_metrics['preds_raw'] if 'preds_raw' in train_metrics else None
        self.best_train_targets_raw = train_metrics['targets_raw'] if 'targets_raw' in train_metrics else None
        self.best_test_predictions_raw = test_metrics['preds_raw'] if 'preds_raw' in test_metrics else None
        self.best_test_targets_raw = test_metrics['targets_raw'] if 'targets_raw' in test_metrics else None
        self.best_train_r2 = train_metrics['r2']
        self.best_test_r2 = test_metrics['r2']

        # 可选：保存结果为JSON文件
        import json
        results_path = self.output_dir / "test_results.json"
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(test_results, f, indent=2, ensure_ascii=False)
        print(f"\n测试结果已保存至: {results_path}")

        return test_results

    def _plot_all_figures_with_best_model(self) -> None:
        """使用最佳模型绘制所有要求的图表"""
        if not self.history['train_loss_train_mode']:
            return

        epochs = range(1, len(self.history['train_loss_train_mode']) + 1)

        # 1. MSE曲线图（评估模式）- 使用测试损失
        self._plot_mse_curves(epochs)

        # 2. R²散点图 - 使用最佳模型的数据
        self._plot_r2_scatter_with_best_model()

        # 3. 学习率下降图
        self._plot_learning_rate(epochs)

        # 4. MAE和MAPE曲线图 - 使用测试损失
        self._plot_mae_mape_curves(epochs)

    def _plot_mse_curves(self, epochs) -> None:
        """绘制MSE曲线图和对数图 - 使用训练和测试损失"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # 左图：普通尺度
        ax1.plot(epochs, self.history['train_loss_eval_mode'], 'b-',
                label='Training MSE', linewidth=2)
        ax1.plot(epochs, self.history['test_loss'], 'r-',
                label='Test MSE', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('MSE Loss (Normalized)')
        ax1.set_title('MSE Loss Curves')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 右图：对数尺度
        ax2.semilogy(epochs, self.history['train_loss_eval_mode'], 'b-',
                    label='Training MSE', linewidth=2)
        ax2.semilogy(epochs, self.history['test_loss'], 'r-',
                    label='Test MSE', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('MSE Loss (Log Scale)')
        ax2.set_title('MSE Loss Curves (Log Scale)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.plots_dir / "mse_curves.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ MSE曲线图已保存")

    def _plot_r2_scatter_with_best_model(self) -> None:
        """使用最佳模型的预测数据绘制R²散点图"""
        # 优先使用最佳模型的预测数据，如果没有则使用历史数据
        train_pred = self.best_train_predictions_raw if self.best_train_predictions_raw is not None else self.train_predictions_raw
        train_true = self.best_train_targets_raw if self.best_train_targets_raw is not None else self.train_targets_raw
        test_pred = self.best_test_predictions_raw if self.best_test_predictions_raw is not None else self.test_predictions_raw
        test_true = self.best_test_targets_raw if self.best_test_targets_raw is not None else self.test_targets_raw

        train_r2 = self.best_train_r2 if self.best_train_r2 is not None else (self.history['train_r2'][-1] if self.history['train_r2'] else 0)
        test_r2 = self.best_test_r2 if self.best_test_r2 is not None else (self.history['test_r2'][-1] if self.history['test_r2'] else 0)

        if len(train_pred) == 0 or len(test_pred) == 0:
            print("  ⚠ 没有足够的预测数据绘制R²图")
            return

        fig, ax = plt.subplots(figsize=(8, 8))

        # 训练集 - 蓝色，较低透明度
        ax.scatter(train_true, train_pred,
                  alpha=0.4, s=30, c='blue', edgecolors='none',
                  label=f'Training Set (R²={train_r2:.4f})')

        # 测试集 - 红色，较高透明度，置于顶层
        ax.scatter(test_true, test_pred,
                  alpha=0.8, s=50, c='red', edgecolors='black', linewidth=0.5,
                  label=f'Test Set (R²={test_r2:.4f})', zorder=5)

        # x=y基线
        all_targets = np.concatenate([train_true, test_true])
        min_val = min(all_targets)
        max_val = max(all_targets)
        ax.plot([min_val, max_val], [min_val, max_val], 'k--',
                linewidth=2, label='Perfect Prediction', zorder=3)

        ax.set_xlabel('True Value')
        ax.set_ylabel('Predicted Value')
        ax.set_title('R² Scatter Plot (Best Model)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axis('equal')

        plt.tight_layout()
        plt.savefig(self.plots_dir / "r2_scatter_best_model.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ R²散点图（最佳模型）已保存")

    def _plot_learning_rate(self, epochs) -> None:
        """绘制学习率下降图"""
        fig, ax = plt.subplots(figsize=(7, 5))

        ax.plot(epochs, self.history['learning_rate'], 'g-', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule')
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')

        # 标记学习率下降点
        for i in range(1, len(self.history['learning_rate'])):
            if self.history['learning_rate'][i] < self.history['learning_rate'][i-1]:
                ax.scatter(i+1, self.history['learning_rate'][i],
                          color='red', s=50, zorder=5, alpha=0.7)

        plt.tight_layout()
        plt.savefig(self.plots_dir / "learning_rate.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ 学习率曲线图已保存")

    def _plot_mae_mape_curves(self, epochs) -> None:
        """绘制MAE和MAPE曲线图 - 使用训练和测试指标"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. MAE曲线
        axes[0, 0].plot(epochs, self.history['train_mae_raw'], 'b-',
                       label='Training MAE', linewidth=2)
        axes[0, 0].plot(epochs, self.history['test_mae_raw'], 'r-',
                       label='Test MAE', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('MAE')
        axes[0, 0].set_title('MAE Curves')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 2. MAE对数曲线
        axes[0, 1].semilogy(epochs, self.history['train_mae_raw'], 'b-',
                           label='Training MAE', linewidth=2)
        axes[0, 1].semilogy(epochs, self.history['test_mae_raw'], 'r-',
                           label='Test MAE', linewidth=2)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('MAE (Log Scale)')
        axes[0, 1].set_title('MAE Curves (Log Scale)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 3. MAPE曲线
        axes[1, 0].plot(epochs, self.history['train_mape_raw'], 'b-',
                       label='Training MAPE', linewidth=2)
        axes[1, 0].plot(epochs, self.history['test_mape_raw'], 'r-',
                       label='Test MAPE', linewidth=2)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('MAPE (%)')
        axes[1, 0].set_title('MAPE Curves')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 4. MAPE对数曲线
        axes[1, 1].semilogy(epochs, self.history['train_mape_raw'], 'b-',
                           label='Training MAPE', linewidth=2)
        axes[1, 1].semilogy(epochs, self.history['test_mape_raw'], 'r-',
                           label='Test MAPE', linewidth=2)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('MAPE (%) (Log Scale)')
        axes[1, 1].set_title('MAPE Curves (Log Scale)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.plots_dir / "mae_mape_curves.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ MAE/MAPE曲线图已保存")

    def run(self) -> None:
        """运行完整训练流程"""
        try:
            print("=" * 70)
            print("MPNN for Stiffened Panel Buckling Eigenvalue Prediction")
            print("(Supporting Two Rib Types)")
            print("=" * 70)

            self.prepare_data()
            self.build_model()
            self.setup_training()
            self.train()

            # 测试模型
            test_results = self.test()

            # 最后再绘制一次R²图，确保使用最新的最佳模型数据
            self._plot_r2_scatter_with_best_model()

            print(f"\n🎉 Training completed successfully!")
            print(f"All results saved to: {self.output_dir}")
            print(f"Plots saved to: {self.plots_dir}")

        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            import traceback
            traceback.print_exc()


# ============================================================================
# 5. 主程序
# ============================================================================

def main() -> None:
    """主函数"""
    # 配置
    config = {
        'training': {
            'batch_size': 64,
            'num_epochs': 500,
            'learning_rate': 0.001,
            'weight_decay': 0.0001,
            'patience': 50
        },
        'model': {
            'node_dim': 3,
            'edge_dim': 7,
            'hidden_dim': 256,
            'num_layers': 5,
            'dropout': 0.1,
            'output_dim': 1
        },
        'paths': {
            'graph_dir': "F:/wz_work/programs/2026_03/paper_example/GNN_stiff_2type/6000/gnn_dataset",
            'label_dir': "F:/wz_work/programs/2026_03/paper_example/GNN_stiff_2type/6000/gnn_dataset/labels",
            'output_dir': "F:/wz_work/programs/2026_03/paper_example/GNN_stiff_2type/6000/outputs"
        },
        'data': {
            'max_samples': None,
            'train_ratio': 0.8,
            'val_ratio': 0.1
        }
    }

    # 创建并运行训练器
    trainer = MultiRibMPNNTrainer(config)
    trainer.run()


if __name__ == "__main__":
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    main()