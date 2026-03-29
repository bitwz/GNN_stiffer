"""
GNN 加筋板预测模块
使用训练好的模型预测新设计的最大位移
修正：根据设计矩阵正确计算筋条数目，编号预留6位
"""

import os
import json
import torch
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import matplotlib.pyplot as plt
from torch_geometric.data import Data, Batch
import re

# 设置全局字体为Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'  # 数学字体也使用类似Times的字体

# 导入之前定义的模型类
from GNN import MultiRibMPNN


class StiffenedPanelPredictor:
    """加筋板最大位移预测器 - 匹配训练程序"""

    def __init__(self,
                 model_path: str,
                 label_mean: Optional[float] = None,
                 label_std: Optional[float] = None):
        """
        初始化预测器

        Args:
            model_path: 训练好的模型权重路径 (.pt文件)
            label_mean: 标签均值（如果不提供，从checkpoint加载）
            label_std: 标签标准差（如果不提供，从checkpoint加载）
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {self.device}")

        # 加载模型检查点
        self.checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)

        # 获取模型配置
        if 'config' in self.checkpoint:
            self.config = self.checkpoint['config']
        else:
            # 默认配置（与训练程序一致）
            self.config = {
                'model': {
                    'node_dim': 3,
                    'edge_dim': 7,
                    'hidden_dim': 128,
                    'num_layers': 3,
                    'dropout': 0.2,
                    'output_dim': 1
                }
            }

        # 加载统计信息
        self.label_mean = label_mean if label_mean is not None else self.checkpoint.get('label_mean', 0.0)
        self.label_std = label_std if label_std is not None else self.checkpoint.get('label_std', 1.0)

        # 构建模型
        self.model = self._build_model()

        # 加载权重
        self.model.load_state_dict(self.checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        print(f"Model loaded: {model_path}")
        print(f"Label stats: mean={self.label_mean:.4f}, std={self.label_std:.4f}")

    def _build_model(self) -> MultiRibMPNN:
        """构建模型结构"""
        model_config = self.config['model']
        model = MultiRibMPNN(
            node_dim=model_config['node_dim'],
            edge_dim=model_config['edge_dim'],
            hidden_dim=model_config['hidden_dim'],
            num_layers=model_config['num_layers'],
            dropout=model_config['dropout'],
            output_dim=model_config['output_dim']
        )
        return model

    def extract_design_number(self, filename: str) -> Tuple[Optional[int], str]:
        """
        从文件名中提取设计编号

        Args:
            filename: 文件名，如 "graph_123.pt" 或 "graph_000123.pt"

        Returns:
            (设计编号, 原始文件名) 如果无法提取编号，返回 (None, 原始文件名)
        """
        # 匹配模式：graph_后面跟数字，然后.pt
        pattern = r'graph_(\d+)\.pt$'
        match = re.search(pattern, filename)

        if match:
            number_str = match.group(1)
            try:
                # 转换为整数
                number = int(number_str)
                return number, filename
            except ValueError:
                return None, filename
        else:
            # 尝试其他可能的模式
            pattern2 = r'(\d+)\.pt$'
            match2 = re.search(pattern2, filename)
            if match2:
                number_str = match2.group(1)
                try:
                    number = int(number_str)
                    return number, filename
                except ValueError:
                    return None, filename

        return None, filename

    def calculate_rib_counts_from_design(self, design_vector: torch.Tensor) -> Dict[str, int]:
        """
        从设计向量计算筋条数目
        设计向量维度: [16] 或 [16*2] depending on format

        Args:
            design_vector: 设计向量（从图数据中提取）

        Returns:
            包含各种筋条数目的字典
        """
        if design_vector is None:
            return {'total_ribs': 0, 'type1_count': 0, 'type2_count': 0}

        # 如果设计向量是 [32] (16*2) 格式，重塑为 [16, 2]
        if len(design_vector) == 32:
            design_reshaped = design_vector.reshape(16, 2)
        else:
            design_reshaped = design_vector

        # 每个位置对应一条筋条，位置有筋条的条件是 type1=1 或 type2=1
        type1_ribs = 0
        type2_ribs = 0

        for i in range(16):
            if len(design_reshaped.shape) == 2 and design_reshaped.shape[1] == 2:
                # [16, 2] 格式
                if i < design_reshaped.shape[0]:
                    if design_reshaped[i, 0] == 1:
                        type1_ribs += 1
                    if design_reshaped[i, 1] == 1:
                        type2_ribs += 1
            else:
                # 扁平格式
                if i * 2 < len(design_reshaped):
                    if design_reshaped[i * 2] == 1:
                        type1_ribs += 1
                    if design_reshaped[i * 2 + 1] == 1:
                        type2_ribs += 1

        total_ribs = type1_ribs + type2_ribs

        return {
            'total_ribs': total_ribs,
            'type1_count': type1_ribs,
            'type2_count': type2_ribs
        }

    def load_graph_pt(self, pt_path: str) -> Data:
        """
        直接加载训练时保存的图数据文件 (.pt)

        Args:
            pt_path: .pt文件路径

        Returns:
            PyG Data对象
        """
        # 加载图数据
        graph_data = torch.load(pt_path, map_location='cpu', weights_only=False)

        # 处理边特征维度
        if 'edge_attr' in graph_data:
            edge_attr = graph_data['edge_attr']
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.unsqueeze(0)

            # 确保边特征维度为7
            if edge_attr.size(1) < 7:
                padding = torch.zeros((edge_attr.size(0), 7 - edge_attr.size(1)))
                edge_attr = torch.cat([edge_attr, padding], dim=1)
            elif edge_attr.size(1) > 7:
                edge_attr = edge_attr[:, :7]
        else:
            raise ValueError(f"Missing edge_attr in graph data: {pt_path}")

        # 创建Data对象
        data = Data(
            x=graph_data['x'].float() if 'x' in graph_data else None,
            edge_index=graph_data['edge_index'].long() if 'edge_index' in graph_data else None,
            edge_attr=edge_attr.float()
        )

        # 保存设计向量（如果有）
        if 'design_vector' in graph_data:
            data.design_vector = graph_data['design_vector']
        elif 'design' in graph_data:
            data.design_vector = graph_data['design']

        # 添加原始边特征
        data.raw_edge_attr = edge_attr.float()

        print(f"Loading graph: {Path(pt_path).name}")
        print(f"  Nodes: {data.num_nodes}")
        print(f"  Edges: {data.num_edges}")

        # 从设计向量计算实际筋条数
        if hasattr(data, 'design_vector'):
            rib_stats = self.calculate_rib_counts_from_design(data.design_vector)
            print(f"  Rib counts (from design matrix):")
            print(f"    Total ribs: {rib_stats['total_ribs']}")
            print(f"    Type 1: {rib_stats['type1_count']}")
            print(f"    Type 2: {rib_stats['type2_count']}")
            data.rib_stats = rib_stats
        else:
            # 如果没有设计向量，从边特征估算
            print(f"  Warning: No design_vector found, estimating from edge_attr")
            type1_count = (data.edge_attr[:, 6] == 1).sum().item() if data.edge_attr.shape[1] >= 7 else 0
            type2_count = (data.edge_attr[:, 6] == 2).sum().item() if data.edge_attr.shape[1] >= 7 else 0
            data.rib_stats = {
                'total_ribs': data.num_edges,
                'type1_count': type1_count,
                'type2_count': type2_count
            }

        return data

    def load_json_info(self, json_path: str) -> Dict[str, Any]:
        """
        加载JSON设计文件中的信息

        Args:
            json_path: JSON文件路径

        Returns:
            设计信息的字典
        """
        if not os.path.exists(json_path):
            return {}

        with open(json_path, 'r', encoding='utf-8') as f:
            design_data = json.load(f)

        info = {
            'panel_size_mm': design_data.get('panel_size_mm', 'N/A'),
            'num_ribs': design_data.get('num_edges', 0),
            'type1_count': design_data.get('rib_summary', {}).get('type_1_count', 0),
            'type2_count': design_data.get('rib_summary', {}).get('type_2_count', 0),
            'design_id': design_data.get('design_id', 'N/A'),
            'design_name': design_data.get('design_name', 'N/A')
        }

        return info

    def predict_single(self, data: Data) -> float:
        """
        预测单个设计的最大位移

        Args:
            data: PyG Data对象

        Returns:
            原始尺度的最大位移预测值
        """
        data = data.to(self.device)
        data.batch = torch.zeros(data.num_nodes, dtype=torch.long, device=self.device)

        with torch.no_grad():
            normalized_pred = self.model(data)

        if isinstance(normalized_pred, torch.Tensor):
            normalized_pred = normalized_pred.cpu().item()

        raw_prediction = normalized_pred * self.label_std + self.label_mean
        return raw_prediction

    def predict_from_pt(self, pt_path: str, json_path: Optional[str] = None) -> Dict[str, Any]:
        """
        从.pt文件预测

        Args:
            pt_path: .pt文件路径
            json_path: 对应的JSON文件路径（可选）

        Returns:
            包含预测结果的字典
        """
        # 加载图数据
        data = self.load_graph_pt(pt_path)

        # 预测
        max_disp = self.predict_single(data)

        # 获取设计信息
        design_info = {}
        if json_path and os.path.exists(json_path):
            design_info = self.load_json_info(json_path)
        else:
            possible_json = pt_path.replace('.pt', '.json')
            if os.path.exists(possible_json):
                design_info = self.load_json_info(possible_json)

        # 使用从设计向量计算的筋条统计
        rib_stats = getattr(data, 'rib_stats', {
            'total_ribs': data.num_edges,
            'type1_count': 0,
            'type2_count': 0
        })

        # 从文件名提取设计编号
        filename = Path(pt_path).name
        design_number, _ = self.extract_design_number(filename)

        result = {
            'design_file': filename,
            'design_number': design_number,  # 添加设计编号
            'design_id': design_info.get('design_id', Path(pt_path).stem),
            'predicted_max_displacement': float(max_disp),
            'normalized_prediction': float((max_disp - self.label_mean) / self.label_std),
            'design_parameters': {
                'panel_size_mm': design_info.get('panel_size_mm', 'N/A'),
                'num_ribs_corrected': rib_stats['total_ribs'],
                'raw_edges': data.num_edges,
                'type1_count_corrected': rib_stats['type1_count'],
                'type2_count_corrected': rib_stats['type2_count']
            },
            'model_info': {
                'label_mean': float(self.label_mean),
                'label_std': float(self.label_std)
            }
        }

        print(f"\nPrediction results:")
        print(f"  Design ID: {result['design_id']}")
        if design_number:
            print(f"  Design Number: {design_number:06d}")  # 显示为6位
        print(f"  Predicted displacement: {max_disp:.6f}")
        print(f"  Ribs (from design matrix): {rib_stats['total_ribs']} (Edges in graph: {data.num_edges})")
        print(f"  Type 1 ribs: {rib_stats['type1_count']}, Type 2 ribs: {rib_stats['type2_count']}")

        return result

    def predict_multiple_pt(self, pt_dir: str, pattern: str = "graph_*.pt",
                           max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        批量预测目录中的.pt文件

        Args:
            pt_dir: .pt文件目录
            pattern: 文件匹配模式
            max_samples: 最大预测样本数

        Returns:
            预测结果列表
        """
        start_time = time.time()

        pt_dir = Path(pt_dir)
        pt_files = sorted(list(pt_dir.glob(pattern)))

        if not pt_files:
            print(f"No .pt files found matching {pattern}")
            return []

        # 如果有max_samples限制，优先选择编号最小的文件
        if max_samples:
            # 提取每个文件的编号
            file_with_numbers = []
            for f in pt_files:
                number, _ = self.extract_design_number(f.name)
                if number is not None:
                    file_with_numbers.append((number, f))
                else:
                    file_with_numbers.append((float('inf'), f))  # 无法提取编号的文件放在最后

            # 按编号排序
            file_with_numbers.sort(key=lambda x: x[0])
            pt_files = [f for _, f in file_with_numbers[:max_samples]]

            # 显示文件范围
            if file_with_numbers and len(pt_files) > 0:
                first_num = file_with_numbers[0][0] if file_with_numbers[0][0] != float('inf') else 'unknown'
                last_num = file_with_numbers[min(max_samples-1, len(file_with_numbers)-1)][0]
                if isinstance(first_num, int) and isinstance(last_num, int):
                    print(f"Selected files from #{first_num:06d} to #{last_num:06d}")
        else:
            # 对所有文件按编号排序
            file_with_numbers = []
            for f in pt_files:
                number, _ = self.extract_design_number(f.name)
                file_with_numbers.append((number if number is not None else float('inf'), f))

            file_with_numbers.sort(key=lambda x: x[0])
            pt_files = [f for _, f in file_with_numbers]

            # 显示文件范围
            valid_numbers = [num for num, _ in file_with_numbers if num != float('inf')]
            if valid_numbers:
                print(f"Files sorted by design number: #{min(valid_numbers):06d} to #{max(valid_numbers):06d}")
            else:
                print("Files sorted by name (no design numbers found)")

        print(f"Found {len(pt_files)} .pt files")

        results = []
        for i, pt_file in enumerate(pt_files):
            try:
                print(f"\nProcessing {i+1}/{len(pt_files)}: {pt_file.name}")
                result = self.predict_from_pt(str(pt_file))
                results.append(result)
            except Exception as e:
                print(f"Error processing {pt_file}: {e}")
                continue

        # 计算总时间
        end_time = time.time()
        total_time = end_time - start_time
        avg_time_per_sample = total_time / len(results) if results else 0

        # Summary statistics
        if results:
            predictions = [r['predicted_max_displacement'] for r in results]
            rib_counts = [r['design_parameters']['num_ribs_corrected'] for r in results]
            design_numbers = [r.get('design_number') for r in results if r.get('design_number') is not None]

            print(f"\n{'='*60}")
            print("BATCH PREDICTION SUMMARY")
            print('='*60)
            print(f"  Samples processed: {len(results)}")
            if design_numbers:
                print(f"  Design number range: #{min(design_numbers):06d} - #{max(design_numbers):06d}")
            print(f"  Total prediction time: {total_time:.2f} seconds")
            print(f"  Average time per sample: {avg_time_per_sample:.4f} seconds")
            print(f"  Prediction range: {min(predictions):.6f} - {max(predictions):.6f}")
            print(f"  Mean: {np.mean(predictions):.6f}")
            print(f"  Std: {np.std(predictions):.6f}")
            print(f"  Median: {np.median(predictions):.6f}")
            print(f"\n  Rib counts :")
            print(f"    Range: {min(rib_counts)} - {max(rib_counts)}")
            print(f"    Mean: {np.mean(rib_counts):.1f}")

        return results

    def save_predictions(self, results: List[Dict[str, Any]], output_path: str) -> None:
        """
        保存预测结果到文件

        Args:
            results: 预测结果列表
            output_path: 输出文件路径（不含扩展名）
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 如果有design_number，按design_number排序
        sorted_results = sorted(results, key=lambda x: x.get('design_number', float('inf')) if x.get('design_number') is not None else float('inf'))

        # Save as JSON
        json_path = output_path.with_suffix('.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(sorted_results, f, indent=2, ensure_ascii=False)

        # Save as CSV
        try:
            import pandas as pd
            df_data = []
            for result in sorted_results:
                # 格式化设计编号为6位字符串
                design_num_str = f"{result.get('design_number', 0):06d}" if result.get('design_number') is not None else result['design_file']

                row = {
                    'design_number': design_num_str,  # 6位格式的编号
                    'design_id': result['design_id'],
                    'design_file': result['design_file'],
                    'predicted_max_displacement': result['predicted_max_displacement'],
                    'normalized_prediction': result['normalized_prediction'],
                    'panel_size_mm': result['design_parameters']['panel_size_mm'],
                    'num_ribs_corrected': result['design_parameters']['num_ribs_corrected'],
                    'raw_edges': result['design_parameters']['raw_edges'],
                    'type1_count_corrected': result['design_parameters']['type1_count_corrected'],
                    'type2_count_corrected': result['design_parameters']['type2_count_corrected']
                }
                df_data.append(row)

            df = pd.DataFrame(df_data)

            # 确保按design_number排序
            if 'design_number' in df.columns:
                df['design_number'] = df['design_number'].astype(str)
                df = df.sort_values('design_number')

            csv_path = output_path.with_suffix('.csv')
            df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f"\nPredictions saved:")
            print(f"  JSON: {json_path}")
            print(f"  CSV: {csv_path}")
            print(f"  Total designs: {len(df_data)}")
            if 'design_number' in df.columns:
                print(f"  Design number range: {df['design_number'].iloc[0]} - {df['design_number'].iloc[-1]}")

            # Plot predictions
            self._plot_predictions(df, output_path)
        except ImportError:
            print("pandas not installed, skipping CSV save and plots")

    def _plot_predictions(self, df, output_path: Path) -> None:
        """Plot prediction results (all labels in English) with Times New Roman font"""
        try:
            # 设置Times New Roman字体
            plt.rcParams['font.family'] = 'Times New Roman'
            plt.rcParams['mathtext.fontset'] = 'stix'

            plt.figure(figsize=(15, 5))

            # Prediction distribution
            plt.subplot(1, 3, 1)
            plt.hist(df['predicted_max_displacement'], bins=20, alpha=0.7, edgecolor='black')
            plt.xlabel('Critical Buckling Load (N)', fontname='Times New Roman', fontsize=12)
            plt.ylabel('Frequency', fontname='Times New Roman', fontsize=12)
            plt.title('Prediction Distribution', fontname='Times New Roman', fontsize=14)
            plt.grid(True, alpha=0.3)

            # Prediction vs Rib count (corrected)
            plt.subplot(1, 3, 2)
            plt.scatter(df['num_ribs_corrected'], df['predicted_max_displacement'],
                        alpha=0.6, s=30, c='gray', marker='o')
            plt.xlabel('Number of Ribs ', fontname='Times New Roman', fontsize=12)
            plt.ylabel('Predicted Buckling strength (N)', fontname='Times New Roman', fontsize=12)
            plt.title('Rib Count vs Prediction', fontname='Times New Roman', fontsize=14)
            plt.grid(True, alpha=0.3)

            # Type distribution - using different markers
            plt.subplot(1, 3, 3)
            if 'type1_count_corrected' in df.columns and 'type2_count_corrected' in df.columns:
                # Type 1 (青色) - 实心圆
                plt.scatter(df['type1_count_corrected'], df['predicted_max_displacement'],
                            alpha=0.5, c='#4ECDC4', s=60, marker='o',
                            label='Type 1', edgecolors='white', linewidth=0.5)

                # Type 2 (红色) - 空心圆
                plt.scatter(df['type2_count_corrected'], df['predicted_max_displacement'],
                            alpha=0.7, facecolors='none', edgecolors='#FF6B6B', s=80, marker='^',
                            label='Type 2', linewidth=1.5)

                plt.xlabel('Rib Type Count ', fontname='Times New Roman', fontsize=12)
                plt.ylabel('Critical Buckling Load (N)', fontname='Times New Roman', fontsize=12)
                plt.title('Rib Type Distribution', fontname='Times New Roman', fontsize=14)
                plt.legend(prop={'family': 'Times New Roman', 'size': 10},
                          frameon=True, fancybox=True, shadow=True)
                plt.grid(True, alpha=0.3)

            plt.tight_layout()
            plot_path = output_path.with_suffix('.png')
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  Plot: {plot_path}")
        except Exception as e:
            print(f"Error plotting: {e}")


def main():
    """Main function"""

    # Configuration
    config = {
        'paths': {
            'model_path': r"F:\wz_work\programs\2026_03\paper_example\GNN_stiff_2type\6000\outputs\best_model.pt",
            'pt_dir': r"F:\wz_work\programs\2026_03\paper_example\GNN_stiff_2type\new_20000\gnn_dataset",
            'output_dir': r"F:\wz_work\programs\2026_03\paper_example\GNN_stiff_2type\new_20000\predictions",
        },
        'prediction': {
            'max_samples': None,  # 设为None处理所有文件，或设数字限制数量
            'pattern': "graph_*.pt"
        }
    }

    print("=" * 60)
    print("STIFFENED PANEL PREDICTOR")
    print("=" * 60)
    print("Rib counting: Using design matrix (1 rib per design element)")
    print("Design numbering: 6-digit format (e.g., 000001)")
    print(f"Font: Times New Roman")

    # 记录总开始时间
    total_start_time = time.time()

    # Check model file
    if not os.path.exists(config['paths']['model_path']):
        print(f"Error: Model file not found: {config['paths']['model_path']}")
        return

    # Create predictor
    predictor = StiffenedPanelPredictor(
        model_path=config['paths']['model_path']
    )

    # Batch prediction
    results = predictor.predict_multiple_pt(
        pt_dir=config['paths']['pt_dir'],
        pattern=config['prediction']['pattern'],
        max_samples=config['prediction']['max_samples']
    )

    # Save results
    if results:
        output_path = Path(config['paths']['output_dir']) / "predictions"
        predictor.save_predictions(results, str(output_path))

        # 计算总运行时间
        total_end_time = time.time()
        total_runtime = total_end_time - total_start_time

        print(f"\n{'='*60}")
        print("🎉 PREDICTION COMPLETE!")
        print('='*60)
        print(f"Successfully predicted: {len(results)} designs")
        print(f"Total runtime: {total_runtime:.2f} seconds")
        print(f"Results saved to: {config['paths']['output_dir']}")
    else:
        print("\nNo predictions generated")


if __name__ == "__main__":
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    main()