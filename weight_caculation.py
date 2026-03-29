import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm


class WeightCalculator:
    """筋板设计重量计算器"""

    def __init__(self, panel_size=110.0):
        self.panel_size = panel_size
        self.grid_size = 5

        # 筋条参数
        self.rib_params = {
            1: {"width": 2.0, "height": 3.0, "cross_section": 6.0},
            2: {"width": 2.0, "height": 9.0, "cross_section": 18.0}
        }

        # 铝的密度 (g/mm³)
        self.aluminum_density = 2.7e-3

        # 斜筋配对映射
        self.diagA_map = {
            0: [(0, 0, 4, 4)],
            1: [(0, 1, 3, 4), (3, 0, 4, 1)],
            2: [(0, 2, 2, 4), (2, 0, 4, 2)],
            3: [(0, 3, 1, 4), (1, 0, 4, 3)],
        }

        self.diagB_map = {
            0: [(0, 4, 4, 0)],
            1: [(0, 3, 3, 0), (3, 4, 4, 3)],
            2: [(0, 2, 2, 0), (2, 4, 4, 2)],
            3: [(0, 1, 1, 0), (1, 4, 4, 1)],
        }

    def calculate_rib_weight(self, rib_type, length_mm):
        """计算单个筋条的重量"""
        cross_section = self.rib_params[rib_type]["cross_section"]
        return cross_section * length_mm * self.aluminum_density

    def calculate_total_weight(self, design_tensor):
        """计算设计的总体重量"""
        total_weight = 0.0

        # 横竖筋长度
        horizontal_length = self.panel_size
        vertical_length = self.panel_size
        diagonal_length = np.sqrt(2) * self.panel_size

        # 统计各种筋条的数量和重量
        # 水平筋条
        for pos_idx in range(4):
            if design_tensor[0, pos_idx, 0] == 1:
                total_weight += self.calculate_rib_weight(1, horizontal_length)
            elif design_tensor[0, pos_idx, 1] == 1:
                total_weight += self.calculate_rib_weight(2, horizontal_length)

        # 垂直筋条
        for pos_idx in range(4):
            if design_tensor[1, pos_idx, 0] == 1:
                total_weight += self.calculate_rib_weight(1, vertical_length)
            elif design_tensor[1, pos_idx, 1] == 1:
                total_weight += self.calculate_rib_weight(2, vertical_length)

        # 对角线A
        for pos_idx in range(4):
            if design_tensor[2, pos_idx, 0] == 1:
                if pos_idx == 0:  # 主对角线：1条
                    total_weight += self.calculate_rib_weight(1, diagonal_length)
                else:  # 副对角线：2条
                    total_weight +=  self.calculate_rib_weight(1, diagonal_length)
            elif design_tensor[2, pos_idx, 1] == 1:
                if pos_idx == 0:
                    total_weight += self.calculate_rib_weight(2, diagonal_length)
                else:
                    total_weight +=  self.calculate_rib_weight(2, diagonal_length)

        # 对角线B
        for pos_idx in range(4):
            if design_tensor[3, pos_idx, 0] == 1:
                if pos_idx == 0:
                    total_weight += self.calculate_rib_weight(1, diagonal_length)
                else:
                    total_weight +=  self.calculate_rib_weight(1, diagonal_length)
            elif design_tensor[3, pos_idx, 1] == 1:
                if pos_idx == 0:
                    total_weight += self.calculate_rib_weight(2, diagonal_length)
                else:
                    total_weight +=  self.calculate_rib_weight(2, diagonal_length)

        return total_weight

    def _reconstruct_design_from_graph(self, graph_data):
        """从图数据重建设计向量"""
        design_tensor = np.zeros((4, 4, 2))

        if 'edge_attr' in graph_data:
            edge_attr = graph_data['edge_attr']
            if torch.is_tensor(edge_attr):
                edge_attr = edge_attr.numpy()

            for i in range(edge_attr.shape[0]):
                attr = edge_attr[i]

                # 假设边属性格式: [is_H, is_V, is_DA, is_DB, length, pos_idx, rib_type]
                if len(attr) >= 7:
                    is_H, is_V, is_DA, is_DB, length, pos_idx, rib_type = attr[:7]

                    # 确定方向
                    if is_H > 0.5:
                        dir_idx = 0
                    elif is_V > 0.5:
                        dir_idx = 1
                    elif is_DA > 0.5:
                        dir_idx = 2
                    elif is_DB > 0.5:
                        dir_idx = 3
                    else:
                        continue

                    pos_idx_int = int(round(pos_idx))
                    pos_idx_int = max(0, min(3, pos_idx_int))

                    rib_type_int = int(round(rib_type))
                    rib_type_int = 1 if rib_type_int == 1 else 2

                    if rib_type_int == 1:
                        design_tensor[dir_idx, pos_idx_int, 0] = 1
                    else:
                        design_tensor[dir_idx, pos_idx_int, 1] = 1

        return design_tensor

    def _extract_design_from_data(self, data):
        """从数据中提取设计张量"""
        # 格式1: 直接包含design_vector
        if 'design_vector' in data:
            design_vector = data['design_vector']
            if torch.is_tensor(design_vector):
                design_vector = design_vector.numpy()
            if design_vector.shape[0] == 32:
                return design_vector.reshape(4, 4, 2)

        # 格式2: 图数据
        if 'edge_attr' in data:
            return self._reconstruct_design_from_graph(data)

        # 格式3: 直接是设计数组
        if isinstance(data, np.ndarray) and data.size == 32:
            return data.reshape(4, 4, 2)

        # 格式4: 元组格式 (name, design_array)
        if isinstance(data, tuple) and len(data) == 2:
            if isinstance(data[1], np.ndarray) and data[1].size == 32:
                return data[1].reshape(4, 4, 2)

        return None

    def calculate_weight_for_pt_file(self, pt_file_path):
        """计算单个.pt文件的重量"""
        try:
            # 加载文件
            data = torch.load(pt_file_path, map_location='cpu')

            # 提取设计张量
            design_tensor = self._extract_design_from_data(data)

            if design_tensor is None:
                print(f"警告: 无法从 {pt_file_path.name} 提取设计数据")
                return None

            # 计算重量
            weight = self.calculate_total_weight(design_tensor)

            return weight

        except Exception as e:
            print(f"错误: 处理 {pt_file_path.name} 时出错: {e}")
            return None

    def process_dataset(self, dataset_path, output_dir):
        """处理整个数据集，保存重量标签"""
        print("=" * 60)
        print("筋板设计重量计算器")
        print("=" * 60)

        dataset_path = Path(dataset_path)
        output_dir = Path(output_dir)

        if not dataset_path.exists():
            print(f"错误: 数据集路径不存在: {dataset_path}")
            return

        # 确保输出目录存在
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"重量标签将保存到: {output_dir}")

        # 统计信息
        total_files = 0
        processed_files = 0
        failed_files = 0

        weights = []

        # 查找所有.pt文件
        pt_files = list(dataset_path.rglob("*.pt"))
        print(f"找到 {len(pt_files)} 个.pt文件")

        if len(pt_files) == 0:
            print("错误: 未找到任何.pt文件")
            return

        # 处理每个文件
        for pt_file in tqdm(pt_files, desc="计算重量"):
            total_files += 1

            # 计算重量
            weight = self.calculate_weight_for_pt_file(pt_file)

            if weight is not None:
                processed_files += 1
                weights.append(weight)

                # 生成输出文件名
                # 保持相同的相对路径结构
                if dataset_path.is_file():
                    rel_path = pt_file.parent.relative_to(dataset_path.parent)
                else:
                    rel_path = pt_file.relative_to(dataset_path.parent)

                # 创建对应的txt文件名
                txt_filename = pt_file.stem + ".txt"
                txt_path = output_dir / rel_path.parent / txt_filename
                txt_path.parent.mkdir(parents=True, exist_ok=True)

                # 保存重量到txt文件
                with open(txt_path, 'w') as f:
                    # f.write(f"设计文件: {pt_file.name}\n")
                    f.write(f" {weight:.6f} ")
                    # f.write(f"重量(克): {weight:.2f} g\n")

            else:
                failed_files += 1

        # 打印统计信息
        print("\n" + "=" * 60)
        print("处理完成!")
        print("=" * 60)
        print(f"总文件数: {total_files}")
        print(f"成功处理: {processed_files}")
        print(f"失败文件: {failed_files}")

        if weights:
            weights_array = np.array(weights)
            print(f"\n重量统计:")
            print(f"最小值: {weights_array.min():.2f} g")
            print(f"最大值: {weights_array.max():.2f} g")
            print(f"平均值: {weights_array.mean():.2f} g")
            print(f"标准差: {weights_array.std():.2f} g")
            print(f"中位数: {np.median(weights_array):.2f} g")

            # 保存统计信息
            stats_path = output_dir / "weight_statistics.txt"
            with open(stats_path, 'w') as f:
                f.write("重量统计信息\n")
                f.write("=" * 40 + "\n\n")
                f.write(f"总设计数: {len(weights)}\n")
                f.write(f"重量范围: {weights_array.min():.2f} ~ {weights_array.max():.2f} g\n")
                f.write(f"平均重量: {weights_array.mean():.2f} g\n")
                f.write(f"重量标准差: {weights_array.std():.2f} g\n")
                f.write(f"重量中位数: {np.median(weights_array):.2f} g\n\n")

                # 分位数
                f.write("分位数统计:\n")
                for q in [0.1, 0.25, 0.5, 0.75, 0.9]:
                    f.write(f"{int(q * 100)}%分位数: {np.percentile(weights_array, q * 100):.2f} g\n")

                # 重量分布
                f.write("\n重量分布:\n")
                hist, bins = np.histogram(weights_array, bins=10)
                for i in range(len(hist)):
                    f.write(f"{bins[i]:.1f}-{bins[i + 1]:.1f} g: {hist[i]} 个 ({hist[i] / len(weights) * 100:.1f}%)\n")

            print(f"\n统计信息保存到: {stats_path}")

            # 绘制重量分布图
            import matplotlib.pyplot as plt
            plt.figure(figsize=(10, 6))

            plt.subplot(1, 2, 1)
            plt.hist(weights_array, bins=20, edgecolor='black', alpha=0.7)
            plt.xlabel('重量 (g)')
            plt.ylabel('数量')
            plt.title('重量分布直方图')
            plt.grid(True, alpha=0.3)

            plt.subplot(1, 2, 2)
            plt.boxplot(weights_array, vert=False)
            plt.xlabel('重量 (g)')
            plt.title('重量箱线图')
            plt.grid(True, alpha=0.3)

            plt.tight_layout()

            # 保存分布图
            plot_path = output_dir / "weight_distribution.png"
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            print(f"重量分布图保存到: {plot_path}")

            plt.close()

        return weights


def main():
    """主程序"""
    # 配置路径
    dataset_path = r"F:\wz_work\programs\2025_12\GNN_stiff_2type\output\gnn_dataset"
    output_dir = r"F:\wz_work\programs\2025_12\GNN_stiff_2type\output\weight_labels"

    # 创建重量计算器
    calculator = WeightCalculator()

    # 处理数据集
    weights = calculator.process_dataset(dataset_path, output_dir)

    # 如果需要，可以进一步处理重量数据
    if weights:
        print("\n重量计算完成！")

        # 示例：生成一些常用重量目标
        if len(weights) > 0:
            weights_array = np.array(weights)
            print("\n推荐的目标重量值:")
            print(f"1. 最轻: {weights_array.min():.1f} g")
            print(f"2. 10%分位数: {np.percentile(weights_array, 10):.1f} g")
            print(f"3. 25%分位数: {np.percentile(weights_array, 25):.1f} g")
            print(f"4. 中位数: {np.percentile(weights_array, 50):.1f} g")
            print(f"5. 75%分位数: {np.percentile(weights_array, 75):.1f} g")
            print(f"6. 90%分位数: {np.percentile(weights_array, 90):.1f} g")
            print(f"7. 最重: {weights_array.max():.1f} g")


def test_single_file():
    """测试单个文件"""
    test_file = r"F:\wz_work\programs\2025_12\GNN_stiff_2type\output\gnn_dataset\design_0000.pt"

    calculator = WeightCalculator()

    print(f"测试文件: {test_file}")

    weight = calculator.calculate_weight_for_pt_file(Path(test_file))

    if weight is not None:
        print(f"重量: {weight:.2f} g")
    else:
        print("计算失败")


if __name__ == "__main__":
    # 运行主程序
    main()

    # 或者测试单个文件
    # test_single_file()