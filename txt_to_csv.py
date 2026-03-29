import os
import csv
import re


def extract_values_to_csv(labels_folder, output_csv):
    """
    从文件夹中的所有txt文件提取数值并保存到CSV文件

    Args:
        labels_folder: labels文件夹的完整路径
        output_csv: 输出的CSV文件完整路径
    """

    # 检查文件夹是否存在
    if not os.path.exists(labels_folder):
        print(f"错误：找不到文件夹 {labels_folder}")
        return False

    # 准备数据
    data = []

    # 获取文件夹中所有txt文件并按数字编号排序
    txt_files = [f for f in os.listdir(labels_folder) if f.endswith('.txt') and f.startswith('graph_')]

    if not txt_files:
        print(f"警告：在 {labels_folder} 中没有找到graph_开头的txt文件")
        return False

    txt_files.sort(key=lambda x: int(re.findall(r'\d+', x)[0]))  # 按数字编号排序

    print(f"找到 {len(txt_files)} 个文件")

    for filename in txt_files:
        file_path = os.path.join(labels_folder, filename)

        try:
            with open(file_path, 'r') as file:
                content = file.read().strip()

                # 尝试提取数值
                try:
                    value = float(content)
                except ValueError:
                    # 如果文件包含"max_buckling_strength = 数值"这样的格式
                    match = re.search(r'[-+]?\d*\.?\d+', content)
                    if match:
                        value = float(match.group())
                    else:
                        print(f"警告：无法从文件 {filename} 中提取数值")
                        value = None

                # 提取文件编号
                file_number = int(re.findall(r'\d+', filename)[0])

                data.append({
                    'filename': filename,
                    'file_number': file_number,
                    'max_buckling_strength': value
                })

        except Exception as e:
            print(f"读取文件 {filename} 时出错：{e}")

    # 写入CSV文件
    if data:
        # 确保输出目录存在
        output_dir = os.path.dirname(output_csv)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)

        with open(output_csv, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['filename', 'file_number', 'max_buckling_strength']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            writer.writeheader()
            for row in data:
                writer.writerow(row)

        print(f"成功将 {len(data)} 个文件的数据保存到 {output_csv}")

        # 显示统计信息
        valid_values = [row['max_buckling_strength'] for row in data if row['max_buckling_strength'] is not None]
        print(f"有效数值个数：{len(valid_values)}")
        if valid_values:
            print(f"数值范围：{min(valid_values):.4f} - {max(valid_values):.4f}")

        # 显示前几行数据作为示例
        print("\n前5行数据示例：")
        for i, row in enumerate(data[:5]):
            print(f"  {row['filename']}: {row['max_buckling_strength']}")

        return True
    else:
        print("没有找到有效数据")
        return False


def main():
    # ===== 请在这里修改labels文件夹的路径 =====
    labels_folder = r'F:\wz_work\programs\2026_03\paper_example\GNN_stiff_2type\2400_u_shaped\gnn_dataset\labels'
    # ======================================

    # 自动设置输出路径为上一级文件夹
    parent_folder = os.path.dirname(labels_folder)  # 获取labels的上一级目录
    output_csv = os.path.join(parent_folder, 'max_buckling_strength.csv')

    print(f"输入文件夹：{labels_folder}")
    print(f"输出文件：{output_csv}")
    print("-" * 50)

    # 执行提取
    success = extract_values_to_csv(labels_folder, output_csv)

    if success:
        print("\n处理完成！")
    else:
        print("\n处理失败，请检查路径和文件。")


if __name__ == "__main__":
    main()