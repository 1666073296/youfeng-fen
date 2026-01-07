"""
数据集划分脚本 - 增强数据专用版
功能：
1. 只使用 youfengX_augmented 文件夹的数据
2. 支持去重（基于MD5哈希）
3. 数量验证（确保划分前后一致）
4. 按照 训练集:验证集:测试集 = 7:2:1 的比例划分
5. 详细的统计和验证
"""
import sys
import re
import hashlib
from pathlib import Path
import shutil
import random
from collections import defaultdict

# 导入配置文件
sys.path.append(str(Path(__file__).parent))
import config
from utils import check_dataset, get_dataset_stats, print_banner, print_success, print_error, print_warning


def natural_sort_key(text):
    """自然排序的key函数"""
    return [int(c) if c.isdigit() else c.lower()
            for c in re.split(r'(\d+)', text)]


def calculate_file_hash(file_path):
    """
    计算文件的MD5哈希值

    Args:
        file_path: 文件路径

    Returns:
        str: MD5哈希值
    """
    hash_md5 = hashlib.md5()
    try:
        with open(file_path, "rb") as f:
            # 分块读取，避免大文件占用过多内存
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except Exception as e:
        print(f"      ⚠️  无法计算哈希值: {file_path.name} - {e}")
        return None


def deduplicate_images(image_paths, class_name=""):
    """
    对图片列表进行去重

    Args:
        image_paths: 图片路径列表
        class_name: 类别名称（用于显示）

    Returns:
        (unique_images, duplicates): 去重后的图片列表和重复图片数量
    """
    if not image_paths:
        return [], 0

    hash_dict = {}
    unique_images = []
    duplicate_count = 0

    print(f"      🔍 正在去重 {class_name}...", end=" ")

    for img_path in image_paths:
        file_hash = calculate_file_hash(img_path)

        if file_hash is None:
            # 无法计算哈希值，跳过
            continue

        if file_hash in hash_dict:
            # 发现重复
            duplicate_count += 1
        else:
            # 新图片
            hash_dict[file_hash] = img_path
            unique_images.append(img_path)

    if duplicate_count > 0:
        print(f"发现 {duplicate_count} 张重复")
    else:
        print(f"无重复")

    return unique_images, duplicate_count


def find_augmented_images(source_base_dir, enable_dedup=True):
    """
    从youfeng文件夹中查找所有增强后的图片

    只扫描 youfengX_augmented 文件夹！

    Args:
        source_base_dir: youfeng 文件夹路径
        enable_dedup: 是否启用去重

    Returns:
        dict: {油封类型: {类别: [图片路径列表]}}
        dict: 去重统计信息
    """
    source_path = Path(source_base_dir)

    if not source_path.exists():
        print(f"❌ 源目录不存在: {source_base_dir}")
        return None, None

    print(f"📁 扫描目录: {source_path}")
    print(f"   模式: 只使用增强数据 (*_augmented)")

    # 支持的图片格式
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.JPG', '.JPEG', '.PNG'}

    # 存储结构: {油封类型: {类别: [图片路径]}}
    images_dict = {}
    dedup_summary = {}

    # 遍历所有 youfengX_augmented 文件夹
    augmented_folders = []
    for folder in sorted(source_path.iterdir()):
        if folder.is_dir() and folder.name.endswith('_augmented'):
            augmented_folders.append(folder)

    if not augmented_folders:
        print(f"\n❌ 未找到任何 *_augmented 文件夹")
        print(f"   请确保已运行数据增强脚本")
        return None, None

    print(f"\n✅ 找到 {len(augmented_folders)} 个增强数据集\n")

    for youfeng_dir in augmented_folders:
        dir_name = youfeng_dir.name

        # 提取油封类型名称（去掉 _augmented 后缀）
        youfeng_name = dir_name.replace('_augmented', '')

        print(f"{'='*80}")
        print(f"🔍 扫描 {dir_name} → {youfeng_name}")
        print(f"{'='*80}")

        # 查找 zheng 和 fan 文件夹
        zheng_dir = youfeng_dir / 'zheng'
        fan_dir = youfeng_dir / 'fan'

        classes = {}
        dedup_info = {}

        # 扫描正面图片
        if zheng_dir.exists():
            zheng_images = []
            for ext in image_extensions:
                zheng_images.extend(zheng_dir.glob(f'*{ext}'))

            print(f"   📂 正面: 原始 {len(zheng_images)} 张")

            if enable_dedup and zheng_images:
                unique_images, dup_count = deduplicate_images(zheng_images, "正面")
                classes['正面'] = unique_images
                dedup_info['正面'] = {
                    'original': len(zheng_images),
                    'unique': len(unique_images),
                    'duplicates': dup_count
                }
                print(f"      ✓ 去重后: {len(unique_images)} 张")
            else:
                classes['正面'] = zheng_images
                print(f"      ✓ 使用全部")
        else:
            print(f"   ⚠️  未找到 zheng 文件夹")

        # 扫描反面图片
        if fan_dir.exists():
            fan_images = []
            for ext in image_extensions:
                fan_images.extend(fan_dir.glob(f'*{ext}'))

            print(f"   📂 反面: 原始 {len(fan_images)} 张")

            if enable_dedup and fan_images:
                unique_images, dup_count = deduplicate_images(fan_images, "反面")
                classes['反面'] = unique_images
                dedup_info['反面'] = {
                    'original': len(fan_images),
                    'unique': len(unique_images),
                    'duplicates': dup_count
                }
                print(f"      ✓ 去重后: {len(unique_images)} 张")
            else:
                classes['反面'] = fan_images
                print(f"      ✓ 使用全部")
        else:
            print(f"   ⚠️  未找到 fan 文件夹")

        if classes:
            images_dict[youfeng_name] = classes
            dedup_summary[youfeng_name] = dedup_info

            total = sum(len(v) for v in classes.values())
            print(f"\n   ✅ {youfeng_name}: 共 {total} 张图片")
        else:
            print(f"\n   ⚠️  {youfeng_name}: 没有找到图片")

        print()

    return images_dict, dedup_summary


def split_and_copy_images(images_dict, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, selected_types=None):
    """
    划分数据集并复制到目标目录（带数量验证）

    Args:
        images_dict: {油封类型: {类别: [图片路径]}}
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        selected_types: 要处理的油封类型列表，None表示全部
    """
    print("\n" + "="*80)
    print("📊 开始划分数据集")
    print("="*80)

    total_copied = 0
    summary = {}

    # 过滤要处理的类型
    if selected_types:
        items_to_process = [(k, v) for k, v in images_dict.items() if k in selected_types]
    else:
        items_to_process = list(images_dict.items())

    for youfeng_type, classes in sorted(items_to_process, key=lambda x: natural_sort_key(x[0])):
        print(f"\n{'='*80}")
        print(f"🔹 处理 {youfeng_type}")
        print("="*80)

        # 创建目标目录
        target_base = config.DATASET_DIR / youfeng_type

        # 清空旧数据（可选）
        if target_base.exists():
            print(f"   ⚠️  目标目录已存在: {target_base}")
            response = input("   是否覆盖? (y/n, 默认n): ").strip().lower()
            if response not in ['y', 'yes', '是']:
                print(f"   ⏭️  跳过 {youfeng_type}")
                continue
            # 清空目录
            shutil.rmtree(target_base)

        type_stats = {'train': {}, 'val': {}, 'test': {}}

        # 记录原始数量
        original_counts = {}

        for class_name, image_paths in classes.items():
            if not image_paths:
                print(f"   ⚠️  {class_name}: 没有图片")
                continue

            original_counts[class_name] = len(image_paths)

            # 打乱图片顺序
            image_paths_list = list(image_paths)
            random.shuffle(image_paths_list)

            total = len(image_paths_list)
            train_count = int(total * train_ratio)
            val_count = int(total * val_ratio)

            # 划分数据集
            train_images = image_paths_list[:train_count]
            val_images = image_paths_list[train_count:train_count + val_count]
            test_images = image_paths_list[train_count + val_count:]

            print(f"\n   📂 {class_name}: 总计 {total} 张")
            print(f"      - 训练集: {len(train_images)} 张 ({len(train_images)/total*100:.1f}%)")
            print(f"      - 验证集: {len(val_images)} 张 ({len(val_images)/total*100:.1f}%)")
            print(f"      - 测试集: {len(test_images)} 张 ({len(test_images)/total*100:.1f}%)")

            # 复制文件
            splits = {
                'train': train_images,
                'val': val_images,
                'test': test_images
            }

            copied_count = 0

            for split_name, split_images in splits.items():
                if not split_images:
                    continue

                target_dir = target_base / split_name / class_name
                target_dir.mkdir(parents=True, exist_ok=True)

                print(f"      ⏳ 正在复制 {split_name} 集...", end=" ")

                for idx, img_path in enumerate(split_images, 1):
                    # 生成新文件名，保留原始扩展名
                    new_name = f"{youfeng_type}_{class_name}_{split_name}_{idx:04d}{img_path.suffix}"
                    target_path = target_dir / new_name

                    # 复制文件
                    try:
                        shutil.copy2(img_path, target_path)
                        total_copied += 1
                        copied_count += 1
                    except Exception as e:
                        print(f"\n         ❌ 复制失败: {img_path.name} - {e}")

                print("✅")

                # 记录统计
                type_stats[split_name][class_name] = len(split_images)

            # 验证数量
            if copied_count != total:
                print(f"      ⚠️  数量不匹配: 预期 {total} 张, 实际复制 {copied_count} 张")

        # 验证总数
        total_original = sum(original_counts.values())
        total_split = sum(sum(counts.values()) for counts in type_stats.values())

        print(f"\n   📊 数量验证:")
        print(f"      源文件夹: {total_original} 张")
        print(f"      划分后: {total_split} 张")

        if total_original == total_split:
            print(f"      ✅ 数量一致")
        else:
            diff = total_original - total_split
            print(f"      ⚠️  数量不一致，差异: {diff} 张")

        summary[youfeng_type] = {
            'stats': type_stats,
            'original_total': total_original,
            'split_total': total_split,
            'original_counts': original_counts
        }

        print(f"\n   ✅ {youfeng_type} 完成！")
        print(f"   📁 保存位置: {target_base}")

    print("\n" + "="*80)
    print(f"✅ 数据集划分完成！共复制 {total_copied} 张图片")
    print("="*80)

    return summary


def verify_dataset(youfeng_types):
    """验证划分后的数据集"""
    print("\n" + "="*80)
    print("🔍 验证数据集")
    print("="*80)

    all_valid = True

    for youfeng_type in sorted(youfeng_types, key=natural_sort_key):
        dataset_path = config.DATASET_DIR / youfeng_type

        if not dataset_path.exists():
            print(f"\n❌ {youfeng_type}: 目录不存在")
            all_valid = False
            continue

        is_valid, message = check_dataset(dataset_path)

        if is_valid:
            print(f"\n✅ {youfeng_type}: {message}")
            stats = get_dataset_stats(dataset_path)
            for split, counts in stats.items():
                total = sum(counts.values())
                正面 = counts.get('正面', 0)
                反面 = counts.get('反面', 0)
                print(f"   {split:5s}: {total:4d} 张 (正面:{正面:3d}, 反面:{反面:3d})")
        else:
            print(f"\n❌ {youfeng_type}: {message}")
            all_valid = False

    return all_valid


def select_youfeng_types(images_dict):
    """让用户选择要处理的油封类型"""
    print("\n" + "="*80)
    print("📋 选择要处理的油封类型")
    print("="*80)

    available_types = sorted(images_dict.keys(), key=natural_sort_key)

    print("\n可用的油封类型:")
    for idx, youfeng_type in enumerate(available_types, 1):
        classes = images_dict[youfeng_type]
        正面_count = len(classes.get('正面', []))
        反面_count = len(classes.get('反面', []))
        total = 正面_count + 反面_count
        print(f"   {idx:2d}. {youfeng_type:15s} - {total:4d} 张 (正面:{正面_count:3d}, 反面:{反面_count:3d})")

    print("\n💡 提示:")
    print("   0. 全部处理")
    print("   1,2,3 - 选择特定类型")
    print("   1-5 - 选择范围")

    choice = input("\n请选择 (例如: 0 或 1,3,5 或 1-5): ").strip()

    if choice == '0':
        return None  # 处理全部

    try:
        selected = []
        for part in choice.replace(',', ' ').split():
            part = part.strip()
            if '-' in part:
                # 范围
                start, end = map(int, part.split('-'))
                for i in range(start, end + 1):
                    if 1 <= i <= len(available_types):
                        selected.append(available_types[i - 1])
            else:
                # 单个
                i = int(part)
                if 1 <= i <= len(available_types):
                    selected.append(available_types[i - 1])

        if selected:
            print(f"\n✅ 已选择 {len(selected)} 个类型:")
            for t in selected:
                print(f"   • {t}")
            return selected
        else:
            print("\n❌ 未选择任何类型，将处理全部")
            return None

    except Exception as e:
        print(f"❌ 输入错误: {e}，将处理全部")
        return None


def main():
    """主函数"""
    print("="*80)
    print("🎯 数据集划分工具 - 增强数据专用版")
    print("="*80)
    print("\n📌 说明:")
    print("   • 只使用 *_augmented 文件夹的数据")
    print("   • 自动去重（基于MD5哈希）")
    print("   • 数量验证（确保划分前后一致）")

    # 1. 获取源目录（使用config中的SOURCE_DIR）
    print(f"\n📁 源目录: {config.SOURCE_DIR}")
    print(f"   (配置文件中定义的路径)")

    use_default = input("\n使用默认路径? (y/n, 默认y): ").strip().lower()

    if use_default in ['n', 'no', '否']:
        print("\n📁 请输入包含增强数据的文件夹路径:")
        print(f"   示例: {config.SOURCE_DIR}")
        source_dir = input("\n源目录路径: ").strip().strip('"')

        if not source_dir:
            source_dir = str(config.SOURCE_DIR)
    else:
        source_dir = str(config.SOURCE_DIR)

    source_path = Path(source_dir)

    if not source_path.exists():
        print(f"\n❌ 错误: 目录不存在: {source_dir}")
        print(f"\n💡 提示:")
        print(f"   1. 确保路径正确")
        print(f"   2. 确保 youfeng 文件夹存在")
        print(f"   3. 当前配置的源目录: {config.SOURCE_DIR}")
        return

    # 1.5 询问是否启用去重
    print("\n🔍 图片去重:")
    print("   去重会基于文件内容的MD5哈希值，确保没有完全相同的图片")
    enable_dedup_input = input("\n是否启用去重? (y/n, 默认y): ").strip().lower()
    enable_dedup = enable_dedup_input not in ['n', 'no', '否']

    # 2. 查找增强图片
    print(f"\n🔍 正在扫描增强数据...")
    images_dict, dedup_summary = find_augmented_images(source_dir, enable_dedup)

    if not images_dict:
        print("\n❌ 没有找到增强数据")
        print("\n💡 提示:")
        print("   1. 确保已运行数据增强脚本")
        print("   2. 确保存在 youfengX_augmented 文件夹")
        print(f"   3. 检查路径: {source_dir}")
        return

    # 3. 显示统计信息
    print("\n" + "="*80)
    print("📊 增强数据集统计")
    print("="*80)

    total_images = 0
    total_removed = 0

    for youfeng_type in sorted(images_dict.keys(), key=natural_sort_key):
        classes = images_dict[youfeng_type]
        正面_count = len(classes.get('正面', []))
        反面_count = len(classes.get('反面', []))
        type_total = 正面_count + 反面_count
        total_images += type_total

        print(f"\n{youfeng_type:15s}: {type_total:4d} 张")
        print(f"  - 正面: {正面_count:3d} 张")
        print(f"  - 反面: {反面_count:3d} 张")

        # 显示去重信息
        if enable_dedup and youfeng_type in dedup_summary:
            dedup_info = dedup_summary[youfeng_type]
            for class_name in ['正面', '反面']:
                if class_name in dedup_info:
                    info = dedup_info[class_name]
                    if info['duplicates'] > 0:
                        print(f"    └─ {class_name}去重: 移除 {info['duplicates']} 张")
                        total_removed += info['duplicates']

    print(f"\n{'='*80}")
    print(f"总计: {total_images} 张图片，{len(images_dict)} 个油封类型")
    if enable_dedup and total_removed > 0:
        print(f"去重: 移除 {total_removed} 张重复图片")
    print("="*80)

    # 4. 选择要处理的类型
    selected_types = select_youfeng_types(images_dict)

    if not selected_types:
        print(f"\n✅ 将处理全部 {len(images_dict)} 个类型")

    # 5. 确认划分比例
    print("\n📐 数据集划分比例:")
    print("   默认: 训练集 70% | 验证集 20% | 测试集 10%")

    use_default = input("\n使用默认比例? (y/n, 默认y): ").strip().lower()

    if use_default in ['n', 'no', '否']:
        try:
            train_ratio = float(input("训练集比例 (0-1): "))
            val_ratio = float(input("验证集比例 (0-1): "))
            test_ratio = float(input("测试集比例 (0-1): "))

            if abs(train_ratio + val_ratio + test_ratio - 1.0) > 0.01:
                print("❌ 错误: 比例之和必须等于1")
                return
        except ValueError:
            print("❌ 错误: 请输入有效的数字")
            return
    else:
        train_ratio, val_ratio, test_ratio = 0.7, 0.2, 0.1

    # 6. 显示目标目录
    print(f"\n📁 目标目录: {config.DATASET_DIR}")
    print(f"\n结构预览:")
    print(f"   {config.DATASET_DIR}/")
    types_to_show = selected_types[:3] if selected_types else list(images_dict.keys())[:3]
    for t in types_to_show:
        print(f"   ├── {t}/")
        print(f"   │   ├── train/")
        print(f"   │   │   ├── 正面/")
        print(f"   │   │   └── 反面/")
        print(f"   │   ├── val/")
        print(f"   │   └── test/")
    if (selected_types and len(selected_types) > 3) or (not selected_types and len(images_dict) > 3):
        remaining = len(selected_types) - 3 if selected_types else len(images_dict) - 3
        print(f"   └── ... (还有 {remaining} 个)")

    # 7. 确认执行
    confirm = input("\n确认开始划分? (y/n): ").strip().lower()

    if confirm not in ['y', 'yes', '是']:
        print("❌ 已取消")
        return

    # 8. 执行划分
    summary = split_and_copy_images(images_dict, train_ratio, val_ratio, test_ratio, selected_types)

    # 9. 验证结果
    types_to_verify = selected_types if selected_types else list(images_dict.keys())
    verify_dataset(types_to_verify)

    # 10. 保存统计报告
    report_path = config.LOG_DIR / 'dataset_split_report.txt'
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("数据集划分报告 - 增强数据\n")
        f.write("="*80 + "\n\n")
        f.write(f"源目录: {source_dir}\n")
        f.write(f"目标目录: {config.DATASET_DIR}\n")
        f.write(f"数据类型: 增强数据 (*_augmented)\n")
        f.write(f"去重: {'启用' if enable_dedup else '禁用'}\n")
        f.write(f"划分比例: 训练集 {train_ratio*100:.0f}% | 验证集 {val_ratio*100:.0f}% | 测试集 {test_ratio*100:.0f}%\n")
        f.write("\n" + "="*80 + "\n\n")

        for youfeng_type in sorted(summary.keys(), key=natural_sort_key):
            info = summary[youfeng_type]
            stats = info['stats']
            f.write(f"\n{youfeng_type}:\n")
            f.write(f"  源文件夹: {info['original_total']} 张\n")
            f.write(f"  划分后: {info['split_total']} 张\n")

            # 去重信息
            if enable_dedup and youfeng_type in dedup_summary:
                dedup_info = dedup_summary[youfeng_type]
                for class_name in ['正面', '反面']:
                    if class_name in dedup_info:
                        d_info = dedup_info[class_name]
                        if d_info['duplicates'] > 0:
                            f.write(f"  去重 ({class_name}): 原始 {d_info['original']} 张, 去重后 {d_info['unique']} 张, 移除 {d_info['duplicates']} 张\n")

            f.write("\n")
            for split, counts in stats.items():
                total = sum(counts.values())
                f.write(f"  {split}: {total} 张\n")
                for class_name, count in counts.items():
                    f.write(f"    - {class_name}: {count} 张\n")

    print(f"\n📄 统计报告已保存: {report_path}")

    print("\n" + "="*80)
    print("✅ 全部完成！")
    print("="*80)
    print("\n💡 下一步:")
    print("   1. 训练单个模型: python train/train_single.py youfeng1")
    print("   2. 批量训练: python train/train_batch.py")
    print("   3. 测试模型: python train/test_model_accuracy.py youfeng1")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ 用户中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()