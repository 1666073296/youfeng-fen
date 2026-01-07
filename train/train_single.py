"""
单模型训练脚本 - 高准确率版
支持三种训练模式：fast、balanced、accurate
"""
import sys
from pathlib import Path
from ultralytics import YOLO
from datetime import datetime
import matplotlib.pyplot as plt
import torch

# 配置matplotlib中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 导入配置和工具
sys.path.append(str(Path(__file__).parent))
import config
from utils import (
    check_dataset,
    get_dataset_stats,
    save_training_log,
    print_banner,
    print_success,
    print_error,
    print_warning,
    print_info
)


def get_optimal_batch_size():
    """根据GPU显存自动计算最优batch size"""
    if not torch.cuda.is_available():
        return 16

    gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

    if gpu_memory >= 24:
        return 64
    elif gpu_memory >= 16:
        return 48
    elif gpu_memory >= 12:
        return 32
    elif gpu_memory >= 8:
        return 24
    elif gpu_memory >= 6:
        return 16
    else:
        return 12


def get_optimal_workers():
    """根据CPU核心数自动计算最优workers数量"""
    import os
    cpu_count = os.cpu_count() or 4
    # 保守一点，避免占用过多资源
    return max(2, min(cpu_count * 3 // 4, 8))


def train_single_model(youfeng_type, custom_config=None, mode='balanced'):
    """
    训练单个油封类型的分类模型（高准确率版）

    Args:
        youfeng_type: 油封类型名称
        custom_config: 自定义训练配置
        mode: 训练模式
            - 'fast': 快速模式（5-8分钟，准确率95-97%）
            - 'balanced': 平衡模式（10-15分钟，准确率98-99%）推荐
            - 'accurate': 高精度模式（20-30分钟，准确率99%+）
    """
    print_banner(f"🚀 开始训练 {youfeng_type} 油封正反面分类模型")
    print(f"   训练模式: {mode.upper()}")

    # 1. 检查数据集
    dataset_path = config.DATASET_DIR / youfeng_type

    if not dataset_path.exists():
        print_error(f"数据集目录不存在: {dataset_path}")
        print("\n💡 提示:")
        print(f"   1. 确保已运行数据集划分脚本")
        print(f"   2. 数据集应该在: {config.DATASET_DIR}")
        print(f"   3. 运行: python train/split_dataset.py")
        return False

    is_valid, message = check_dataset(dataset_path)

    if not is_valid:
        print_error(message)
        print(f"\n💡 提示: 请确保数据集结构如下:")
        print(f"   {dataset_path}/")
        print(f"   ├── train/")
        print(f"   │   ├── 正面/")
        print(f"   │   └── 反面/")
        print(f"   └── val/")
        print(f"       ├── 正面/")
        print(f"       └── 反面/")
        return False

    print_success(message)

    # 2. 显示数据集统计
    stats = get_dataset_stats(dataset_path)
    print("\n📊 数据集统计:")
    total_train = 0
    total_val = 0
    for split, counts in stats.items():
        total = sum(counts.values())
        if split == 'train':
            total_train = total
        elif split == 'val':
            total_val = total
        print(f"  {split}: 共 {total} 张")
        for class_name, count in counts.items():
            print(f"    - {class_name}: {count} 张")

    # 检查数据集大小
    if total_train < 100:
        print_warning(f"训练集样本太少 ({total_train} 张)，建议至少 200 张")
        print(f"   提示: 运行数据增强脚本增加样本数量")
        print(f"   命令: python train/augment_dataset.py")

    # 3. 根据模式配置训练参数
    optimal_batch = get_optimal_batch_size()
    optimal_workers = get_optimal_workers()

    if mode == 'fast':
        # 快速模式：速度优先
        config_preset = {
            'model': 'yolov8n-cls.pt',
            'epochs': 50,
            'batch': optimal_batch,
            'imgsz': 224,
            'patience': 20,
            'lr0': 0.001,
            'lrf': 0.01,
            'optimizer': 'AdamW',
            'weight_decay': 0.0005,
            'warmup_epochs': 3,
            'cache': True,
            'amp': True,
        }
    elif mode == 'balanced':
        # 平衡模式：速度与准确率平衡（推荐）
        config_preset = {
            'model': 'yolov8s-cls.pt',  # 使用small模型
            'epochs': 100,
            'batch': optimal_batch // 2,  # 减小batch size提高准确率
            'imgsz': 224,
            'patience': 30,
            'lr0': 0.0005,  # 更小的学习率
            'lrf': 0.001,
            'optimizer': 'AdamW',
            'weight_decay': 0.0005,
            'warmup_epochs': 5,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            'cache': True,
            'amp': True,
            'dropout': 0.2,  # 添加dropout防止过拟合
        }
    else:  # accurate
        # 高精度模式：准确率优先
        config_preset = {
            'model': 'yolov8m-cls.pt',  # 使用medium模型
            'epochs': 150,
            'batch': optimal_batch // 2,
            'imgsz': 256,  # 更大的图片尺寸
            'patience': 50,
            'lr0': 0.0003,  # 更小的学习率
            'lrf': 0.0001,
            'optimizer': 'AdamW',
            'weight_decay': 0.0005,
            'warmup_epochs': 10,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.05,
            'cache': True,
            'amp': True,
            'dropout': 0.3,
            'label_smoothing': 0.1,  # 标签平滑
        }

    # 基础配置
    train_config = {
        'device': 0,
        'workers': optimal_workers,
        'save_period': -1,
        'momentum': 0.937,
        'close_mosaic': 10,
    }

    train_config.update(config_preset)

    if custom_config:
        train_config.update(custom_config)

    # 4. 创建模型保存目录
    model_save_dir = config.MODEL_DIR / youfeng_type
    model_save_dir.mkdir(parents=True, exist_ok=True)

    # 5. 检查GPU
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"\n🎮 GPU信息:")
        print(f"  - 设备: {gpu_name}")
        print(f"  - 显存: {gpu_memory:.1f} GB")
        print(f"  - CUDA版本: {torch.version.cuda}")

        # 显存警告
        if gpu_memory < 4:
            print_warning("显存不足4GB，可能会出现OOM错误")
            print("   建议: 减小 batch size 或使用更小的模型")
    else:
        print_warning("未检测到GPU，将使用CPU训练（速度较慢）")
        train_config['device'] = 'cpu'

    # 6. 加载模型
    print(f"\n📦 加载预训练模型: {train_config['model']}")
    try:
        model = YOLO(train_config['model'])
        print_success("模型加载成功")
    except Exception as e:
        print_error(f"模型加载失败: {e}")
        print("\n💡 提示:")
        print("   1. 确保已安装 ultralytics")
        print("   2. 首次运行会自动下载预训练模型")
        print("   3. 检查网络连接")
        return False

    # 7. 显示训练参数
    mode_desc = {
        'fast': '快速模式 - 速度优先',
        'balanced': '平衡模式 - 推荐',
        'accurate': '高精度模式 - 准确率优先'
    }

    print(f"\n🎯 训练参数 [{mode_desc.get(mode, mode)}]:")
    print(f"  - 模型: {train_config['model']}")
    print(f"  - Epochs: {train_config['epochs']}")
    print(f"  - Batch Size: {train_config['batch']}")
    print(f"  - Image Size: {train_config['imgsz']}")
    print(f"  - Device: {'GPU-' + str(train_config['device']) if train_config['device'] != 'cpu' else 'CPU'}")
    print(f"  - Workers: {train_config['workers']}")
    print(f"  - Learning Rate: {train_config['lr0']}")
    print(f"  - Optimizer: {train_config['optimizer']}")
    print(f"  - Early Stopping: {train_config['patience']} epochs")
    print(f"  - Cache: {'启用' if train_config.get('cache') else '禁用'}")
    print(f"  - AMP: {'启用' if train_config.get('amp') else '禁用'}")
    if 'dropout' in train_config:
        print(f"  - Dropout: {train_config['dropout']}")
    if 'label_smoothing' in train_config:
        print(f"  - Label Smoothing: {train_config['label_smoothing']}")

    # 预估训练时间
    time_estimates = {
        'fast': (5, 8),
        'balanced': (10, 15),
        'accurate': (20, 30)
    }
    min_time, max_time = time_estimates.get(mode, (10, 20))
    print(f"\n⏱️  预估训练时间: {min_time}-{max_time} 分钟")
    print(f"💡 预期准确率: ", end="")
    if mode == 'fast':
        print("95-97%")
    elif mode == 'balanced':
        print("98-99%")
    else:
        print("99%+")

    print("\n⏳ 3秒后开始训练...")
    import time
    time.sleep(3)

    # 8. 开始训练
    print(f"\n🎯 训练中，请耐心等待...\n")
    start_time = datetime.now()

    try:
        # 构建训练参数
        train_params = {
            'data': str(dataset_path),
            'epochs': train_config['epochs'],
            'imgsz': train_config['imgsz'],
            'batch': train_config['batch'],
            'patience': train_config['patience'],
            'device': train_config['device'],
            'workers': train_config['workers'],
            'optimizer': train_config['optimizer'],
            'lr0': train_config['lr0'],
            'lrf': train_config.get('lrf', 0.01),
            'momentum': train_config.get('momentum', 0.937),
            'weight_decay': train_config.get('weight_decay', 0.0005),
            'warmup_epochs': train_config.get('warmup_epochs', 3),
            'warmup_momentum': train_config.get('warmup_momentum', 0.8),
            'warmup_bias_lr': train_config.get('warmup_bias_lr', 0.1),
            'save_period': train_config['save_period'],
            'project': str(config.MODEL_DIR),
            'name': youfeng_type,
            'exist_ok': True,
            'pretrained': True,
            'verbose': True,
            'cache': train_config.get('cache', False),
            'amp': train_config.get('amp', True),
            'close_mosaic': train_config.get('close_mosaic', 10),
        }

        # 添加可选参数
        if 'dropout' in train_config:
            train_params['dropout'] = train_config['dropout']
        if 'label_smoothing' in train_config:
            train_params['label_smoothing'] = train_config['label_smoothing']

        results = model.train(**train_params)

        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds() / 60

        # 9. 保存最佳模型
        best_model_path = config.MODEL_DIR / youfeng_type / 'weights' / 'best.pt'
        if best_model_path.exists():
            target_path = model_save_dir / 'best.pt'
            import shutil
            shutil.copy(best_model_path, target_path)
            print_success(f"最佳模型已保存: {target_path}")
        else:
            print_warning("未找到最佳模型文件")

        # 10. 验证模型
        print("\n🔍 验证模型性能...")
        val_results = model.val()

        # 判断准确率是否达标
        accuracy = val_results.top1
        is_good = accuracy >= 0.99

        print_banner("✅ 训练完成!" if is_good else "⚠️  训练完成（准确率偏低）")
        print(f"  ⏱️  训练耗时: {duration:.2f} 分钟")
        print(f"  📊 Top-1 准确率: {accuracy:.4f} ({accuracy * 100:.2f}%)", end="")

        if is_good:
            print(" ✅ 优秀")
        elif accuracy >= 0.97:
            print(" ⚠️  一般")
        else:
            print(" ❌ 偏低")

        print(f"  📊 Top-5 准确率: {val_results.top5:.4f} ({val_results.top5 * 100:.2f}%)")

        # 给出建议
        if not is_good:
            print(f"\n💡 提升准确率的建议:")
            if accuracy < 0.95:
                print(f"  1. 检查数据集质量（是否有标注错误）")
                print(f"  2. 增加训练样本（运行数据增强脚本）")
                print(f"  3. 使用更大的模型（yolov8m-cls.pt）")
                print(f"  4. 增加训练轮数（--epochs 200）")
            elif accuracy < 0.97:
                print(f"  1. 切换到 'balanced' 或 'accurate' 模式")
                print(f"  2. 增加训练轮数")
            else:
                print(f"  1. 切换到 'accurate' 模式")
                print(f"  2. 使用更大的图片尺寸（--imgsz 256）")

        # 11. 保存训练日志
        log_data = {
            'top1_accuracy': float(val_results.top1),
            'top5_accuracy': float(val_results.top5),
            'training_time_minutes': duration,
            'best_model_path': str(target_path) if best_model_path.exists() else None,
            'dataset_path': str(dataset_path),
            'dataset_stats': stats,
            'training_config': {
                'mode': mode,
                'model': train_config['model'],
                'epochs': train_config['epochs'],
                'batch_size': train_config['batch'],
                'image_size': train_config['imgsz'],
                'optimizer': train_config['optimizer'],
                'learning_rate': train_config['lr0'],
                'cache': train_config.get('cache'),
                'amp': train_config.get('amp')
            }
        }
        save_training_log(youfeng_type, log_data, config.LOG_DIR)

        # 显示保存位置
        print(f"\n📁 文件保存位置:")
        print(f"   模型: {model_save_dir}")
        print(f"   日志: {config.LOG_DIR}")
        print(f"   训练记录: {config.MODEL_DIR / youfeng_type}")

        return True

    except KeyboardInterrupt:
        print_warning("\n训练被用户中断")
        return False
    except Exception as e:
        print_error(f"训练失败: {str(e)}")
        import traceback
        traceback.print_exc()

        print("\n💡 常见错误解决方案:")
        print("   1. OOM错误: 减小 batch size 或使用更小的模型")
        print("   2. CUDA错误: 检查GPU驱动和CUDA版本")
        print("   3. 数据集错误: 检查数据集结构和路径")

        return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='训练单个油封分类模型（高准确率版）')
    parser.add_argument('youfeng_type', nargs='?', help='油封类型（例如: youfeng1）')
    parser.add_argument('--mode', choices=['fast', 'balanced', 'accurate'],
                        default='balanced', help='训练模式（默认: balanced）')
    parser.add_argument('--batch', type=int, help='自定义batch size')
    parser.add_argument('--epochs', type=int, help='自定义训练轮数')
    parser.add_argument('--imgsz', type=int, help='自定义图片尺寸')
    parser.add_argument('--model', help='自定义模型（例如: yolov8m-cls.pt）')

    args = parser.parse_args()

    # 获取油封类型
    if args.youfeng_type:
        youfeng_type = args.youfeng_type
    else:
        # 交互式输入
        print_banner("🎯 单模型训练")

        # 检查可用的数据集
        available_datasets = []
        if config.DATASET_DIR.exists():
            for d in config.DATASET_DIR.iterdir():
                if d.is_dir() and d.name.startswith('youfeng'):
                    available_datasets.append(d.name)

        if available_datasets:
            print("\n可用的数据集:")
            for i, yt in enumerate(sorted(available_datasets), 1):
                print(f"  {i}. {yt}")
        else:
            print_warning("未找到可用的数据集")
            print("\n💡 提示:")
            print(f"   1. 数据集目录: {config.DATASET_DIR}")
            print(f"   2. 运行数据集划分: python train/split_dataset.py")
            sys.exit(1)

        youfeng_type = input("\n请输入要训练的油封类型（例如: youfeng1）: ").strip()

        # 询问训练模式
        print("\n训练模式:")
        print("  1. fast - 快速模式（5-8分钟，准确率95-97%）")
        print("  2. balanced - 平衡模式（10-15分钟，准确率98-99%）推荐")
        print("  3. accurate - 高精度模式（20-30分钟，准确率99%+）")

        mode_input = input("\n请选择模式 (1/2/3, 默认2): ").strip()
        mode_map = {'1': 'fast', '2': 'balanced', '3': 'accurate', '': 'balanced'}
        args.mode = mode_map.get(mode_input, 'balanced')

    # 验证油封类型
    dataset_path = config.DATASET_DIR / youfeng_type
    if not dataset_path.exists():
        print_error(f"数据集不存在: {dataset_path}")
        print("\n💡 可用的数据集:")
        for d in config.DATASET_DIR.iterdir():
            if d.is_dir() and d.name.startswith('youfeng'):
                print(f"   - {d.name}")
        sys.exit(1)

    # 自定义配置
    custom_config = {}
    if args.batch:
        custom_config['batch'] = args.batch
    if args.epochs:
        custom_config['epochs'] = args.epochs
    if args.imgsz:
        custom_config['imgsz'] = args.imgsz
    if args.model:
        custom_config['model'] = args.model

    success = train_single_model(youfeng_type, custom_config, mode=args.mode)
    sys.exit(0 if success else 1)