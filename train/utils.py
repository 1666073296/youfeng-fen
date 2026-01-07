"""
工具函数模块
提供数据集检查、统计、日志保存等功能
"""
import json
from pathlib import Path
from datetime import datetime
import sys


# ============================================================================
# 数据集检查函数
# ============================================================================

def check_dataset(dataset_path):
    """
    检查数据集是否完整

    Args:
        dataset_path: 数据集路径

    Returns:
        (bool, str): (是否通过, 消息)
    """
    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        return False, f"数据集目录不存在: {dataset_path}"

    # 检查必要的子目录
    required_dirs = ['train/正面', 'train/反面', 'val/正面', 'val/反面']

    for dir_name in required_dirs:
        dir_path = dataset_path / dir_name
        if not dir_path.exists():
            return False, f"缺少目录: {dir_path}"

        # 检查是否有图片
        images = list(dir_path.glob('*.jpg')) + \
                 list(dir_path.glob('*.png')) + \
                 list(dir_path.glob('*.jpeg')) + \
                 list(dir_path.glob('*.JPG')) + \
                 list(dir_path.glob('*.PNG'))

        if len(images) == 0:
            return False, f"目录为空: {dir_path}"

    return True, "数据集检查通过"


def check_dataset_detailed(dataset_path):
    """
    详细检查数据集（包含警告信息）

    Args:
        dataset_path: 数据集路径

    Returns:
        dict: 检查结果详情
    """
    dataset_path = Path(dataset_path)

    result = {
        'valid': True,
        'errors': [],
        'warnings': [],
        'stats': {}
    }

    if not dataset_path.exists():
        result['valid'] = False
        result['errors'].append(f"数据集目录不存在: {dataset_path}")
        return result

    # 检查必要的子目录
    required_dirs = ['train/正面', 'train/反面', 'val/正面', 'val/反面']

    for dir_name in required_dirs:
        dir_path = dataset_path / dir_name

        if not dir_path.exists():
            result['valid'] = False
            result['errors'].append(f"缺少目录: {dir_path}")
            continue

        # 统计图片数量
        images = list(dir_path.glob('*.jpg')) + \
                 list(dir_path.glob('*.png')) + \
                 list(dir_path.glob('*.jpeg')) + \
                 list(dir_path.glob('*.JPG')) + \
                 list(dir_path.glob('*.PNG'))

        num_images = len(images)
        result['stats'][dir_name] = num_images

        if num_images == 0:
            result['valid'] = False
            result['errors'].append(f"目录为空: {dir_path}")
        elif num_images < 10:
            result['warnings'].append(f"图片数量过少 ({num_images}): {dir_path}")

    # 检查数据平衡性
    if 'train/正面' in result['stats'] and 'train/反面' in result['stats']:
        pos = result['stats']['train/正面']
        neg = result['stats']['train/反面']

        if pos > 0 and neg > 0:
            ratio = max(pos, neg) / min(pos, neg)
            if ratio > 3:
                result['warnings'].append(
                    f"训练集类别不平衡: 正面={pos}, 反面={neg}, 比例={ratio:.2f}"
                )

    return result


# ============================================================================
# 数据集统计函数
# ============================================================================

def get_dataset_stats(dataset_path):
    """
    获取数据集统计信息

    Args:
        dataset_path: 数据集路径

    Returns:
        dict: 统计信息
    """
    dataset_path = Path(dataset_path)

    stats = {
        'train': {
            '正面': len(list((dataset_path / 'train/正面').glob('*.*'))),
            '反面': len(list((dataset_path / 'train/反面').glob('*.*')))
        },
        'val': {
            '正面': len(list((dataset_path / 'val/正面').glob('*.*'))),
            '反面': len(list((dataset_path / 'val/反面').glob('*.*')))
        }
    }

    if (dataset_path / 'test').exists():
        stats['test'] = {
            '正面': len(list((dataset_path / 'test/正面').glob('*.*'))),
            '反面': len(list((dataset_path / 'test/反面').glob('*.*')))
        }

    return stats


def print_dataset_stats(stats):
    """
    打印数据集统计信息

    Args:
        stats: 统计信息字典
    """
    print("\n📊 数据集统计:")
    print("-" * 60)

    for split, classes in stats.items():
        total = sum(classes.values())
        print(f"\n{split.upper()}:")
        for class_name, count in classes.items():
            percentage = (count / total * 100) if total > 0 else 0
            print(f"  {class_name}: {count:4d} ({percentage:5.2f}%)")
        print(f"  总计: {total:4d}")

    # 计算总数
    total_all = sum(sum(classes.values()) for classes in stats.values())
    print(f"\n总样本数: {total_all}")
    print("-" * 60)


# ============================================================================
# 日志保存函数
# ============================================================================

def save_training_log(youfeng_type, results, log_dir):
    """
    保存训练日志

    Args:
        youfeng_type: 油封类型
        results: 训练结果
        log_dir: 日志目录
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f"{youfeng_type}_training_log.json"

    log_data = {
        'youfeng_type': youfeng_type,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'results': results
    }

    with open(log_file, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)

    print(f"✅ 训练日志已保存: {log_file}")


def load_training_log(youfeng_type, log_dir):
    """
    加载训练日志

    Args:
        youfeng_type: 油封类型
        log_dir: 日志目录

    Returns:
        dict: 日志数据，如果不存在返回None
    """
    log_dir = Path(log_dir)
    log_file = log_dir / f"{youfeng_type}_training_log.json"

    if not log_file.exists():
        return None

    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"⚠️  读取日志失败: {e}")
        return None


def get_all_training_logs(log_dir):
    """
    获取所有训练日志

    Args:
        log_dir: 日志目录

    Returns:
        list: 日志数据列表
    """
    log_dir = Path(log_dir)

    if not log_dir.exists():
        return []

    logs = []
    for log_file in log_dir.glob('*_training_log.json'):
        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                log_data = json.load(f)
                logs.append(log_data)
        except Exception as e:
            print(f"⚠️  读取日志失败 {log_file}: {e}")

    # 按时间排序
    logs.sort(key=lambda x: x.get('timestamp', ''), reverse=True)

    return logs


# ============================================================================
# 格式化输出函数
# ============================================================================

def print_banner(text):
    """
    打印横幅

    Args:
        text: 要显示的文本
    """
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80 + "\n")


def print_section(text):
    """
    打印章节标题

    Args:
        text: 章节标题
    """
    print("\n" + "-" * 80)
    print(f"  {text}")
    print("-" * 80)


def print_success(text):
    """打印成功消息"""
    print(f"✅ {text}")


def print_error(text):
    """打印错误消息"""
    print(f"❌ {text}")


def print_warning(text):
    """打印警告消息"""
    print(f"⚠️  {text}")


def print_info(text):
    """打印信息消息"""
    print(f"ℹ️  {text}")


# ============================================================================
# 进度显示函数
# ============================================================================

def print_progress(current, total, prefix='', suffix='', length=50):
    """
    打印进度条

    Args:
        current: 当前进度
        total: 总数
        prefix: 前缀文本
        suffix: 后缀文本
        length: 进度条长度
    """
    percent = 100 * (current / float(total))
    filled_length = int(length * current // total)
    bar = '█' * filled_length + '-' * (length - filled_length)

    print(f'\r{prefix} |{bar}| {percent:.1f}% {suffix}', end='')

    if current == total:
        print()


# ============================================================================
# 文件操作函数
# ============================================================================

def get_image_files(directory):
    """
    获取目录下所有图片文件

    Args:
        directory: 目录路径

    Returns:
        list: 图片文件路径列表
    """
    directory = Path(directory)

    if not directory.exists():
        return []

    image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    images = []

    for ext in image_extensions:
        images.extend(directory.glob(f'*{ext}'))

    return sorted(images)


def ensure_dir(directory):
    """
    确保目录存在，不存在则创建

    Args:
        directory: 目录路径
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)


def get_file_size_mb(file_path):
    """
    获取文件大小（MB）

    Args:
        file_path: 文件路径

    Returns:
        float: 文件大小（MB）
    """
    file_path = Path(file_path)

    if not file_path.exists():
        return 0

    return file_path.stat().st_size / (1024 * 1024)


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == "__main__":
    # 测试工具函数
    print_banner("工具函数测试")

    print_success("这是成功消息")
    print_error("这是错误消息")
    print_warning("这是警告消息")
    print_info("这是信息消息")

    print_section("进度条测试")
    import time

    for i in range(101):
        print_progress(i, 100, prefix='进度:', suffix='完成')
        time.sleep(0.02)

    print("\n✅ 工具函数测试完成")