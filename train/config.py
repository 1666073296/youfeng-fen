"""
配置文件 - 统一路径版
所有数据和输出都在 E:\Pycharm\Work\youfeng-fen 下
"""
from pathlib import Path
import shutil

# ============================================================================
# 路径配置
# ============================================================================

# 项目根目录（自动检测当前文件所在目录的父目录）
PROJECT_ROOT = Path(__file__).parent.parent.resolve()

# 如果自动检测不准确，可以手动指定：
# PROJECT_ROOT = Path(r"E:\Pycharm\Work\youfeng-fen")

# 原始图片数据目录
SOURCE_DIR = PROJECT_ROOT / "youfeng"

# 划分后的数据集目录
DATASET_DIR = PROJECT_ROOT / "dataset"

# 模型保存目录
MODEL_DIR = PROJECT_ROOT / "model"

# 日志保存目录
LOG_DIR = PROJECT_ROOT / "logs"

# 临时文件目录
TEMP_DIR = PROJECT_ROOT / "temp"

# ============================================================================
# 自动创建必要的目录
# ============================================================================
for directory in [SOURCE_DIR, DATASET_DIR, MODEL_DIR, LOG_DIR, TEMP_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ============================================================================
# 油封类型配置
# ============================================================================
YOUFENG_TYPES = [
    'youfeng1', 'youfeng2', 'youfeng3', 'youfeng4', 'youfeng5',
    'youfeng6', 'youfeng7', 'youfeng8', 'youfeng9', 'youfeng10',
    'youfeng11', 'youfeng12', 'youfeng13', 'youfeng14', 'youfeng15',
    'youfeng16', 'youfeng17', 'youfeng18', 'youfeng19', 'youfeng20',
    'youfeng21', 'youfeng22'
]

# 类别名称
CLASS_NAMES = ['正面', '反面']

# ============================================================================
# YOLOv8训练参数 - 针对RTX 3050 Ti 4GB优化
# ============================================================================
TRAIN_CONFIG = {
    # 模型配置
    'model': 'yolov8n-cls.pt',  # 分类模型（nano版本，适合4GB显存）

    # 训练参数
    'epochs': 50,
    'batch': 16,  # 降低batch size适配4GB显存
    'imgsz': 224,
    'patience': 20,  # Early stopping

    # 优化器配置
    'optimizer': 'Adam',
    'lr0': 0.001,  # 初始学习率
    'lrf': 0.01,  # 最终学习率因子
    'momentum': 0.937,
    'weight_decay': 0.0005,

    # 学习率预热
    'warmup_epochs': 3,
    'warmup_momentum': 0.8,
    'warmup_bias_lr': 0.1,

    # 设备配置
    'device': 0,  # GPU编号，-1为CPU
    'workers': 2,  # 降低线程数适配4GB显存

    # 其他配置
    'save_period': -1,  # 只保存最佳模型
    'cache': False,  # 不缓存数据集（节省显存）
    'amp': True,  # 混合精度训练（节省显存）
    'verbose': True,
    'close_mosaic': 10,  # 最后10个epoch关闭mosaic
}

# ============================================================================
# 数据增强配置
# ============================================================================
AUGMENT_CONFIG = {
    # 每张图片生成的增强版本数量
    'augment_per_image': 5,

    # 旋转角度范围
    'rotation_range': (-15, 15),

    # 亮度调整范围
    'brightness_range': (0.8, 1.2),

    # 对比度调整范围
    'contrast_range': (0.8, 1.2),

    # 是否水平翻转
    'horizontal_flip': True,

    # 是否添加噪声
    'add_noise': True,

    # 噪声强度
    'noise_factor': 0.05,
}

# ============================================================================
# 数据集划分配置
# ============================================================================
SPLIT_CONFIG = {
    'train_ratio': 0.7,
    'val_ratio': 0.2,
    'test_ratio': 0.1,
    'random_seed': 42,
}


# ============================================================================
# 工具函数
# ============================================================================

def check_disk_space():
    """检查磁盘剩余空间"""
    # 获取项目根目录所在的盘符
    drive = PROJECT_ROOT.drive + "\\"

    try:
        total, used, free = shutil.disk_usage(drive)
        free_gb = free / (1024 ** 3)
        total_gb = total / (1024 ** 3)
        used_gb = used / (1024 ** 3)

        print(f"\n💾 磁盘空间信息:")
        print(f"   盘符: {drive}")
        print(f"   总容量: {total_gb:.2f} GB")
        print(f"   已使用: {used_gb:.2f} GB")
        print(f"   剩余空间: {free_gb:.2f} GB")

        if free_gb < 10:
            print(f"   ❌ 错误: 剩余空间不足10GB，请清理磁盘！")
            return False
        elif free_gb < 50:
            print(f"   ⚠️  警告: 剩余空间不足50GB")
        else:
            print(f"   ✅ 空间充足")

        return free_gb
    except Exception as e:
        print(f"   ⚠️  无法检查磁盘空间: {e}")
        return None


def check_project_structure():
    """检查项目结构是否完整"""
    print(f"\n📂 项目结构检查:")
    print(f"   项目根目录: {PROJECT_ROOT}")
    print(f"   {'✅' if PROJECT_ROOT.exists() else '❌'} {PROJECT_ROOT}")
    print(f"   {'✅' if SOURCE_DIR.exists() else '❌'} {SOURCE_DIR} (原始图片)")
    print(f"   {'✅' if DATASET_DIR.exists() else '❌'} {DATASET_DIR} (数据集)")
    print(f"   {'✅' if MODEL_DIR.exists() else '❌'} {MODEL_DIR} (模型)")
    print(f"   {'✅' if LOG_DIR.exists() else '❌'} {LOG_DIR} (日志)")

    # 检查原始数据
    if SOURCE_DIR.exists():
        youfeng_dirs = [d for d in SOURCE_DIR.iterdir() if d.is_dir() and d.name.startswith('youfeng')]
        print(f"\n   找到 {len(youfeng_dirs)} 个油封类型:")
        for d in sorted(youfeng_dirs)[:5]:  # 只显示前5个
            print(f"      - {d.name}")
        if len(youfeng_dirs) > 5:
            print(f"      ... 还有 {len(youfeng_dirs) - 5} 个")
    else:
        print(f"\n   ⚠️  未找到原始图片目录: {SOURCE_DIR}")
        print(f"   请确保将图片数据放在该目录下")


def get_available_youfeng_types():
    """获取实际存在的油封类型"""
    if not SOURCE_DIR.exists():
        return []

    available = []
    for youfeng_type in YOUFENG_TYPES:
        youfeng_dir = SOURCE_DIR / youfeng_type
        if youfeng_dir.exists() and youfeng_dir.is_dir():
            available.append(youfeng_type)

    return available


# ============================================================================
# 主程序
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("🔧 配置文件信息")
    print("=" * 80)

    # 显示路径配置
    print(f"\n📁 路径配置:")
    print(f"   项目根目录: {PROJECT_ROOT}")
    print(f"   原始图片: {SOURCE_DIR}")
    print(f"   数据集: {DATASET_DIR}")
    print(f"   模型: {MODEL_DIR}")
    print(f"   日志: {LOG_DIR}")
    print(f"   临时文件: {TEMP_DIR}")

    # 检查项目结构
    check_project_structure()

    # 检查磁盘空间
    check_disk_space()

    # 显示油封类型
    available_types = get_available_youfeng_types()
    print(f"\n📋 配置的油封类型: {len(YOUFENG_TYPES)} 个")
    print(f"📋 实际可用的油封类型: {len(available_types)} 个")

    if available_types:
        print(f"\n   可用类型:")
        for yt in available_types[:10]:  # 显示前10个
            print(f"      - {yt}")
        if len(available_types) > 10:
            print(f"      ... 还有 {len(available_types) - 10} 个")

    # 显示训练配置
    print(f"\n⚙️  训练配置:")
    print(f"   模型: {TRAIN_CONFIG['model']}")
    print(f"   Epochs: {TRAIN_CONFIG['epochs']}")
    print(f"   Batch Size: {TRAIN_CONFIG['batch']}")
    print(f"   Image Size: {TRAIN_CONFIG['imgsz']}")
    print(f"   Device: GPU-{TRAIN_CONFIG['device']}")
    print(f"   Workers: {TRAIN_CONFIG['workers']}")
    print(f"   AMP: {'启用' if TRAIN_CONFIG['amp'] else '禁用'}")

    print("\n" + "=" * 80)
    print("✅ 配置文件加载完成")
    print("=" * 80)