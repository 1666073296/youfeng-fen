"""
数据增强脚本（优化版）
功能：
1. 选择要增强的数据集类型（youfeng1/youfeng2/...）
2. 选择要增强的文件夹（正面/反面，支持多选）
3. 自定义增强参数和方法
4. 显示详细的增强进度和结果
"""
import sys
import re
from pathlib import Path
import shutil
import random
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
from tqdm import tqdm

# 导入配置文件
sys.path.append(str(Path(__file__).parent))
import config
from utils import print_banner, print_success, print_error, print_warning


class ImageAugmentor:
    """图片增强器"""

    def __init__(self):
        self.augmentations = {
            '旋转': self.rotate,
            '水平翻转': self.flip_horizontal,
            '垂直翻转': self.flip_vertical,
            '调整亮度': self.adjust_brightness,
            '调整对比度': self.adjust_contrast,
            '调整饱和度': self.adjust_saturation,
            '添加噪声': self.add_noise,
            '高斯模糊': self.blur,
            '锐化': self.sharpen,
            '随机裁剪': self.crop_and_resize,
        }

    def rotate(self, img):
        """随机旋转"""
        angle = random.choice([-15, -10, -5, 5, 10, 15])
        return img.rotate(angle, fillcolor='white')

    def flip_horizontal(self, img):
        """水平翻转"""
        return img.transpose(Image.FLIP_LEFT_RIGHT)

    def flip_vertical(self, img):
        """垂直翻转"""
        return img.transpose(Image.FLIP_TOP_BOTTOM)

    def adjust_brightness(self, img):
        """调整亮度"""
        factor = random.uniform(0.7, 1.3)
        enhancer = ImageEnhance.Brightness(img)
        return enhancer.enhance(factor)

    def adjust_contrast(self, img):
        """调整对比度"""
        factor = random.uniform(0.8, 1.2)
        enhancer = ImageEnhance.Contrast(img)
        return enhancer.enhance(factor)

    def adjust_saturation(self, img):
        """调整饱和度"""
        factor = random.uniform(0.8, 1.2)
        enhancer = ImageEnhance.Color(img)
        return enhancer.enhance(factor)

    def add_noise(self, img):
        """添加噪声"""
        img_array = np.array(img)
        noise = np.random.normal(0, 10, img_array.shape)
        noisy_img = np.clip(img_array + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy_img)

    def blur(self, img):
        """模糊"""
        return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))

    def sharpen(self, img):
        """锐化"""
        return img.filter(ImageFilter.SHARPEN)

    def crop_and_resize(self, img):
        """随机裁剪并调整大小"""
        width, height = img.size
        crop_ratio = random.uniform(0.8, 0.95)

        new_width = int(width * crop_ratio)
        new_height = int(height * crop_ratio)

        left = random.randint(0, width - new_width)
        top = random.randint(0, height - new_height)

        cropped = img.crop((left, top, left + new_width, top + new_height))
        return cropped.resize((width, height), Image.LANCZOS)

    def augment(self, img, selected_methods, num_augmentations=2):
        """
        对图片应用多个增强

        Args:
            img: PIL Image对象
            selected_methods: 选择的增强方法列表
            num_augmentations: 应用的增强数量

        Returns:
            增强后的图片
        """
        augmented = img.copy()

        # 从选择的方法中随机选择
        if len(selected_methods) < num_augmentations:
            num_augmentations = len(selected_methods)

        selected_augs = random.sample(selected_methods, num_augmentations)

        for aug_func in selected_augs:
            try:
                augmented = aug_func(augmented)
            except Exception as e:
                print(f"      ⚠️  增强失败 - {e}")
                continue

        return augmented


def natural_sort_key(text):
    """自然排序的key函数"""
    return [int(c) if c.isdigit() else c.lower()
            for c in re.split(r'(\d+)', text)]


def find_available_datasets(source_dir):
    """查找所有可用的数据集"""
    source_path = Path(source_dir)
    datasets = []

    if source_path.exists():
        for dataset_dir in source_path.iterdir():
            if dataset_dir.is_dir() and dataset_dir.name.startswith('youfeng'):
                # 跳过已增强的文件夹
                if dataset_dir.name.endswith('_augmented'):
                    continue

                # 检查是否有 zheng 或 fan 文件夹
                has_data = (dataset_dir / 'zheng').exists() or (dataset_dir / 'fan').exists()
                if has_data:
                    datasets.append(dataset_dir.name)

    return sorted(datasets, key=natural_sort_key)


def select_dataset(source_dir):
    """交互式选择数据集"""
    available_datasets = find_available_datasets(source_dir)

    if not available_datasets:
        print("=" * 80)
        print("❌ 没有找到可用的数据集")
        print("=" * 80)
        print(f"\n在 {source_dir} 下没有找到 youfeng* 文件夹")
        print("\n💡 提示:")
        print(f"   1. 确保路径正确: {source_dir}")
        print(f"   2. 确保存在 youfeng1, youfeng2 等文件夹")
        print(f"   3. 确保文件夹内有 zheng 或 fan 子文件夹")
        return None

    print("\n" + "=" * 80)
    print("📂 可用的数据集")
    print("=" * 80)
    for idx, dataset_name in enumerate(available_datasets, 1):
        # 统计图片数量
        dataset_path = Path(source_dir) / dataset_name
        zheng_count = len(list((dataset_path / 'zheng').glob('*.*'))) if (dataset_path / 'zheng').exists() else 0
        fan_count = len(list((dataset_path / 'fan').glob('*.*'))) if (dataset_path / 'fan').exists() else 0
        total = zheng_count + fan_count
        print(f"  {idx}. {dataset_name:<15} (正面: {zheng_count:>3} 张, 反面: {fan_count:>3} 张, 共: {total:>3} 张)")

    while True:
        choice = input(f"\n请选择数据集 (1-{len(available_datasets)}): ").strip()
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(available_datasets):
                return available_datasets[idx]
            else:
                print(f"❌ 请输入 1-{len(available_datasets)} 之间的数字")
        except ValueError:
            print("❌ 请输入有效的数字")


def select_folders(source_dir, dataset_name):
    """选择要增强的文件夹（支持多选）"""
    dataset_path = Path(source_dir) / dataset_name

    # 查找可用的文件夹
    folders = []
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG'}

    for folder_name, class_name in [('zheng', '正面'), ('fan', '反面')]:
        folder_path = dataset_path / folder_name
        if folder_path.exists():
            # 统计图片数量
            images = []
            for ext in image_extensions:
                images.extend(folder_path.glob(f'*{ext}'))

            if images:
                folders.append({
                    'path': folder_path,
                    'folder_name': folder_name,
                    'class_name': class_name,
                    'count': len(images)
                })

    if not folders:
        print(f"\n❌ 在 {dataset_path} 下没有找到包含图片的文件夹")
        return []

    print("\n" + "=" * 80)
    print("📂 选择要增强的文件夹")
    print("=" * 80)
    for idx, folder in enumerate(folders, 1):
        print(f"  {idx}. {folder['class_name']:<10} ({folder['count']:>3} 张图片)")
    print(f"  0. 全部选择")

    print("\n💡 提示: 可以输入多个编号，用空格或逗号分隔")
    print("   例如: 1 2  或  1,2  或  0 (全选)")

    while True:
        choice = input(f"\n请选择文件夹 (0-{len(folders)}): ").strip()

        try:
            # 处理输入
            if ',' in choice:
                indices = [int(x.strip()) for x in choice.split(',') if x.strip()]
            else:
                indices = [int(x.strip()) for x in choice.split() if x.strip()]

            # 检查是否选择全部
            if 0 in indices:
                return folders

            # 验证索引
            selected = []
            for idx in indices:
                if 1 <= idx <= len(folders):
                    selected.append(folders[idx - 1])
                else:
                    print(f"❌ 索引 {idx} 超出范围")
                    break
            else:
                if selected:
                    return selected
                else:
                    print("❌ 请至少选择一个文件夹")

        except ValueError:
            print("❌ 请输入有效的数字")


def select_augmentation_methods(augmentor):
    """选择增强方法"""
    print("\n" + "=" * 80)
    print("🎨 选择增强方法")
    print("=" * 80)

    methods = list(augmentor.augmentations.items())

    for idx, (name, _) in enumerate(methods, 1):
        print(f"  {idx}. {name}")
    print(f"  0. 全部选择")

    print("\n💡 提示: 可以输入多个编号，用空格或逗号分隔")
    print("   例如: 1 2 3  或  1,2,3  或  0 (全选)")
    print("   推荐: 1,2,4,5,7,10 (旋转、翻转、亮度、对比度、噪声、裁剪)")

    while True:
        choice = input(f"\n请选择增强方法 (0-{len(methods)}): ").strip()

        try:
            # 处理输入
            if ',' in choice:
                indices = [int(x.strip()) for x in choice.split(',') if x.strip()]
            else:
                indices = [int(x.strip()) for x in choice.split() if x.strip()]

            # 检查是否选择全部
            if 0 in indices:
                return [func for _, func in methods], [name for name, _ in methods]

            # 验证索引
            selected_funcs = []
            selected_names = []
            for idx in indices:
                if 1 <= idx <= len(methods):
                    name, func = methods[idx - 1]
                    selected_funcs.append(func)
                    selected_names.append(name)
                else:
                    print(f"❌ 索引 {idx} 超出范围")
                    break
            else:
                if selected_funcs:
                    return selected_funcs, selected_names
                else:
                    print("❌ 请至少选择一个增强方法")

        except ValueError:
            print("❌ 请输入有效的数字")


def configure_augmentation():
    """配置增强参数"""
    print("\n" + "=" * 80)
    print("⚙️  配置增强参数")
    print("=" * 80)

    # 1. 增强倍数
    while True:
        try:
            multiplier_input = input("\n增强倍数 (例如: 10 表示从30张生成300张, 默认: 10): ").strip()
            multiplier = int(multiplier_input) if multiplier_input else 10
            if multiplier >= 2:
                break
            else:
                print("❌ 倍数至少为 2")
        except ValueError:
            print("❌ 请输入有效的数字")

    # 2. 每次应用的增强数量
    while True:
        try:
            num_augs_input = input("\n每张图片应用多少个增强方法？ (2-4, 默认: 3): ").strip()
            num_augs = int(num_augs_input) if num_augs_input else 3
            if 1 <= num_augs <= 10:
                break
            else:
                print("❌ 请输入 1-10 之间的数字")
        except ValueError:
            print("❌ 请输入有效的数字")

    return multiplier, num_augs


def augment_folder(folder_info, dataset_name, source_dir, multiplier, num_augs, augmentor, selected_methods):
    """增强单个文件夹"""
    folder_path = folder_info['path']
    folder_name = folder_info['folder_name']
    class_name = folder_info['class_name']

    print(f"\n" + "=" * 80)
    print(f"🎨 增强文件夹: {class_name}")
    print("=" * 80)

    # 获取所有图片
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG'}
    images = []
    for ext in image_extensions:
        images.extend(folder_path.glob(f'*{ext}'))

    original_count = len(images)
    target_count = original_count * multiplier
    to_generate = target_count - original_count

    print(f"   原始图片: {original_count} 张")
    print(f"   目标数量: {target_count} 张")
    print(f"   需要生成: {to_generate} 张")

    # 创建输出目录
    aug_base_dir = Path(source_dir) / f"{dataset_name}_augmented"
    output_dir = aug_base_dir / folder_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 复制原始图片
    print(f"\n   ⏳ 复制原始图片...")
    for idx, img_path in enumerate(tqdm(images, desc="   复制"), 1):
        new_name = f"{dataset_name}_{class_name}_orig_{idx:04d}{img_path.suffix}"
        shutil.copy2(img_path, output_dir / new_name)

    # 2. 生成增强图片
    print(f"\n   ⏳ 生成增强图片...")
    generated = 0
    failed = 0

    with tqdm(total=to_generate, desc="   增强") as pbar:
        while generated < to_generate:
            # 随机选择一张原始图片
            source_img_path = random.choice(images)

            try:
                # 打开图片
                img = Image.open(source_img_path)

                # 转换为RGB
                if img.mode != 'RGB':
                    img = img.convert('RGB')

                # 应用增强
                augmented_img = augmentor.augment(img, selected_methods, num_augs)

                # 保存
                aug_idx = original_count + generated + 1
                new_name = f"{dataset_name}_{class_name}_aug_{aug_idx:04d}.jpg"
                augmented_img.save(output_dir / new_name, quality=95)

                generated += 1
                pbar.update(1)

            except Exception as e:
                failed += 1
                if failed < 10:  # 只显示前10个错误
                    print(f"\n      ❌ 处理失败: {source_img_path.name} - {e}")
                continue

    print(f"\n   ✅ 完成: {original_count + generated} 张图片")
    if failed > 0:
        print(f"   ⚠️  失败: {failed} 张")

    return {
        'class_name': class_name,
        'original': original_count,
        'generated': generated,
        'total': original_count + generated,
        'failed': failed
    }


def main():
    """主函数"""
    print("=" * 80)
    print("🎨 数据增强工具（优化版）")
    print("=" * 80)

    # 1. 获取源目录（使用config中的SOURCE_DIR）
    print(f"\n📁 源目录: {config.SOURCE_DIR}")
    print(f"   (配置文件中定义的路径)")

    use_default = input("\n使用默认路径? (y/n, 默认y): ").strip().lower()

    if use_default in ['n', 'no', '否']:
        print("\n📁 请输入 youfeng 文件夹的路径:")
        print(f"   示例: {config.SOURCE_DIR}")
        source_dir = input("\n源目录路径: ").strip().strip('"')

        if not source_dir:
            source_dir = str(config.SOURCE_DIR)
    else:
        source_dir = str(config.SOURCE_DIR)

    if not Path(source_dir).exists():
        print(f"\n❌ 错误: 目录不存在: {source_dir}")
        print(f"\n💡 提示:")
        print(f"   1. 确保路径正确")
        print(f"   2. 当前配置的源目录: {config.SOURCE_DIR}")
        return

    # 2. 选择数据集
    dataset_name = select_dataset(source_dir)
    if not dataset_name:
        return

    print(f"\n✅ 已选择数据集: {dataset_name}")

    # 3. 选择要增强的文件夹
    selected_folders = select_folders(source_dir, dataset_name)
    if not selected_folders:
        return

    print(f"\n✅ 已选择 {len(selected_folders)} 个文件夹:")
    for folder in selected_folders:
        print(f"   • {folder['class_name']} ({folder['count']} 张)")

    # 4. 配置增强参数
    multiplier, num_augs = configure_augmentation()

    # 5. 选择增强方法
    augmentor = ImageAugmentor()
    selected_methods, method_names = select_augmentation_methods(augmentor)

    print(f"\n✅ 已选择 {len(selected_methods)} 个增强方法:")
    for name in method_names:
        print(f"   • {name}")

    # 6. 显示配置摘要
    print("\n" + "=" * 80)
    print("📋 配置摘要")
    print("=" * 80)
    print(f"   数据集: {dataset_name}")
    print(f"   文件夹: {', '.join([f['class_name'] for f in selected_folders])}")
    print(f"   增强倍数: {multiplier}x")
    print(f"   每次应用: {num_augs} 个增强方法")
    print(f"   增强方法: {', '.join(method_names)}")

    # 计算总数
    total_original = sum(f['count'] for f in selected_folders)
    total_target = total_original * multiplier
    total_to_generate = total_target - total_original

    print(f"\n   原始图片: {total_original} 张")
    print(f"   将生成: {total_to_generate} 张")
    print(f"   总计: {total_target} 张")

    # 输出目录
    aug_dir = Path(source_dir) / f"{dataset_name}_augmented"
    print(f"\n   📁 输出目录: {aug_dir}")

    # 7. 确认
    confirm = input("\n确认开始增强? (y/n): ").strip().lower()

    if confirm not in ['y', 'yes', '是']:
        print("❌ 已取消")
        return

    # 8. 执行增强
    print("\n" + "=" * 80)
    print("🚀 开始增强")
    print("=" * 80)

    results = []
    for folder_info in selected_folders:
        result = augment_folder(
            folder_info,
            dataset_name,
            source_dir,
            multiplier,
            num_augs,
            augmentor,
            selected_methods
        )
        results.append(result)

    # 9. 显示结果
    print("\n" + "=" * 80)
    print("✅ 数据增强完成！")
    print("=" * 80)

    for result in results:
        print(f"\n   {result['class_name']}:")
        print(f"      原始: {result['original']} 张")
        print(f"      生成: {result['generated']} 张")
        print(f"      总计: {result['total']} 张")
        if result['failed'] > 0:
            print(f"      失败: {result['failed']} 张")

    total_original = sum(r['original'] for r in results)
    total_generated = sum(r['generated'] for r in results)
    total_all = sum(r['total'] for r in results)

    print(f"\n   汇总:")
    print(f"      原始图片: {total_original} 张")
    print(f"      生成图片: {total_generated} 张")
    print(f"      总计: {total_all} 张")

    aug_dir = Path(source_dir) / f"{dataset_name}_augmented"
    print(f"\n   📁 增强后的图片保存在: {aug_dir}")

    print("\n💡 下一步:")
    print("   1. 检查增强后的图片质量")
    print("   2. 运行数据集划分: python train/split_dataset.py")
    print("   3. 划分脚本会自动使用 *_augmented 文件夹")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ 用户中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()