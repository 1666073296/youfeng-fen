"""
油封正反面分类模型测试工具
功能：
1. 选择要测试的模型
2. 选择测试模式：整个文件夹 或 单张图片
3. 显示详细的预测结果和准确率
"""
import sys
from pathlib import Path
from ultralytics import YOLO
import torch
from tqdm import tqdm
from collections import Counter

# 导入配置和工具
sys.path.append(str(Path(__file__).parent))
import config
from utils import print_banner, print_success, print_error, print_warning, print_info


def collect_images(folder_path):
    """收集文件夹中的所有图片（去重）"""
    # 支持的图片格式（小写）
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.tif'}

    images = []
    seen = set()  # 用于去重

    # 遍历文件夹中的所有文件
    for file in folder_path.iterdir():
        if file.is_file():
            # 检查扩展名（不区分大小写）
            if file.suffix.lower() in valid_extensions:
                # 使用绝对路径去重
                abs_path = str(file.resolve())
                if abs_path not in seen:
                    seen.add(abs_path)
                    images.append(file)

    return images


def find_available_models():
    """查找所有可用的模型"""
    import re

    def natural_sort_key(text):
        """自然排序的key函数"""
        return [int(c) if c.isdigit() else c.lower()
                for c in re.split(r'(\d+)', text)]

    models = []
    if config.MODEL_DIR.exists():
        for model_dir in config.MODEL_DIR.iterdir():
            if model_dir.is_dir():
                best_model = model_dir / 'best.pt'
                if best_model.exists():
                    models.append(model_dir.name)

    # 使用自然排序
    return sorted(models, key=natural_sort_key)


def select_model():
    """交互式选择模型"""
    available_models = find_available_models()

    if not available_models:
        print("=" * 80)
        print("❌ 没有找到可用的模型")
        print("=" * 80)
        print(f"\n模型目录: {config.MODEL_DIR}")
        print("\n💡 提示:")
        print("   1. 请先训练模型")
        print("   2. 运行: python train/train_single.py")
        return None

    print("=" * 80)
    print("🔍 可用的模型")
    print("=" * 80)
    for idx, model_name in enumerate(available_models, 1):
        model_path = config.MODEL_DIR / model_name / 'best.pt'
        # 显示模型大小
        size_mb = model_path.stat().st_size / (1024 * 1024)
        print(f"  {idx}. {model_name:<15} ({size_mb:.1f} MB)")

    while True:
        choice = input(f"\n请选择模型 (1-{len(available_models)}): ").strip()
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(available_models):
                return available_models[idx]
            else:
                print(f"❌ 请输入 1-{len(available_models)} 之间的数字")
        except ValueError:
            print("❌ 请输入有效的数字")


def select_test_mode():
    """选择测试模式"""
    print("\n" + "=" * 80)
    print("📂 选择测试模式")
    print("=" * 80)
    print("  1. 测试整个文件夹")
    print("  2. 测试单张图片")

    while True:
        choice = input("\n请选择测试模式 (1-2): ").strip()
        if choice == '1':
            return 'folder'
        elif choice == '2':
            return 'single'
        else:
            print("❌ 请输入 1 或 2")


def select_folder(youfeng_type):
    """选择要测试的文件夹"""
    dataset_path = config.DATASET_DIR / youfeng_type

    if not dataset_path.exists():
        print_error(f"数据集目录不存在: {dataset_path}")
        return None, None

    # 查找所有可能的文件夹
    folders = []

    # 添加 train/val/test 下的正面和反面文件夹
    for split in ['train', 'val', 'test']:
        split_dir = dataset_path / split
        if split_dir.exists():
            for class_name in ['正面', 'front', '反面', 'back']:
                class_dir = split_dir / class_name
                if class_dir.exists():
                    # 收集图片
                    images = collect_images(class_dir)
                    if len(images) > 0:
                        folders.append({
                            'path': class_dir,
                            'name': f"{split}/{class_name}",
                            'count': len(images)
                        })

    if not folders:
        print(f"\n❌ 在 {dataset_path} 下没有找到包含图片的文件夹")
        print("\n💡 提示:")
        print(f"   1. 检查数据集路径: {dataset_path}")
        print(f"   2. 确保存在 train/val/test 文件夹")
        print(f"   3. 确保文件夹内有图片")
        return None, None

    print("\n" + "=" * 80)
    print("📂 可用的文件夹")
    print("=" * 80)
    for idx, folder in enumerate(folders, 1):
        print(f"  {idx}. {folder['name']:<20} ({folder['count']:>3} 张图片)")

    while True:
        choice = input(f"\n请选择文件夹 (1-{len(folders)}): ").strip()
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(folders):
                selected = folders[idx]

                # 判断预期标签
                folder_name = selected['name'].lower()
                if '正面' in folder_name or 'front' in folder_name:
                    expected_label = '正面'
                elif '反面' in folder_name or 'back' in folder_name:
                    expected_label = '反面'
                else:
                    expected_label = None

                return selected['path'], expected_label
            else:
                print(f"❌ 请输入 1-{len(folders)} 之间的数字")
        except ValueError:
            print("❌ 请输入有效的数字")


def select_custom_image():
    """选择自定义路径的图片"""
    print("\n" + "=" * 80)
    print("🔍 自定义图片路径")
    print("=" * 80)
    print("提示：")
    print("  - 支持绝对路径和相对路径")
    print("  - 支持格式：.jpg, .jpeg, .png, .bmp, .gif, .tiff, .tif")
    print("  - 输入 'q' 返回上一级")

    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.tif'}

    while True:
        path_input = input("\n请输入图片路径: ").strip()

        # 退出
        if path_input.lower() == 'q':
            return None

        # 去除可能的引号
        path_input = path_input.strip('"').strip("'")

        # 转换为Path对象
        image_path = Path(path_input)

        # 验证路径
        if not image_path.exists():
            print(f"❌ 路径不存在: {image_path}")
            print("   请检查路径是否正确")
            continue

        if not image_path.is_file():
            print(f"❌ 不是文件: {image_path}")
            continue

        # 验证文件格式
        if image_path.suffix.lower() not in valid_extensions:
            print(f"❌ 不支持的图片格式: {image_path.suffix}")
            print(f"   支持的格式: {', '.join(valid_extensions)}")
            continue

        # 验证文件大小（可选）
        file_size = image_path.stat().st_size
        if file_size == 0:
            print(f"❌ 文件为空: {image_path}")
            continue

        if file_size > 50 * 1024 * 1024:  # 50MB
            print(f"⚠️  文件较大: {file_size / 1024 / 1024:.2f} MB")
            confirm = input("   是否继续？(y/n): ").strip().lower()
            if confirm != 'y':
                continue

        print(f"\n✅ 已选择图片: {image_path.name}")
        print(f"   文件大小: {file_size / 1024:.2f} KB")
        return image_path


def select_image(youfeng_type):
    """选择要测试的单张图片"""
    dataset_path = config.DATASET_DIR / youfeng_type

    # 收集所有图片
    images = []

    if dataset_path.exists():
        for split in ['train', 'val', 'test']:
            split_dir = dataset_path / split
            if split_dir.exists():
                for class_name in ['正面', 'front', '反面', 'back']:
                    class_dir = split_dir / class_name
                    if class_dir.exists():
                        imgs = collect_images(class_dir)
                        for img in imgs:
                            images.append({
                                'path': img,
                                'name': f"{split}/{class_name}/{img.name}"
                            })

    print("\n" + "=" * 80)
    print("📷 图片选择")
    print("=" * 80)

    if images:
        print(f"找到 {len(images)} 张数据集图片")

        # 显示前20张
        display_count = min(20, len(images))
        for idx, img in enumerate(images[:display_count], 1):
            print(f"  {idx}. {img['name']}")

        if len(images) > display_count:
            print(f"  ... 还有 {len(images) - display_count} 张图片")

        print(f"\n  0. 🔍 自定义路径（输入任意图片路径）")
    else:
        print("❌ 数据集中没有找到图片")
        print("\n  0. 🔍 自定义路径（输入任意图片路径）")

    while True:
        if images:
            choice = input(f"\n请选择 (0=自定义路径, 1-{len(images)}=数据集图片): ").strip()
        else:
            choice = input(f"\n请输入 0 选择自定义路径: ").strip()

        # 自定义路径
        if choice == '0':
            return select_custom_image()

        # 选择数据集图片
        if images:
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(images):
                    return images[idx]['path']
                else:
                    print(f"❌ 请输入 0-{len(images)} 之间的数字")
            except ValueError:
                print("❌ 请输入有效的数字")
        else:
            print("❌ 请输入 0 选择自定义路径")


def test_single_image(model, image_path, device):
    """测试单张图片"""
    results = model.predict(source=str(image_path), verbose=False, device=device)
    predicted = results[0].names[results[0].probs.top1]
    confidence = results[0].probs.top1conf.item()

    # 获取所有类别概率
    probs = results[0].probs
    all_probs = {}
    for i, prob in enumerate(probs.data.cpu().numpy()):
        class_name = results[0].names[i]
        all_probs[class_name] = float(prob)

    return {
        'predicted': predicted,
        'confidence': confidence,
        'all_probs': all_probs
    }


def test_folder(model, folder_path, device, expected_label=None):
    """测试文件夹中的所有图片"""
    # 收集图片
    images = collect_images(folder_path)

    print(f"\n📂 测试文件夹: {folder_path}")
    print(f"   图片数量: {len(images)} 张")

    # 显示图片格式分布
    extensions = Counter([img.suffix.lower() for img in images])
    print(f"   图片格式: {dict(extensions)}")

    if expected_label:
        print(f"   预期标签: {expected_label}")

    if len(images) == 0:
        print("\n❌ 文件夹中没有图片！")
        return

    # 测试所有图片
    results = []
    correct = 0
    wrong = 0

    print(f"\n⏳ 开始预测...")
    for img in tqdm(images, desc="预测进度"):
        try:
            result = test_single_image(model, img, device)
            result['image'] = img.name
            result['image_path'] = str(img)

            # 如果有预期标签，判断是否正确
            if expected_label:
                # 标准化标签（支持中英文）
                predicted = result['predicted']

                # 简单判断：如果预测和预期都包含"正面"或"反面"关键词
                is_correct = (
                    ('正面' in predicted or 'front' in predicted.lower()) and
                    ('正面' in expected_label or 'front' in expected_label.lower())
                ) or (
                    ('反面' in predicted or 'back' in predicted.lower()) and
                    ('反面' in expected_label or 'back' in expected_label.lower())
                )

                result['correct'] = is_correct
                result['expected'] = expected_label

                if is_correct:
                    correct += 1
                else:
                    wrong += 1

            results.append(result)
        except Exception as e:
            print(f"\n⚠️  预测失败: {img.name} - {e}")
            continue

    # 显示结果
    print("\n" + "=" * 80)
    print("📊 预测结果")
    print("=" * 80)

    if expected_label:
        total = correct + wrong
        accuracy = correct / total if total > 0 else 0
        print(f"\n✅ 正确: {correct}/{total} ({accuracy:.2%})")
        print(f"❌ 错误: {wrong}/{total}")

        # 评价
        if accuracy >= 0.95:
            print(f"📈 评价: ✅ 优秀！准确率 ≥ 95%")
        elif accuracy >= 0.90:
            print(f"📈 评价: ✅ 良好！准确率 ≥ 90%")
        elif accuracy >= 0.85:
            print(f"📈 评价: ⚠️  一般。准确率 ≥ 85%")
        else:
            print(f"📈 评价: ❌ 较差。准确率 < 85%")

        # 显示错误案例
        errors = [r for r in results if not r.get('correct', True)]
        if errors:
            print(f"\n" + "=" * 80)
            print(f"❌ 错误预测 ({len(errors)} 个)")
            print("=" * 80)
            for err in errors[:10]:
                print(f"   {err['image']}")
                print(f"      预测: {err['predicted']} (置信度: {err['confidence']:.2%})")
                print(f"      预期: {err['expected']}")
            if len(errors) > 10:
                print(f"   ... 还有 {len(errors) - 10} 个错误")
    else:
        # 统计各类别数量
        predictions = Counter([r['predicted'] for r in results])

        print(f"\n预测分布:")
        for label, count in predictions.most_common():
            percentage = count / len(results)
            bar = "█" * int(percentage * 50)
            print(f"   {label:<10} {count:>4} 张 ({percentage:>6.2%})  {bar}")

    # 显示部分详细结果
    print(f"\n" + "=" * 80)
    print("📋 详细结果 (前10张)")
    print("=" * 80)

    for idx, r in enumerate(results[:10], 1):
        status = ""
        if expected_label:
            status = " ✅" if r.get('correct', False) else " ❌"

        print(f"\n{idx}. {r['image']}{status}")
        print(f"   预测: {r['predicted']} (置信度: {r['confidence']:.2%})")
        print(f"   概率: ", end="")
        for label, prob in sorted(r['all_probs'].items(), key=lambda x: x[1], reverse=True):
            print(f"{label}={prob:.2%} ", end="")
        print()

    if len(results) > 10:
        print(f"\n... 还有 {len(results) - 10} 张图片")

    print("=" * 80)


def test_single_image_display(model, image_path, device):
    """测试并显示单张图片结果"""
    print(f"\n📁 图片路径: {image_path}")
    print(f"   绝对路径: {image_path.resolve()}")
    print(f"\n⏳ 开始预测...")

    try:
        result = test_single_image(model, image_path, device)

        print("\n" + "=" * 80)
        print("📊 预测结果")
        print("=" * 80)

        print(f"\n图片: {image_path.name}")
        print(f"预测类别: {result['predicted']}")
        print(f"置信度: {result['confidence']:.2%}")

        # 置信度评价
        if result['confidence'] >= 0.95:
            print(f"评价: ✅ 非常确定")
        elif result['confidence'] >= 0.85:
            print(f"评价: ✅ 比较确定")
        elif result['confidence'] >= 0.70:
            print(f"评价: ⚠️  一般确定")
        else:
            print(f"评价: ⚠️  不太确定，建议人工复核")

        print(f"\n所有类别概率:")
        for label, prob in sorted(result['all_probs'].items(), key=lambda x: x[1], reverse=True):
            bar = "█" * int(prob * 50)
            print(f"   {label:<10} {prob:>6.2%}  {bar}")

        print("=" * 80)

    except Exception as e:
        print(f"\n❌ 预测失败: {str(e)}")
        print(f"   请检查图片是否损坏或格式是否正确")
        import traceback
        traceback.print_exc()


def main():
    """主函数"""
    print_banner("🎯 油封正反面分类模型测试工具")

    # 1. 选择模型
    youfeng_type = select_model()
    if not youfeng_type:
        return

    print_success(f"已选择模型: {youfeng_type}")

    # 2. 加载模型
    model_path = config.MODEL_DIR / youfeng_type / 'best.pt'
    print(f"\n⏳ 加载模型: {model_path}")

    try:
        model = YOLO(str(model_path))
        device = 0 if torch.cuda.is_available() else 'cpu'
        print(f"🖥️  设备: {'GPU' if device == 0 else 'CPU'}")
        print_success("模型加载成功")
    except Exception as e:
        print_error(f"模型加载失败: {e}")
        return

    # 3. 选择测试模式
    test_mode = select_test_mode()

    # 4. 执行测试
    if test_mode == 'folder':
        folder_path, expected_label = select_folder(youfeng_type)
        if folder_path:
            test_folder(model, folder_path, device, expected_label)

    elif test_mode == 'single':
        image_path = select_image(youfeng_type)
        if image_path:
            test_single_image_display(model, image_path, device)

    print("\n✅ 测试完成！")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ 用户中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()