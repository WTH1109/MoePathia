#!/usr/bin/env python3
"""
MoePathia 环境检查脚本
检查所有必需的依赖项是否正确安装
"""

import sys
import importlib

def check_package(package_name, import_name=None):
    """检查包是否可导入"""
    try:
        importlib.import_module(import_name or package_name)
        print(f"✅ {package_name} - 已安装")
        return True
    except ImportError:
        print(f"❌ {package_name} - 未安装")
        return False

def main():
    """主检查函数"""
    print("🔍 MoePathia 环境依赖检查")
    print("=" * 50)

    required_packages = [
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("pytorch-lightning", "pytorch_lightning"),
        ("torchmetrics", "torchmetrics"),
        ("torch-geometric", "torch_geometric"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scikit-learn", "sklearn"),
        ("xgboost", "xgboost"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("PIL", "PIL"),
        ("cv2", "cv2"),
        ("tqdm", "tqdm"),
        ("shap", "shap"),
        ("clip", "clip"),
    ]

    failed_packages = []

    for package, import_name in required_packages:
        if not check_package(package, import_name):
            failed_packages.append(package)

    print("\n" + "=" * 50)

    if failed_packages:
        print(f"❌ 缺少 {len(failed_packages)} 个依赖包:")
        for package in failed_packages:
            print(f"   - {package}")
        print("\n💡 解决方案:")
        print("   pip install -r requirements.txt")
        return False
    else:
        print("✅ 所有依赖包已正确安装!")
        print("\n🚀 MoePathia 环境配置完成，可以开始训练!")
        return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)