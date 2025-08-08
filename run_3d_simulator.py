"""
运行三维电磁场模拟器的启动脚本
"""

import subprocess
import sys
import os

def main():
    # 获取当前目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    print("=" * 60)
    print("🌟 三维电磁场模拟器")
    print("=" * 60)
    print()
    print("功能特性:")
    print("✅ 三维静电场模拟 (基于库仑定律和勒让德多项式)")
    print("✅ 三维磁场模拟 (基于毕奥-萨伐尔定律)")
    print("✅ 三维电磁波模拟 (球面波解)")
    print("✅ 三维天线方向图 (球谐函数)")
    print("✅ 交互式3D可视化")
    print("✅ 特殊函数数学分析")
    print()
    print("支持的元素:")
    print("🔵 3D点电荷 (任意位置)")
    print("⚪ 球形导体")
    print("🔲 圆柱形导体") 
    print("🔄 电流环 (各方向)")
    print("📡 电磁波源")
    print()
    
    # 检查是否在虚拟环境中
    venv_python = os.path.join(current_dir, '.venv', 'bin', 'python')
    
    if os.path.exists(venv_python):
        print(f"✅ 使用虚拟环境: {venv_python}")
        python_cmd = venv_python
    else:
        print("⚠️  使用系统Python")
        python_cmd = sys.executable
    
    # 启动3D模拟器
    simulator_script = os.path.join(current_dir, 'electromagnetic_3d_simulator.py')
    
    print()
    print("🚀 启动三维模拟器...")
    print("📱 请在浏览器中访问: http://localhost:8051")
    print()
    print("💡 使用提示:")
    print("1. 选择模拟模式 (静电场/磁场/电磁波/天线)")
    print("2. 添加电荷/导体/电流环/波源")
    print("3. 调整3D显示参数")
    print("4. 点击'更新3D图形'查看结果")
    print("5. 可以旋转、缩放、平移3D图形")
    print()
    print("按 Ctrl+C 停止服务器")
    print("=" * 60)
    
    try:
        # 运行3D模拟器
        subprocess.run([python_cmd, simulator_script], check=True)
    except KeyboardInterrupt:
        print("\\n\\n🛑 服务器已停止")
    except subprocess.CalledProcessError as e:
        print(f"\\n❌ 启动失败: {e}")
        print("\\n请检查依赖包是否安装完整")
    except FileNotFoundError:
        print(f"\\n❌ 找不到Python解释器: {python_cmd}")

if __name__ == "__main__":
    main()
