#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
GPU 资源清理脚本
用于清理残存的 car_intent_core 子进程
"""
import os
import subprocess
import signal
import sys
import time

def find_car_intent_processes():
    """查找正在运行的 car_intent_core 进程"""
    try:
        # 查找包含 car_intent_core 的进程
        result = subprocess.run([
            'ps', 'aux'
        ], capture_output=True, text=True)
        
        car_processes = []
        for line in result.stdout.split('\n'):
            if 'car_intent_core' in line and 'python' in line:
                parts = line.split()
                if len(parts) >= 2:
                    pid = int(parts[1])
                    car_processes.append((pid, ' '.join(parts[10:])))
        
        return car_processes
    except Exception as e:
        print(f"查找进程失败: {e}")
        return []

def force_kill_gpu_processes():
    """强制杀死所有 GPU 相关进程"""
    print("正在查找 GPU 进程...")
    
    # 1. 查找 car_intent_core 进程
    car_processes = find_car_intent_processes()
    
    if car_processes:
        print(f"找到 {len(car_processes)} 个残留进程:")
        for pid, cmd in car_processes:
            print(f"  PID {pid}: {cmd[:100]}...")
            
            try:
                os.kill(pid, signal.SIGTERM)
                print(f"  ✓ 已发送终止信号到进程 {pid}")
                time.sleep(1)
                
                # 检查是否还在运行
                if os.path.exists(f"/proc/{pid}"):
                    os.kill(pid, signal.SIGKILL)
                    print(f"  ⚠ 强制杀死进程 {pid}")
            except ProcessLookupError:
                print(f"  ✓ 进程 {pid} 已结束")
            except Exception as e:
                print(f"  ✗ 清理进程 {pid} 失败: {e}")
    else:
        print("✓ 未找到残留的 car_intent_core 进程")
    
    # 2. 检查 GPU 使用情况
    try:
        nvidia_result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
        print("\n当前 GPU 状态:")
        print(nvidia_result.stdout[:500] + "...")
    except:
        print("\n无法获取 GPU 状态")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--force":
        force_kill_gpu_processes()
    else:
        print("GPU 清理脚本")
        print("用法:")
        print("  python gpu_cleanup.py          # 查看进程状态")
        print("  python gpu_cleanup.py --force  # 强制清理")
        
        car_processes = find_car_intent_processes()
        if car_processes:
            print(f"\n发现 {len(car_processes)} 个残留进程 (使用 --force 清理)")
            for pid, cmd in car_processes:
                print(f"  PID {pid}: {cmd[:80]}...")
        else:
            print("\n✓ 未发现残留进程")