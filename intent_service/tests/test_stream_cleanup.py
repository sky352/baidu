#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试流式接口的进程清理功能
模拟客户端断开连接时的情况
"""
import os
import requests
import time
import json

CAR_SERVICE_URL = os.getenv("CAR_SERVICE_URL", "http://127.0.0.1:8004").rstrip("/")
TEST_INPUT_PATH = os.getenv("TEST_INPUT_PATH", "test.json")

def test_stream_interruption():
    """测试客户端断开连接时子进程是否正常清理"""
    
    print("🔧 测试流式接口进程清理功能...")
    
    # 构造请求数据
    test_data = {
        "input_path": TEST_INPUT_PATH,
        "model_params": {
            "model": "Qwen3-30B-A3B-Instruct-2507",
            "batch_size": 512,
            "tp_size": 1,
            "max_tokens": 128,
            "temperature": 0.0,
            "top_p": 1.0
        },
        "on_demand": True,
        "gpu_mem_free_mb": 30000,
        "gpu_util_max": 10
    }
    
    try:
        # 检查服务状态
        health_resp = requests.get(f"{CAR_SERVICE_URL}/health")
        print(f"✅ 服务健康状态: {health_resp.json()}")
        
        # 检查当前进程状态
        process_resp = requests.get(f"{CAR_SERVICE_URL}/monitor/processes")
        processes = process_resp.json()
        print(f"📊 当前活跃进程数: {processes['alive_count']}")
        
        # 启动流式请求但提前中断
        print("⏳ 启动流式请求（将提前中断）...")
        
        try:
            # 发送请求但提前断开
            response = requests.post(
                f"{CAR_SERVICE_URL}/car/infer_file_stream",
                json=test_data,
                stream=True,
                timeout=5  # 5秒超时，模拟快速中断
            )
            
            # 读取第一行后立即中断
            line_count = 0
            for line in response.iter_lines(decode_unicode=True):
                if line:
                    print(f"📨 接收: {line}")
                    line_count += 1
                
                # 读取几行后模拟客户端断开
                if line_count >= 3:
                    print("🛑 模拟客户端断开连接...")
                    response.close()  # 断开连接
                    break
                    
        except requests.exceptions.Timeout:
            print("?? 请求超时（模拟断开连接）")
        except requests.exceptions.RequestException as e:
            print(f"🛑 连接异常: {e}")
        
        # 等待一下让清理逻辑执行
        print("⏳ 等待2秒让清理逻辑执行...")
        time.sleep(2)
        
        # 检查进程是否被清理
        process_resp = requests.get(f"{CAR_SERVICE_URL}/monitor/processes")
        processes = process_resp.json()
        print(f"📊 清理后活跃进程数: {processes['alive_count']}")
        
        if processes['alive_count'] == 0:
            print("✅ 测试通过：客户端断开时子进程被正确清理")
        else:
            print("❌ 测试失败：检测到残留子进程")
            print("残留进程详情:", json.dumps(processes, indent=2))
            
    except Exception as e:
        print(f"❌ 测试异常: {e}")
        import traceback
        traceback.print_exc()

def test_cleanup_api():
    """测试强制清理API"""
    print("\n🧹 测试强制清理API...")
    
    try:
        # 强制清理
        cleanup_resp = requests.post(f"{CAR_SERVICE_URL}/monitor/cleanup")
        result = cleanup_resp.json()
        print(f"强制清理结果: {result}")
    except Exception as e:
        print(f"清理API测试失败: {e}")

if __name__ == "__main__":
    print("=" * 50)
    print("汽车服务GPU资源清理测试")
    print("=" * 50)
    
    test_stream_interruption()
    test_cleanup_api()
    
    print("\n" + "=" * 50)
    print("测试完成")
    print("=" * 50)
