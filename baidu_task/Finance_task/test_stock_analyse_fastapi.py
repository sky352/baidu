#!/usr/bin/env python
# -*- coding: utf-8 -*-

import pytest
import json
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from Finance_task.stock_analyse_fastapi import app, BosInferRequest
import os

# 创建测试客户端
client = TestClient(app)

class TestInferFromMultipleBos:
    """测试 infer_from_multiple_bos 端点"""
    
    def test_infer_from_multiple_bos_single_url(self):
        """测试单个BOS URL的正常处理"""
        # 模拟的BOS响应数据
        mock_bos_data = [
            {
                "query_info": [
                    {"query": "股票开户", "query_type": "search"},
                    {"query": "今日股价", "query_type": "news"}
                ]
            }
        ]
        
        # 模拟的推理响应
        mock_infer_response = [
            {
                "query": "股票开户",
                "query_type": "search",
                "prediction": {"股票意向强度": "高意向", "判断理由": "证券服务类"},
                "raw_output": "mock_output_1"
            },
            {
                "query": "今日股价",
                "query_type": "news", 
                "prediction": {"股票意向强度": "高意向", "判断理由": "行情分析类"},
                "raw_output": "mock_output_2"
            }
        ]
        
        with patch('Finance_task.stock_analyse_fastapi.requests.get') as mock_get, \
             patch('Finance_task.stock_analyse_fastapi.infer_batch') as mock_infer:
            
            # 设置模拟返回值
            mock_get.return_value.json.return_value = mock_bos_data
            mock_infer.return_value = mock_infer_response
            
            # 构建请求
            request_data = {
                "bos_urls": ["http://mock-bos.com/data1.json"],
                "batch_size": 64
            }
            
            # 发送请求
            response = client.post("/infer_from_multiple_bos", json=request_data)
            
            # 验证响应
            assert response.status_code == 200
            data = response.json()
            assert data["total"] == 2
            assert len(data["results"]) == 2
            assert data["results"][0]["query"] == "股票开户"
            assert data["results"][1]["query"] == "今日股价"
            
            # 验证mock调用
            mock_get.assert_called_once_with("http://mock-bos.com/data1.json", timeout=300)
            mock_infer.assert_called_once()
    
    def test_infer_from_multiple_bos_multiple_urls(self):
        """测试多个BOS URL的处理"""
        # 模拟的BOS响应数据
        mock_bos_data_1 = [
            {
                "query_info": [
                    {"query": "股票开户", "query_type": "search"}
                ]
            }
        ]
        
        mock_bos_data_2 = [
            {
                "query_info": [
                    {"query": "今日股价", "query_type": "news"}
                ]
            }
        ]
        
        # 模拟的推理响应
        mock_infer_response_1 = [
            {
                "query": "股票开户",
                "query_type": "search",
                "prediction": {"股票意向强度": "高意向", "判断理由": "证券服务类"},
                "raw_output": "mock_output_1"
            }
        ]
        
        mock_infer_response_2 = [
            {
                "query": "今日股价",
                "query_type": "news",
                "prediction": {"股票意向强度": "高意向", "判断理由": "行情分析类"},
                "raw_output": "mock_output_2"
            }
        ]
        
        with patch('Finance_task.stock_analyse_fastapi.requests.get') as mock_get, \
             patch('Finance_task.stock_analyse_fastapi.infer_batch') as mock_infer:
            
            # 设置模拟返回值（调用两次返回不同数据）
            mock_get.side_effect = [
                MagicMock(json=MagicMock(return_value=mock_bos_data_1)),
                MagicMock(json=MagicMock(return_value=mock_bos_data_2))
            ]
            mock_infer.side_effect = [mock_infer_response_1, mock_infer_response_2]
            
            # 构建请求
            request_data = {
                "bos_urls": [
                    "http://mock-bos.com/data1.json",
                    "http://mock-bos.com/data2.json"
                ],
                "batch_size": 64
            }
            
            # 发送请求
            response = client.post("/infer_from_multiple_bos", json=request_data)
            
            # 验证响应
            assert response.status_code == 200
            data = response.json()
            assert data["total"] == 2
            assert len(data["results"]) == 2
            
            # 验证mock调用次数
            assert mock_get.call_count == 2
            assert mock_infer.call_count == 2
            
            # 验证URL调用顺序
            calls = mock_get.call_args_list
            assert calls[0][0][0] == "http://mock-bos.com/data1.json"
            assert calls[1][0][0] == "http://mock-bos.com/data2.json"
    
    def test_infer_from_multiple_bos_batch_processing(self):
        """测试批量处理逻辑（batch_size小于数据量）"""
        # 模拟大量数据
        mock_bos_data = [
            {
                "query_info": [
                    {"query": f"query_{i}", "query_type": "search"} for i in range(100)
                ]
            }
        ]
        
        # 模拟推理响应
        mock_infer_responses = []
        for i in range(0, 100, 32):
            batch_results = [
                {
                    "query": f"query_{j}",
                    "query_type": "search",
                    "prediction": {"股票意向强度": "高意向", "判断理由": "测试"},
                    "raw_output": f"mock_output_{j}"
                }
                for j in range(i, min(i+32, 100))
            ]
            mock_infer_responses.append(batch_results)
        
        with patch('Finance_task.stock_analyse_fastapi.requests.get') as mock_get, \
             patch('Finance_task.stock_analyse_fastapi.infer_batch') as mock_infer:
            
            mock_get.return_value.json.return_value = mock_bos_data
            mock_infer.side_effect = mock_infer_responses
            
            # 构建请求（小批量大小）
            request_data = {
                "bos_urls": ["http://mock-bos.com/data.json"],
                "batch_size": 32  # 小批量测试分批逻辑
            }
            
            # 发送请求
            response = client.post("/infer_from_multiple_bos", json=request_data)
            
            # 验证响应
            assert response.status_code == 200
            data = response.json()
            assert data["total"] == 100
            assert len(data["results"]) == 100
            
            # 验证分批次调用（100/32=4次，但最后一次只有4个元素）
            assert mock_infer.call_count == 4
    
    def test_infer_from_multiple_bos_empty_urls(self):
        """测试空URL列表"""
        request_data = {
            "bos_urls": [],
            "batch_size": 64
        }
        
        response = client.post("/infer_from_multiple_bos", json=request_data)
        
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 0
        assert data["results"] == []
    
    def test_infer_from_multiple_bos_zero_batch_size(self):
        """测试批量大小为0的情况"""
        request_data = {
            "bos_urls": ["http://mock-bos.com/data.json"],
            "batch_size": 0
        }
        
        response = client.post("/infer_from_multiple_bos", json=request_data)
        
        # 应该返回空结果，因为无法处理0批量大小
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 0
        assert data["results"] == []
    
    def test_infer_from_multiple_bos_empty_query_items(self):
        """测试BOS数据中包含空query的情况"""
        mock_bos_data = [
            {
                "query_info": [
                    {"query": "股票开户", "query_type": "search"},
                    {"query": "", "query_type": "empty"},  # 空query应该被过滤
                    {"query": "   ", "query_type": "whitespace"},  # 只有空格的query应该被过滤
                    {"query": "今日股价", "query_type": "news"}
                ]
            }
        ]
        
        mock_infer_response = [
            {
                "query": "股票开户",
                "query_type": "search",
                "prediction": {"股票意向强度": "高意向", "判断理由": "证券服务类"},
                "raw_output": "mock_output_1"
            },
            {
                "query": "今日股价",
                "query_type": "news",
                "prediction": {"股票意向强度": "高意向", "判断理由": "行情分析类"},
                "raw_output": "mock_output_2"
            }
        ]
        
        with patch('Finance_task.stock_analyse_fastapi.requests.get') as mock_get, \
             patch('Finance_task.stock_analyse_fastapi.infer_batch') as mock_infer:
            
            mock_get.return_value.json.return_value = mock_bos_data
            mock_infer.return_value = mock_infer_response
            
            request_data = {
                "bos_urls": ["http://mock-bos.com/data.json"],
                "batch_size": 64
            }
            
            response = client.post("/infer_from_multiple_bos", json=request_data)
            
            assert response.status_code == 200
            data = response.json()
            # 应该只有2个有效结果（空query被过滤）
            assert data["total"] == 2
            assert len(data["results"]) == 2
    
    def test_infer_from_multiple_bos_network_error(self):
        """测试网络错误情况"""
        with patch('Finance_task.stock_analyse_fastapi.requests.get') as mock_get:
            # 模拟网络错误
            mock_get.side_effect = Exception("Network error")
            
            request_data = {
                "bos_urls": ["http://mock-bos.com/data.json"],
                "batch_size": 64
            }
            
            # 应该捕获异常并返回错误响应
            response = client.post("/infer_from_multiple_bos", json=request_data)
            
            # FastAPI默认会返回500错误
            assert response.status_code == 500
    
    def test_infer_from_multiple_bos_invalid_json(self):
        """测试返回无效JSON的情况"""
        with patch('Finance_task.stock_analyse_fastapi.requests.get') as mock_get:
            # 模拟返回无效JSON
            mock_response = MagicMock()
            mock_response.json.side_effect = json.JSONDecodeError("Invalid JSON", "doc", 0)
            mock_get.return_value = mock_response
            
            request_data = {
                "bos_urls": ["http://mock-bos.com/data.json"],
                "batch_size": 64
            }
            
            response = client.post("/infer_from_multiple_bos", json=request_data)
            
            # 应该返回500错误
            assert response.status_code == 500
    
    def test_infer_from_multiple_bos_missing_query_info(self):
        """测试BOS数据中缺少query_info字段的情况"""
        mock_bos_data = [
            {
                "other_field": "value"  # 没有query_info字段
            },
            {
                "query_info": [
                    {"query": "股票开户", "query_type": "search"}
                ]
            }
        ]
        
        mock_infer_response = [
            {
                "query": "股票开户",
                "query_type": "search",
                "prediction": {"股票意向强度": "高意向", "判断理由": "证券服务类"},
                "raw_output": "mock_output"
            }
        ]
        
        with patch('Finance_task.stock_analyse_fastapi.requests.get') as mock_get, \
             patch('Finance_task.stock_analyse_fastapi.infer_batch') as mock_infer:
            
            mock_get.return_value.json.return_value = mock_bos_data
            mock_infer.return_value = mock_infer_response
            
            request_data = {
                "bos_urls": ["http://mock-bos.com/data.json"],
                "batch_size": 64
            }
            
            response = client.post("/infer_from_multiple_bos", json=request_data)
            
            assert response.status_code == 200
            data = response.json()
            # 只有有query_info的数据会被处理
            assert data["total"] == 1
            assert len(data["results"]) == 1

def test_bos_infer_request_model():
    """测试BosInferRequest数据模型"""
    # 测试正常数据
    request = BosInferRequest(
        bos_urls=["http://example.com/data1.json", "http://example.com/data2.json"],
        batch_size=32
    )
    
    assert request.bos_urls == ["http://example.com/data1.json", "http://example.com/data2.json"]
    assert request.batch_size == 32
    
    # 测试默认值
    request_default = BosInferRequest(bos_urls=["http://example.com/data.json"])
    assert request_default.batch_size == 64  # 默认值

if __name__ == "__main__":
    pytest.main([__file__, "-v"])