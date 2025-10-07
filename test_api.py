import requests
import json

def test_local_api():
    """测试本地API"""
    base_url = "http://localhost:5000"
    
    print("=== 测试本地API ===")
    try:
        # 测试健康检查
        response = requests.get(f"{base_url}/health")
        print("健康检查:", response.status_code, response.json())
        
        # 测试利润分析
        profit_data = {
            "products": [
                {"name": "产品A", "profit": 100, "demand": 200, "production_cost": 50},
                {"name": "产品B", "profit": 150, "demand": 150, "production_cost": 60}
            ]
        }
        response = requests.post(f"{base_url}/analyze/profit-priority", json=profit_data)
        print("利润分析:", response.status_code)
        
        return True
    except Exception as e:
        print(f"测试失败: {e}")
        return False

if __name__ == "__main__":
    test_local_api()
