from flask import Flask, request, jsonify
from flask_cors import CORS
import pulp
import pandas as pd
import numpy as np
import logging
from datetime import datetime
import json

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # 启用跨域请求

class ProductionOptimizer:
    """生产优化器核心类"""
    
    def __init__(self):
        self.setup_parameters()
        logger.info("ProductionOptimizer initialized")
    
    def setup_parameters(self):
        """设置生产参数"""
        # 产品资源需求（从iBizSim规则中提取）
        self.product_resources = {
            'A': {'machine': 100.0, 'labor': 80.0, 'material': 550.0},
            'B': {'machine': 150.0, 'labor': 100.0, 'material': 900.0},
            'C': {'machine': 220.0, 'labor': 120.0, 'material': 1500.0},
            'D': {'machine': 320.0, 'labor': 150.0, 'material': 2500.0}
        }
        
        # 产品价格（基于市场情况的假设）
        self.product_prices = {
            'A': 2000, 'B': 3000, 'C': 4500, 'D': 6000
        }
        
        # 产品利润率（基于iBizSim规则估算）
        self.product_profit_margins = {
            'A': 0.25, 'B': 0.30, 'C': 0.35, 'D': 0.40
        }
        
        # 计算单位原材料利润
        self.profit_per_material = {}
        for product in ['A', 'B', 'C', 'D']:
            profit = self.product_prices[product] * self.product_profit_margins[product]
            material_usage = self.product_resources[product]['material']
            self.profit_per_material[product] = profit / material_usage
        
        logger.info("Production parameters setup completed")
    
    def parse_demands(self, demands_input):
        """解析需求输入字符串"""
        try:
            demands = {}
            if isinstance(demands_input, str):
                parts = demands_input.split(',')
                for part in parts:
                    if ':' in part:
                        product, quantity = part.split(':')
                        product = product.strip().upper()
                        demands[product] = float(quantity.strip())
            elif isinstance(demands_input, dict):
                demands = demands_input
            else:
                demands = {"A": 500, "B": 400, "C": 300, "D": 200}
            
            # 确保所有产品都有值
            for product in ['A', 'B', 'C', 'D']:
                if product not in demands:
                    demands[product] = 0
            
            return demands
            
        except Exception as e:
            logger.error(f"Error parsing demands: {e}")
            return {"A": 500, "B": 400, "C": 300, "D": 200}
    
    def optimize_shortage(self, demands, shortage_level):
        """原材料短缺优化"""
        logger.info(f"Starting shortage optimization: demands={demands}, shortage={shortage_level}")
        
        try:
            # 计算总原材料需求
            total_material_needed = sum(
                demands[product] * self.product_resources[product]['material']
                for product in demands
            )
            available_material = total_material_needed * (1 - shortage_level)
            
            # 创建优化问题
            prob = pulp.LpProblem("Material_Shortage_Optimization", pulp.LpMaximize)
            
            # 决策变量
            production_vars = {}
            for product in ['A', 'B', 'C', 'D']:
                var_name = f"prod_{product}"
                production_vars[var_name] = pulp.LpVariable(
                    var_name, lowBound=0, upBound=demands.get(product, 0), cat='Integer'
                )
            
            # 目标函数：最大化利润
            profit_expr = pulp.lpSum([
                production_vars[f"prod_{product}"] * self.product_prices[product] * self.product_profit_margins[product]
                for product in ['A', 'B', 'C', 'D']
            ])
            prob += profit_expr
            
            # 原材料约束
            material_expr = pulp.lpSum([
                production_vars[f"prod_{product}"] * self.product_resources[product]['material']
                for product in ['A', 'B', 'C', 'D']
            ])
            prob += material_expr <= available_material
            
            # 求解
            prob.solve()
            
            # 提取结果
            production_plan = {}
            for product in ['A', 'B', 'C', 'D']:
                production_plan[product] = pulp.value(production_vars[f"prod_{product}"]) or 0
            
            # 计算各项指标
            total_profit = self.calculate_total_profit(production_plan)
            material_used = sum(production_plan[p] * self.product_resources[p]['material'] for p in production_plan)
            machine_used = sum(production_plan[p] * self.product_resources[p]['machine'] for p in production_plan)
            labor_used = sum(production_plan[p] * self.product_resources[p]['labor'] for p in production_plan)
            
            # 生成建议
            recommendations = self.generate_recommendations(production_plan, demands, shortage_level)
            
            result = {
                'production_plan': production_plan,
                'total_profit': total_profit,
                'resource_usage': {
                    'material': material_used,
                    'machine': machine_used,
                    'labor': labor_used
                },
                'resource_available': {
                    'material': available_material,
                    'machine': 500000,  # 假设值
                    'labor': 200000     # 假设值
                },
                'recommendations': recommendations,
                'optimization_status': pulp.LpStatus[prob.status]
            }
            
            logger.info(f"Shortage optimization completed: profit={total_profit}")
            return result
            
        except Exception as e:
            logger.error(f"Error in shortage optimization: {e}")
            raise e
    
    def multi_constraint_optimization(self, demands, constraints):
        """多约束优化"""
        logger.info(f"Starting multi-constraint optimization: demands={demands}, constraints={constraints}")
        
        try:
            prob = pulp.LpProblem("Multi_Constraint_Optimization", pulp.LpMaximize)
            
            # 决策变量
            production_vars = {}
            for product in ['A', 'B', 'C', 'D']:
                var_name = f"prod_{product}"
                production_vars[var_name] = pulp.LpVariable(
                    var_name, lowBound=0, upBound=demands.get(product, 0), cat='Integer'
                )
            
            # 目标函数
            profit_expr = pulp.lpSum([
                production_vars[f"prod_{product}"] * self.product_prices[product] * self.product_profit_margins[product]
                for product in ['A', 'B', 'C', 'D']
            ])
            prob += profit_expr
            
            # 多约束条件
            # 原材料约束
            if 'material' in constraints:
                material_expr = pulp.lpSum([
                    production_vars[f"prod_{product}"] * self.product_resources[product]['material']
                    for product in ['A', 'B', 'C', 'D']
                ])
                prob += material_expr <= constraints['material']
            
            # 机器工时约束
            if 'machine' in constraints:
                machine_expr = pulp.lpSum([
                    production_vars[f"prod_{product}"] * self.product_resources[product]['machine']
                    for product in ['A', 'B', 'C', 'D']
                ])
                prob += machine_expr <= constraints['machine']
            
            # 人工工时约束
            if 'labor' in constraints:
                labor_expr = pulp.lpSum([
                    production_vars[f"prod_{product}"] * self.product_resources[product]['labor']
                    for product in ['A', 'B', 'C', 'D']
                ])
                prob += labor_expr <= constraints['labor']
            
            # 求解
            prob.solve()
            
            # 提取结果
            production_plan = {}
            for product in ['A', 'B', 'C', 'D']:
                production_plan[product] = pulp.value(production_vars[f"prod_{product}"]) or 0
            
            total_profit = self.calculate_total_profit(production_plan)
            
            # 计算资源使用率
            resource_usage = {}
            if 'material' in constraints:
                material_used = sum(production_plan[p] * self.product_resources[p]['material'] for p in production_plan)
                resource_usage['material'] = material_used / constraints['material']
            
            if 'machine' in constraints:
                machine_used = sum(production_plan[p] * self.product_resources[p]['machine'] for p in production_plan)
                resource_usage['machine'] = machine_used / constraints['machine']
            
            if 'labor' in constraints:
                labor_used = sum(production_plan[p] * self.product_resources[p]['labor'] for p in production_plan)
                resource_usage['labor'] = labor_used / constraints['labor']
            
            result = {
                'production_plan': production_plan,
                'total_profit': total_profit,
                'resource_utilization': resource_usage,
                'optimization_status': pulp.LpStatus[prob.status]
            }
            
            logger.info(f"Multi-constraint optimization completed: profit={total_profit}")
            return result
            
        except Exception as e:
            logger.error(f"Error in multi-constraint optimization: {e}")
            raise e
    
    def analyze_profit_priority(self, demands):
        """利润优先级分析"""
        logger.info(f"Starting profit priority analysis: demands={demands}")
        
        try:
            # 计算单位原材料利润
            profit_per_material = {}
            for product in ['A', 'B', 'C', 'D']:
                profit = self.product_prices[product] * self.product_profit_margins[product]
                material_usage = self.product_resources[product]['material']
                profit_per_material[product] = profit / material_usage
            
            # 排序
            sorted_products = sorted(profit_per_material.items(), key=lambda x: x[1], reverse=True)
            
            # 计算总利润潜力
            total_profit_potential = sum(
                demands[product] * self.product_prices[product] * self.product_profit_margins[product]
                for product in demands
            )
            
            result = {
                'profit_priority': [
                    {
                        'product': product,
                        'profit_per_material': profit,
                        'priority_rank': i + 1,
                        'total_profit_potential': demands[product] * self.product_prices[product] * self.product_profit_margins[product]
                    }
                    for i, (product, profit) in enumerate(sorted_products)
                ],
                'total_profit_potential': total_profit_potential,
                'recommendation': f"生产优先级: {' → '.join([p[0] for p in sorted_products])}"
            }
            
            logger.info("Profit priority analysis completed")
            return result
            
        except Exception as e:
            logger.error(f"Error in profit priority analysis: {e}")
            raise e
    
    def calculate_total_profit(self, production_plan):
        """计算总利润"""
        return sum(
            production_plan[product] * self.product_prices[product] * self.product_profit_margins[product]
            for product in production_plan
        )
    
    def generate_recommendations(self, optimized_plan, original_demands, shortage_level):
        """生成优化建议"""
        recommendations = []
        
        # 分析各产品调整情况
        for product in ['A', 'B', 'C', 'D']:
            optimized = optimized_plan.get(product, 0)
            original = original_demands.get(product, 0)
            
            if original > 0:
                change_ratio = (optimized - original) / original
                
                if change_ratio < -0.3:
                    recommendations.append(f"📉 产品{product}生产量减少{(1-optimized/original)*100:.1f}%，建议关注客户关系维护")
                elif change_ratio > 0.2:
                    recommendations.append(f"📈 产品{product}生产量增加{(optimized/original-1)*100:.1f}%，请确保供应链稳定")
        
        # 总体建议
        total_original = sum(original_demands.values())
        total_optimized = sum(optimized_plan.values())
        reduction_ratio = (total_original - total_optimized) / total_original
        
        if reduction_ratio > 0.1:
            recommendations.append(f"🔍 总体产量减少{reduction_ratio*100:.1f}%，建议重新评估市场需求预测")
        
        # 添加战略建议
        if shortage_level > 0.3:
            recommendations.append("🚨 严重原材料短缺，建议紧急寻找替代供应商或调整产品结构")
        elif shortage_level > 0.15:
            recommendations.append("⚠️ 中度原材料短缺，建议优化库存管理和生产计划")
        else:
            recommendations.append("✅ 轻度原材料短缺，当前调整方案合理")
        
        # 确保至少有一条建议
        if not recommendations:
            recommendations.append("📊 生产计划调整合理，建议按优化方案执行")
        
        return recommendations

# 创建优化器实例
optimizer = ProductionOptimizer()

# API路由定义
@app.route('/')
def home():
    """首页"""
    return jsonify({
        "service": "iBizSim Production Optimization API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "/health": "GET - 健康检查",
            "/optimize/shortage": "POST - 原材料短缺优化",
            "/optimize/multi-constraint": "POST - 多约束优化", 
            "/analyze/profit-priority": "POST - 利润优先级分析"
        }
    })

@app.route('/health', methods=['GET'])
def health_check():
    """健康检查端点"""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "service": "iBizSim Production Optimization API"
    })

@app.route('/optimize/shortage', methods=['POST'])
def api_optimize_shortage():
    """原材料短缺优化API端点"""
    try:
        # 验证请求数据
        if not request.json:
            return jsonify({"success": False, "error": "请求体必须是JSON格式"}), 400
        
        data = request.json
        demands_input = data.get('demands', 'A:800,B:600,C:400,D:300')
        shortage_level = data.get('shortage_level', 0.2)
        
        # 验证参数
        if shortage_level < 0 or shortage_level > 1:
            return jsonify({"success": False, "error": "shortage_level必须在0到1之间"}), 400
        
        # 解析需求
        demands = optimizer.parse_demands(demands_input)
        
        # 执行优化
        result = optimizer.optimize_shortage(demands, shortage_level)
        
        # 构建响应
        response = {
            "success": True,
            "optimization_type": "material_shortage",
            "timestamp": datetime.now().isoformat(),
            "input_parameters": {
                "demands": demands,
                "shortage_level": shortage_level
            },
            "results": result
        }
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"API error in /optimize/shortage: {str(e)}")
        return jsonify({
            "success": False,
            "error": f"优化计算失败: {str(e)}",
            "timestamp": datetime.now().isoformat()
        }), 500

@app.route('/optimize/multi-constraint', methods=['POST'])
def api_multi_constraint():
    """多约束优化API端点"""
    try:
        if not request.json:
            return jsonify({"success": False, "error": "请求体必须是JSON格式"}), 400
        
        data = request.json
        demands_input = data.get('demands', 'A:800,B:600,C:400,D:300')
        constraints = data.get('constraints', {
            'material': 1000000,
            'machine': 200000,
            'labor': 150000
        })
        
        # 解析需求
        demands = optimizer.parse_demands(demands_input)
        
        # 执行优化
        result = optimizer.multi_constraint_optimization(demands, constraints)
        
        # 构建响应
        response = {
            "success": True,
            "optimization_type": "multi_constraint",
            "timestamp": datetime.now().isoformat(),
            "input_parameters": {
                "demands": demands,
                "constraints": constraints
            },
            "results": result
        }
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"API error in /optimize/multi-constraint: {str(e)}")
        return jsonify({
            "success": False,
            "error": f"多约束优化失败: {str(e)}",
            "timestamp": datetime.now().isoformat()
        }), 500

@app.route('/analyze/profit-priority', methods=['POST'])
def api_profit_priority():
    """利润优先级分析API端点"""
    try:
        if not request.json:
            return jsonify({"success": False, "error": "请求体必须是JSON格式"}), 400
        
        data = request.json
        demands_input = data.get('demands', 'A:800,B:600,C:400,D:300')
        
        # 解析需求
        demands = optimizer.parse_demands(demands_input)
        
        # 执行分析
        result = optimizer.analyze_profit_priority(demands)
        
        # 构建响应
        response = {
            "success": True,
            "analysis_type": "profit_priority",
            "timestamp": datetime.now().isoformat(),
            "input_parameters": {
                "demands": demands
            },
            "results": result
        }
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"API error in /analyze/profit-priority: {str(e)}")
        return jsonify({
            "success": False,
            "error": f"利润分析失败: {str(e)}",
            "timestamp": datetime.now().isoformat()
        }), 500

# 错误处理
@app.errorhandler(404)
def not_found(error):
    return jsonify({"success": False, "error": "端点不存在"}), 404

@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({"success": False, "error": "请求方法不允许"}), 405

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"success": False, "error": "服务器内部错误"}), 500

if __name__ == '__main__':
    logger.info("Starting iBizSim Production Optimization API...")
    # 在生产环境中使用 waitress 或其他WSGI服务器
    app.run(host='0.0.0.0', port=5000, debug=False)

# Vercel 服务器less函数需要这个handler
handler = app

# 如果是本地运行，保持原来的启动方式
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
