# iBizSim 生产优化 API

这是一个用于生产优化的 RESTful API，提供以下功能：

## 功能端点

- GET / - API 基本信息
- GET /health - 健康检查
- POST /analyze/profit-priority - 利润优先级分析
- POST /optimize/shortage - 原材料短缺优化
- POST /optimize/multi-constraint - 多约束优化

## 本地运行

```bash
pip install -r requirements.txt
python production_optimization_api.py
```

## 部署

可部署到 Vercel、Heroku、Render 等云平台。
