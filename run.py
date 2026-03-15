# -*- coding: utf-8 -*-
"""PyCharm / 本地一键启动：运行后访问 http://localhost:8000"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8002,
        reload=True,
    )
