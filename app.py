"""剪纸工坊 —— Web 服务入口。

启动：.venv/bin/python app.py   然后打开 http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from papercut.api.routes import router
from papercut.config import WEB_DIR

app = FastAPI(title="剪纸工坊", version="1.0.0", description="交互式剪纸设计工具")
app.include_router(router)
app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


def main() -> None:
    parser = argparse.ArgumentParser(description="启动剪纸工坊")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    print(f"剪纸工坊已启动： http://{args.host}:{args.port}")
    uvicorn.run("app:app" if args.reload else app, host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
