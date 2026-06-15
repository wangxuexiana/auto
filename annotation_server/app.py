from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import time

import uvicorn
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .corrections import CorrectionStore
from .jobs import RunManager
from .models import CorrectionRecord, CorrectionRequest, RunRequest, RunSummary, TraceStep


def create_app() -> FastAPI:
    app = FastAPI(title="Auto Annotation Agent API", version="0.1.0")
    run_manager = RunManager()
    correction_store = CorrectionStore()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {
            "ok": True,
            "auth_state_exists": Path("auth/state.json").exists(),
            "workflows": _list_workflows(),
        }

    @app.get("/api/workflows")
    def workflows() -> list[dict[str, object]]:
        return _list_workflows()

    @app.post("/api/runs", response_model=RunSummary)
    def start_run(request: RunRequest) -> RunSummary:
        try:
            return run_manager.start(request)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/runs", response_model=list[RunSummary])
    def list_runs() -> list[RunSummary]:
        return run_manager.list()

    @app.get("/api/runs/{run_id}", response_model=RunSummary)
    def get_run(run_id: str) -> RunSummary:
        try:
            return run_manager.get(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="运行任务不存在") from exc

    @app.get("/api/runs/{run_id}/trace", response_model=list[TraceStep])
    def get_trace(run_id: str) -> list[TraceStep]:
        try:
            return run_manager.trace(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="运行任务不存在") from exc

    @app.get("/api/runs/{run_id}/screenshots/{filename}")
    def get_screenshot(run_id: str, filename: str) -> FileResponse:
        try:
            path = run_manager.screenshot_path(run_id, filename)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail="截图不存在") from exc
        return FileResponse(path, media_type="image/png")

    @app.post("/api/corrections", response_model=CorrectionRecord)
    def save_correction(request: CorrectionRequest) -> CorrectionRecord:
        record = correction_store.save(request)
        if request.apply_to_current_page:
            if not request.run_id:
                raise HTTPException(status_code=400, detail="应用纠偏到页面时必须提供 run_id")
            try:
                apply_result = run_manager.apply_correction(request.run_id, request)
            except RuntimeError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            record.applied_to_run_id = request.run_id
            record.apply_result = apply_result
        return record

    @app.post("/api/runs/{run_id}/close-browser")
    def close_browser(run_id: str) -> dict[str, object]:
        try:
            return run_manager.close_browser(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="运行任务不存在") from exc

    @app.post("/api/runs/{run_id}/submit-and-continue", response_model=RunSummary)
    def submit_and_continue(run_id: str) -> RunSummary:
        try:
            return run_manager.submit_and_continue(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="运行任务不存在") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/system/restart")
    def restart_service() -> dict[str, object]:
        blockers = run_manager.restart_blockers()
        if blockers:
            raise HTTPException(
                status_code=409,
                detail="当前不能重启服务，请先处理：" + "；".join(blockers),
            )
        _schedule_backend_restart()
        return {"ok": True, "message": "后端服务正在重启"}

    frontend_dist = Path("frontend/dist")
    if frontend_dist.exists():
        app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")

    return app


def _schedule_backend_restart() -> None:
    """返回响应后用当前 Python 进程替换成新的 uvicorn 进程。"""

    def restart_after_response() -> None:
        # 留足时间让 HTTP 响应完整返回给前端，再替换当前进程。
        time.sleep(1.8)
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-m",
                "uvicorn",
                "annotation_server.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ],
        )

    thread = threading.Thread(target=restart_after_response, name="backend-restart", daemon=True)
    thread.start()


def _list_workflows() -> list[dict[str, object]]:
    root = Path("workflows")
    items: list[dict[str, object]] = []
    if not root.exists():
        return items
    for path in sorted([*root.glob("*.yaml"), *root.glob("*.yml")]):
        if ".generated." in path.name:
            continue
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception:
            data = {}
        items.append(
            {
                "name": path.name,
                "path": str(path),
                "task_type": data.get("task_type") or path.stem,
                "match": data.get("match") or {},
            }
        )
    return items


app = create_app()


def main() -> None:
    uvicorn.run("annotation_server.app:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    main()
