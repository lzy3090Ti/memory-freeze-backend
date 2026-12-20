"""回忆定格 · 电脑渲染图形化控制台。

一个独立的 Web 界面，用来操作「回忆定格」电脑渲染服务（pipeline/server.py）。
它不实现推理，只负责通过 HTTP 接口与渲染服务通信：
健康检查、上传照片 / 全景、轮询任务进度、取消任务、下载结果。

运行：./start.sh 或 python console.py
"""
from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"

# 渲染服务地址，可用环境变量 RENDER_BASE 覆盖，默认指向本机 8000 端口。
DEFAULT_BASE = os.environ.get("RENDER_BASE", "http://127.0.0.1:8000")

app = FastAPI(title="回忆定格 · 渲染控制台", version="1.0.0")


class RenderClient:
    """对渲染服务的轻量封装，客户端统一通过它访问远程接口。"""

    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def _url(self, path: str) -> str:
        return f"{self.base}{path}"

    def health(self) -> dict:
        with httpx.Client(timeout=10) as c:
            r = c.get(self._url("/health"))
            r.raise_for_status()
            return r.json()

    def upload(self, file_path: Path, points: int) -> dict:
        with open(file_path, "rb") as f:
            with httpx.Client(timeout=120) as c:
                r = c.post(
                    self._url("/jobs"),
                    files={"photo": (file_path.name, f, "image/jpeg")},
                    data={"points": str(points)},
                )
        return self._parse(r)

    def upload_scan(self, frame_files: list[Path], manifest: dict, points: int) -> dict:
        files = [
            ("frames", (p.name, open(p, "rb"), "image/jpeg")) for p in frame_files
        ]
        try:
            with httpx.Client(timeout=300) as c:
                r = c.post(
                    self._url("/jobs/scan"),
                    files=files,
                    data={"manifest": json.dumps(manifest), "points": str(points)},
                )
        finally:
            for _, (_, f, _) in files:
                f.close()
        return self._parse(r)

    def status(self, job_id: str) -> dict:
        with httpx.Client(timeout=10) as c:
            r = c.get(self._url(f"/jobs/{job_id}"))
            return self._parse(r)

    def cancel(self, job_id: str) -> dict:
        with httpx.Client(timeout=10) as c:
            r = c.post(self._url(f"/jobs/{job_id}/cancel"))
            return self._parse(r)

    def download(self, job_id: str, dest: Path) -> Path:
        with httpx.Client(timeout=300, follow_redirects=True) as c:
            with c.stream("GET", self._url(f"/jobs/{job_id}/result")) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)
        return dest

    @staticmethod
    def _parse(r: httpx.Response) -> dict:
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except Exception:
                detail = r.text
            raise HTTPException(r.status_code, str(detail))
        return r.json()


def client() -> RenderClient:
    return RenderClient(DEFAULT_BASE)


@app.get("/")
def home():
    return (STATIC / "index.html").read_text()


@app.get("/api/health")
def api_health():
    try:
        return client().health()
    except httpx.HTTPError as e:
        raise HTTPException(502, f"无法连接渲染服务：{e}")
    except Exception as e:
        raise HTTPException(502, f"渲染服务异常：{e}")


@app.get("/api/config")
def api_config():
    return {"renderBase": DEFAULT_BASE}


@app.post("/api/jobs")
async def api_upload(photo: UploadFile = File(...), points: int = Form(120000)):
    if points not in (60000, 120000, 400000):
        raise HTTPException(422, "points 必须是 60000、120000 或 400000")
    tmp = ROOT / "tmp"
    tmp.mkdir(exist_ok=True)
    path = tmp / f"{os.urandom(8).hex()}.jpg"
    try:
        with open(path, "wb") as f:
            while chunk := await photo.read(1024 * 1024):
                f.write(chunk)
        return client().upload(path, points)
    except HTTPException:
        raise
    except httpx.HTTPError as e:
        raise HTTPException(502, f"上传失败：{e}")
    finally:
        path.unlink(missing_ok=True)


@app.post("/api/jobs/scan")
async def api_upload_scan(
    frames: list[UploadFile] = File(...),
    manifest: str = Form(...),
    points: int = Form(120000),
):
    if points not in (60000, 120000, 400000):
        raise HTTPException(422, "points 必须是 60000、120000 或 400000")
    try:
        data = json.loads(manifest)
    except ValueError:
        raise HTTPException(422, "manifest 不是合法 JSON")
    tmp = ROOT / "tmp"
    tmp.mkdir(exist_ok=True)
    saved: list[Path] = []
    try:
        for i, up in enumerate(frames):
            p = tmp / f"{os.urandom(8).hex()}_{i}.jpg"
            with open(p, "wb") as f:
                while chunk := await up.read(1024 * 1024):
                    f.write(chunk)
            saved.append(p)
        return client().upload_scan(saved, data, points)
    except HTTPException:
        raise
    except httpx.HTTPError as e:
        raise HTTPException(502, f"上传失败：{e}")
    finally:
        for p in saved:
            p.unlink(missing_ok=True)


@app.get("/api/jobs/{job_id}")
def api_status(job_id: str):
    try:
        return client().status(job_id)
    except HTTPException:
        raise
    except httpx.HTTPError as e:
        raise HTTPException(502, f"查询失败：{e}")


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel(job_id: str):
    try:
        return client().cancel(job_id)
    except HTTPException:
        raise
    except httpx.HTTPError as e:
        raise HTTPException(502, f"取消失败：{e}")


@app.get("/api/jobs/{job_id}/download")
def api_download(job_id: str):
    dest = ROOT / "downloads" / f"memory-{job_id[:8]}.zip"
    dest.parent.mkdir(exist_ok=True)
    try:
        client().download(job_id, dest)
    except httpx.HTTPStatusError as e:
        raise HTTPException(e.response.status_code, "场景尚未完成或下载失败")
    except httpx.HTTPError as e:
        raise HTTPException(502, f"下载失败：{e}")
    return FileResponse(dest, media_type="application/zip", filename=dest.name)


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("CONSOLE_HOST", "127.0.0.1")
    port = int(os.environ.get("CONSOLE_PORT", "8001"))
    uvicorn.run(app, host=host, port=port, log_level="info")
