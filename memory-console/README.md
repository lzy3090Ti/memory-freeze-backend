# 回忆定格 · 渲染控制台

一个图形化操作界面，用来操作「回忆定格」电脑渲染服务（`pipeline/server.py`）。

它**不实现推理**，而是作为一个友好的 Web 控制台，通过 HTTP 接口与渲染服务通信，提供：

- 服务健康状态实时显示
- 照片转 3D（上传照片 → 选择高斯预算 → 生成）
- 全景扫描转 3D（上传关键帧 + manifest → 融合）
- 任务列表实时进度（每 2 秒轮询）
- 取消任务、下载场景包
- 会话恢复（刷新页面后任务状态不丢失）

## 一行命令拉取部署

```bash
git clone <你的仓库地址> && cd 回忆定格/memory-console && ./install.sh
```

如果你已经把 `install.sh` 发布到 GitHub，也可以直接：

```bash
curl -fsSL https://raw.githubusercontent.com/<用户>/<仓库>/main/memory-console/install.sh | bash
```

`install.sh` 会自动完成：检查 Python → 创建虚拟环境 → 安装依赖 → 启动控制台。

启动后浏览器打开 **http://127.0.0.1:8001** 即可使用。

## 前置条件

1. **Python 3.9+**
2. 「回忆定格」渲染服务已启动（`pipeline/server.py`，默认监听 8000 端口）

## 手动运行

```bash
cd memory-console
./start.sh            # 自动创建环境并启动
# 或
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python console.py
```

## 配置

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `RENDER_BASE` | `http://127.0.0.1:8000` | 渲染服务地址 |
| `CONSOLE_HOST` | `127.0.0.1` | 控制台监听地址 |
| `CONSOLE_PORT` | `8001` | 控制台端口 |

连接局域网内其他电脑的渲染服务：

```bash
RENDER_BASE=http://192.168.31.59:8000 ./start.sh
```

## 目录结构

```text
memory-console/
├── console.py          # 后端：API 封装 + Web 服务
├── static/index.html   # 前端：图形化操作界面
├── requirements.txt    # 依赖
├── install.sh          # 一键安装脚本
├── start.sh            # 启动脚本
└── README.md
```

## 接口映射

控制台与渲染服务的接口对应关系（见 `docs/回忆定格-电脑渲染接口规范-v1.md`）：

| 控制台 | 渲染服务接口 |
|---|---|
| 健康检查 | `GET /health` |
| 照片转 3D | `POST /jobs` |
| 全景转 3D | `POST /jobs/scan` |
| 查询进度 | `GET /jobs/{id}` |
| 取消任务 | `POST /jobs/{id}/cancel` |
| 下载结果 | `GET /jobs/{id}/result` |
