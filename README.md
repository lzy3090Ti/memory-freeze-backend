<div align="center">

<img src="docs/assets/hero.svg" alt="回忆定格 · Memory Freeze Backend" width="100%">

# 回忆定格 · 后端

### Memory Freeze — Backend

**照片与全景扫描 → 3D Gaussian 场景的电脑渲染后端，配图形化操作控制台。**

<br>

<img src="https://img.shields.io/badge/Platform-macOS%20%7C%20Linux%20%7C%20Windows-3E6837?style=flat-square&labelColor=49454F" alt="Platform">
<img src="https://img.shields.io/badge/Server-FastAPI-3E6837?style=flat-square&labelColor=49454F" alt="FastAPI">
<img src="https://img.shields.io/badge/Inference-PyTorch-0B57D0?style=flat-square&labelColor=49454F" alt="PyTorch">
<img src="https://img.shields.io/badge/Model-Apple%20SHARP-59576D?style=flat-square&labelColor=49454F" alt="SHARP">
<img src="https://img.shields.io/badge/Scene-3D%20Gaussian%20SPZ%20v2-B25E09?style=flat-square&labelColor=49454F" alt="3D Gaussian">
<img src="https://img.shields.io/badge/Console-Web%20GUI-6750A4?style=flat-square&labelColor=49454F" alt="Web GUI">
<img src="https://img.shields.io/badge/License-Research%20Only-B3261E?style=flat-square&labelColor=49454F" alt="License">

</div>

---

## ✦ 这是什么

**回忆定格 · 后端** 是「回忆定格」项目的电脑端渲染后端，负责把一张照片或一段全景扫描重建为**可换角度查看的 3D Gaussian 场景**，并配有一个**图形化操作控制台**，无需记忆命令、点几下就能完成生成。

- 🖥️ **渲染服务**（`pipeline/`）— FastAPI 服务，运行 Apple SHARP 模型，支持 CUDA / MPS / CPU 加速，任务排队、进度上报、结果打包。
- 🎛️ **图形化控制台**（`memory-console/`）— 浏览器里的操作界面，健康状态、照片/全景上传、实时进度、取消、下载一站式搞定。
- 📱 配合 Android 客户端「回忆定格」使用：手机连同一 Wi-Fi，在 App 里把服务地址指向电脑即可。

> 一张照片，走进一段回忆。

---

## 🖼️ 图形化控制台

控制台是一个**纯 Web 界面**，启动后在浏览器打开即可操作，跨平台、无需安装 GUI 库。

| 功能 | 说明 |
| --- | --- |
| 🟢 健康状态 | 实时显示服务是否就绪、模型是否加载完成 |
| 📷 照片转 3D | 上传一张照片，选择高斯预算（6 万 / 12 万 / 40 万），一键生成 |
| 🌀 全景转 3D | 上传关键帧（3–36 张）+ manifest，融合成全景场景 |
| 📊 任务进度 | 任务列表实时刷新（2 秒轮询），进度条 + 阶段提示 |
| ⏹️ 取消 / 下载 | 排队或运行中的任务可取消；完成后一键下载场景包 |

---

## 🧩 系统架构

<img src="docs/assets/architecture.svg" alt="系统架构" width="100%">

| 目录 | 内容 |
| --- | --- |
| `pipeline/` | FastAPI 渲染服务：任务队列、隔离推理进程、SHARP 重建、Walk Into Memory 地面摆正、SPZ v2 导出 |
| `memory-console/` | 图形化控制台：Web 前端 + API 封装，通过 HTTP 操作渲染服务 |
| `docs/` | 接口规范文档 |
| `pipeline/wim/` | 衍生自 [walk-into-memory](https://github.com/xibihe/walk-into-memory)（MIT）的清理与地面摆正 |

---

## 🚀 快速开始

### 一键部署（拉取即用）

```bash
git clone https://github.com/lzy3090Ti/memory-freeze-backend.git
cd memory-freeze-backend
./setup.sh          # 一键安装依赖 + 下载模型 + 启动
```

> 脚本会自动：创建虚拟环境 → 安装依赖 → 拉取 SHARP 模型权重 → 启动渲染服务和控制台。

### 手动部署

**1. 安装渲染服务依赖**

```bash
cd pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# 拉取 SHARP 推理库（第三方依赖）
git clone --depth 1 https://github.com/apple/ml-sharp.git ../vendor/ml-sharp
pip install ../vendor/ml-sharp
# 下载模型权重（约 2.81 GB）
mkdir -p models
curl -L --fail https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt -o models/sharp_2572gikvuh.pt
```

**2. 启动渲染服务**

```bash
cd pipeline
./start.sh          # 监听 0.0.0.0:8000
```

**3. 启动图形化控制台**

```bash
cd memory-console
./start.sh          # 自动创建环境并启动，监听 127.0.0.1:8001
```

浏览器打开 **http://127.0.0.1:8001**，即可开始生成。

---

## ⚙️ 配置

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `SHARP_DEVICE` | `auto` | 推理设备，可选 `cuda` / `mps` / `cpu` |
| `SHARP_CHECKPOINT` | `pipeline/models/sharp_2572gikvuh.pt` | 模型权重路径 |
| `SPATIAL_DATA_DIR` | `pipeline/data` | 任务数据目录 |
| `RENDER_BASE` | `http://127.0.0.1:8000` | 控制台连接的渲染服务地址 |
| `CONSOLE_PORT` | `8001` | 控制台端口 |

连接局域网内其他电脑的渲染服务：

```bash
RENDER_BASE=http://192.168.31.59:8000 ./start.sh
```

---

## 🔌 接口一览

详见 [`docs/回忆定格-电脑渲染接口规范-v1.md`](docs/回忆定格-电脑渲染接口规范-v1.md)。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | 健康检查 |
| `POST` | `/jobs` | 上传照片创建任务 |
| `POST` | `/jobs/scan` | 上传全景关键帧创建任务 |
| `GET` | `/jobs/{id}` | 查询任务进度 |
| `POST` | `/jobs/{id}/cancel` | 取消任务 |
| `GET` | `/jobs/{id}/result` | 下载结果场景包 |

---

## ⚖️ 许可与来源

> SHARP 模型权重仅限**非商业科学研究及学术开发**，不包含商业产品开发授权。模型权重不打进本仓库，需自行从 Apple 官方地址下载。

- SHARP 推理使用 [Apple ml-sharp](https://github.com/apple/ml-sharp)。
- `pipeline/wim/` 衍生自 [xibihe/walk-into-memory](https://github.com/xibihe/walk-into-memory)（MIT）。
- 完整清单见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

---

<div align="center"><sub>回忆定格 · Memory Freeze Backend · 用一张照片，留住一个空间</sub></div>
