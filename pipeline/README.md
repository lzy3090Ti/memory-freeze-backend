# 照片转 3D 服务

`./start.sh` 启动到所有局域网网卡的 8000 端口。仅供可信局域网内的研究原型。模型在 `models/`，本地任务和照片在 `data/`（均已排除 Git）。

- `GET /health`：`ready=true` 表示模型和依赖已就绪。
- `POST /jobs`：multipart `photo` + `points`（60000 / 120000 / 400000）；返回任务 ID。兼容手机旧版精细档的 180000 / 200000 请求，服务端自动按 400000 预算执行，无需更新 APK。清理后的实际高斯数量可能少于预算。
- `GET /jobs/{id}`：状态、阶段、进度、错误、下载地址。
- `POST /jobs/{id}/cancel`：取消排队或运行中的任务。
- `GET /jobs/{id}/result`：下载 `scene.spz`、`scene.json`、`photo.jpg` ZIP。
- `GET /`：手机可用的服务入口和 APK 下载。

同一时间一个推理进程，避免 8GB 电脑被多个模型实例耗尽内存。进程完成即释放模型和 GPU 内存。原始 PLY 在成功打包后清理，保留最终场景、源照片和转换日志。服务重启后未完成的任务会标记失败，可重试。

精细档保留最多 40 万高斯，输入照片长边上限 3072 像素，使用 JPEG 98 / 4:4:4 减少颜色细节损失；不会放大小照片。SHARP 神经网络仍使用上游的 1536×1536 输入尺寸，不虚增模型分辨率。流畅 / 标准档仍为 6 万 / 12 万。已下载的旧场景不会自动变清晰，需要用精细档重新生成；高斯数量增加会增加手机绘制负担，实际帧率取决于照片与设备。

`SHARP_DEVICE=cpu ./start.sh` 可强制 CPU。默认优先 CUDA，其次 Apple MPS，最后 CPU。

`mobile_pack.py` 在导出前按屏幕分区保留高不透明度高斯，再复用 Walk Into Memory 的清理 / 地面摆正；关闭昂贵的多视角 CPU 精简与边缘迭代，以适配本地手机查看。完整管线仍可通过 `python -m wim run ...` 使用。

测试：`.venv/bin/python -m pytest tests/test_service.py`。模型推理的真实端到端测试需使用已下载的完整 checkpoint。
