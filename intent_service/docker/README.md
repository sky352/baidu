# 汽车意图常驻单卡版

部署包只包含镜像、启动脚本、配置模板及校验文件，不含权重和 BOS 凭证。目标机需准备完整的 Qwen3-30B-A3B-Instruct-2507 模型目录、Linux x86_64、Docker、NVIDIA Container Toolkit 和兼容 CUDA 12.4 的驱动。建议使用 80 GB 显存的空闲单卡。

将 `intent-service-external-model.tar` 和同名 `.sha256` 放到目标机的空目录：

```bash
sha256sum -c intent-service-external-model.tar.sha256
tar -xf intent-service-external-model.tar
cd intent-docker
install -m 600 deploy.env.example deploy.env
vi deploy.env
bash start.sh
```

首次填写六个 BOS 配置，值不加引号。已有配置时跳过 install。默认只读挂载宿主机 `/data/models/Qwen3-30B-A3B-Instruct-2507` 到 `/models`，使用 GPU 0、本机 8091 端口。自定义示例：`MODEL_DIR=/mnt/models/qwen GPU_ID=2 PORT=18091 bash start.sh`。离线启动不需要访问镜像仓库，业务读写仍需连通 BOS。

```bash
curl -fsS http://127.0.0.1:8091/health
docker logs -f intent-service
docker stop intent-service
docker start intent-service
```

网关仅绑定本机，远程访问请使用带鉴权的反向代理。输入、输出、缓存持久化到 `data/`。修改配置后需重建容器，先确认任务已结束，再停止并重命名旧容器以便回退，随后重新执行 `bash start.sh`。

在项目根目录执行 `bash docker/package.sh` 构建并打包，或 `bash docker/bundle.sh` 复用 `dist/intent-docker` 下的已导出镜像。重新发布前请先移走已有的同名 tar 和校验文件。
