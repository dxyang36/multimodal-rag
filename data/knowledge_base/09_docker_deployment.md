# Docker 部署实践

## Docker 是什么

Docker 是一个容器化平台，它将应用程序及其所有依赖打包到一个轻量级的可移植容器中。容器与虚拟机不同，它们共享宿主机的操作系统内核，启动速度快，资源开销小。

## Dockerfile 基础

Dockerfile 是构建 Docker 镜像的脚本文件：

```dockerfile
FROM python:3.10-slim      # 基础镜像
WORKDIR /app                # 工作目录
COPY requirements.txt .     # 复制依赖文件
RUN pip install -r requirements.txt  # 安装依赖
COPY . .                    # 复制项目代码
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

## 多阶段构建

为了减小最终镜像体积，可以使用多阶段构建：

```dockerfile
FROM python:3.10 AS builder
COPY requirements.txt .
RUN pip install --user -r requirements.txt

FROM python:3.10-slim
COPY --from=builder /root/.local /root/.local
COPY . .
```

## docker-compose

对于需要多个服务的项目，docker-compose 可以管理多容器编排：

```yaml
version: '3.8'
services:
  app:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./artifacts:/app/artifacts  # 索引持久化
    environment:
      - DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}
```

## 常用命令

- `docker build -t multimodal-rag .` — 构建镜像
- `docker run -p 8000:8000 multimodal-rag` — 运行容器
- `docker compose up` — 启动编排服务
- `docker compose down` — 停止并删除服务
- `docker logs <container_id>` — 查看日志
