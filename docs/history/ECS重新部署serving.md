# ECS 重新部署（backend/ → serving/）

> 在已部署过旧原型（`backend/`）的 ECS 上切到真实数据版本（`serving/`）。
> 按顺序执行，每步复制粘贴。全程约 30–40 分钟，大头是依赖下载。

---

## 零、先记住三个与旧部署不同的点

| | 旧（backend/） | 新（serving/） |
|---|---|---|
| 模块入口 | `app:app` | `main:app` |
| 工作目录 | `/opt/apps/deeptime-rec/backend` | `/opt/apps/deeptime-rec/serving` |
| 业务数据 | 仓库内自带 mock | `serving/data/*.json`，**gitignore，须手动传** |

因此：**代码 `git pull` 能拿到，模型产物 `artifacts/v1/`（58MB）跟着仓库走，但业务快照（19MB）必须从本地 scp 上去。**

---

## 一、本地准备（在你 Mac 上，先做完再登 ECS）

### 1.1 确认前端已构建

```bash
cd /Users/piaoapiao/workplace/deeptime-rec/frontend
npm run build
ls -la dist/                  # 应有 index.html + assets/
```

### 1.2 确认业务快照存在

```bash
ls -la /Users/piaoapiao/workplace/deeptime-rec/serving/data/
# 应有 products.json (18MB) / users.json (70KB) / interactions.json (1MB)
```

### 1.3 提交并推送最新代码

```bash
cd /Users/piaoapiao/workplace/deeptime-rec
git status                     # 确认改动
git add -A
git commit -m "E-serve: serving 部署适配（torch 锁 CPU 索引）"
git push origin main
```

### 1.4 传业务快照到 ECS（先建目录）

把 `<ECS_IP>` 替换成实际公网 IP，`<user>` 替换成你的登录名（旧文档用 `ecs-user`）。

```bash
# 先在 ECS 上建目录（也可直接 rsync --mkpath）
ssh <user>@<ECS_IP> "mkdir -p /opt/apps/deeptime-rec/serving/data"

# 传三个 JSON（19MB，几秒钟）
scp /Users/piaoapiao/workplace/deeptime-rec/serving/data/*.json \
    <user>@<ECS_IP>:/opt/apps/deeptime-rec/serving/data/
```

> 如果 ECS 上的仓库还没 clone，先做完第二节再回来传。

---

## 二、ECS 上拉代码

```bash
ssh <user>@<ECS_IP>
cd /opt/apps/deeptime-rec
git pull origin main
```

确认关键文件都在：

```bash
ls serving/main.py                    # 存在
ls artifacts/v1/code_din.pt           # 26MB，存在
du -sh artifacts/v1                   # 约 58MB
ls serving/data/*.json                # 3 个文件（若为空回到 1.4 传）
```

---

## 三、停止旧服务

```bash
sudo systemctl stop deeptime-backend
sudo systemctl status deeptime-backend    # 应显示 inactive (dead)
```

> 服务名如果叫别的：`systemctl list-units --type=service | grep -i deep`

---

## 四、安装 Python 依赖（CPU 版 torch）

```bash
cd /opt/apps/deeptime-rec/serving

# 第一次在这台机跑，会解析并生成本地 uv.lock（不入库，正常）
UV_CACHE_DIR=/tmp/.uv_cache uv sync
```

**关键点**：`pyproject.toml` 已把 torch 锁到 `https://download.pytorch.org/whl/cpu`，
所以这里装的是 CPU 版，不会拉 43 个 `nvidia-*` 包（那会多占 2GB，2C2G 装不下）。

装完核对，两条都应满足：

```bash
# 应该没有任何 nvidia 包
UV_CACHE_DIR=/tmp/.uv_cache uv pip list | grep -c nvidia     # 输出 0

# torch 是 cpu 版本
UV_CACHE_DIR=/tmp/.uv_cache uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 期望类似：2.x.x False
```

磁盘检查（2C2G 机器要留意）：

```bash
df -h /opt        # Avail 应 > 3G
free -h
```

---

## 五、前台试运行（确认能起来再进 systemd）

```bash
cd /opt/apps/deeptime-rec/serving
OMP_NUM_THREADS=2 UV_CACHE_DIR=/tmp/.uv_cache \
  uv run uvicorn main:app --host 127.0.0.1 --port 8000
```

期望看到：

```
✓ 产物加载完成：v1
INFO:     Uvicorn running on http://127.0.0.1:8000
```

**另开一个 SSH 窗口**验证，然后回第一个窗口 Ctrl+C：

```bash
curl -s http://127.0.0.1:8000/api/health
# {"status":"ok","version":"v1"}

curl -s "http://127.0.0.1:8000/api/products?size=2" | head -c 300
curl -s http://127.0.0.1:8000/api/users | head -c 200
curl -s "http://127.0.0.1:8000/api/recommend?user_id=user_8306&size=5" | head -c 300
```

四个都返回数据（非 500）再继续。

---

## 六、换 systemd 服务

`WorkingDirectory` 和 `ExecStart` 全变了，直接覆写整个 unit：

```bash
sudo tee /etc/systemd/system/deeptime-backend.service << 'EOF'
[Unit]
Description=DeepTime Rec Serving
After=network.target

[Service]
Type=simple
User=SET_USER
WorkingDirectory=/opt/apps/deeptime-rec/serving
Environment="UV_CACHE_DIR=/tmp/.uv_cache"
Environment="OMP_NUM_THREADS=2"
Environment="CORS_ORIGINS=http://<ECS_IP>"
ExecStart=SET_HOME/.cargo/bin/uv run uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
Restart=always
RestartSec=5
StandardOutput=append:/opt/logs/backend/access.log
StandardError=append:/opt/logs/backend/error.log

[Install]
WantedBy=multi-user.target
EOF

sudo sed -i "s/SET_USER/$USER/g" /etc/systemd/system/deeptime-backend.service
sudo sed -i "s|SET_HOME|$HOME|g"  /etc/systemd/system/deeptime-backend.service
sudo sed -i "s|<ECS_IP>|$(curl -s ifconfig.me)|g" /etc/systemd/system/deeptime-backend.service
```

说明：
- `--workers 1`：2C2G 上多 worker 会各复制一份 58MB 产物到内存，必须单进程。
- `OMP_NUM_THREADS=2`：torch 默认按物理核数开线程，2 核机器上限制住避免互相抢。
- `CORS_ORIGINS`：同源部署其实用不上 CORS，写上只是保险。

启动：

```bash
sudo systemctl daemon-reload
sudo systemctl enable deeptime-backend
sudo systemctl start deeptime-backend

sudo systemctl status deeptime-backend      # active (running)
curl -s http://127.0.0.1:8000/api/health    # {"status":"ok","version":"v1"}
```

日志：

```bash
tail -30 /opt/logs/backend/error.log
```

---

## 七、上传前端产物

ECS 不装 Node、不构建，直接传本地 `dist/`（约 915KB）。

**在本地 Mac 上执行：**

```bash
cd /Users/piaoapiao/workplace/deeptime-rec/frontend

# --delete 清掉旧的 assets/ 里过期 hash 文件
rsync -avz --delete dist/ root@39.97.189.26:/opt/apps/deeptime-rec/frontend/dist/
workbench connect root@i-2zebzk3crpikal1lik8k
workbench connect --instance-id i-2zebzk3crpikal1lik8k -r cn-beijing

rsync -avz --delete dist/ root@39.97.189.26:/opt/apps/deeptime-rec/frontend/dist/

```

**在 ECS 上确认：**

```bash
ls -la /opt/apps/deeptime-rec/frontend/dist/
# index.html + assets/index-xxxx.js、index-xxxx.css
```

---

## 八、Nginx

如果旧配置的 `root` 已经指向 `frontend/dist`、`/api/` 已经代理到 `127.0.0.1:8000`，
**不用改 Nginx**，只 reload 一次让新的 dist 生效即可：

```bash
sudo nginx -t && sudo systemctl reload nginx
```

核对现有配置是否对得上：

```bash
grep -E "root|proxy_pass" /etc/nginx/conf.d/deeptime-rec.conf
# root 应为 /opt/apps/deeptime-rec/frontend/dist
# proxy_pass 应为 http://127.0.0.1:8000
```

若文件不存在或不符，按 `docs/ECS部署执行步骤.md` 第八节重建。

---

## 九、验证

命令行（从你的 Mac 打公网）：

```bash
curl -s http://39.97.189.26/api/health
curl -s "http://39.97.189.26/api/products?size=2" | head -c 300
```

浏览器访问 `http://<ECS_IP>`，逐页点一遍：

- `/` 首页：四类召回标签、理由、热门商品都有内容（不是空白/骨架屏）
- 点进任意商品详情：相似商品、"看了又看"有结果
- `/search` 搜个关键词：有结果
- `/user/user_8306`：行为时间线、类目分布有数据

F12 Network 里确认 `/api/*` 全是 200。

---

## 十、出问题怎么查

| 现象 | 排查 |
|---|---|
| 服务起不来，日志报 `FileNotFoundError` artifacts | `ls artifacts/v1/`，缺就回到第二节 `git pull` |
| 日志报 json 缺失 | 回到 1.4 传 `serving/data/*.json` |
| 502 / 页面能开但接口全挂 | `sudo ss -tlnp \| grep 8000` 看进程在不在；`curl 127.0.0.1:8000/api/health` |
| 页面白屏 | `ls frontend/dist/index.html`；Nginx `root` 对不对 |
| 接口 404 | 确认 Nginx 有 `location /api/` 且 `proxy_pass` 无尾斜杠 |
| 内存吃满 / 被 OOM kill | `free -h`；确认 `--workers 1` 生效；`dmesg \| tail` 看 oom |
| 依赖装不下 | `df -h /opt`；`UV_CACHE_DIR=/tmp/.uv_cache` 是否设了 |

常用：

```bash
sudo systemctl status deeptime-backend
sudo journalctl -u deeptime-backend -n 50 --no-pager
tail -50 /opt/logs/backend/error.log
sudo ss -tlnp | grep -E '80|8000'
```

---

## 十一、以后更新

代码改动走 Git，前端本地构建后 rsync，数据快照只在变化时重传：

```bash
# ECS 上
cd /opt/apps/deeptime-rec && git pull origin main
cd serving && UV_CACHE_DIR=/tmp/.uv_cache uv sync
sudo systemctl restart deeptime-backend

# 本地
cd frontend && npm run build && \
  rsync -avz --delete dist/ <user>@<ECS_IP>:/opt/apps/deeptime-rec/frontend/dist/

# 业务数据重新导出后
cd serving && python offline/export_business_data.py --out data
scp data/*.json <user>@<ECS_IP>:/opt/apps/deeptime-rec/serving/data/
```

可把这四段合进 `/opt/scripts/deploy.sh`，但前端那段必须在本地跑，别放进 ECS 脚本。