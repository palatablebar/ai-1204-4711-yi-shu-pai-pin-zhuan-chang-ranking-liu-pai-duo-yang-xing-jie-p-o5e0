> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 艺术拍品专场精排与流派多样性截拍时效重排引擎 (`auction_lot_rank`)

面向艺术品拍卖专场的纯 Python 3.11 标准库精排与重排引擎，将藏家拍品浏览队列转化为兼顾截拍倒计时紧迫度、位置去偏出价意愿、PAVA 概率校准、书画/瓷器/当代艺术流派打散与委托专场展位配额守恒的展示序列，并签发可核验的截拍前存证单。

## 核心能力

- **零第三方依赖**：仅使用 Python 3.11 标准库（`sqlite3`、`http.server`、`argparse`、`math`、`hashlib`、`statistics` 等），无需联网安装依赖。
- **7 个物理隔离业务模块（DAG 无环依赖）**：
  1. `collector_signal`：藏家竞买资质解析与严格 Point-in-Time 历史参拍特征回溯，杜绝未来出价记录穿越。
  2. `closing_urgency`：专场截拍半开时间窗 `[start, end)` 分段加权、同展厅多专场展期重叠冲突检测与精确截拍时刻即时剔除。
  3. `bid_propensity`：首屏展位位置倾向（IPS）去偏出价意愿精排与极端估值分 Softmax / LogSumExp 数值稳定化。
  4. `isotonic_adjust`：保序回归（PAVA）成交率概率校准（降低 ECE）与虚高估价 / 低置信度 OOD 拍品显式拒推；TRAP-56 起按流派分流拟合曲线，样本不足的冷门流派不硬拟合而回退全局池化曲线并登记回退依据，离群 MAD 离散度只取本流派估价基准（别场增删不改结论），校准样本严格 Point-in-Time 截断；分流派曲线、回退依据与拦截结果写入 SHA-256 存证段。
  5. `school_mmr`：异构出价意愿与紧迫度分数 RRF 秩融合（对单路线性缩放完全不变）及书画/瓷器/当代艺术/画廊滑窗 MMR 多样性打散。
  6. `reserve_guard`：保留价护栏过滤、委托专场展位配额最大余额法精确守恒分配与专场/策略变更后陈旧重排缓存自动失效。
  7. `catalog_proof`：策略与专场版本追踪、配额守恒核验与截拍前展示序列 SHA-256 存证单签发与校验。
- **SQLite WAL 持久化状态联动**：专场顺延、截拍关闭或重排权重调整写入 SQLite WAL 后生成全新 `state_digest`，自动使 `rerank_cache` 陈旧条目失效，并贯穿下游全链路直至存证单。

## 快速运行

### 1. 运行单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 运行 CLI 演示与脏数据降级验证

```bash
# 正常春拍专场演示（含缓存命中 -> 专场顺延 -> 陈旧缓存拒绝与重算 -> 存证核验）
PYTHONPATH=src python3 -m auction_lot_rank.cli demo

# 对抗脏数据演示（未来穿越出价、精确截拍边界、展期重叠、极端分值、OOD虚高估价、超保留价）
PYTHONPATH=src python3 -m auction_lot_rank.cli degraded
```

### 3. 其他 CLI 子命令

```bash
# 对指定数据库加载拍品并排序
PYTHONPATH=src python3 -m auction_lot_rank.cli --db data/auction.sqlite3 rank \
  --bundle-file sample_data/spring_catalog_lots.json \
  --collector-id COL-SH-0891 --request-ts 1775030400

# 更新专场顺延或重排权重（自动使旧缓存失效）
PYTHONPATH=src python3 -m auction_lot_rank.cli --db data/auction.sqlite3 update-session \
  --patch-file sample_data/session_extension_patch.json

# 查询并核验最新存证单
PYTHONPATH=src python3 -m auction_lot_rank.cli --db data/auction.sqlite3 proof --verify-latest

# 按查询时刻 PIT 口径查验分流派 PAVA 曲线、冷门流派回退依据与未来样本剔除计数
PYTHONPATH=src python3 -m auction_lot_rank.cli --db data/auction.sqlite3 calibration-curves \
  --request-ts 1775030400
```

`rank` 输出的 `proof_receipt.calibration_evidence` 即随存证单签名的 M4 证据：每个流派的曲线步骤/ECE/样本数/路由状态（`SCHOOL_CURVE_FITTED` 或 `GLOBAL_CURVE_FALLBACK` + `fallback_reason`）、PIT 口径、流派内估价离散度，以及全部 OOD 拦截明细（原因、MAD z、估价倍数、截拍档位）。

### 4. 启动 HTTP 服务

```bash
PYTHONPATH=src python3 -m auction_lot_rank.server --host 127.0.0.1 --port 8000
```

容器部署可直接执行 `docker compose up --build`（宿主机映射 `18211:8000`）。

## 文档索引

- [docs/SPEC.md](docs/SPEC.md)：数据契约、SQLite WAL 表结构、HTTP 接口与 CLI 规范。
- [docs/DEPTH.md](docs/DEPTH.md)：模块隔离边界、依赖 DAG 与 8 项核心算法/工程陷阱登记表。
