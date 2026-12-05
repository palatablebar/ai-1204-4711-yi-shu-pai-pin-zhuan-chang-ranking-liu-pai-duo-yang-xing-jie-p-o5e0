# 艺术拍品专场精排与重排引擎接口与数据契约规范

## 1. 业务处理流水线

输入为藏家标识 `collector_id`、请求时刻 `request_ts`（Unix 纪元秒）及持久化于 SQLite WAL 中的专场日程、拍品目录、藏家历史参拍日志、概率校准样本与策略配置；输出为经过保留价护栏与配额守恒约束的拍品展示序列，以及带有 SHA-256 签名的截拍前存证单。

```text
collector_signal (M1: PIT 特征与资质)
        |
closing_urgency  (M2: 半开窗截拍剔除 + 展期冲突检测)
        |
bid_propensity   (M3: IPS 位置去偏 + 稳定 Softmax/LogSumExp)
        |
isotonic_adjust  (M4: PAVA 概率校准 + OOD 拒推标记)
        |
school_mmr       (M5: 异构分数 RRF 融合 + 流派/画廊滑窗 MMR)
        |
reserve_guard    (M6: 保留价过滤 + 最大余额法配额 + 摘要缓存失效)
        |
catalog_proof    (M7: 版本追踪 + 配额守恒核验 + 签名存证单)
```

## 2. SQLite WAL 持久化表结构

`src/auction_lot_rank/core/auction_store.py` 初始化并维护 8 张核心表：

- `auction_sessions`：专场 ID、展厅 `venue_hall`、委托组 `consignor_group`、估值权重 `valuation_weight`、半开生效窗 `[effective_start_ts, effective_end_ts)`、递增版本号 `version` 与状态 `status`。
- `auction_lots`：拍品 ID、所属专场、流派 `school`、画廊 `gallery`、开拍/截拍时间 `[open_ts, close_ts)`、保留价、中位估价、流派估价中位数、鉴评置信度、历史首屏展位 `historical_slot_pos`、曝光与出价统计及基础质量分 `base_quality_logit`。
- `collector_profiles`：藏家等级 `verified_tier`、保证金余额、授信额度、偏好流派与画廊及注册时间。
- `collector_bid_logs`：带 `(collector_id, event_ts)` 联合索引的历史浏览与出价日志，供 M1 执行严格 `event_ts <= request_ts` 回溯。
- `calibration_observations`：历史原始概率与真实成交/出价结果样本，供 M4 拟合 PAVA 单调阶梯曲线。
- `policy_state`：当前生效策略版本号 `policy_version`、JSON 策略体与 SHA-256 `policy_digest`。
- `rerank_cache`：按 `(collector_id, request_ts, slot_limit)` 索引的排序结果缓存，附带 `state_digest` 与 `FRESH/STALE` 状态。
- `catalog_proof_receipts`：存证单 ID、策略版本、状态摘要、配额守恒标记、展示拍品列表与完整签名 JSON。

## 3. 跨模块状态摘要传播规则

`AuctionStore.compute_live_state_digest()` 将下列状态规范化序列化后计算 SHA-256：

1. 当前 `policy_version` 与 `policy_digest`；
2. 全部专场的 `(session_id, version, status, effective_start_ts, effective_end_ts, valuation_weight)`；
3. 全部拍品的 `(lot_id, session_id, close_ts, reserve_price_cny, lot_version)`。

调用 `update_session_schedule()` 或 `patch_policy()` 时，版本号递增且 `mark_stale_caches()` 将 `state_digest != live_digest` 的缓存全部置为 `STALE`。下一次排序请求进入 `ReserveGuardService` 时拒绝陈旧缓存，重新计算展示序列并签发新版本存证单。

## 4. HTTP API 契约

服务由 `src/auction_lot_rank/server.py` 基于 `ThreadingHTTPServer` 提供，默认监听 `0.0.0.0:8000`（容器对外端口 `18211`）：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 返回服务状态、WAL 模式、策略版本、实时状态摘要及专场/拍品计数 |
| `GET` | `/routes` | 返回全部已注册路由清单 |
| `GET` | `/api/sessions` | 查询全部专场日程与当前版本号 |
| `POST` | `/api/catalog/load` | 批量写入专场、拍品、藏家、历史日志与校准样本 |
| `POST` | `/api/sessions/update` | 顺延/关闭专场或局部更新策略权重，返回失效缓存数与新摘要 |
| `POST` | `/api/rank` | 按 `collector_id` 与 `request_ts` 执行完整精排重排并返回存证单 |
| `GET` | `/api/proofs` | 按时间倒序列出最近存证单（支持 `?limit=N`） |
| `POST` | `/api/proof/verify` | 校验指定或最新存证单的签名完整性、配额守恒与状态时效 |

## 5. CLI 子命令契约

入口模块 `python3 -m auction_lot_rank.cli` 支持以下子命令：

- `demo`：加载春季拍卖目录，验证首次计算、缓存命中、专场顺延后陈旧缓存失效重算与存证核验。
- `degraded`：加载脏数据目录，验证未来日志隔离、精确截拍退场、展期冲突检测、极端分数稳定、OOD 拒推与保留价过滤。
- `update-session`：通过参数或补丁 JSON 文件更新专场日程或策略权重。
- `rank`：针对指定藏家与时刻运行 M1..M7 全链路并输出 JSON。
- `proof`：列出或核验最新存证单。
