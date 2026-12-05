# 艺术拍品专场精排与流派多样性截拍时效重排引擎深度说明

- 领域：AI/ML - 搜索与推荐
- 规模：精简
- 形态：纯后端 CLI + HTTP API（Python 3.11 标准库零第三方依赖）
- 持久化：SQLite WAL（`src/auction_lot_rank/core/auction_store.py`）

## 功能模块

| 编号 | 模块名称 | 核心职责 | 核心文件 | 对应测试 |
| --- | --- | --- | --- | --- |
| M1 | collector_signal | 藏家出价资质解析与严格时间点（Point-in-Time）历史参拍特征回溯 | `src/auction_lot_rank/collector_signal/contracts.py` `src/auction_lot_rank/collector_signal/pit_profiler.py` `src/auction_lot_rank/collector_signal/service.py` | `tests/test_collector_signal.py` |
| M2 | closing_urgency | 截拍倒计时半开时间窗分段加权、专场展期重叠检测与截拍即时剔除 | `src/auction_lot_rank/closing_urgency/contracts.py` `src/auction_lot_rank/closing_urgency/countdown_window.py` `src/auction_lot_rank/closing_urgency/service.py` | `tests/test_closing_urgency.py` |
| M3 | bid_propensity | 首屏展位 IPS 位置去偏精排与极端分数 Softmax/LogSumExp 稳定化 | `src/auction_lot_rank/bid_propensity/contracts.py` `src/auction_lot_rank/bid_propensity/ips_scorer.py` `src/auction_lot_rank/bid_propensity/service.py` | `tests/test_bid_propensity.py` |
| M4 | isotonic_adjust | 分流派 PAVA 概率校准降低 ECE（样本不足流派确定性回退全局曲线并记录依据）、严格 PIT 样本截断、本流派 MAD 离散度 OOD 拒推，曲线/回退/拦截结果写入签名存证 | `src/auction_lot_rank/isotonic_adjust/contracts.py` `src/auction_lot_rank/isotonic_adjust/pava_calibrator.py` `src/auction_lot_rank/isotonic_adjust/service.py` | `tests/test_isotonic_adjust.py` `tests/test_school_calibration.py` |
| M5 | school_mmr | 异构出价意愿/紧迫度 RRF 秩融合与书画/瓷器/画廊滑窗 MMR 多样性打散 | `src/auction_lot_rank/school_mmr/contracts.py` `src/auction_lot_rank/school_mmr/diversity_reranker.py` `src/auction_lot_rank/school_mmr/service.py` | `tests/test_school_mmr.py` |
| M6 | reserve_guard | 保留价护栏过滤、委托专场展位配额最大余额法守恒分配与陈旧重排缓存失效 | `src/auction_lot_rank/reserve_guard/contracts.py` `src/auction_lot_rank/reserve_guard/quota_allocator.py` `src/auction_lot_rank/reserve_guard/service.py` | `tests/test_reserve_guard.py` |
| M7 | catalog_proof | 排序策略与专场版本追踪、配额守恒核验与截拍前展示序列签名存证单 | `src/auction_lot_rank/catalog_proof/contracts.py` `src/auction_lot_rank/catalog_proof/receipt_auditor.py` `src/auction_lot_rank/catalog_proof/service.py` | `tests/test_catalog_proof.py` |

## 依赖拓扑（严格 DAG）

- 基础设施层：`core/auction_store.py` 不依赖任何业务模块。
- `M1 collector_signal`、`M2 closing_urgency`：仅依赖基础设施层。
- `M3 bid_propensity`：仅经公开契约依赖 `M1`、`M2`。
- `M4 isotonic_adjust`：仅经公开契约依赖 `M3`。
- `M5 school_mmr`：仅经公开契约依赖 `M4`。
- `M6 reserve_guard`：仅经公开契约依赖 `M1`、`M2`、`M5`。
- `M7 catalog_proof`：仅经公开契约依赖 `M2`、`M4`、`M5`、`M6`。

## 陷阱登记

| 编号 | 陷阱描述 | 处理机制 | 处理位置 | 测试 |
| --- | --- | --- | --- | --- |
| TRAP-23 | 截拍紧迫度时段边界重叠与截拍精确时刻滞留 | 拍品有效窗与紧迫度分级统一采用半开区间 `[start, end)`，在 `request_ts == close_ts` 即时退场并禁止分段重叠 | `src/auction_lot_rank/closing_urgency/countdown_window.py` | `tests/test_closing_urgency.py::TestClosingUrgency::test_half_open_exact_close_boundary_evicted_trap23` `tests/test_closing_urgency.py::TestClosingUrgency::test_half_open_urgency_band_boundaries_no_double_count_trap23` |
| TRAP-24 | 委托专场展位配额按估值权重取整导致总展位漂移 | 采用最大余额法（Hamilton 方法）先向下取整再按余数降序补位，确保分配展位之和与目标展位数精确相等 | `src/auction_lot_rank/reserve_guard/quota_allocator.py` | `tests/test_reserve_guard.py::TestReserveGuard::test_largest_remainder_exact_slot_conservation_trap24` `tests/test_reserve_guard.py::TestReserveGuard::test_largest_remainder_tie_breaking_deterministic_trap24` |
| TRAP-25 | 同展厅多专场展期版本生效时间窗重叠未检测 | 按展厅聚合活跃专场并在半开区间 `[effective_start_ts, effective_end_ts)` 上检测真实交集，相邻窗不误报，重叠窗生成冲突记录 | `src/auction_lot_rank/closing_urgency/countdown_window.py` | `tests/test_closing_urgency.py::TestClosingUrgency::test_overlapping_session_windows_flagged_trap25` `tests/test_closing_urgency.py::TestClosingUrgency::test_adjacent_half_open_session_windows_no_conflict_trap25` |
| TRAP-31 | 极端高/低估值打分下 Softmax 与 LogSumExp 溢出或下溢为 NaN/Inf | 实施最大值平移（max-shift）LogSumExp 与分段安全 Sigmoid，在 `±1e6` 输入下保持有限概率分布且严格平移不变 | `src/auction_lot_rank/bid_propensity/ips_scorer.py` | `tests/test_bid_propensity.py::TestBidPropensity::test_extreme_logits_softmax_logsumexp_no_nan_inf_trap31` `tests/test_bid_propensity.py::TestBidPropensity::test_softmax_shift_invariance_under_large_offset_trap31` |
| TRAP-42 | 历史参拍特征回溯混入请求时刻之后的未来出价日志（数据穿越） | SQL 查询与领域过滤器双重强制 `event_ts <= request_ts`，修改/新增未来出价记录绝不改变当前特征向量并记录拦截条数 | `src/auction_lot_rank/collector_signal/pit_profiler.py` | `tests/test_collector_signal.py::TestCollectorSignal::test_pit_future_events_mutation_invariant_trap42` |
| TRAP-44 | 未校准成交率概率存在显著 ECE 偏差，且虚高估价 OOD 拍品混入精排 | 使用邻近违反者合并算法（PAVA）拟合单调校准曲线降低 ECE，并结合流派估价中位数倍数、MAD Z-Score 与鉴评置信度显式拒推 OOD 拍品 | `src/auction_lot_rank/isotonic_adjust/pava_calibrator.py` | `tests/test_isotonic_adjust.py::TestIsotonicAdjust::test_pava_monotonicity_and_ece_reduction_trap44` `tests/test_isotonic_adjust.py::TestIsotonicAdjust::test_ood_forged_high_estimate_and_low_confidence_rejected_trap44` |
| TRAP-56 | 全局混算所有在拍专场的估价离散度与单条校准曲线：别场上下架会翻转同一书画的离群拒识；冷门流派样本稀疏时独立 PAVA 曲线失真；校准样本可能穿越查询时点 | 校准样本带 `school/obs_ts`，排序时按 `request_ts` 严格 PIT 过滤；逐流派拟合 PAVA，样本数 `< min_school_samples` 不硬拟合而确定性回退全局池化曲线并登记 `status/basis/fallback_reason`；MAD 离散度仅在同流派候选内、以 `school_median_estimate_cny` 为基准计算，小流派组（`< min_dispersion_candidates`）不启用 MAD 规则；分流派曲线、回退依据、PIT 口径与拦截明细组成 `calibration_evidence` 进入存证签名载荷，经 rank/HTTP 排序入口验收 | `src/auction_lot_rank/isotonic_adjust/pava_calibrator.py` `src/auction_lot_rank/isotonic_adjust/contracts.py` `src/auction_lot_rank/core/auction_store.py` `src/auction_lot_rank/catalog_proof/receipt_auditor.py` | `tests/test_school_calibration.py::TestSchoolAwarePavaCurves` `tests/test_school_calibration.py::TestPointInTimeCalibrationSamples` `tests/test_school_calibration.py::TestSchoolScopedOutlierInvariance` `tests/test_school_calibration.py::TestProofEvidenceAndEntryAcceptance` |
| TRAP-50 | 首屏展位曝光偏差扭曲出价意愿，且异构分数直接加权受量纲缩放影响 | M3 采用裁剪逆倾向加权（IPS）校正展位位置偏置；M5 采用倒数秩融合（RRF）合并意愿与紧迫度排序，单路正比例线性缩放不改变融合序 | `src/auction_lot_rank/bid_propensity/ips_scorer.py` `src/auction_lot_rank/school_mmr/diversity_reranker.py` | `tests/test_bid_propensity.py::TestBidPropensity::test_ips_position_debiasing_lifts_lower_slot_high_engagement_trap50` `tests/test_school_mmr.py::TestSchoolMmr::test_rrf_linear_scale_invariance_on_heterogeneous_scores_trap50` |
| TRAP-54 | 专场顺延/截拍或重排策略权重变更后继续返回陈旧重排缓存 | SQLite 实时计算专场版本、截拍时间戳与策略哈希构成 `state_digest`，变更时将旧缓存标为 `STALE`，M6 校验摘要不匹配即拒绝旧缓存并重算 | `src/auction_lot_rank/core/auction_store.py` `src/auction_lot_rank/reserve_guard/service.py` | `tests/test_reserve_guard.py::TestReserveGuard::test_stale_rerank_cache_rejected_after_session_update_trap54` `tests/test_reserve_guard.py::TestReserveGuard::test_stale_rerank_cache_rejected_after_policy_weight_change_trap54` |
