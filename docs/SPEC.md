# 契约规范与算法设计 (`camp_site_rank`)

## 1. 数据流与模块依赖拓扑（DAG）

```text
core.camp_wal_store (SQLite WAL + 原子 JSON 导出)
  ├── M1 campsite_attr_pack      (特征清洗、掩码拼批不变性)
  ├── M5 pitch_vacancy_guard     (WAL 乐观锁余量/预警版本 + 规则冲突硬裁决)
  ├── M2 trip_score_calibrator   (依赖 M1.contracts：稳定 Softmax、温度校准、拒识)
  ├── M3 rain_hazard_decay       (依赖 M1.contracts, M5.contracts：降雨阵风半衰期衰减 + 临期余位加权)
  ├── M4 terrain_diversity_opt   (依赖 M1/M2/M3/M5.contracts：多路异构分校准 + 地貌滑动窗打散)
  ├── M6 weekend_exposure_cap    (依赖 M4/M5.contracts：热门频控 + 最大余额法地貌配额守恒)
  └── M7 camp_decision_journal   (依赖 M6/M5.contracts, core：7 项不变量核验 + WAL 落盘 + 原子导出)
```

跨模块导入严格限制在 `__init__.py`、`contracts.py` 与 `service.py`，禁止跨子包直接导入内部算法实现文件。

## 2. 核心配置契约 (`configs/campsite_rank_policy.json`)

| 配置节点 | 关键字段 | 含义 |
| :--- | :--- | :--- |
| `feature_packing` | `altitude_norm_min_m`, `altitude_norm_max_m`, `max_tag_vocab`, `default_altitude_m` | 海拔归一化边界、有效设施标签词表与缺测回退值 |
| `calibration` | `temperature`, `abstain_prob_threshold`, `max_normalized_entropy`, `feature_weights`, `bias` | 温度缩放参数、拒识置信度下限、归一化熵上限与线性权重 |
| `weather_decay` | `rain_half_life_hours`, `wind_half_life_hours`, `severe_rain_mm_per_hr`, `near_term_horizon_hours`, `near_term_urgency_boost_cap` | 降雨/阵风半衰期、强降水参考阈值、48 小时临期窗口与稀缺加权上限 |
| `terrain_diversity` | `supported_terrains`, `window_size`, `min_distinct_per_window`, `max_consecutive_same_terrain`, `mmr_novelty_weight`, `channel_weights`（并从 `exposure_quota.weekend_site_impression_cap` 读取触顶阈值以剔除标定样本；收缩先验强度 $\kappa_0=6$ 与近 tie 基础带宽为代码内常量） | 支持地貌集合、滑动窗长度、窗内最少地貌数、连出上限与多路融合权重 |
| `exposure_quota` | `default_page_slots`, `weekend_site_impression_cap`, `soft_throttle_ratio`, `terrain_target_shares` | 终排目标槽位、热门营地周末曝光硬上限、软限流阈值与地貌目标占比 |
| `hazard_rules` | `priority_order`, `red_alert_rain_mm`, `red_alert_wind_mps` | 多规则裁决优先序与气象自动红警触发阈值 |

## 3. 关键数学与算法规范

### 3.1 掩码归约与混长拼批不变性（M1）

对批内最大标签长度 $L_{\max}$ 与最大预报时步 $H_{\max}$，每个候选营地构造显式布尔掩码 $m_i \in \{0, 1\}^{L_{\max}}$，设施均值与干燥度归约定义为：

$$\bar{x}_i = \frac{\sum_{t=1}^{L_{\max}} m_{i,t} x_{i,t}}{\sum_{t=1}^{L_{\max}} m_{i,t}}$$

当分母为 0 时直接返回确定性回退值（`0.0` 或默认干燥度 `0.72`），保证补零位对单条特征与 L2 范数贡献恒为 0。

### 3.2 数值稳定 Softmax 与温度校准拒识（M2）

给定温度 $T > 0$ 与原始 Logits $z = (z_1, \dots, z_K)$，令 $s_k = z_k / T$、$s_{\max} = \max_k s_k$：

$$p_k(T) = \frac{\exp(\max(-700, s_k - s_{\max}))}{\sum_{j=1}^K \exp(\max(-700, s_j - s_{\max}))}$$

归一化香农熵为 $H_{\text{norm}} = -\frac{1}{\ln K}\sum_{k=1}^K p_k \ln p_k \in [0, 1]$。当预订概率低于 `abstain_prob_threshold`、归一化熵高于 `max_normalized_entropy` 或低意图概率占主导时，输出 `decision = "ABSTAIN"`。

### 3.3 降雨/阵风半衰期衰减与临期余位加权（M3）

第 $t$ 小时预报权重按半衰期 $h_{1/2}$ 衰减：$w(t) = \exp(-\ln 2 \cdot t / h_{1/2})$。对每小时雨量 $r_t$，先归一化 $u_t = \min(1, r_t / R_{\text{severe}})$ 再施加凸性惩罚 $0.6 u_t + 0.4 u_t^{1.65}$。当营地未被硬拦截、剩余营位 $v \ge 1$ 且距离入住小时数 $\Delta h \le 48$ 时，按稀缺度与晴好天气门控计算临期加权：

$$B = B_{\max} \cdot \exp\left(-\frac{\Delta h}{0.55 \cdot 48}\right) \cdot S(v) \cdot \max(0, 1 - 1.45 P_{\text{rain}})$$

### 3.4 多路异构分值校准与地貌滑动窗重排（M4）

#### 3.4.1 标定样本与触顶剔除

每个召回通道的均值/方差**仅由可投放标定样本**估计：硬阻断（M5/M3）与拒识（M2）候选不进入 M4；当候选 `weekend_impressions >= weekend_site_impression_cap`（触顶）时，该营地被标记 `cap_excluded_from_calibration=True` 且**不得进入任何通道的标定样本**，但其仍随重排透传，由 M6 权威剔除进 `exposure_capped_ids`。设通道 $c$ 的可投放标定集合为 $\mathcal{S}_c$（样本量 $n_c=|\mathcal{S}_c|$），触顶异常高分因此无法抬高 $\mu_c$、放大 $\sigma_c$ 而压平其余营地的预订意愿。

#### 3.4.2 小样本经验贝叶斯收缩标准化

对标定样本计算 $\mu_c=\frac{1}{n_c}\sum_{i\in\mathcal{S}_c}x_{c,i}$ 与总体标准差 $\sigma_c=\sqrt{\frac{1}{n_c}\sum_{i\in\mathcal{S}_c}(x_{c,i}-\mu_c)^2}$；当 $n_c=0$ 时通道确定性归约到中性 $0.5$，当 $\sigma_c<10^{-9}$（常量通道）同样归约 $0.5$。收缩强度取经验贝叶斯形式

$$\kappa_c=\frac{n_c}{n_c+\kappa_0},\qquad \kappa_0=6$$

样本越少 $\kappa_c$ 越小（$n=3\Rightarrow 1/3$，$n=4\Rightarrow 0.4$，$n\to\infty\Rightarrow 1$），z-score 被阻尼后再过 Sigmoid：

$$\tilde{x}_{c,i}=\sigma\!\bigl(\kappa_c\,(x_{c,i}-\mu_c)/\sigma_c\bigr)$$

由此候选仅三四个时，微小原始差距不会被放大成接近 $0/1$ 的两极；触顶行用可投放统计量变换但不参与统计量本身。各通道按归一化权重线性融合得 `fused_base_score`，每通道的 `sample_size` 与 `shrinkage_strength` 写入 `ChannelScaleStats` 供审计。

#### 3.4.3 按样本量裁决的近预订率防反转

预订概率是最可信信号。按收缩强度自适应放大噪声带宽（半带宽对齐分桶 `round(x/band)`，保证带宽内即使跨越整数桶边界也共享一层）：

$$b_{\text{book}}=b_{\text{book},0}\,(2-\kappa),\qquad b_{\text{fused}}=b_{\text{fused},0}\,(2-\kappa)$$

终排与多样性贪心的确定性排序键为 `(-booking_layer, -fused_layer, -fused_score, -booking_prob, site_id)`：预订率差距超过 $b_{\text{book}}$ 的真实差距永远主导，绝不被其它通道标准化噪声拉反；落入同一预订噪声层（统计不可区分）的相近营地再由融合分层裁决，融合分自身也按 $b_{\text{fused}}$ 分桶，避免微差伪造层级。随后以贪心滑动窗策略构造终排：优先满足 `max_consecutive_same_terrain <= 1` 与窗口内至少 `min_distinct_per_window` 类地貌，结合新颖度奖励提升未出现地貌排序；同输入重跑结果逐字节确定。

#### 3.4.4 标定样本—终排对账

M4 输出 `CalibrationSampleAudit`（标定样本 ID、样本量、触顶剔除 ID、各通道收缩强度、近 tie 带宽），M6 透传进 `FinalExposurePlan`。M7 在原 7 项不变量之外追加两项对账：`capped_sites_excluded_from_calibration`（触顶营地零泄漏进标定样本，且 M6 硬触顶清单与 M4 触顶剔除轨迹一致）与 `calibration_sample_final_rank_reconciled`（样本量与去重样本数一致，且每个发布营地都来自标定样本）。审计字段随决策台账纳入 SHA-256 哈希，重跑后台账与终排一起变化。

### 3.5 WAL 乐观锁与多规则冲突硬裁决（M5）

- 规则优先级固定为 `HARD_CLOSURE > HAZARD_RESTRICT > INVENTORY_EXHAUSTED > SOFT_ADVISORY > PROMO_BOOST`。一旦命中前三类阻断规则，立即将 `hard_blocked = True` 并将 `promo_delta` 清零。
- 状态更新采用 SQLite WAL `BEGIN IMMEDIATE` 事务内 `WHERE site_id = ? AND version = ?` 条件更新，行计数不为 1 时回滚并抛出 `VersionConflictError`。

### 3.6 最大余额法地貌配额守恒（M6）

对有效可用地貌集合执行容量上限水填（Water-filling）与最大余额法（Hamilton Apportionment）：任何地貌当理论配额达到可用候选上限时先锁定上限并将剩余槽位重分配给其余地貌，其余地貌先取下整，再按小数余额降序、目标占比降序、地貌名字典序依次补齐余数槽位，确保 $\sum_g q_g = \min(N_{\text{req}}, \sum_g A_g)$ 严格成立。

## 4. SQLite WAL 表结构

- `global_edition(edition_key PRIMARY KEY, edition_num INTEGER, updated_at TEXT)`
- `pitch_inventory_state(site_id PRIMARY KEY, terrain TEXT, total_pitches INTEGER, vacant_pitches INTEGER, alert_level TEXT, alert_reason TEXT, active_rules_json TEXT, version INTEGER, updated_at TEXT)`
- `camp_decision_journal(journal_id PRIMARY KEY, request_id TEXT, state_edition INTEGER, selected_count INTEGER, blocked_count INTEGER, abstained_count INTEGER, invariants_passed INTEGER, payload_json TEXT, created_at TEXT)`

## 5. HTTP API 契约

- 所有请求与响应均使用 `application/json; charset=utf-8`。
- `POST /api/v1/vacancy-guard/update` 在 `expected_version` 过期时返回 `409 Conflict` 与 `{"error": "version_conflict", "site_id": ..., "expected_version": ..., "actual_version": ...}`。
- `POST /api/v1/rank` 返回完整的 `pack_summary`、`calibration`、`weather_decay`、`terrain_diversity`、`exposure_plan` 与 `decision_journal` 字段。
