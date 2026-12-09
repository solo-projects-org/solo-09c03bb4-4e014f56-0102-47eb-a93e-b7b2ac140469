# 机械臂抓取轨迹 · 分片 GAE 收片 / 查片服务

工作进程把机械臂抓取仿真轨迹切成片段回传，片段可能乱序到达。本项目用 **FastAPI**
实现收片与查片服务：按「回合 `episode_id` + 起始步 `start_step`」接收片段，
支持按**原范围更正**；每步含奖励 `reward` 与价值估计 `value`；服务端按固定
**GAE γ=0.9、λ=0.8**（γλ=0.72）计算逐步优势。自然终止时末观测价值（bootstrap
`V(s_T)`）取 `0`；仿真时限截断时取末段上报的末观测价值 `end.tail_value`。
片段到回合末步的连续后缀未接齐时只报 `pending`（待算）；补齐缺口或更正末段后，
前段查询自动按新数据重算。交叠或越过末步的上报返回 409 并保留原轨迹与结果。
网页可选择片段查看逐步数值，以及**收片**与**查片**各自为计算读取的原始轨迹步数。
附乱序补片与两种结束的样例；分片结果与 **CPU PyTorch float64 整回合参考**逐步
最大相差 **0.0**（阈值 1e-9）。用 **Docker Compose** 启动。

---

## 1. 实现内容

### 1.1 语义约定（与需求逐条对应）

| 需求 | 实现 |
|---|---|
| 按回合、起始步提交片段 | `POST /api/episodes/{episode_id}/fragments`，body 含 `start_step` 与有序 `steps[]`；片段覆盖半开区间 `[start_step, start_step+len(steps))`，全局步号 = `start_step + i` |
| 每步含奖励和价值估计 | `StepIn {reward: float, value: float}`，均校验为有限数（NaN/Inf → 422） |
| GAE 固定 γ=0.9、λ=0.8 | `app/gae.py` 常量 `GAMMA=0.9, LAMBDA=0.8`，递归 `δ_t=r_t+γV(s_{t+1})−V(s_t)`、`A_t=δ_t+γλA_{t+1}`，全部 Python float（IEEE binary64）；δ 按 `(r_t−V(s_t))+γV(s_{t+1})` 分组以避免 `r+γV_next−V` 在 1e308 量级的中间和溢出（数学上可表示的 `9e307` 不再被算成 `inf`/`null`） |
| 超大有限数值与越界拒收 | 输入仍须有限（NaN/Inf→422）；提交前在** prospective 副本**上对提交后所有可算步复算，`td_error/advantage/return_estimate` 任一超出 binary64 有限范围（`±1.7976931348623157e308`，出现 inf/NaN）即整体拒绝：HTTP **409 `result_out_of_range`**，错误体含 `episode_id`、`step_numbers`（全局步号）与 `out_of_range_steps`（字段/`value_text`，JSON 安全）；拒绝发生在写入与快照之前，原片段/状态/数值不变，重启后亦然。 canonical 自然两步 `(1e308,1e308),(0,1e308)` 整段或拆片，首步 δ/A/R = `9e307 / 1.8e307 / 1.18e308`（rel ≤ 1e-12） |
| 自然终止末观测价值取 0 | 末段带 `end={"kind":"natural"}` → bootstrap `v_T=0.0`（忽略任何 tail） |
| 时限截断用末段上报的末观测价值 | 末段带 `end={"kind":"truncated","tail_value":<float>}` → bootstrap `v_T=tail_value`；缺 `tail_value` → 422 |
| 乱序片段、未连续接到回合末步只报待算 | 查片 `GET .../fragments/{start}` 时组装后缀 `[start,T)`；末段/`T` 未知或区间内有缺步 → `status="pending"`，附 `reason`、`missing_ranges`、所需/连续步数 |
| 补齐缺口或更正末段后前段按新数据出结果 | 优势是派生状态，查询时从当前已提交数据实时重算；写入后返回所有受影响片段状态；已用脚本验证更正末段后 `A_0` 变化且与新参考一致 |
| 可按原范围更正 | 相同 `(start_step, 步数)` 的 `POST` 重报识别为 `corrected`（200，revision+1，整片段替换）；另有严格的 `PUT .../fragments/{start}`，路径起始步、`expected_step_count` 必须与原范围一致，否则 409 |
| 交叠 / 越过末步退回，保留原轨迹和结果 | 区间相交于不同已存片段 → `409 overlap`；`end>T` → `409 beyond_end`；末段声明的 `T` 与已有数据冲突 → `409 beyond_end/end_conflict`。所有校验在提交前完成，拒绝不改状态（有测试断言范围与优势不变） |
| 网页选片看数值 + 收片/查片读取原始步数 | 单页仪表盘：片段列表状态徽标；详情含逐步表（r/V/δ/A/回报）与两张计数卡：`ingest.read_raw_steps`（本片入库步数=片段长度）、`compute.read_raw_steps`（GAE 后缀窗口 `[start,T)` 读取的原始步数）；列表行与 `/api/stats` 另有累计计数 |
| 乱序补片 + 两种结束样例 | `app/examples.py` 三个确定性回合；`examples/*.json` 与 `examples/payloads/`；网页按钮一键载入/补片/更正；`scripts/seed_examples.py` 现场回放 |
| 分片 vs CPU PyTorch float64 整回合 ≤1e-9 | `scripts/verify_gae_torch.py` 用 `torch.float64` CPU 整回合反向递推作参考，经 TestClient 或真实 HTTP 取分片结果逐步比对；本次实测最大差 **0.0** |
| Docker Compose 启动 | `Dockerfile`（服务）、`Dockerfile.verify`（带 torch 的核对镜像）、`docker-compose.yml`（`web` + `seed/acceptance/verify` 三个 profile 一次性作业） |

**计数口径（避免歧义）**

- **收片读取原始轨迹步数** `ingest.read_raw_steps`：一次收片请求中解析、校验并入库的本片段步数，即 `len(steps)`。
- **查片计算读取原始轨迹步数** `compute.read_raw_steps`：计算所选片段优势时，GAE 反向递推实际读取的连续后缀原始步数 = `T - start_step`（完整可算时）；待算时为从该片起始步向前连续可用的步数，并同时给出 `required_raw_steps=T-start` 与 `missing_ranges`。
- 服务端 `/api/stats` 累计：`raw_steps_ingested_total`（所有被接受写入的步数，含更正）、`raw_steps_read_by_queries_total`（所有查片后缀窗口读取量）、查询/接受/退回计数。

### 1.2 代码结构

```
/workspace
├── Dockerfile              # 服务镜像（python:3.11-slim + requirements.txt，非 root，健康检查）
├── Dockerfile.verify       # 核对镜像（再加 CPU torch 2.15.0+cpu）
├── docker-compose.yml      # web(默认) + seed/acceptance/verify profiles
├── requirements.txt        # fastapi/uvicorn/pydantic/httpx（锁定本次试跑版本）
├── requirements-verify.txt # torch==2.15.0+cpu
├── .dockerignore / .gitignore
├── app/
│   ├── main.py             # FastAPI 路由、404/409/422 结构化错误、静态页面、样例接口
│   ├── models.py           # Pydantic  schema（EndInfo/StepIn/FragmentIn/CorrectFragmentIn）
│   ├── gae.py              # 固定 γ/λ 的 binary64 GAE 反向递推（无第三方依赖）
│   ├── store.py            # 回合/片段存储、交叠与越界校验、后缀组装、pending/计算、计数、JSON 快照
│   ├── examples.py         # 确定性样例（自然/截断/乱序补片 + 更正脚本）
│   └── static/             # 零依赖原生 HTML/CSS/JS 仪表盘（/ 提供，/static 挂载）
├── scripts/
│   ├── run_local.sh            # 本地 uvicorn 启动
│   ├── export_examples.py       # 导出 examples/*.json
│   ├── seed_examples.py        # 乱序+两结局+补片+更正的 HTTP 演示脚本
│   ├── acceptance_api.py       # 53 项 HTTP 行为验收
│   └── verify_gae_torch.py     # PyTorch float64 参考逐步核对（≤1e-9）
├── tests/test_store_gae.py     # 14 个 unittest（数学手算、存储不变量、API、快照）
├── examples/                   # 可直接 curl 的样例 JSON（见 examples/README.md）
└── reports/                    # 本次试跑留存的日志与核对 JSON
```

---

## 2. 快速启动（Docker Compose，推荐）

```bash
cd /workspace
docker compose up --build
# 等待健康检查通过后：
#   网页仪表盘   http://localhost:8000
#   OpenAPI      http://localhost:8000/docs
#   健康检查     http://localhost:8000/api/health
# 端口可用 WEB_PORT 覆盖：WEB_PORT=9000 docker compose up --build
```

网页打开后建议依次点击：

1. **「载入两种结束样例（乱序完整）」**：载入 `arm-grasp-natural`（自然终止）与
   `arm-grasp-truncated`（时限截断），片段均按乱序提交；左侧选片查看数值与两张步数卡。
2. **「载入乱序补片演示（留缺口）」**：`arm-grasp-gap-demo` 的 `[3,6)` 缺口未回传，
   选 `[0,3)` 可见黄色「待算」横幅与缺失范围；点 **「一键补齐缺失片」** 后立即出优势。
3. 选中任意内置样例的**末段**，点 **「应用脚本化末段更正」**（或点
   **「按原范围更正此片」** 在表单里改数后提交），可看到前段优势按新数据变化。
4. 右侧表单可提交任意新回合：填回合 ID、起始步、每行 `reward,value`（或 JSON 数组），
   选择结束方式；同范围重报即更正。

可选的容器化验收作业（默认 `up` 不启动这些 profile）：

```bash
docker compose --profile seed run --rm seed            # 乱序/两结局/补片/更正回放
docker compose --profile acceptance run --rm acceptance # 53 项行为验收
docker compose --profile acceptance-huge run --rm acceptance-huge  # 42 项 1e308 超大值回归
docker compose --profile verify run --rm verify         # torch float64 数值核对（结果在容器内 reports/）
```

超大值回归也可在裸跑服务上直接执行：

```bash
python3 scripts/acceptance_huge.py --base-url http://127.0.0.1:8000
# 网页（jsdom，需在临时目录 npm i jsdom@24 后用 NODE_PATH 指向其 node_modules）：
NODE_PATH=/tmp/ui-smoke/node_modules node scripts/ui_smoke_huge.js http://127.0.0.1:8000
```

数据默认保存在容器内存；`web` 服务把 `PERSIST_PATH=/data/state.json` 指向命名卷
`gae-shard-data`，每次写入原子快照，重启后自动恢复（单 worker 设计）。

### 本地裸跑（无 Docker 时）

```bash
python3 -m pip install -r requirements.txt
bash scripts/run_local.sh            # 或 python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
# 数值核对需要 CPU torch（见 requirements-verify.txt 注释）
python3 -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

---

## 3. API 一览

所有响应为 JSON；错误体统一为 `{"detail": {"code": ..., "message": ..., ...}}`。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 服务状态、固定 γ/λ、结束规则、持久化路径 |
| GET | `/api/config` | 语义/规则说明 |
| GET | `/api/stats` | 收片/查片累计计数 |
| GET | `/api/episodes` | 回合列表（T、end、覆盖范围、是否接齐） |
| GET | `/api/episodes/{id}` | 回合详情与全部片段（含原始步骤） |
| GET | `/api/episodes/{id}/advantages` | 训练器拉取：每片状态 + 逐步优势（或 pending/缺失） |
| POST | `/api/episodes/{id}/fragments` | 收片；新范围 201，同原范围更正 200 |
| PUT | `/api/episodes/{id}/fragments/{start}` | 严格按原范围更正（起始步/步数必须匹配） |
| GET | `/api/episodes/{id}/fragments/{start}` | 查片：逐步 r/V/δ/A/回报 + 两类读取步数 |
| DELETE | `/api/episodes/{id}/fragments/{start}` | 删除片段（清理/重建用） |
| POST | `/api/examples/load?dataset=both\|natural\|truncated\|gap\|all` | 服务端载入确定性样例（乱序提交） |
| POST | `/api/examples/apply-correction/{id}` | 应用内置末段更正脚本 |

提交体示例（截断末段）：

```bash
curl -X POST http://localhost:8000/api/episodes/demo-trunc/fragments \
  -H 'Content-Type: application/json' -d '{
    "start_step": 7,
    "steps": [{"reward": 0.08, "value": 0.47}, {"reward": 0.04, "value": 0.51},
              {"reward": 0.05, "value": 0.56}],
    "end": {"kind": "truncated", "tail_value": 0.42}
  }'
```

查片响应（完整可算时的关键字段）：

```json
{
  "status": "computed", "gamma": 0.9, "lambda": 0.8,
  "fragment": {"start_step": 0, "step_count": 4, "range": [0, 4], "revision": 1},
  "end": {"kind": "natural"}, "bootstrap_value": 0.0,
  "steps": [{"index": 0, "reward": 0.033, "value": 0.279,
             "td_error": 0.082914..., "advantage": 0.3410404094...,
             "return_estimate": 0.6200404094...}],
  "ingest": {"read_raw_steps": 4},
  "compute": {"read_raw_steps": 12, "window_range": [0, 12],
              "source_ranges": [[0, 4], [4, 8], [8, 12]], "missing_ranges": []}
}
```

待算时 `status="pending"`，`steps` 中优势为 `null`，并给出
`compute.missing_ranges`（如 `[[4,8]]`）与 `required_raw_steps`。

---

## 4. 实测结果（本次交付前在工作区真跑）

> 本沙箱是 Debian 12 / Python 3.11.2 容器，**没有 docker 二进制也没有 daemon、
> 无 root**，因此未能在沙箱内实际执行 `docker compose build/up`；改为用同一套
> 依赖在本机直接启动 uvicorn 并对真实 HTTP 跑完全部验收与数值核对（Dockerfile
> 基于 `python:3.11-slim-bookworm`，依赖版本与本机试跑一致；compose 文件经
> YAML 解析与结构核对）。Docker 路径的命令已在第 2 节给出，在有 Docker 的环境
> 可直接复跑。所有原始日志在 `reports/`。

环境与关键版本：Python 3.11.2；FastAPI 0.165.2；Uvicorn 0.56.0；Pydantic 2.14.4；
Starlette 1.10.0；httpx 0.29.0；**CPU PyTorch 2.15.0+cpu（float64，4 线程）**；
Node v22.23.4（JS 语法检查 + jsdom 仪表盘冒烟）。

### 4.1 单元测试：14/14 通过

`python3 -m unittest discover -s tests -v` → `Ran 14 tests ... OK`
（`reports/unittest.log`）。覆盖：手算 GAE（`A=[0.6548,-0.41,-0.5]` 等）、
截断 bootstrap 传播、非有限数拒绝、乱序 pending→补齐 computed、交叠/越界拒绝且
状态不变、同范围更正级联、PUT 原范围约束、快照持久化往返、TestClient 端到端与
首页文案。

### 4.2 HTTP 行为验收：53/53 通过

`python3 scripts/acceptance_api.py --base-url http://127.0.0.1:8000`
→ `PASS=53 FAIL=0`（`reports/acceptance.log`）。关键断言包括：

- health γ=0.9/λ=0.8；`/` 与 `/static/app.js` 可访问；OpenAPI 含全部路由；
- 末段先到可自查 computed 且 natural bootstrap=0；头段在缺 `[2,4)` 时
  pending 并报告缺失范围、所需 6 步/连续 2 步；补片后 computed，三片拼接优势与
  独立 float64 递推一致（<1e-12）；
- `[1,3)` 交叠、同起始步异长度、`[6,7)` 越末步、`[5,7)` 跨末步均 409；
  拒绝后覆盖范围与已查优势逐值不变；`submissions_rejected` 增长；
- POST 同范围更正头段 → 200/revision=2；PUT 更正末段后前段 `A0` 按新数据变化且
  与独立递推一致；PUT 步数不符 → 409 `range_mismatch`；PUT 不存在 → 404；
  NaN/Inf 与 truncated 缺 `tail_value` → 422；
- 截断回合 bootstrap=0.37，更正 tail 为 0.61 后前段重算且与参考一致；
- `/api/episodes/{id}/advantages` 与 `/api/stats` 计数完整。

### 4.3 乱序补片与两种结束演示：exit 0

`python3 scripts/seed_examples.py --base-url http://127.0.0.1:8000`
（`reports/seed.log`）关键实测摘录：

```
arm-grasp-natural（T=12，natural，boot=0）
  提交顺序 start=8(created, 本片 computed) → start=0(created, 当时 pending) → start=4(created, computed)
  片 [8,12) 收片读=4 查片读=4   A_t0=0.0935870780
  片 [0,4) 收片读=4 查片读=12  A_t0=0.3410404094
  片 [4,8) 收片读=4 查片读=8   A_t0=0.2758363815
arm-grasp-truncated（T=10，truncated tail=0.42，boot=0.42）
  片 [7,10) 收片读=3 查片读=3   A_t0=-0.0225645696
  片 [3,7) 收片读=4 查片读=7   A_t0= 0.1465910570
  片 [0,3) 收片读=3 查片读=10  A_t0= 0.1995674846
乱序补片：缺口 [3,6) 时头段 [0,3) PENDING missing=[[3,6]] 连续读=3/8；
  补片 POST 201 后 [0,3) computed，查片读=8，A_t0=0.4407482705
更正末段级联：
  natural   r_11 1.00→1.25：前段 A0 0.341040409441 → 0.347779440677（+6.739e-3）
  truncated tail 0.42→0.60、r_9 0.04→0.09：前段 A0 0.199567484590 → 0.210591208526（+1.102e-2），新 bootstrap=0.6
```

### 4.4 PyTorch float64 整回合参考核对：最大逐步差 0.0（≤ 1e-9）

`python3 scripts/verify_gae_torch.py`（TestClient，`reports/verify_testclient.json`）
与 `python3 scripts/verify_gae_torch.py --base-url http://127.0.0.1:8000`
（真实 HTTP，`reports/verify_http.json`）均退出码 0。参考实现为 CPU
`torch.float64` 张量按同一递推反向计算整回合；核对覆盖自然/截断两个场景、
乱序+补片后的原始数据与末段更正后的数据，以及 advantage 和 td_error：

| 场景 / 阶段 | advantage max\|Δ\| | td_error max\|Δ\| | 结论 |
|---|---|---|---|
| natural · 乱序补片后（boot=0） | **0.0e+00** | 0.0e+00 | PASS |
| natural · 末段更正后（r₁₁→1.25） | **0.0e+00** | 0.0e+00 | PASS |
| truncated · 原始（boot=0.42） | **0.0e+00** | 0.0e+00 | PASS |
| truncated · 末段更正后（tail=0.60） | **0.0e+00** | 0.0e+00 | PASS |

两种传输方式（进程内 TestClient / 真实 uvicorn HTTP）结果一致；脚本断言阈值
`1e-9` 且要求更正后前段 `A0` 确实变化（`cascade=True`）。差异为 0 是因为服务端
与参考使用相同的 binary64 运算顺序（同一递归、同一 `0.9*0.8=0.7200000000000001`）。

### 4.5 网页冒烟（jsdom + 真实后端）：0 JS 错误

用 jsdom 加载 `index.html` + `app.js`，fetch 桩接到本机 uvicorn，自动执行：
健康徽标、9 个回合渲染、选 `arm-grasp-natural` 出 3 片与 4 行步骤表、计数卡
`4 / 12`（收片/查片步数）、「按原范围更正此片」填表（模式徽标
`更正 [0, 4)`、起始步只读、4 行）并提交 PUT 成功、载入 gap 样例→一键补片→
`[0,3)` 出 3 行、载入两种结束、脚本化末段更正成功；`js errors: 0`
（`reports/ui_smoke.txt`）。`node --check app/static/app.js` 通过。

### 4.6 试跑中发现并修复的问题（如实记录）

1. **NaN/Inf 请求体导致 500**：Pydantic 拒绝非有限值后，FastAPI 默认 422
   处理器把含 `NaN` 的原始输入放进错误体，Starlette 严格 JSON 渲染
   （`allow_nan=False`）抛 `ValueError`，使本应 422 的请求变成 500/连接重置。
   已在 `app/main.py` 增加 `RequestValidationError` 处理器，递归把非有限浮点与
   异常对象清洗为 JSON 安全值；修复后 curl 与验收均得到干净 422。
2. 验收脚本自身一处 URL 漏写 `/fragments`（truncated 缺 tail 用例得到 405），已修。
3. `seed_examples.py` 末尾 `try/except` 缩进导致 SyntaxError，已重构入口异常处理。
4. 前端一处 CSS 笔误与 `scrollIntoView` 在无布局 DOM 中的防御性调用，已修。

### 4.7 超大有限数值（≈1e308）收片/查片修复回归（本轮）

**问题复现**：自然结束两步回合按步上报 `(r,V)=(1e308,1e308)`、`(0,1e308)` 时，旧
`gae.py` 按 `r + γ·V_next − V` 从左到右求值，首步中间和 `1e308 + 0.9e308 = 1.9e308`
溢出为 `inf`（数学上的 δ₀=9e307 本可表示）。POST 回执仍是 201、片段列表徽标仍为
「可算」，但路由返回类型 `dict[str, Any]` 经 FastAPI/Pydantic JSON 序列化时把 `inf`
落成 `null`，网页优势列空白——即题述「收到成功回执、前段标为可算、优势值却是空的」。

**修复**：

- `app/gae.py`：δ 改为 overflow-safe 分组 `(r_t − V_t) + γ·V_{t+1}`（同步 r/V 先抵消；
  `γ·V_next ≤ 0.9·MAX_FLOAT` 永不溢出），递推与 `A+V` 回报不变；新增
  `evaluate_gae()`/`compute_gae()` 与 `GAEOutOfRangeError`，逐字段校验最终结果是否落在
  binary64 有限范围。若 float 路径出现非有限终值，再用 `fractions.Fraction` 按 binary64
  操作数与常量做精确有理回放：区分「中间分组溢出但最终结果可表示」（恢复为有限 float，
  不误拒）与「最终结果确实越界」（才记 violation）。正常量级数据与原递推的差异 ≤ 数个
  ulp（< 6e-16），原有 14 个单测、53 项 HTTP 验收的 1e-12 口径全部不变。
- `app/store.py`：`submit()` 在任何写入前用深拷贝构造「提交后 prospective 回合」，对提交后
  所有可算步（最大连续后缀 `[suffix_start,T)`）复算；任一最终结果越界即抛
  `ResultOutOfRangeError`（409 `result_out_of_range`），错误体带 `episode_id`、
  `step_numbers` 与 JSON 安全的 `out_of_range_steps`（`value=null`+`value_text="inf"`）。
  拒绝路径不再预先创建空回合、不计数写入、不触发快照；查询路径对残余越界也转成结构化 409
  而非 `null`/500。查片响应的 `fragment` 增加本片自己的 `end`（区别于回合级 `end`）。
- `app/static/app.js`：`r/V/δ/A/回报` 对 ≥1e12 或极小值改用指数格式（不再 `toFixed(6)`
  打出数百位）；错误框结构化展示越界回合/步号/字段；提交成功后按 **episode id** 重载
  （原误传起始步，start=0 时靠 falsy 兜底）；更正预填改用 `fragment.end`，更正中间片不会把
  末段结束标记误挂到该片；被拒后不刷新详情，页面保持提交前片段/状态/数值。
- 新增 `tests/test_huge_values.py`（16 个用例：kernel 数值、整段/拆片两种到达顺序、
  截断大 tail、缺轨迹 pending、越界更正/补片拒绝且状态不变、精确回放区分中间/最终溢出、
  快照重启、TestClient 严格 JSON）与 `scripts/acceptance_huge.py`（42 项真实 HTTP 检查）、
  `scripts/ui_smoke_huge.js`（jsdom 驱动真实仪表盘三流程）；`docker-compose.yml` 增加
  `acceptance-huge` profile。

**本轮真跑结果**（Debian 12 / Python 3.11.2，venv 锁定依赖；uvicorn 127.0.0.1:8000，
`PERSIST_PATH` 指向临时 JSON 快照，全新数据目录）：

| 检查 | 结果 | 日志 |
|---|---|---|
| `python3 -m unittest discover -s tests`（系统 Python 与 venv 各一次） | **30/30 OK**（原 14 + 超大值回归 16） | `reports/unittest_all.log` |
| `scripts/acceptance_huge.py` | **PASS=42 FAIL=0**；整段/拆片首步 δ/A/R 相对误差 ≤ ~3e-16；越界 409 含回合与步 0；退回后 revision/数值/优势逐值不变；缺片仍 pending `[[1,3)]` | `reports/acceptance_huge.log` |
| `scripts/acceptance_api.py` | **PASS=53 FAIL=0**（原行为无回归） | `reports/acceptance_api_rerun.log` |
| `scripts/seed_examples.py` | exit 0；A0 摘录与 4.3 完全一致（natural 0.341040409441→更正后 0.347779440677；truncated 0.199567484590→0.210591208526；gap 补片 0.4407482705） | `reports/seed_rerun.log` |
| `scripts/ui_smoke_huge.js`（jsdom 24 + 真实后端） | **UI SMOKE PASS，js_errors: none**：表单提交 canonical 后表格显示 `9.0000e+307 / 1.8000e+307 / 1.1800e+308`；越界更正弹出含「回合/步号 0」的错误且详情仍为旧值；缺口头片显示待算横幅 `[1,3)` | `reports/ui_smoke_huge.txt` |
| 真实 HTTP 重启（kill 进程后用同一 `state.json` 重启 uvicorn） | canonical 大值、被拒更正前的 revision=1 旧值、gap pending 状态全部恢复；重启后再次越界提交仍 409 且原子性保持 | 会话内手工验证 |

沙箱仍无 docker 二进制/守护进程（同 4 节说明），未在本机执行 `docker compose up`；
`docker-compose.yml` 已用 PyYAML 解析并核对 5 个服务/profile/卷/健康检查，`requirements.txt`
锁定版本已在干净 venv 安装并通过全部测试，Dockerfile 基于 `python:3.11-slim-bookworm` 且
未新增依赖（`decimal` 等均未使用，核心仍为 binary64 float 递推）。

---

## 5. 改动核对

- 交付前在 `/workspace` 执行：`python3 -m compileall -q app scripts tests`（通过）、
  `node --check app/static/app.js` 与 `node --check scripts/ui_smoke_huge.js`（通过）、
  30 个单测（原 14 + 超大值回归 16）、53 项原验收、42 项超大值验收、seed 演示、
  jsdom 冒烟，全部通过；日志留存于 `reports/`（`unittest_all.log`、
  `acceptance_api_rerun.log`、`acceptance_huge.log`、`seed_rerun.log`、
  `ui_smoke_huge.txt`）。
- 1e308 修复轮新增/改动：`app/gae.py`（overflow-safe 分组 + 越界检测）、
  `app/store.py`（提交前 prospective 范围校验、`result_out_of_range` 409、
  查询路径防御、`fragment.end`）、`app/static/app.js`（大数字格式、错误明细、
  重载参数、更正预填）、`docker-compose.yml`（`acceptance-huge` profile）、
  `tests/test_huge_values.py`、`scripts/acceptance_huge.py`、
  `scripts/ui_smoke_huge.js`、本 README 4.7 节。
- `git status` 显示本次交付为新增树（初始提交 `1f39a31` 为空平台归档，无文件）：
  `app/`、`scripts/`、`tests/`、`examples/`、`reports/`、`Dockerfile`、
  `Dockerfile.verify`、`docker-compose.yml`、`requirements.txt`、
  `requirements-verify.txt`、`.dockerignore`、`.gitignore`、本 README。
- 未做 git commit（按约定仅在用户要求时提交）；如需提交，建议信息
  `feat: FastAPI 分片 GAE 收片/查片服务 + 样例与 PyTorch 1e-9 核对`。

复现实验的最短命令序列（服务已在 8000 时）：

```bash
python3 -m unittest discover -s tests -v
python3 scripts/acceptance_api.py --base-url http://127.0.0.1:8000
python3 scripts/seed_examples.py --base-url http://127.0.0.1:8000
python3 scripts/verify_gae_torch.py --base-url http://127.0.0.1:8000 --json-out reports/verify_http.json
```

---

## 6. 余项与限制

1. **沙箱无 Docker 守护进程**，未在本环境实际构建/启动 Compose；已用等价的本机
   uvicorn 全量试跑验证应用与脚本，Dockerfile/Compose 需在装有 Docker Engine +
   Compose v2 的环境执行 `docker compose up --build` 做最终确认（预期与本机一致）。
2. 存储为**进程内线程安全单例** + 可选 JSON 原子快照（`PERSIST_PATH`，Compose 已挂
   命名卷）；当前以单 uvicorn worker 运行。若要多副本/多进程水平扩展，需把
   `app/store.py` 换成 SQLite/PostgreSQL 等共享存储（接口已收敛在 `Store` 类）。
3. 服务无鉴权/多租户，定位为训练平台内网收片查片服务；如需对外应加网关与认证。
4. `verify` 镜像会安装 CPU 版 torch（wheel 约 209 MB），首次构建较慢；核对脚本
   也支持 `--base-url` 指向任意已运行服务，或在宿主已有 torch 时用 TestClient 模式。
5. GAE 超参按需求硬编码为 γ=0.9、λ=0.8（`app/gae.py`），不提供运行时修改，
   以免偏离任务口径；`/api/health` 会回显实际值。
6. 网页为原生 JS 单页（无构建步骤、无 CDN 依赖，离线可用）；已用 jsdom 做逻辑
   冒烟，但未在真实图形浏览器中人工点击（沙箱无浏览器）。
