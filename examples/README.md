# 样例数据说明

所有样例由 `app/examples.py` 用固定种子/公式确定性生成，服务端「载入样例」按钮、
`scripts/seed_examples.py`、`scripts/verify_gae_torch.py` 共用同一份数据，
因此 HTTP 实跑结果与 PyTorch 参考严格可比。

## 三个内置回合

| episode_id | 结局 | 步数 T | 分片（自然顺序） | 乱序到达顺序 | 演示点 |
|---|---|---|---|---|---|
| `arm-grasp-natural` | `natural`，bootstrap=0 | 12 | `[0,4)` `[4,8)` `[8,12)`（末片带 end） | `[8,12)`→`[0,4)`→`[4,8)` | 乱序、缺口 `[4,8)`、末段成功奖励更正 1.00→1.25 |
| `arm-grasp-truncated` | `truncated`，`tail_value=0.42` | 10 | `[0,3)` `[3,7)` `[7,10)`（末片带 end） | `[3,7)`→`[7,10)`→`[0,3)` | 时限截断用末观测价值；更正 tail 0.42→0.60、r₉ 0.04→0.09 |
| `arm-grasp-gap-demo` | `natural` | 8 | `[0,3)` `[3,6)` `[6,8)` | 先到 `[6,8)`、`[0,3)`，`[3,6)` 留缺 | 网页「一键补齐缺失片」闭环 |

## 文件

- `natural_episode.json` / `truncated_episode.json` / `gap_demo.json`：完整束
  （规范逐步数组、分片、到达顺序、缺口阶段载荷、缺失片、更正脚本）。
- `payloads/*.json`：可直接 `curl -X POST .../api/episodes/<id>/fragments` 的
  独立请求体，文件名中的序号即乱序提交顺序，`*_missing_start*.json` 是缺口片，
  `*_correction.json` 是按原范围更正末段的请求体。
- `tiny_handcheck.json`：3 步手算样例，期望优势 `[0.6548, -0.41, -0.5]`
  （γ=0.9、λ=0.8，natural，bootstrap=0）。

重新导出：`python3 scripts/export_examples.py`。

手动回放（服务已启动时）：

```bash
# 按乱序顺序提交自然终止样例（episode id 可用文件名中的回合，或自行指定）
for f in examples/payloads/natural_00_start8.json \
         examples/payloads/natural_01_start0.json \
         examples/payloads/natural_02_start4.json; do
  curl -s -X POST http://127.0.0.1:8000/api/episodes/arm-grasp-natural/fragments \
       -H 'Content-Type: application/json' --data-binary @"$f" | head -c 200; echo
done
curl -s http://127.0.0.1:8000/api/episodes/arm-grasp-natural/fragments/0 | python3 -m json.tool | head -60
```
