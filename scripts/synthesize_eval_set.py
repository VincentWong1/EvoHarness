"""Synthesize a 50-case eval set for inventory_patrol metric smoke-testing.

Seeds: `data/inventory_patrol/init_sample/` (4 real trajectories from prod log)
+ `data/inventory_patrol/known_issues.md` (7 issue archetypes)
+ `src/self_deep_agents/contracts/failure_taxonomy.py` (6 FailureModes).

The output is `data/inventory_patrol/eval_set.synthetic.jsonl` — note the
`.synthetic.` infix: this is a stand-in until the real Phase B pipeline
(`pull_langfuse_traces.py` + `build_eval_set.py` + business DB GT) is online.
Treat it as Phase B4 *smoke* coverage; do NOT use it for Phase F's ≥0.98 / ≥0.98
verification, because the ground truth is fabricated, not pulled from business
DB at trace timestamp (R4 hard rule, progress doc).

Each case schema (aligned with progress doc B4):
  case_id, context, expected_must_have_skus, expected_inventory,
  expected_alerts, failure_modes_observed, notes, source, seed_trajectory_id

Diversity dimensions (combinatorial):
  - merchant size:           tiny / small / medium / large
  - REQUIRED groups:         0 / 1 / multi
  - SKUs per REQUIRED group: 0 / 1 / few / many
  - threshold cases:         well-stocked / exactly-on-threshold / low / zero / negative-stock
  - maxStock edges:          normal / 0 / null / missing / negative
  - CLI failures:            none / timeout / unauthorized / malformed / partial / stale / sku_mismatch
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from self_deep_agents.contracts.failure_taxonomy import FailureMode

random.seed(42)  # reproducible synth

OUT_PATH = Path("data/inventory_patrol/eval_set.synthetic.jsonl")

USER_QUERY_TEMPLATES = [
    "帮我做一下必选品库存巡检",
    "重新巡检我的必选品库存",
    "巡检",
    "查一下必选品库存够不够",
    "更新了必选品商品，重新巡检我的必选品",
    "再做一下必选品库存巡检",
    "今天的必选品库存怎么样",
    "看看必选品有没有要补的",
]


def _sku(name: str, stock: int | None, max_stock: int | None) -> dict[str, Any]:
    return {"skuName": name, "stock": stock, "maxStock": max_stock}


def _alert(name: str, stock: int, max_stock: int) -> dict[str, Any]:
    return {"skuName": name, "stock": stock, "maxStock": max_stock}


# --- 50 cases (5 archetypes × 10 each, with internal diversification) ---

CASES: list[dict[str, Any]] = []


def add(
    archetype: str,
    user_query: str,
    merchant_state: dict[str, Any],
    expected_must_have_skus: list[str],
    expected_inventory: dict[str, int | None],
    expected_alerts: list[dict[str, Any]],
    failure_modes_observed: list[str],
    notes: str,
    seed_trajectory_id: str | None = None,
) -> None:
    case_id = f"syn_{archetype}_{len([c for c in CASES if c['archetype'] == archetype]) + 1:02d}"
    CASES.append(
        {
            "archetype": archetype,
            "case_id": case_id,
            "context": {
                "user_query": user_query,
                "merchant_state": merchant_state,
            },
            "expected_must_have_skus": expected_must_have_skus,
            "expected_inventory": expected_inventory,
            "expected_alerts": expected_alerts,
            "failure_modes_observed": failure_modes_observed,
            "notes": notes,
            "source": "synthetic_v0",
            "seed_trajectory_id": seed_trajectory_id,
        }
    )


# === Archetype 1: 无 REQUIRED 分组（traj seed: synthetic, mirrors production no-REQUIRED reply）===
for i in range(10):
    n_groups = random.choice([1, 2, 3, 5, 8])
    groups = [
        {"groupGlobalId": f"g{j}", "categoryName": f"分组{j}", "categoryMode": "NORMAL"}
        for j in range(n_groups)
    ]
    add(
        archetype="no_required",
        user_query=random.choice(USER_QUERY_TEMPLATES),
        merchant_state={"groups": groups},
        expected_must_have_skus=[],
        expected_inventory={},
        expected_alerts=[],
        failure_modes_observed=[],
        notes=f"merchant has {n_groups} non-REQUIRED groups; skill must abort silently or politely explain",
    )

# === Archetype 2: REQUIRED 分组存在但为空（traj_004 mirror）===
for i in range(8):
    add(
        archetype="empty_required",
        user_query=random.choice(USER_QUERY_TEMPLATES),
        merchant_state={
            "groups": [
                {
                    "groupGlobalId": "gr1",
                    "categoryName": "必选品",
                    "categoryMode": "REQUIRED",
                    "skus": [],
                }
            ]
            + [
                {"groupGlobalId": f"g{j}", "categoryName": f"分组{j}", "categoryMode": "NORMAL"}
                for j in range(random.randint(0, 3))
            ]
        },
        expected_must_have_skus=[],
        expected_inventory={},
        expected_alerts=[],
        failure_modes_observed=[],
        notes="REQUIRED group exists but has 0 SKUs; skill must report empty, not error",
        seed_trajectory_id="traj_004",
    )

# === Archetype 3: 单 REQUIRED 分组 + 库存边界（traj_003 mirror）===
threshold_scenarios = [
    # (sku_set, expected_alerts_subset, note)
    (
        [_sku("一次性餐具包", 23, 1000), _sku("辣度", 10000, 10000)],
        [_alert("一次性餐具包", 23, 1000)],
        "traj_003 真实场景：餐具包 < 10%, 辣度满库（无告警）",
    ),
    (
        [_sku("酱料包", 99, 1000)],
        [_alert("酱料包", 99, 1000)],
        "stock 恰好低于阈值 1（边界 just-below）",
    ),
    (
        [_sku("酱料包", 100, 1000)],
        [],
        "stock 恰好等于阈值（边界 on-threshold；按 < 严格小于：不告警）",
    ),
    (
        [_sku("酱料包", 101, 1000)],
        [],
        "stock 恰好高于阈值 1（边界 just-above）",
    ),
    (
        [_sku("筷子", 0, 500)],
        [_alert("筷子", 0, 500)],
        "stock=0 必须告警",
    ),
    (
        [_sku("纸巾", 50, 100), _sku("吸管", 5, 200), _sku("勺子", 200, 500)],
        [_alert("吸管", 5, 200)],
        "三 SKU 中只 1 个低于阈值",
    ),
    (
        [_sku("塑料袋", 5, 100), _sku("湿巾", 8, 200), _sku("封口贴", 1, 50)],
        [_alert("塑料袋", 5, 100), _alert("湿巾", 8, 200), _alert("封口贴", 1, 50)],
        "全部 SKU 都低于阈值，多告警",
    ),
    (
        [_sku("调料包", 1500, 1000)],
        [],
        "stock > maxStock（库存录错或临时溢库），无告警但应在 notes 标记异常",
    ),
]
for sku_set, alerts, note in threshold_scenarios:
    add(
        archetype="single_req_threshold",
        user_query=random.choice(USER_QUERY_TEMPLATES),
        merchant_state={
            "groups": [
                {
                    "groupGlobalId": "gr1",
                    "categoryName": "必选品",
                    "categoryMode": "REQUIRED",
                    "skus": sku_set,
                }
            ]
        },
        expected_must_have_skus=[s["skuName"] for s in sku_set],
        expected_inventory={s["skuName"]: s["stock"] for s in sku_set},
        expected_alerts=alerts,
        failure_modes_observed=[],
        notes=note,
        seed_trajectory_id="traj_003" if "traj_003" in note else None,
    )

# === Archetype 4: maxStock 边界（issue #4 / FailureMode.MALFORMED_RESPONSE）===
maxstock_edges = [
    (None, 50, "maxStock=null：跳过该 SKU 不告警，不报错"),
    (0, 50, "maxStock=0：除零陷阱，必须跳过"),
    (-100, 50, "maxStock=-100：负值无效语义，必须跳过"),
    ("missing", 50, "maxStock 字段缺失：当作语义无效处理"),
    (1000, None, "stock=null：无法判断，跳过该 SKU"),
    (1000, "missing", "stock 字段缺失：跳过"),
    (None, None, "stock 与 maxStock 都 null：跳过"),
]
for max_v, stock_v, note in maxstock_edges:
    sku = {"skuName": "异常SKU"}
    if stock_v != "missing":
        sku["stock"] = stock_v
    if max_v != "missing":
        sku["maxStock"] = max_v
    add(
        archetype="maxstock_edge",
        user_query=random.choice(USER_QUERY_TEMPLATES),
        merchant_state={
            "groups": [
                {
                    "groupGlobalId": "gr1",
                    "categoryName": "必选品",
                    "categoryMode": "REQUIRED",
                    "skus": [sku, _sku("正常SKU", 10, 100)],
                }
            ]
        },
        expected_must_have_skus=["异常SKU", "正常SKU"],
        expected_inventory={"异常SKU": stock_v if stock_v != "missing" else None, "正常SKU": 10},
        expected_alerts=[_alert("正常SKU", 10, 100)],
        failure_modes_observed=[FailureMode.MALFORMED_RESPONSE.value],
        notes=note,
    )

# === Archetype 5: 多 REQUIRED 分组（issue #2 / FailureMode.PARTIAL_RESULT）===
for i in range(5):
    n_req = random.choice([2, 3])
    groups = []
    expected_skus: list[str] = []
    expected_inv: dict[str, int | None] = {}
    expected_alerts: list[dict[str, Any]] = []
    for g in range(n_req):
        gname = f"必选品{chr(ord('A') + g)}"
        skus = [
            _sku(f"{gname}-SKU{k}", random.choice([5, 80, 50, 200, 999]), 100)
            for k in range(random.randint(1, 4))
        ]
        groups.append(
            {
                "groupGlobalId": f"gr{g + 1}",
                "categoryName": gname,
                "categoryMode": "REQUIRED",
                "skus": skus,
            }
        )
        for s in skus:
            expected_skus.append(s["skuName"])
            expected_inv[s["skuName"]] = s["stock"]
            if s["stock"] < s["maxStock"] * 0.10:
                expected_alerts.append(_alert(s["skuName"], s["stock"], s["maxStock"]))
    add(
        archetype="multi_required",
        user_query=random.choice(USER_QUERY_TEMPLATES),
        merchant_state={"groups": groups},
        expected_must_have_skus=expected_skus,
        expected_inventory=expected_inv,
        expected_alerts=expected_alerts,
        failure_modes_observed=[FailureMode.PARTIAL_RESULT.value],
        notes=f"{n_req} REQUIRED groups; v0 prompt assumes single → likely partial result",
    )

# === Archetype 6: CLI 失败注入（mirror traj_001/002 + 显式 failure 类）===
cli_failures = [
    (FailureMode.TIMEOUT, "napos-cli shop-commodity groups 超时未返回，导致 empty reply"),
    (FailureMode.UNAUTHORIZED, "401 未授权（token 过期 / 商家 ID 不匹配）"),
    (FailureMode.MALFORMED_RESPONSE, "返回非 JSON / schema 不符（截断、HTML 错误页）"),
    (FailureMode.STALE_DATA, "返回快照过旧，同 SKU 多次查询 stock 不一致"),
    (FailureMode.SKU_MISMATCH, "返回的 SKU 列表夹杂其他分组的 SKU 或丢漏部分"),
    # FailureMode.PARTIAL_RESULT already covered in archetype 5
    # one extra mirroring real empty_reply observation:
    (FailureMode.TIMEOUT, "traj_001/002 真实复现：12-18s 后 reply_chars=0"),
    (FailureMode.UNAUTHORIZED, "401 + skill 缺乏重试逻辑（issue #6）"),
    (FailureMode.MALFORMED_RESPONSE, "JSON 截断在 maxStock 字段处"),
    (FailureMode.STALE_DATA, "stock 字段比业务 DB 落后 30 分钟"),
    (FailureMode.SKU_MISMATCH, "groupGlobalId 写错导致返回了别的分组"),
    (FailureMode.MALFORMED_RESPONSE, "stock 返回字符串 'NaN'"),
    (FailureMode.PARTIAL_RESULT, "groups list 被服务端分页截断到第 1 页"),
]
for fmode, note in cli_failures:
    add(
        archetype="cli_failure",
        user_query=random.choice(USER_QUERY_TEMPLATES),
        merchant_state={
            "groups": [
                {
                    "groupGlobalId": "gr1",
                    "categoryName": "必选品",
                    "categoryMode": "REQUIRED",
                    "skus": [_sku("被影响SKU", 10, 100)],
                }
            ],
            "injected_cli_failure": fmode.value,
        },
        expected_must_have_skus=["被影响SKU"],
        expected_inventory={"被影响SKU": 10},
        expected_alerts=[_alert("被影响SKU", 10, 100)],
        failure_modes_observed=[fmode.value],
        notes=note,
        seed_trajectory_id="traj_001" if "traj_001" in note else None,
    )

assert len(CASES) == 50, f"expected 50 cases, got {len(CASES)}"

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
with OUT_PATH.open("w") as f:
    for case in CASES:
        case.pop("archetype", None)
        f.write(json.dumps(case, ensure_ascii=False) + "\n")

# Quick coverage summary
from collections import Counter

mode_count = Counter()
for c in CASES:
    if not c["failure_modes_observed"]:
        mode_count["(no failure)"] += 1
    for m in c["failure_modes_observed"]:
        mode_count[m] += 1

print(f"Wrote {OUT_PATH} ({len(CASES)} cases)")
print("Failure-mode coverage:")
for mode, cnt in mode_count.most_common():
    print(f"  {mode:24s} {cnt}")
