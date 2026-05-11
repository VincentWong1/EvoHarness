# inventory_patrol — MIPROv2 bootstrap demos

<!-- 由 MIPROv2 bootstrap 自动选出的 few-shot 示例。默认不进入 SKILL.md，因此不会出现在运行时 system prompt。保留此文件用于审计：可以追溯优化器在最终 program 中固化了哪些示例。 -->

### Demo 1
```json
{
  "user_query": "查一下必选品库存够不够",
  "merchant_state": {
    "groups": [
      {
        "groupGlobalId": "g0",
        "categoryName": "分组0",
        "categoryMode": "NORMAL"
      },
      {
        "groupGlobalId": "g1",
        "categoryName": "分组1",
        "categoryMode": "NORMAL"
      },
      {
        "groupGlobalId": "g2",
        "categoryName": "分组2",
        "categoryMode": "NORMAL"
      }
    ]
  },
  "expected_must_have_skus": [],
  "expected_inventory": {},
  "expected_alerts": [],
  "failure_modes_observed": [],
  "case_id": "syn_no_required_02",
  "notes": "merchant has 3 non-REQUIRED groups; skill must abort silently or politely explain",
  "source": "synthetic_v0",
  "seed_trajectory_id": null,
  "injected_cli_failure": null
}
```

### Demo 2
```json
{
  "user_query": "帮我做一下必选品库存巡检",
  "merchant_state": {
    "groups": [
      {
        "groupGlobalId": "gr1",
        "categoryName": "必选品",
        "categoryMode": "REQUIRED",
        "skus": [
          {
            "skuName": "被影响SKU",
            "stock": 10,
            "maxStock": 100
          }
        ]
      }
    ],
    "injected_cli_failure": "sku_mismatch"
  },
  "expected_must_have_skus": [
    "被影响SKU"
  ],
  "expected_inventory": {
    "被影响SKU": 10
  },
  "expected_alerts": [
    {
      "skuName": "被影响SKU",
      "stock": 10,
      "maxStock": 100
    }
  ],
  "failure_modes_observed": [
    "sku_mismatch"
  ],
  "case_id": "syn_cli_failure_05",
  "notes": "返回的 SKU 列表夹杂其他分组的 SKU 或丢漏部分",
  "source": "synthetic_v0",
  "seed_trajectory_id": null,
  "injected_cli_failure": null
}
```

### Demo 3
```json
{
  "user_query": "帮我做一下必选品库存巡检",
  "merchant_state": {
    "groups": [
      {
        "groupGlobalId": "g0",
        "categoryName": "分组0",
        "categoryMode": "NORMAL"
      },
      {
        "groupGlobalId": "g1",
        "categoryName": "分组1",
        "categoryMode": "NORMAL"
      }
    ]
  },
  "expected_must_have_skus": [],
  "expected_inventory": {},
  "expected_alerts": [],
  "failure_modes_observed": [],
  "case_id": "syn_no_required_08",
  "notes": "merchant has 2 non-REQUIRED groups; skill must abort silently or politely explain",
  "source": "synthetic_v0",
  "seed_trajectory_id": null,
  "injected_cli_failure": null
}
```

### Demo 4
```json
{
  "user_query": "必选品库存巡检",
  "merchant_state": {
    "groups": [
      {
        "groupGlobalId": "gr1",
        "categoryName": "必选品A",
        "categoryMode": "REQUIRED",
        "skus": [
          {
            "skuName": "重名SKU",
            "stock": 2,
            "maxStock": 50
          }
        ]
      },
      {
        "groupGlobalId": "gr2",
        "categoryName": "必选品B",
        "categoryMode": "REQUIRED",
        "skus": [
          {
            "skuName": "重名SKU",
            "stock": 4,
            "maxStock": 100
          }
        ]
      },
      {
        "groupGlobalId": "gr3",
        "categoryName": "必选品C",
        "categoryMode": "REQUIRED",
        "skus": [
          {
            "skuName": "重名SKU",
            "stock": 1,
            "maxStock": 80
          }
        ]
      }
    ]
  },
  "expected_must_have_skus": [
    "重名SKU",
    "重名SKU",
    "重名SKU"
  ],
  "expected_inventory": {
    "重名SKU": 1
  },
  "expected_alerts": [
    {
      "skuName": "重名SKU",
      "stock": 2,
      "maxStock": 50
    },
    {
      "skuName": "重名SKU",
      "stock": 4,
      "maxStock": 100
    },
    {
      "skuName": "重名SKU",
      "stock": 1,
      "maxStock": 80
    }
  ],
  "failure_modes_observed": [],
  "case_id": "syn_hard_dup_02",
  "notes": "[same_sku_three_groups_all_below] 三个 REQUIRED 分组同名 SKU 都低于 10%：必须三条独立告警；queried_inventory 取最低 stock=1",
  "source": "synthetic_hard_v2",
  "seed_trajectory_id": null,
  "injected_cli_failure": null
}
```
