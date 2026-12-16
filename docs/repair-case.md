# 修复案例 · 混合数值排序

本例记录于 50 任务评测。任务 ID 为 `synthetic-numeric-conversion`，模式为 `L2`，运行 ID 为 `394133029816453bbd634585f185af97`。输入列表包含数字字符串和整数，直接排序会触发 `TypeError`。Agent 先将每个元素转换为整数，再按数值排序。

[实验中应用的原始补丁](evidence/numeric-conversion.patch) · [验证记录](evidence/numeric-conversion.json)

| 验证项 | 修复前 | 修复后 |
| --- | --- | --- |
| 目标用例 `test_numeric_strings_are_converted_before_sorting` | 失败 | 通过 |
| 演示仓库的全量测试 | 6 个失败 | 5 个失败 |
| 新增失败 `C − B` | — | 0 个 |

修复后仍失败的五个用例在基线中已失败，覆盖演示仓库中的其他缺陷。该次运行调用模型一次，消耗 2,764 Token。目标测试通过且全量验证未发现新增失败，最终状态为 `verified`。
