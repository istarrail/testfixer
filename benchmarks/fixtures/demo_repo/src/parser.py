"""用于开发和演示 TestFixer 的小型解析器，故意保留缺陷。"""

from __future__ import annotations


def parse_integer(value: str | int | None) -> int:
    """将值转换为整数，空值按零处理。"""
    return int(value)  # 缺陷：None 和空字符串应转换为零。


def normalize_numbers(values: list[str | int]) -> list[int]:
    """将数字字符串转换为整数，并按数值排序。"""
    return sorted(values)  # 缺陷：混合字符串和整数时会抛出 TypeError。


def sort_scores(scores: list[int]) -> list[int]:
    """按从高到低的顺序返回分数。"""
    return sorted(scores)  # 缺陷：排序方向反了。


def require_name(record: dict[str, object]) -> str:
    """返回必填名称，缺失时抛出 ValueError。"""
    try:
        return str(record["name"])
    except KeyError as exc:  # 缺陷：接口约定抛出 ValueError。
        raise exc


def record_status(record: dict[str, object]) -> str:
    """返回状态，字段缺失时使用 'pending'。"""
    return str(record["status"])  # 缺陷：缺少状态时应使用默认值。
