"""Synthetic read-only SQLite order/logistics database and tool definitions for TOOL-01.

AI scaffolding: creates a deterministic local SQLite database and exposes two
strictly read-only tools (`query_order`, `query_logistics`) with clean,
independent JSON Schemas.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent
DB_PATH = PROJECT_DIR / "data" / "orders.db"

SEED_ORDERS = [
    ("OD-1001", "机械键盘 87键", 299.0, "shipped", "2026-11-20 10:15:00"),
    ("OD-1002", "USB-C 扩展坞", 129.0, "delivered", "2026-11-18 14:30:00"),
    ("OD-1003", "无线鼠标", 159.0, "paid", "2026-11-24 09:05:00"),
    ("OD-1004", "显示器挂灯", 199.0, "cancelled", "2026-11-15 19:40:00"),
    ("OD-1005", "降噪耳机", 599.0, "shipped", "2026-11-23 16:20:00"),
    ("OD-1006", "笔记本散热支架", 89.0, "delivered", "2026-11-12 08:50:00"),
]

SEED_LOGISTICS = [
    ("OD-1001", "顺丰速运", "SF1001001", "in_transit", "已到达深圳南山集散中心", "2026-11-24 20:10:00"),
    ("OD-1002", "京东物流", "JD1002002", "signed", "已签收（代收点）", "2026-11-20 11:22:00"),
    ("OD-1003", "待分配", "", "pending_dispatch", "仓库拣货中，尚未揽收", "2026-11-24 10:00:00"),
    ("OD-1005", "顺丰速运", "SF1005005", "in_transit", "派送员正在派件", "2026-11-25 08:30:00"),
    ("OD-1006", "中通快递", "ZT1006006", "signed", "本人已签收", "2026-11-14 15:45:00"),
]

# Independent, clean business JSON Schemas (never derived from dirty upstream schemas).
# `require_in_user_query` is a runtime provenance metadata flag enforced by validator.py.
TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "query_order": {
        "name": "query_order",
        "description": "按订单号只读查询订单基础信息（商品、金额、订单状态、下单时间）。",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "pattern": r"^OD-\d{4}$",
                    "require_in_user_query": True,
                    "description": "订单编号，格式为 OD- 加 4 位数字，例如 OD-1001。",
                }
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    "query_logistics": {
        "name": "query_logistics",
        "description": "按订单号只读查询物流承运商、运单号、物流状态与最新轨迹。",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "pattern": r"^OD-\d{4}$",
                    "require_in_user_query": True,
                    "description": "订单编号，格式为 OD- 加 4 位数字，例如 OD-1001。",
                }
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
}


def init_db(db_path: Path = DB_PATH, reset: bool = False) -> Path:
    """Create and seed the synthetic SQLite database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if reset and db_path.exists():
        db_path.unlink()

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                item_name TEXT NOT NULL,
                amount REAL NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS logistics (
                order_id TEXT PRIMARY KEY,
                carrier TEXT NOT NULL,
                tracking_no TEXT NOT NULL,
                delivery_status TEXT NOT NULL,
                latest_event TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (order_id) REFERENCES orders(order_id)
            )
            """
        )
        conn.executemany(
            "INSERT OR REPLACE INTO orders (order_id, item_name, amount, status, created_at) VALUES (?, ?, ?, ?, ?)",
            SEED_ORDERS,
        )
        conn.executemany(
            "INSERT OR REPLACE INTO logistics (order_id, carrier, tracking_no, delivery_status, latest_event, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            SEED_LOGISTICS,
        )
        conn.commit()
    return db_path


def _connect_readonly(db_path: Path = DB_PATH) -> sqlite3.Connection:
    if not db_path.exists():
        init_db(db_path)
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def query_order(order_id: str, db_path: Path = DB_PATH) -> dict[str, Any]:
    """Read-only lookup of an order record by order_id."""
    with _connect_readonly(db_path) as conn:
        row = conn.execute(
            "SELECT order_id, item_name, amount, status, created_at FROM orders WHERE order_id = ?",
            (order_id,),
        ).fetchone()
    if row is None:
        return {"found": False, "error": "ORDER_NOT_FOUND", "order_id": order_id}
    return {"found": True, "data": dict(row)}


def query_logistics(order_id: str, db_path: Path = DB_PATH) -> dict[str, Any]:
    """Read-only lookup of logistics status by order_id."""
    with _connect_readonly(db_path) as conn:
        row = conn.execute(
            "SELECT order_id, carrier, tracking_no, delivery_status, latest_event, updated_at FROM logistics WHERE order_id = ?",
            (order_id,),
        ).fetchone()
    if row is None:
        return {"found": False, "error": "LOGISTICS_NOT_FOUND", "order_id": order_id}
    return {"found": True, "data": dict(row)}


TOOL_REGISTRY = {
    "query_order": query_order,
    "query_logistics": query_logistics,
}


def execute_tool(name: str, arguments: dict[str, Any], db_path: Path = DB_PATH) -> dict[str, Any]:
    """Execute a registered read-only tool after validation."""
    if name not in TOOL_REGISTRY:
        raise ValueError(f"Unregistered tool: {name}")
    func = TOOL_REGISTRY[name]
    return func(db_path=db_path, **arguments)


if __name__ == "__main__":
    path = init_db(reset=True)
    print(f"DB initialized at: {path}")
    print("query_order('OD-1001'):", query_order("OD-1001", path))
    print("query_logistics('OD-1001'):", query_logistics("OD-1001", path))
    print("query_order('OD-9999'):", query_order("OD-9999", path))
