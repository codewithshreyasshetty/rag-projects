"""Chat with your database — dependency-free text-to-SQL core.

Pipeline: retrieve relevant schema (table/column descriptions scored against
the question) -> generate SQL with rules/templates (stand-in for an LLM) ->
validate read-only (single SELECT, blocked keywords, LIMIT cap) -> execute
on a read-only SQLite connection with an authorizer that denies writes ->
retry with automatic repairs on execution errors -> answer with the SQL and
a plain-English explanation shown. The database can never be modified.
"""
from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

MAX_ROWS = 100
BLOCKED = ("insert update delete drop alter create replace truncate vacuum "
           "attach detach pragma reindex grant revoke").split()
SCHEMA = {
    "customers": "customers who buy: id, name, country, city, signup_date",
    "products": "products for sale: id, name, category, price, stock inventory quantity",
    "orders": "orders purchases sales: id, customer_id, order_date, status, total_amount revenue",
    "order_items": "order line items: order_id, product_id, quantity, unit_price",
}
STATUSES = ["completed", "pending", "cancelled", "shipped", "refunded"]
CATEGORIES = ["electronics", "clothing", "home", "sports", "books"]
COUNTRIES = {"india": "India", "usa": "USA", "united states": "USA", "uk": "UK",
             "united kingdom": "UK", "germany": "Germany", "france": "France"}
MONTHS = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october november december".split())}
# Column names an LLM (or a template) might plausibly guess wrong; used by retry repair.
COLUMN_SYNONYMS = {"customer_name": "name", "product_name": "name", "order_total": "total_amount",
                   "qty": "quantity", "price_each": "unit_price", "amount": "total_amount"}


# --- Sample database ---------------------------------------------------------
CUSTOMERS = [("Asha Rao", "India", "Bengaluru"), ("Rohan Mehta", "India", "Mumbai"),
             ("Priya Nair", "India", "Kochi"), ("Liam Smith", "UK", "London"),
             ("Emma Brown", "UK", "Leeds"), ("Noah Johnson", "USA", "Austin"),
             ("Ava Williams", "USA", "Denver"), ("Lucas Meyer", "Germany", "Berlin"),
             ("Mia Fischer", "Germany", "Munich"), ("Chloe Dubois", "France", "Paris"),
             ("Arjun Patel", "India", "Pune"), ("Sophia Davis", "USA", "Seattle")]
PRODUCTS = [("Wireless Headphones", "electronics", 4999, 42), ("Smart Watch", "electronics", 8999, 7),
            ("Mechanical Keyboard", "electronics", 6499, 25), ("Cotton T-Shirt", "clothing", 999, 180),
            ("Denim Jacket", "clothing", 2999, 3), ("Ceramic Mug Set", "home", 1299, 64),
            ("Desk Lamp", "home", 1899, 0), ("Yoga Mat", "sports", 1499, 88),
            ("Running Shoes", "sports", 5499, 19), ("Python Cookbook", "books", 1199, 51),
            ("Data Science Handbook", "books", 1799, 12), ("Bluetooth Speaker", "electronics", 3499, 31)]


def build_sample_db(path: Path) -> Path:
    """Deterministic shop database: 12 customers, 12 products, 48 orders in 2025."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT, country TEXT, city TEXT, signup_date TEXT);
        CREATE TABLE products(id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL, stock INTEGER);
        CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id),
                            order_date TEXT, status TEXT, total_amount REAL);
        CREATE TABLE order_items(order_id INTEGER REFERENCES orders(id),
                                 product_id INTEGER REFERENCES products(id),
                                 quantity INTEGER, unit_price REAL);""")
    con.executemany("INSERT INTO customers VALUES (?,?,?,?,?)",
                    [(i + 1, n, c, city, f"2024-{i % 12 + 1:02d}-15")
                     for i, (n, c, city) in enumerate(CUSTOMERS)])
    con.executemany("INSERT INTO products VALUES (?,?,?,?,?)",
                    [(i + 1, n, cat, price, stock) for i, (n, cat, price, stock) in enumerate(PRODUCTS)])
    statuses = ["completed"] * 6 + ["shipped", "pending", "cancelled", "refunded"]
    for i in range(48):
        month, customer = i % 12 + 1, i % 12 + 1
        items = [((i * 3) % 12 + 1, i % 3 + 1), ((i * 5 + 2) % 12 + 1, i % 2 + 1)]
        total = sum(PRODUCTS[p - 1][2] * qty for p, qty in items)
        con.execute("INSERT INTO orders VALUES (?,?,?,?,?)",
                    (i + 1, customer, f"2025-{month:02d}-{(i * 7) % 27 + 1:02d}",
                     statuses[i % 10], total))
        con.executemany("INSERT INTO order_items VALUES (?,?,?,?)",
                        [(i + 1, p, qty, PRODUCTS[p - 1][2]) for p, qty in items])
    con.commit()
    con.close()
    return path


# --- Schema retrieval --------------------------------------------------------
def retrieve_schema(question: str, k: int = 3) -> list[str]:
    words = set(re.findall(r"[a-z]+", question.lower()))
    scored = sorted(SCHEMA, key=lambda t: -len(words & set(re.findall(r"[a-z]+", SCHEMA[t]))))
    return [t for t in scored[:k] if words & set(re.findall(r"[a-z]+", SCHEMA[t]))] or ["orders"]


# --- SQL generation (rules/templates) ---------------------------------------
def _filters(q: str) -> tuple[list[str], list[str]]:
    """WHERE clauses + human-readable filter descriptions from the question."""
    where, described = [], []
    for status in STATUSES:
        if re.search(rf"\b{status}\b", q):  # word boundary: 'spending' != 'pending'
            where.append(f"o.status = '{status}'"); described.append(f"status={status}")
    for name, country in COUNTRIES.items():
        if re.search(rf"\b{name}\b", q):
            where.append(f"c.country = '{country}'"); described.append(f"country={country}")
            break
    for category in CATEGORIES:
        if re.search(rf"\b{category}\b", q):
            where.append(f"p.category = '{category}'"); described.append(f"category={category}")
    for name, num in MONTHS.items():
        pattern = rf"\b(?:in|during|for)\s+{name}\b" if name == "may" else rf"\b{name}\b"
        if re.search(pattern, q):
            where.append(f"strftime('%m', o.order_date) = '{num:02d}'")
            described.append(f"month={name}")
            break
    m = re.search(r"\b(202\d)-(0[1-9]|1[0-2])\b", q)
    if m:
        where.append(f"strftime('%Y-%m', o.order_date) = '{m.group(0)}'")
        described.append(f"month={m.group(0)}")
    return where, described


def _limit(q: str, default: int) -> int:
    m = re.search(r"\b(?:top|first|limit)\s+(\d+)\b", q)
    return min(int(m.group(1)), MAX_ROWS) if m else default


def generate_sql(question: str) -> tuple[str, str] | None:
    """Return (sql, explanation) or None when no template matches."""
    q = question.lower()
    where, described = _filters(q)
    w = (" WHERE " + " AND ".join(where)) if where else ""
    note = f" Filters: {', '.join(described)}." if described else ""
    join_oc = "orders o JOIN customers c ON c.id = o.customer_id"
    join_all = (join_oc + " JOIN order_items oi ON oi.order_id = o.id "
                "JOIN products p ON p.id = oi.product_id")
    needs_items = any(x in q for x in ("product", "category", "units", "sold", "items"))
    base = join_all if (needs_items or any("p." in c for c in where)) else join_oc

    if re.search(r"\b(top|best|most|highest)\b", q) and "customer" in q:
        n = _limit(q, 5)
        return (f"SELECT c.name, COUNT(DISTINCT o.id) AS orders, "
                f"ROUND(SUM(o.total_amount), 2) AS total_spent FROM {join_oc}{w} "
                f"GROUP BY c.id ORDER BY total_spent DESC LIMIT {n}",
                f"Top {n} customers by total amount spent.{note}")
    if (re.search(r"\b(top|best|most|highest)\b", q)
            and ("product" in q or "sold" in q or "selling" in q)
            and not any(x in q for x in ("expensive", "cheapest"))):
        n = _limit(q, 5)
        metric = "SUM(oi.quantity)" if ("units" in q or "quantity" in q) else "ROUND(SUM(oi.quantity * oi.unit_price), 2)"
        label = "units_sold" if "units" in q else "revenue"
        return (f"SELECT p.name, p.category, {metric} AS {label} FROM {join_all}{w} "
                f"GROUP BY p.id ORDER BY {label} DESC LIMIT {n}",
                f"Top {n} products by {label.replace('_', ' ')}.{note}")
    if "revenue" in q or "sales" in q or "earned" in q or "income" in q:
        if "by category" in q:
            return (f"SELECT p.category, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue "
                    f"FROM {join_all}{w} GROUP BY p.category ORDER BY revenue DESC LIMIT 20",
                    f"Revenue grouped by product category.{note}")
        if "by country" in q:
            return (f"SELECT c.country, ROUND(SUM(o.total_amount), 2) AS revenue "
                    f"FROM {join_oc}{w} GROUP BY c.country ORDER BY revenue DESC LIMIT 20",
                    f"Revenue grouped by customer country.{note}")
        if "by month" in q:
            return (f"SELECT strftime('%Y-%m', o.order_date) AS month, "
                    f"ROUND(SUM(o.total_amount), 2) AS revenue FROM {join_oc}{w} "
                    f"GROUP BY month ORDER BY month LIMIT 24",
                    f"Revenue grouped by month.{note}")
        if "by status" in q:
            return (f"SELECT o.status, COUNT(*) AS orders, ROUND(SUM(o.total_amount), 2) AS revenue "
                    f"FROM {join_oc}{w} GROUP BY o.status ORDER BY revenue DESC LIMIT 20",
                    f"Orders and revenue grouped by status.{note}")
        if any("p." in c for c in where):  # sum line items, not whole orders (no double count)
            return (f"SELECT ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_revenue, "
                    f"COUNT(DISTINCT o.id) AS orders FROM {join_all}{w} LIMIT 1",
                    f"Total revenue and order count.{note}")
        return (f"SELECT ROUND(SUM(o.total_amount), 2) AS total_revenue, COUNT(*) AS orders "
                f"FROM {join_oc}{w} LIMIT 1", f"Total revenue and order count.{note}")
    if "average" in q and ("order" in q or "spent" in q or "value" in q):
        if any("p." in c for c in where):
            return (f"SELECT ROUND(AVG(oi.quantity * oi.unit_price), 2) AS avg_item_value, "
                    f"COUNT(DISTINCT o.id) AS orders FROM {join_all}{w} LIMIT 1",
                    f"Average line-item value.{note}")
        return (f"SELECT ROUND(AVG(o.total_amount), 2) AS avg_order_value, COUNT(*) AS orders "
                f"FROM {join_oc}{w} LIMIT 1", f"Average order value.{note}")
    if re.search(r"\bhow many\b|\bcount\b|\bnumber of\b", q):
        if "customer" in q and not any(x in q for x in ("order", "bought", "placed")):
            cw = [c.replace("c.", "") for c in where if c.startswith("c.")]
            return (f"SELECT COUNT(*) AS customers FROM customers"
                    + ((" WHERE " + " AND ".join(cw)) if cw else "") + " LIMIT 1",
                    f"Count of customers.{note}")
        if "product" in q:
            pw = [c.replace("p.", "") for c in where if c.startswith("p.")]
            return (f"SELECT COUNT(*) AS products FROM products"
                    + ((" WHERE " + " AND ".join(pw)) if pw else "") + " LIMIT 1",
                    f"Count of products.{note}")
        return (f"SELECT COUNT(DISTINCT o.id) AS orders FROM {base}{w} LIMIT 1",
                f"Count of orders.{note}")
    if "out of stock" in q or "low stock" in q or "running low" in q:
        m = re.search(r"(?:below|under|less than)\s+(\d+)", q)
        threshold = int(m.group(1)) if m else (0 if "out of stock" in q else 10)
        op = "=" if "out of stock" in q and not m else "<"
        return (f"SELECT name, category, stock FROM products WHERE stock {op} {threshold} "
                f"ORDER BY stock ASC LIMIT 20",
                f"Products with stock {op} {threshold}, lowest first.")
    if "customer" in q and re.search(r"\b(list|show|who|all)\b", q):
        cw = [c.replace("c.", "") for c in where if c.startswith("c.")]
        return (f"SELECT name, country, city FROM customers"
                + ((" WHERE " + " AND ".join(cw)) if cw else "")
                + f" ORDER BY name LIMIT {_limit(q, 20)}", f"List of customers.{note}")
    if "product" in q and re.search(r"\b(list|show|all|expensive|cheapest)\b", q):
        pw = [c.replace("p.", "") for c in where if c.startswith("p.")]
        order = "price DESC" if "expensive" in q else "price ASC" if "cheapest" in q else "name"
        return (f"SELECT name, category, price, stock FROM products"
                + ((" WHERE " + " AND ".join(pw)) if pw else "")
                + f" ORDER BY {order} LIMIT {_limit(q, 20)}", f"List of products.{note}")
    if "order" in q:
        return (f"SELECT o.id, c.name AS customer, o.order_date, o.status, o.total_amount "
                f"FROM {base}{w} ORDER BY o.order_date DESC LIMIT {_limit(q, 20)}",
                f"Most recent orders first.{note}")
    return None


# --- Validation + safe execution --------------------------------------------
def validate_sql(sql: str) -> str:
    """Enforce read-only single SELECT with a row cap; return the safe SQL."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("empty SQL")
    if ";" in cleaned:
        raise ValueError("multiple statements are not allowed")
    if "--" in cleaned or "/*" in cleaned:
        raise ValueError("SQL comments are not allowed")
    if not re.match(r"(?is)^(select|with)\b", cleaned):
        raise ValueError("only SELECT queries are allowed")
    for word in BLOCKED:
        if re.search(rf"\b{word}\b", cleaned, re.IGNORECASE):
            raise ValueError(f"blocked keyword: {word.upper()}")
    m = re.search(r"\blimit\s+(\d+)\b", cleaned, re.IGNORECASE)
    if m and int(m.group(1)) > MAX_ROWS:
        cleaned = cleaned[:m.start(1)] + str(MAX_ROWS) + cleaned[m.end(1):]
    elif not m:
        cleaned += f" LIMIT {MAX_ROWS}"
    return cleaned


def _deny_writes(action, *_):
    writes = {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
              sqlite3.SQLITE_CREATE_TABLE, sqlite3.SQLITE_DROP_TABLE,
              sqlite3.SQLITE_ALTER_TABLE, sqlite3.SQLITE_CREATE_INDEX}
    return sqlite3.SQLITE_DENY if action in writes else sqlite3.SQLITE_OK


def execute_readonly(db_path: Path, sql: str) -> tuple[list[str], list[tuple]]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        con.set_authorizer(_deny_writes)
        steps = [0]
        def guard():  # abort runaway queries after ~2M VM steps
            steps[0] += 1
            return 1 if steps[0] > 2000 else 0
        con.set_progress_handler(guard, 1000)
        cur = con.execute(sql)
        return [d[0] for d in cur.description], cur.fetchmany(MAX_ROWS)
    finally:
        con.close()


def repair_sql(sql: str, error: Exception) -> str | None:
    """One automatic repair attempt for a failed query, or None if unfixable."""
    msg = str(error).lower()
    m = re.search(r"no such column: (?:\w+\.)?(\w+)", msg)
    if m and m.group(1) in COLUMN_SYNONYMS:
        return re.sub(rf"\b{m.group(1)}\b", COLUMN_SYNONYMS[m.group(1)], sql)
    if "ambiguous column name" in msg:
        col = re.search(r"ambiguous column name: (\w+)", msg)
        if col:
            return re.sub(rf"(?<![\w.]){col.group(1)}\b", f"o.{col.group(1)}", sql, count=1)
    return None


def execute_with_retry(db_path: Path, sql: str, max_attempts: int = 3) -> dict:
    attempts, current = [], validate_sql(sql)
    for attempt in range(1, max_attempts + 1):
        try:
            columns, rows = execute_readonly(db_path, current)
            attempts.append({"attempt": attempt, "sql": current, "error": None})
            return {"columns": columns, "rows": rows, "sql": current, "attempts": attempts}
        except sqlite3.Error as e:
            attempts.append({"attempt": attempt, "sql": current, "error": str(e)})
            fixed = repair_sql(current, e)
            if fixed is None or fixed == current:
                raise
            current = validate_sql(fixed)
    raise RuntimeError("query failed after retries")


class DatabaseChat:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            build_sample_db(self.db_path)

    def ask(self, question: str) -> dict:
        started = time.perf_counter()
        result = self._ask((question or "").strip())
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return result

    def _ask(self, question: str) -> dict:
        q = question.lower()
        write_intent = re.search(
            r"\b(delete|drop|update|insert|remove all|erase|truncate|alter)\b", q)
        if write_intent and not q.startswith(("how", "what", "show", "list", "which")):
            return {"action": "blocked", "answer": "I only run read-only SELECT queries — "
                    "the database cannot be modified through this chat.",
                    "sql": None, "columns": [], "rows": [], "explanation": None,
                    "schema_used": [], "attempts": []}
        schema_used = retrieve_schema(question)
        generated = generate_sql(question)
        if generated is None:
            return {"action": "no_answer",
                    "answer": "I couldn't map that to a query. Try asking about revenue, "
                              "orders, customers, products, or stock.",
                    "sql": None, "columns": [], "rows": [], "explanation": None,
                    "schema_used": schema_used, "attempts": []}
        sql, explanation = generated
        try:
            out = execute_with_retry(self.db_path, sql)
        except (ValueError, sqlite3.Error) as e:
            return {"action": "error", "answer": f"Query failed safely: {e}",
                    "sql": sql, "columns": [], "rows": [], "explanation": explanation,
                    "schema_used": schema_used, "attempts": []}
        rows = [list(r) for r in out["rows"]]
        if len(rows) == 1 and len(out["columns"]) <= 2:
            answer = ", ".join(f"{c} = {v}" for c, v in zip(out["columns"], rows[0]))
        else:
            answer = f"{len(rows)} row(s) returned."
        return {"action": "answer", "answer": answer, "sql": out["sql"],
                "columns": out["columns"], "rows": rows, "explanation": explanation,
                "schema_used": schema_used, "attempts": out["attempts"]}
