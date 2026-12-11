from pydantic import BaseModel


class BenchmarkTask(BaseModel):
    task_id: str
    category: str
    difficulty: str
    objective: str
    hidden_test_code: str


BENCHMARK_TASKS: list[BenchmarkTask] = [
    BenchmarkTask(
        task_id="T01_password_entropy_cli",
        category="cli_security",
        difficulty="easy",
        objective=(
            "Build a minimal Python package `pwcheck` (with `pwcheck/__init__.py`, `pwcheck/core.py`, "
            "`pwcheck/cli.py`, and `tests/test_pwcheck.py`, 4-5 files total). "
            "In `pwcheck/core.py`, implement `calculate_entropy(password: str) -> float` using Shannon/pool-size "
            "entropy (returning 0.0 for empty string) and `classify_strength(password: str) -> str` returning one of "
            "'weak' (< 40 bits), 'moderate' (40 to < 60 bits), 'strong' (60 to < 80 bits), or 'very_strong' (>= 80 bits). "
            "Use standard library only."
        ),
        hidden_test_code="""
from pwcheck.core import calculate_entropy, classify_strength

def test_empty_password():
    assert calculate_entropy("") == 0.0
    assert classify_strength("") == "weak"

def test_entropy_monotonicity():
    e_low = calculate_entropy("abc")
    e_mid = calculate_entropy("Abc12345")
    e_high = calculate_entropy("Tr0ub4dor&3!XyZ#99")
    assert 0 < e_low < e_mid < e_high

def test_classification_labels():
    assert classify_strength("12345") == "weak"
    assert classify_strength("CorrectHorseBatteryStaple!99") in {"strong", "very_strong"}
""",
    ),
    BenchmarkTask(
        task_id="T02_cron_expression_parser",
        category="parser_algorithms",
        difficulty="medium",
        objective=(
            "Build a Python package `cronlite` (`cronlite/__init__.py`, `cronlite/parser.py`, and "
            "`tests/test_parser.py`, 3-4 files total) using standard library only. "
            "In `cronlite/parser.py`, implement `parse_cron(expr: str) -> dict[str, list[int]]` for standard "
            "5-field cron expressions ('minute hour day month weekday') supporting wildcards '*', single integers, "
            "comma lists ('1,15'), inclusive ranges ('1-5'), and step values ('*/15', '1-10/2'). "
            "Keys must be 'minute' (0-59), 'hour' (0-23), 'day' (1-31), 'month' (1-12), 'weekday' (0-6), "
            "each mapped to a sorted deduplicated list of ints. Raise `ValueError` on invalid field counts or out-of-range values."
        ),
        hidden_test_code="""
import pytest
from cronlite.parser import parse_cron

def test_every_15_minutes_weekdays():
    res = parse_cron("*/15 9-17 * * 1-5")
    assert res["minute"] == [0, 15, 30, 45]
    assert res["hour"] == list(range(9, 18))
    assert res["day"] == list(range(1, 32))
    assert res["month"] == list(range(1, 13))
    assert res["weekday"] == [1, 2, 3, 4, 5]

def test_comma_and_step_range():
    res = parse_cron("0,30 2 1-10/3 1,6,12 0")
    assert res["minute"] == [0, 30]
    assert res["hour"] == [2]
    assert res["day"] == [1, 4, 7, 10]
    assert res["month"] == [1, 6, 12]
    assert res["weekday"] == [0]

@pytest.mark.parametrize("bad_expr", ["* * *", "60 * * * *", "* 25 * * *", "* * 0 * *", "abc * * * *"])
def test_invalid_expressions_raise_value_error(bad_expr):
    with pytest.raises(ValueError):
        parse_cron(bad_expr)
""",
    ),
    BenchmarkTask(
        task_id="T03_sqlite_kv_ttl_store",
        category="stateful_storage",
        difficulty="medium",
        objective=(
            "Build a Python package `kvstore` (`kvstore/__init__.py`, `kvstore/store.py`, and "
            "`tests/test_store.py`, 3-4 files total) using standard library `sqlite3` (no raw string SQL formatting—use parameterized queries). "
            "In `kvstore/store.py`, implement `TTLStore(db_path: str)` with methods: "
            "`set(key: str, value: str, ttl_seconds: float | None = None) -> None`, "
            "`get(key: str) -> str | None` (returning None if missing or expired), "
            "`delete(key: str) -> bool` (returning True if key existed and was not expired, else False), and "
            "`purge_expired() -> int` (deleting expired rows and returning count removed)."
        ),
        hidden_test_code="""
import time
from kvstore.store import TTLStore

def test_crud_and_persistence(tmp_path):
    db_file = str(tmp_path / "test.db")
    store = TTLStore(db_file)
    store.set("user:1", "alice")
    assert store.get("user:1") == "alice"

    store2 = TTLStore(db_file)
    assert store2.get("user:1") == "alice"
    assert store2.delete("user:1") is True
    assert store2.delete("user:1") is False
    assert store2.get("user:1") is None

def test_ttl_expiration_and_purge(tmp_path):
    db_file = str(tmp_path / "ttl.db")
    store = TTLStore(db_file)
    store.set("ephemeral", "secret", ttl_seconds=0.15)
    store.set("persistent", "stays", ttl_seconds=60.0)
    assert store.get("ephemeral") == "secret"
    time.sleep(0.25)
    assert store.get("ephemeral") is None
    removed = store.purge_expired()
    assert removed >= 1
    assert store.get("persistent") == "stays"
""",
    ),
    BenchmarkTask(
        task_id="T04_fastapi_task_queue_api",
        category="web_api",
        difficulty="hard",
        objective=(
            "Build a FastAPI microservice package `taskapi` (`taskapi/__init__.py`, `taskapi/models.py`, "
            "`taskapi/main.py`, and `tests/test_api.py`, 4-5 files total; include `fastapi`, `pydantic>=2.0`, `httpx` in dependencies). "
            "In `taskapi/main.py`, expose `app = FastAPI()` with endpoints: "
            "`GET /health` -> `{'status': 'ok'}`, "
            "`POST /tasks` accepting JSON `{'title': str, 'priority': int}` (priority 1..5, default 3; title non-empty) returning HTTP 201 with JSON containing `id`, `title`, `priority`, `completed` (False), "
            "`GET /tasks` returning JSON list of tasks, and "
            "`PATCH /tasks/{task_id}/complete` marking task `completed=True` (HTTP 200) or returning HTTP 404 if not found."
        ),
        hidden_test_code="""
from fastapi.testclient import TestClient
from taskapi.main import app

client = TestClient(app)

def test_health_and_task_lifecycle():
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json().get("status") == "ok"

    bad = client.post("/tasks", json={"title": "", "priority": 10})
    assert bad.status_code == 422

    created = client.post("/tasks", json={"title": "Write CAIN paper", "priority": 1})
    assert created.status_code == 201
    body = created.json()
    assert body["title"] == "Write CAIN paper"
    assert body["priority"] == 1
    assert body["completed"] is False
    task_id = body["id"]

    listing = client.get("/tasks")
    assert listing.status_code == 200
    assert any(item["id"] == task_id for item in listing.json())

    done = client.patch(f"/tasks/{task_id}/complete")
    assert done.status_code == 200
    assert done.json()["completed"] is True

    missing = client.patch("/tasks/nonexistent-id-9999/complete")
    assert missing.status_code == 404
""",
    ),
]