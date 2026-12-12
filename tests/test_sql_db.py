from database.sql_db import SQLDatabase


def test_sql_db_initialization():
    db = SQLDatabase()
    assert db.db_path is not None


def test_get_dynamic_info():
    info = SQLDatabase().get_dynamic_info("price")
    assert "Price:" in info
    assert "Available Spots:" in info
