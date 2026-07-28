from agent.text2sql.template.schema_formatter import format_schema_to_m_schema


def test_m_schema_contains_all_fields_from_candidate_tables():
    db_info = {
        "orders": {
            "columns": {
                "order_id": {"type": "BIGINT", "comment": "订单ID"},
                "customer_id": {"type": "BIGINT", "comment": "客户ID"},
                "amount": {"type": "DECIMAL", "comment": "订单金额"},
            },
            "table_comment": "订单表",
            "foreign_keys": [],
        }
    }

    schema = format_schema_to_m_schema(
        db_info=db_info,
        db_name="sales",
        db_type="mysql",
    )

    assert "# Table: orders, 订单表" in schema
    assert "(order_id:BIGINT, 订单ID)" in schema
    assert "(customer_id:BIGINT, 客户ID)" in schema
    assert "(amount:DECIMAL, 订单金额)" in schema
