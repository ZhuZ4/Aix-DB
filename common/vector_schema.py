"""
Vector storage schema helpers.
"""

import logging

from sqlalchemy import text

logger = logging.getLogger(__name__)


def ensure_training_question_schema(connectable) -> bool:
    """
    Allow benchmark questions/evidence to exceed the old VARCHAR(255) limit.
    """
    try:
        if hasattr(connectable, "execute"):
            _ensure_training_question_schema(connectable)
        else:
            with connectable.begin() as conn:
                _ensure_training_question_schema(conn)
        return True
    except Exception as e:
        logger.warning("确保训练问题字段存储结构失败: %s", e, exc_info=True)
        return False


def _ensure_training_question_schema(conn) -> None:
    conn.execute(
        text(
            """
            ALTER TABLE t_data_training
            ALTER COLUMN question TYPE TEXT
            """
        )
    )
