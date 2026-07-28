"""
SQL 生成节点
使用模板系统生成 SQL 语句
"""

import json
import logging
import re
import traceback
from datetime import datetime
from typing import Dict, Any

from langchain_core.messages import SystemMessage, HumanMessage

from agent.text2sql.state.agent_state import AgentState
from agent.text2sql.template.prompt_builder import PromptBuilder
from agent.text2sql.template.schema_formatter import format_schema_to_m_schema, get_database_engine_info
from common.llm_util import get_llm
from model.db_connection_pool import get_db_pool
from services.datasource_service import DatasourceService

logger = logging.getLogger(__name__)

NO_SQL_QUERY_GENERATED = "No SQL query generated"


def _mark_sql_generation_failed(state: AgentState) -> None:
    state["initial_sql"] = NO_SQL_QUERY_GENERATED
    state["generated_sql"] = NO_SQL_QUERY_GENERATED
    state["reasoning_trace"] = {}
    state["chart_type"] = None


def _normalize_sql_value(sql_value: Any) -> str:
    if isinstance(sql_value, str):
        return sql_value
    return str(sql_value) if sql_value else ""


def _normalize_reasoning_trace(trace_value: Any) -> Dict[str, Any]:
    if isinstance(trace_value, dict):
        return trace_value
    if trace_value:
        return {"raw": trace_value}
    return {}


def sql_generate(state: AgentState) -> AgentState:
    """
    使用模板系统生成 SQL 语句
    
    Args:
        state: Agent 状态对象
        
    Returns:
        更新后的 state
    """
    try:
        # 获取数据库信息
        db_info = state.get("db_info", {})
        if not db_info:
            logger.error("db_info 为空，无法生成 SQL")
            _mark_sql_generation_failed(state)
            return state
        
        # 获取数据源信息
        datasource_id = state.get("datasource_id")
        db_type = "mysql"  # 默认类型
        db_name = "database"  # 默认数据库名
        enable_query_limit = True
        
        if datasource_id:
            try:
                db_pool = get_db_pool()
                with db_pool.get_session() as session:
                    ds = DatasourceService.get_datasource_by_id(session, datasource_id)
                    if ds:
                        db_type = ds.type
                        # 尝试从配置中获取数据库名 / Schema
                        try:
                            from common.datasource_util import DatasourceConfigUtil
                            config = DatasourceConfigUtil.decrypt_config(ds.configuration)
                            database = config.get("database")
                            db_schema = config.get("dbSchema")
                            query_limit_value = config.get("enableQueryLimit", True)
                            enable_query_limit = (
                                query_limit_value.strip().lower()
                                in {"1", "true", "yes", "on"}
                                if isinstance(query_limit_value, str)
                                else bool(query_limit_value)
                            )
                            # 对于需要 Schema 的数据库（如 PostgreSQL），优先使用 dbSchema
                            if db_type in ["pg", "oracle", "sqlServer", "kingbase", "redshift", "dm"] and db_schema:
                                db_name = db_schema
                            else:
                                db_name = database or db_schema or "database"
                        except Exception:
                            pass
            except Exception as e:
                logger.warning(f"获取数据源信息失败: {e}，使用默认值")

        state["db_type"] = db_type
        
        # 表关系补充：在 SQL 生成阶段补充缺失的关联表，并生成外键关系信息
        # 这样可以在 SQL 生成时根据实际需要补充关联表，而不是在检索阶段就补充
        try:
            from agent.text2sql.database.db_service import DatabaseService
            user_id = state.get("user_id")
            
            # 创建 DatabaseService 实例用于表关系补充
            db_service = DatabaseService(datasource_id)
            
            # 获取所有表信息（用于补充关联表，使用缓存避免重复查询）
            all_table_info = db_service._fetch_all_table_info(user_id=user_id, use_cache=True)
            
            # 获取当前选中的表名
            selected_table_names = list(db_info.keys())
            
            # 补充关联表
            supplemented_table_names = db_service.supplement_related_tables(
                selected_table_names,
                all_table_info
            )
            
            # 无论是否补充新表，都用 all_table_info 中的数据（包含 foreign_keys）重建 db_info
            # 这样可以确保已有表的外键关系也能传递到提示词中
            new_db_info = {}
            for table_name in supplemented_table_names:
                if table_name in all_table_info:
                    new_db_info[table_name] = all_table_info[table_name]
                else:
                    # 兜底：保持原来的表信息
                    if table_name in db_info:
                        new_db_info[table_name] = db_info[table_name]
            
            db_info = new_db_info
            state["db_info"] = db_info
            logger.debug(f"表关系补充完成，当前 db_info 包含 {len(db_info)} 张表")
        except Exception as e:
            logger.warning(f"表关系补充失败: {e}，继续使用原始表列表", exc_info=True)
        
        # 格式化 schema 为 M-Schema 格式（包含补充的关联表）
        schema_str = format_schema_to_m_schema(
            db_info=db_info,
            db_name=db_name,
            db_type=db_type,
        )

        logger.debug(f"Schema 格式化完成，包含 {len(db_info)} 张表")
        
        # 获取数据库引擎信息
        engine = get_database_engine_info(db_type)
        
        # 使用 PromptBuilder 构建提示词
        prompt_builder = PromptBuilder()
        
        # RAG 增强检索：检索术语和训练示例
        try:
            from agent.text2sql.rag.terminology_retriever import retrieve_terminologies
            import asyncio
            
            # 检索术语（同步调用）
            terminologies = retrieve_terminologies(
                question=state["user_query"],
                datasource_id=datasource_id,
                oid=1,  # 默认组织ID，后续可以从用户信息获取
                top_k=10,
            )
            
            # 检索训练示例
            from agent.text2sql.rag.training_retriever import retrieve_training_examples
            data_training = retrieve_training_examples(
                question=state["user_query"],
                datasource_id=datasource_id,
                oid=1,  # 默认组织ID，后续可以从用户信息获取
                top_k=5,
            )
        except Exception as e:
            logger.warning(f"RAG 检索失败: {e}，使用空字符串")
            terminologies = ""
            data_training = ""
        
        custom_prompt = ""  # 自定义提示词（暂时为空）
        error_msg = ""  # 错误消息（暂时为空）
        
        # 获取系统提示词和用户提示词
        system_prompt, user_prompt = prompt_builder.build_sql_prompt(
            db_type=db_type,
            schema=schema_str,
            question=state["user_query"],
            engine=engine,
            lang="简体中文",
            terminologies=terminologies,
            data_training=data_training,
            custom_prompt=custom_prompt,
            enable_query_limit=enable_query_limit,
            error_msg=error_msg,
            current_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            change_title=False,  # 暂时不生成对话标题
        )
        
        # 构建消息列表
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        
        # 调用 LLM
        llm = get_llm(0)
        response = llm.invoke(messages)
        
        # 解析响应（JSON 格式）
        response_content = response.content.strip()
        
        # 清理 JSON 字符串（移除可能的 markdown 代码块标记）
        if "```json" in response_content:
            response_content = response_content.split("```json")[1]
        if "```" in response_content:
            response_content = response_content.split("```")[0]
        response_content = response_content.strip()
        
        # 解析 JSON
        result = None
        try:
            # 先尝试直接解析
            result = json.loads(response_content)
        except json.JSONDecodeError as e:
            # 如果失败，可能是 SQL 字符串中包含了无效的转义序列（如 `\` + 换行符）
            # 尝试修复：将 SQL 字段中的 `\` + 换行符替换为空格
            logger.warning(f"首次 JSON 解析失败: {e}，尝试修复转义序列")
            try:
                # 使用正则表达式匹配 "initial_sql"/"sql" 字段并修复其中的转义问题
                def fix_sql_field(match):
                    """修复 initial_sql/sql 字段中的无效转义序列"""
                    prefix = match.group(1)  # "initial_sql": " 或 "sql": "
                    sql_content = match.group(2)  # SQL 内容
                    suffix = match.group(3)  # "
                    
                    # 将 `\` + 换行符 + 空白字符替换为单个空格
                    # 这修复了 LLM 使用 `\` 作为行继续符的问题
                    # 注意：不转义双引号，因为 JSON 解析器会处理已转义的双引号
                    fixed_sql = re.sub(r'\\\s*\n\s*', ' ', sql_content)
                    
                    return f'{prefix}{fixed_sql}{suffix}'
                
                # 匹配 "initial_sql": "..." 或 "sql": "..." 字段（支持多行）
                fixed_content = re.sub(
                    r'("(?:initial_sql|sql)"\s*:\s*")(.*?)(")',
                    fix_sql_field,
                    response_content,
                    flags=re.DOTALL
                )
                
                result = json.loads(fixed_content)
                logger.info("通过修复转义序列成功解析 JSON")
            except (json.JSONDecodeError, Exception) as e2:
                # 如果修复后仍然失败，记录错误并尝试备用方法
                logger.error(f"修复转义序列后仍然失败: {e2}")
                # 尝试使用正则表达式提取 JSON 对象
                try:
                    json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', response_content, re.DOTALL)
                    if json_match:
                        # 对提取的 JSON 再次尝试修复
                        extracted_json = json_match.group(0)
                        def fix_extracted_sql(m):
                            prefix = m.group(1)
                            sql_content = m.group(2)
                            suffix = m.group(3)
                            # 将 `\` + 换行符 + 空白字符替换为单个空格
                            fixed_sql = re.sub(r'\\\s*\n\s*', ' ', sql_content, flags=re.MULTILINE)
                            return f'{prefix}{fixed_sql}{suffix}'
                        
                        fixed_extracted = re.sub(
                            r'("(?:initial_sql|sql)"\s*:\s*")(.*?)(")',
                            fix_extracted_sql,
                            extracted_json,
                            flags=re.DOTALL
                        )
                        result = json.loads(fixed_extracted)
                        logger.info("通过提取并修复 JSON 对象成功解析")
                    else:
                        raise e2
                except Exception as e3:
                    logger.error(f"所有解析尝试都失败: {e3}")
                    result = None
        
        # 处理解析结果
        if result and result.get("success", True):
            # 成功生成 SQL。initial_sql 是新字段；sql 是兼容历史提示词/训练示例的兜底字段。
            sql = _normalize_sql_value(result.get("initial_sql") or result.get("sql", ""))
            reasoning_trace = _normalize_reasoning_trace(result.get("reasoning_trace", {}))
            state["initial_sql"] = sql
            state["generated_sql"] = sql
            state["reasoning_trace"] = reasoning_trace
            
            chart_type = result.get("chart-type", result.get("chart_type", "table"))
            state["chart_type"] = chart_type
            
            # 保存使用的表名（如果模板返回了 tables 字段）
            if "tables" in result:
                tables = result.get("tables", [])
                if isinstance(tables, list):
                    # 保存到 state 中，以备后用（例如用于权限过滤、日志记录等）
                    state["used_tables"] = tables
                    logger.info(f"SQL 使用的表: {tables}")
            elif isinstance(reasoning_trace.get("linked_tables"), list):
                state["used_tables"] = reasoning_trace["linked_tables"]
                logger.info(f"从 reasoning_trace 中获取 SQL 使用的表: {state['used_tables']}")
        elif result:
            # 生成失败（success 为 false）
            error_message = result.get("message", "无法生成 SQL")
            logger.warning(f"SQL 生成失败: {error_message}")
            _mark_sql_generation_failed(state)
        else:
            # 解析完全失败
            logger.error(f"解析 LLM 响应 JSON 失败，响应内容: {response_content[:500]}")
            _mark_sql_generation_failed(state)

    except Exception as e:
        traceback.print_exception(e)
        logger.error(f"SQL 生成过程中发生错误: {e}", exc_info=True)
        _mark_sql_generation_failed(state)

    return state
