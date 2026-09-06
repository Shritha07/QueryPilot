import os

from dotenv import load_dotenv
from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_groq import ChatGroq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is not configured.")


llm = ChatGroq(
    temperature=0,
    model_name="openai/gpt-oss-20b",
    groq_api_key=GROQ_API_KEY,
)


def build_sqlite_agent(
    db_path="sales.db",
    return_intermediate_steps=False,
):
    """Build the QueryPilot SQL analytics agent."""

    db = SQLDatabase.from_uri(f"sqlite:///{db_path}")

    toolkit = SQLDatabaseToolkit(
        db=db,
        llm=llm,
    )

    system_prefix = """
You are QueryPilot's SQL analytics agent.

You answer questions using ONLY the connected SQLite database.

Rules:
- Always inspect the database before answering.
- Generate SQL based on the actual schema.
- Never invent database values.
- Only perform read-only operations.
- Do not modify, delete, insert, update, drop, or alter data.
- Return the exact answer in a concise format.
- If multiple records match, present them clearly.
- Do not explain SQL unless the user asks.
"""

    agent = create_sql_agent(
        llm=llm,
        toolkit=toolkit,
        agent_type="tool-calling",
        verbose=False,
        return_intermediate_steps=return_intermediate_steps,
        prefix=system_prefix,
    )

    return agent, db
