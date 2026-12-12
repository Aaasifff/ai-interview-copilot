"""MCP server: the question bank, the marking rubrics and the practice history.

Runs over stdio by default, so any MCP client (Claude Desktop, Claude Code, this app) can
start it. Set MCP_TRANSPORT=http to serve it at http://<host>:8000/mcp, as Docker does.
"""

import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from importlib.resources import files
from typing import Annotated, Literal

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field

from .config import Settings

BANK = json.loads(files("interview_copilot").joinpath("data/question_bank.json").read_text("utf8"))
ROLES: dict[str, dict] = BANK["roles"]
QUESTIONS: dict[str, dict] = {q["id"]: q for q in BANK["questions"]}
DIFFICULTIES = ["easy", "medium", "hard"]
READ_ONLY = {"readOnlyHint": True}

mcp = FastMCP(
    "interview-copilot",
    instructions="Practice interview questions, marking rubrics and past results.",
)


class QuestionScore(BaseModel):
    question_id: str
    topic: str
    score: Annotated[int, Field(ge=0, le=10)]


def _connect() -> sqlite3.Connection:
    path = Settings().history_db
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute(
        """CREATE TABLE IF NOT EXISTS scores (
            session_id TEXT, role TEXT, question_id TEXT, topic TEXT, score INTEGER,
            finished_at TEXT, PRIMARY KEY (session_id, question_id))"""
    )
    return db


def _check_role(role: str) -> None:
    if role not in ROLES:
        raise ToolError(f"Unknown role '{role}'. Choose from: {', '.join(ROLES)}")


@mcp.tool(annotations=READ_ONLY)
def list_roles() -> dict[str, dict]:
    """List the job roles that can be practised, with the topics for each."""
    return ROLES


@mcp.tool(annotations=READ_ONLY)
def find_question(
    role: Annotated[str, Field(description="Role id from list_roles")],
    topic: Annotated[str, Field(description="One of the role's topics")],
    difficulty: Literal["easy", "medium", "hard"] = "easy",
    exclude_ids: Annotated[
        list[str] | None, Field(description="Ids of questions already asked")
    ] = None,
) -> dict:
    """Get the unasked interview question closest to a topic and difficulty.

    The rubric is left out on purpose: call get_rubric only once there is an answer to mark.
    """
    _check_role(role)
    unused = [
        q for q in QUESTIONS.values() if role in q["roles"] and q["id"] not in (exclude_ids or [])
    ]
    if not unused:
        raise ToolError("Every question for this role has been asked.")
    wanted = DIFFICULTIES.index(difficulty)
    best = min(
        unused,
        key=lambda q: (q["topic"] != topic, abs(DIFFICULTIES.index(q["difficulty"]) - wanted)),
    )
    return {k: best[k] for k in ("id", "topic", "difficulty", "question")}


@mcp.tool(annotations=READ_ONLY)
def get_rubric(question_id: str) -> dict:
    """Get the key points that a strong answer to a question covers."""
    if question_id not in QUESTIONS:
        raise ToolError(f"Unknown question '{question_id}'.")
    return {"question_id": question_id, "key_points": QUESTIONS[question_id]["key_points"]}


@mcp.tool(annotations=READ_ONLY)
def get_practice_history(role: str) -> dict:
    """Get the number of past sessions for a role and the average score per topic, weakest first."""
    _check_role(role)
    with closing(_connect()) as db:
        sessions = db.execute(
            "SELECT COUNT(DISTINCT session_id) FROM scores WHERE role = ?", (role,)
        ).fetchone()[0]
        rows = db.execute(
            """SELECT topic, ROUND(AVG(score), 1) AS average, COUNT(*) FROM scores
               WHERE role = ? GROUP BY topic ORDER BY average, topic""",
            (role,),
        ).fetchall()
    return {
        "sessions": sessions,
        "topics": [{"topic": t, "average": a, "answers": n} for t, a, n in rows],
    }


@mcp.tool(annotations={"readOnlyHint": False, "idempotentHint": True})
def save_session(session_id: str, role: str, scores: list[QuestionScore]) -> str:
    """Save the scores of a finished session. Saving the same session again replaces it."""
    _check_role(role)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    with closing(_connect()) as db, db:
        db.execute("DELETE FROM scores WHERE session_id = ?", (session_id,))
        db.executemany(
            "INSERT OR REPLACE INTO scores VALUES (?, ?, ?, ?, ?, ?)",
            [(session_id, role, s.question_id, s.topic, s.score, now) for s in scores],
        )
    return f"Saved {len(scores)} scores."


def main() -> None:
    if os.getenv("MCP_TRANSPORT") == "http":
        hosts = os.getenv("MCP_ALLOWED_HOSTS", "localhost:8000,127.0.0.1:8000").split(",")
        mcp.run(
            transport="http",
            host=os.getenv("MCP_HOST", "127.0.0.1"),
            port=8000,
            allowed_hosts=hosts,
            show_banner=False,
        )
    else:
        mcp.run(show_banner=False)


if __name__ == "__main__":
    main()
