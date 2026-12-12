import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from interview_copilot.mcp_server import BANK, DIFFICULTIES, mcp


@pytest.fixture
async def client(settings):
    async with Client(mcp) as client:
        yield client


async def test_exposes_the_documented_tools(client):
    assert {t.name for t in await client.list_tools()} == {
        "list_roles",
        "find_question",
        "get_rubric",
        "get_practice_history",
        "save_session",
    }


async def test_find_question_skips_used_ones_and_hides_the_rubric(client):
    args = {"role": "data_analyst", "topic": "sql", "difficulty": "medium"}
    first = (await client.call_tool("find_question", args)).structured_content
    assert first["id"] == "sql-window"
    assert "key_points" not in first
    args["exclude_ids"] = ["sql-window"]
    second = (await client.call_tool("find_question", args)).structured_content
    assert second["topic"] == "sql" and second["id"] != "sql-window"


async def test_unknown_role_is_a_clear_error(client):
    with pytest.raises(ToolError, match="Unknown role"):
        await client.call_tool("find_question", {"role": "chef", "topic": "sql"})


async def test_history_puts_the_weakest_topic_first(client):
    scores = [
        {"question_id": "sql-joins", "topic": "sql", "score": 9},
        {"question_id": "stats-pvalue", "topic": "statistics", "score": 2},
    ]
    session = {"session_id": "a", "role": "data_analyst", "scores": scores}
    await client.call_tool("save_session", session)
    await client.call_tool("save_session", session)  # saving twice must not count twice
    history = await client.call_tool("get_practice_history", {"role": "data_analyst"})
    assert history.structured_content["sessions"] == 1
    assert [t["topic"] for t in history.structured_content["topics"]] == ["statistics", "sql"]


def test_question_bank_is_consistent():
    ids = [q["id"] for q in BANK["questions"]]
    assert len(ids) == len(set(ids))
    for question in BANK["questions"]:
        assert question["difficulty"] in DIFFICULTIES
        assert 3 <= len(question["key_points"]) <= 4
        for role in question["roles"]:
            assert question["topic"] in BANK["roles"][role]["topics"]
