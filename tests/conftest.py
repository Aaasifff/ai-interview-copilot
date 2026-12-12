import re

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from interview_copilot.config import Settings
from interview_copilot.graph import Evaluation, PointCheck
from interview_copilot.service import InterviewService


class FakeLLM:
    """Stands in for the model, so that tests are fast and need no download.

    It credits a key point when the answer contains "point 1", "point 2" and so on.
    """

    def __init__(self):
        self.tool_args = {"topic": "apis", "difficulty": "easy"}
        self.fail_next = False

    def bind_tools(self, tools):
        call = {"name": tools[0].name, "args": self.tool_args, "id": "1"}
        return RunnableLambda(lambda _: AIMessage("", tool_calls=[call]))

    def with_structured_output(self, schema):
        def evaluate(messages):
            if self.fail_next:
                self.fail_next = False
                raise ConnectionError("model is offline")
            answer = messages[-1].content.split("<answer>")[1]
            found = re.findall(r"point (\d)", answer)
            points = [
                PointCheck(point_number=int(n), evidence=f"point {n}", covered=True) for n in found
            ]
            return Evaluation(points=points)

        return RunnableLambda(evaluate)

    async def ainvoke(self, messages):
        return AIMessage("What else matters?")


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("MCP_URL", raising=False)
    return Settings()


@pytest.fixture
def service(settings, llm):
    """The real graph, talking to the real MCP server over stdio. Only the model is fake."""
    service = InterviewService(settings, llm)
    yield service
    service.close()
