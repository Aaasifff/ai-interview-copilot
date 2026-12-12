"""Runs the async graph for callers that are not async, such as Streamlit and the CLI.

One background thread owns the event loop, the database connection and the MCP tools. Progress
goes back to the caller through a queue, so the screen can update while the model works.
"""

import asyncio
import queue
import threading
import uuid
from collections.abc import Iterator

import aiosqlite
from langchain.chat_models import init_chat_model
from langchain.mcp import MCPAdapter
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from .config import Settings
from .graph import build_graph, tool_data

_DONE = object()


def make_llm(settings: Settings) -> BaseChatModel:
    if settings.llm_model.startswith("ollama:"):
        return init_chat_model(
            settings.llm_model,
            base_url=settings.ollama_base_url,
            temperature=0,
            num_ctx=4096,
            keep_alive="10m",
        )
    return init_chat_model(settings.llm_model)


class InterviewService:
    def __init__(self, settings: Settings | None = None, llm: BaseChatModel | None = None):
        self.settings = settings or Settings()
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self._running: set[str] = set()
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()
        try:
            self._graph = self._run(self._build(llm or make_llm(self.settings)))
        except BaseException:
            self._loop.call_soon_threadsafe(self._loop.stop)
            raise

    def _run(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result()

    async def _build(self, llm: BaseChatModel):
        async with MCPAdapter(self.settings.mcp_target()) as adapter:
            tools = await adapter.list_tools()
            list_roles = next(t for t in tools if t.name == "list_roles")
            request = {"name": "list_roles", "args": {}, "id": "roles", "type": "tool_call"}
            self.roles = tool_data(await list_roles.ainvoke(request))
        self._db = await aiosqlite.connect(self.settings.checkpoint_db)
        return build_graph(llm, tools, AsyncSqliteSaver(self._db))

    def close(self) -> None:
        self._run(self._db.close())
        self._loop.call_soon_threadsafe(self._loop.stop)

    @staticmethod
    def _config(session_id: str) -> dict:
        return {"configurable": {"thread_id": session_id}}

    def _steps(self, session_id: str, graph_input) -> Iterator[str]:
        """Run the graph until it pauses or ends, yielding each step's name as it finishes."""
        events: queue.Queue = queue.Queue()

        async def produce():
            try:
                async for update in self._graph.astream(
                    graph_input, self._config(session_id), stream_mode="updates"
                ):
                    events.put(next(iter(update)))
            except Exception as error:
                events.put(error)
            finally:
                self._running.discard(session_id)
                events.put(_DONE)

        self._running.add(session_id)
        asyncio.run_coroutine_threadsafe(produce(), self._loop)
        while (event := events.get()) is not _DONE:
            if isinstance(event, Exception):
                raise event
            yield event

    @staticmethod
    def new_session_id() -> str:
        return uuid.uuid4().hex

    def start(self, session_id: str, role: str, total_questions: int) -> Iterator[str]:
        return self._steps(session_id, {"role": role, "total_questions": total_questions})

    def reply(self, session_id: str, kind: str, text: str = "") -> Iterator[str]:
        """Send an "answer", "hint" or "skip"."""
        return self._steps(session_id, Command(resume={"kind": kind, "text": text}))

    def retry(self, session_id: str) -> Iterator[str]:
        """Carry on after an error, from the step that failed."""
        return self._steps(session_id, None)

    def view(self, session_id: str) -> dict:
        """Return the saved state. "status" is missing, running, waiting, stopped or finished."""
        running = session_id in self._running  # read first: a step may finish meanwhile
        snapshot = self._run(self._graph.aget_state(self._config(session_id)))
        if running:
            status = "running"
        elif not snapshot.values:
            status = "missing"
        elif snapshot.interrupts:
            status = "waiting"
        else:
            status = "stopped" if snapshot.next else "finished"
        return {**snapshot.values, "status": status}
