from contextlib import asynccontextmanager
from datetime import timedelta
import os, sys, time
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from tools_app.backends import MCPBackend
from .service import ToolService, DirectKnowledgeBackend
from .embeddings import E5
from .retrieval import Retriever


@asynccontextmanager
async def open_support_backend(kind, root, retriever=None):
    if kind == "direct":
        yield DirectKnowledgeBackend(
            ToolService(root, retriever or Retriever(root, E5(root / ".models/e5")))
        )
        return
    if kind != "mcp":
        raise ValueError("unknown backend")
    start = time.perf_counter()
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "rag_app.mcp_server", "--root", str(root.absolute())],
        cwd=str(root),
        env={
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPATH": str(root),
            "TOKENIZERS_PARALLELISM": "false",
        },
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(
            read, write, read_timeout_seconds=timedelta(seconds=30)
        ) as session:
            await session.initialize()
            yield MCPBackend(session, time.perf_counter() - start)
