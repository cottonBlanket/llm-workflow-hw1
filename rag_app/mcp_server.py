"""Тот же сервис четырёх инструментов через официальный MCP stdio."""

import argparse, asyncio, json
from pathlib import Path
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from .embeddings import E5
from .retrieval import Retriever
from .service import ToolService


async def serve(root):
    service = ToolService(root, Retriever(root, E5(root / ".models/e5")))
    server = Server("review-store-rag")

    @server.list_tools()
    async def list_tools():
        return [
            types.Tool(
                name=d["function"]["name"],
                description=d["function"]["description"],
                inputSchema=d["function"]["parameters"],
            )
            for d in service.definitions()
        ]

    @server.call_tool(validate_input=False)
    async def call_tool(name: str, arguments: dict):
        r = service.dispatch(name, arguments)
        return types.CallToolResult(
            content=[
                types.TextContent(type="text", text=json.dumps(r, ensure_ascii=False))
            ],
            structuredContent=r,
            isError=not r["ok"],
        )

    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    asyncio.run(serve(p.parse_args().root.absolute()))
