"""Собственный MCP-сервер: официальный Python SDK 1.x, транспорт stdio."""
import argparse
import asyncio
import json
from pathlib import Path
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp import types
from .domain import Store,tool_definitions

async def serve(db:Path):
    store=Store(db)
    server=Server('review-store-tools')
    @server.list_tools()
    async def list_tools():
        return [types.Tool(name=d['function']['name'],description=d['function']['description'],inputSchema=d['function']['parameters']) for d in tool_definitions()]
    # Один и тот же Pydantic-валидатор в двух вариантах подключения.
    @server.call_tool(validate_input=False)
    async def call_tool(name:str,arguments:dict):
        result=store.dispatch(name,arguments)
        return types.CallToolResult(content=[types.TextContent(type='text',text=json.dumps(result,ensure_ascii=False))],
                                    structuredContent=result,isError=not result['ok'])
    async with stdio_server() as (read,write):
        await server.run(read,write,server.create_initialization_options())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--db',type=Path,required=True)
    asyncio.run(serve(p.parse_args().db))
