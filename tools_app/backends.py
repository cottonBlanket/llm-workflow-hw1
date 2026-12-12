from contextlib import asynccontextmanager
from datetime import timedelta
import os
from pathlib import Path
import sys
import time
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
from .domain import Store,tool_definitions

class DirectBackend:
    name='direct'
    def __init__(self,db):self.store=Store(db);self.startup_seconds=0
    async def list_tools(self):return tool_definitions()
    async def call(self,name,args):return self.store.dispatch(name,args)

class MCPBackend:
    name='mcp'
    def __init__(self,session,startup_seconds):self.session=session;self.startup_seconds=startup_seconds
    async def list_tools(self):
        reply=await self.session.list_tools()
        return [{'type':'function','function':{'name':t.name,'description':t.description,'parameters':t.inputSchema}} for t in reply.tools]
    async def call(self,name,args):
        reply=await self.session.call_tool(name,args)
        if reply.structuredContent is not None:return reply.structuredContent
        return {'ok':False,'error':{'code':'mcp_protocol_error'}}

@asynccontextmanager
async def open_backend(kind,db,root):
    if kind=='direct':
        yield DirectBackend(db);return
    if kind!='mcp':raise ValueError('unknown backend')
    start=time.perf_counter()
    # Ключ API серверу не передаётся. Сервер не обращается к LLM.
    params=StdioServerParameters(command=sys.executable,args=['-m','tools_app.mcp_server','--db',str(db.resolve())],
        cwd=str(root),env={'PATH':os.environ.get('PATH',''),'PYTHONPATH':str(root)})
    async with stdio_client(params) as (read,write):
        async with ClientSession(read,write,read_timeout_seconds=timedelta(seconds=15)) as session:
            await session.initialize()
            yield MCPBackend(session,time.perf_counter()-start)
