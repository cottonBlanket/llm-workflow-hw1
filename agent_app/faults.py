"""Управляемые одинаковые сбои инструментов для парного эксперимента."""


class FaultBackend:
    def __init__(self, backend, fault=None):
        self.backend = backend
        self.name = backend.name
        self.fault = fault
        self.matches = 0

    async def list_tools(self):
        return await self.backend.list_tools()

    async def call(self, name, args):
        if (
            self.fault
            and name == self.fault["tool"]
            and args.get("order_id") == self.fault["order_id"]
        ):
            self.matches += 1
            if self.fault["mode"] == "permanent":
                return {
                    "ok": False,
                    "error": {"code": "service_unavailable", "retryable": False},
                }
            if self.matches == 1:
                return {
                    "ok": False,
                    "error": {"code": "temporary_unavailable", "retryable": True},
                }
        return await self.backend.call(name, args)
