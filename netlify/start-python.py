"""Serve the existing FastAPI app on a private, ephemeral loopback port."""

import socket

import uvicorn

from webapp.server import app


class FunctionServer(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            print(listener.getsockname()[1], flush=True)


if __name__ == "__main__":
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        config = uvicorn.Config(app, access_log=False, log_level="warning")
        FunctionServer(config).run(sockets=[listener])
