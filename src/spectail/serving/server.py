"""Single-client websocket policy server (msgpack-numpy, same wire format as openpi-client).

Requests are observation dicts. Special keys:
    __reset__ (bool)          start of an episode
    __seed__ (int)            seed of the policy noise for this episode
    __executed_steps__ (int)  actions of the previous response that were actually executed
    __command__ = "warmup"    record all compiled graphs on this observation (no actions)
"""
from __future__ import annotations

import asyncio
import selectors
import time

from openpi_client import msgpack_numpy
import websockets.asyncio.server
from websockets.exceptions import ConnectionClosed

from spectail.warmup import warmup


class BusyPollSelector(selectors.DefaultSelector):
    """Poll without sleeping while idle.

    Between rounds the server waits for the simulator. If the process sleeps, the CPU clock
    drops and the next round's host-side work runs slower, which inflates the measured latency.
    """

    def select(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while True:
            events = super().select(0)
            if events or (deadline is not None and time.monotonic() >= deadline):
                return events


def handle(policy, request):
    command = request.get("__command__")
    if command == "warmup":
        return warmup(policy, request)
    if command is not None:
        raise ValueError(f"Unknown command {command}")
    if request.get("__reset__", False):
        policy.reset()
    if "__seed__" in request:
        getattr(policy, "seed", policy.model.seed)(int(request["__seed__"]))
    return policy.infer(request)


async def _serve(policy, host, port):
    active = False

    async def handler(socket):
        nonlocal active
        if active:
            await socket.close(reason="This policy serves one controller at a time")
            return
        active = True
        policy.reset()
        try:
            await socket.send(msgpack_numpy.packb(policy.metadata))
            async for payload in socket:
                await socket.send(msgpack_numpy.packb(handle(policy, msgpack_numpy.unpackb(payload))))
        except ConnectionClosed:
            pass
        finally:
            policy.reset()
            active = False

    async with websockets.asyncio.server.serve(handler, host, port, compression=None, max_size=None):
        await asyncio.Future()


def serve(policy, host="127.0.0.1", port=8000, busy_poll=False):
    if not busy_poll:
        return asyncio.run(_serve(policy, host, port))
    loop = asyncio.SelectorEventLoop(BusyPollSelector())
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(_serve(policy, host, port))
    finally:
        asyncio.set_event_loop(None)
        loop.close()
