"""Abortable inference faults. Turn indices start at one, as in StreamingEpisode."""

from __future__ import annotations

import asyncio
import time

import httpx

from async_rua.contracts import InferenceResponse


class StallingInferenceClient:
    def __init__(
        self, inner_client, *, target_turn=1, first_token_stall_s=0.0, mid_stream_stall_s=0.0, http_500=False
    ):
        self.inner = inner_client
        self.target_turn = target_turn
        self.first_token_stall_s = first_token_stall_s
        self.mid_stream_stall_s = mid_stream_stall_s
        self.http_500 = http_500
        self.turn = 0
        self.injection_fired = False
        self.abort_ms = []
        self._active = {}

    async def stream_action_lines(self, messages, **kwargs):
        return await self._invoke(self.inner.stream_action_lines, messages, **kwargs)

    async def generate(self, messages, **kwargs):
        return await self._invoke(self.inner.generate, messages, **kwargs)

    async def _invoke(self, method, messages, *, request_id, epoch_id, **kwargs):
        self.turn += 1
        kwargs.update(request_id=request_id, epoch_id=epoch_id)
        if self.turn != self.target_turn:
            return await method(messages, **kwargs)
        if self.http_500:
            self.injection_fired = True
            httpx.Response(500, request=httpx.Request("POST", "http://fault/chat/completions")).raise_for_status()

        job = self._active[request_id] = asyncio.create_task(self._deliver(method, messages, kwargs))
        try:
            return await job
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
            return InferenceResponse(request_id, epoch_id, [], "", 0.0, aborted=True, abort_reason="preempted")
        finally:
            self._active.pop(request_id, None)

    async def _stall(self, seconds):
        self.injection_fired = True
        await asyncio.sleep(seconds)

    async def _deliver(self, method, messages, kwargs):
        if self.first_token_stall_s:
            await self._stall(self.first_token_stall_s)
        if not self.mid_stream_stall_s:
            return await method(messages, **kwargs)
        callback = kwargs.get("on_text_chunk")
        if not callback:
            reply = await method(messages, **kwargs)
            await self._stall(self.mid_stream_stall_s)
            return reply

        # The SSE callback is synchronous. Decouple reads from delivery so
        # the stall starts at the first delta and never blocks the watchdog.
        chunks = asyncio.Queue()
        kwargs["on_text_chunk"] = chunks.put_nowait
        reader = asyncio.create_task(method(messages, **kwargs))
        reader.add_done_callback(lambda _: chunks.put_nowait(None))
        first = True
        try:
            while True:
                chunk = await chunks.get()
                if chunk is None:
                    return await reader
                if first and chunk:
                    first = False
                    callback(chunk[:1])
                    await self._stall(self.mid_stream_stall_s)
                    chunk = chunk[1:]
                if chunk:
                    callback(chunk)
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

    async def abort_request(self, request_id, *args, **kwargs):
        start = time.monotonic()
        active = self._active.get(request_id)
        if active:
            active.cancel()
        try:
            forwarded = await asyncio.wait_for(self.inner.abort_request(request_id, *args, **kwargs), 0.025)
        except asyncio.TimeoutError:
            forwarded = False
        self.abort_ms.append((time.monotonic() - start) * 1000)
        return bool(active or forwarded)

    async def aclose(self):
        jobs = list(self._active.values())
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        if hasattr(self.inner, "aclose"):
            await self.inner.aclose()
