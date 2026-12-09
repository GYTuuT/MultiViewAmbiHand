"""Record stock-viser scene state without opening a network listener."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, cast

import viser
from viser.infra import Message, WebsockMessageHandler

if TYPE_CHECKING:
    from viser.infra._async_message_buffer import AsyncMessageBuffer


class _ImmediateSignalLoop:
    """Apply buffer notifications immediately when no consumer loop exists."""

    def call_soon_threadsafe(
        self, callback: Callable[..., object], *args: object
    ) -> None:
        callback(*args)


class _RecordedMessageHandler(WebsockMessageHandler):
    """Keep persistent scene messages and optionally mirror them to a server.

    Viser exposes standalone serialization through its message state, but its
    public scene constructor is owned by a live server. This handler supplies
    the same persistent message-buffer contract in memory so one native
    ``SceneApi`` remains authoritative for both offline export and later live
    viewing.
    """

    def __init__(self) -> None:
        super().__init__()

        # This buffer and the live replay hook are version-specific
        # integration boundaries; ViserPlot warns when the installed viser
        # differs from its verified version instead of refusing to run.
        from viser.infra._async_message_buffer import AsyncMessageBuffer

        self._broadcast_buffer = AsyncMessageBuffer(
            event_loop=cast(asyncio.AbstractEventLoop, _ImmediateSignalLoop()),
            persistent_messages=True,
        )
        self._live_handler: WebsockMessageHandler | None = None
        self._attachment_lock = threading.RLock()

    def get_message_buffer(self) -> AsyncMessageBuffer:
        """Return viser's persistent in-memory message buffer."""
        return self._broadcast_buffer

    def queue_message(self, message: Message) -> None:
        """Record one message and mirror it after a live server is attached."""
        with self._attachment_lock:
            super().queue_message(message)
            if self._live_handler is not None:
                self._live_handler.queue_message(message)

    def attach(self, live_handler: WebsockMessageHandler) -> None:
        """Replay current state and mirror future traffic to one live handler."""
        with self._attachment_lock:
            if self._live_handler is not None:
                raise RuntimeError("a live viser server is already attached")

            buffer = self._broadcast_buffer
            with buffer.buffer_lock:
                current_messages = tuple(buffer.message_from_id.values())
            for message in current_messages:
                live_handler.queue_message(message)

            for message_type, callbacks in self._incoming_handlers.items():
                for callback in callbacks:
                    live_handler.register_handler(message_type, callback)

            self._live_handler = live_handler

    def detach(self) -> None:
        """Stop mirroring messages to the attached live handler."""
        with self._attachment_lock:
            self._live_handler = None

    def flush(self) -> None:
        """Flush live traffic when a server is attached."""
        with self._attachment_lock:
            if self._live_handler is not None:
                self._live_handler.get_message_buffer().flush()


class _OfflineSceneServer(viser.ViserServer):
    """Own a native viser scene and serializer without starting HTTP/WebSocket.

    ``SceneApi`` and ``InitialCameraConfig`` require a server-shaped owner
    (verified against viser 1.1.0). This private adapter initializes only
    their in-memory dependencies. A real ``ViserServer`` can later be attached
    so the recorded state is replayed and subsequent scene messages are
    mirrored online.
    """

    def __init__(self) -> None:
        self._offline_event_loop = asyncio.new_event_loop()
        self._websock_server = _RecordedMessageHandler()
        self._initial_camera = viser.InitialCameraConfig(
            broadcast=self._websock_server.queue_message
        )
        self._connected_clients: dict[int, viser.ClientHandle] = {}
        self._client_lock = threading.Lock()
        self._thread_executor = ThreadPoolExecutor(max_workers=1)
        self._event_loop = self._offline_event_loop
        self._share_tunnel = None
        self._is_disposed = False
        # viser's SceneApi reads this owner attribute at construction.
        self._scene_lifecycle_lock = threading.RLock()

        self.scene = viser.SceneApi(
            self, thread_executor=self._thread_executor, event_loop=self._event_loop
        )
        self.scene.reset()
        self.scene.set_up_direction("+z")

    def attach(self, live_server: viser.ViserServer) -> None:
        """Connect client events and scene messages to a live viser server."""
        previous_clients = self._connected_clients
        previous_client_lock = self._client_lock
        previous_event_loop = self._event_loop
        previous_scene_event_loop = self.scene._event_loop
        previous_scene_executor = self.scene._thread_executor

        self._connected_clients = live_server._connected_clients
        self._client_lock = live_server._client_lock
        self._event_loop = live_server._event_loop
        self.scene._event_loop = live_server._event_loop
        self.scene._thread_executor = live_server._thread_executor
        try:
            self._websock_server.attach(live_server._websock_server)
        except Exception:
            self._connected_clients = previous_clients
            self._client_lock = previous_client_lock
            self._event_loop = previous_event_loop
            self.scene._event_loop = previous_scene_event_loop
            self.scene._thread_executor = previous_scene_executor
            raise

    def dispose(self) -> None:
        """Release recorder resources without assuming a live server exists."""
        if self._is_disposed:
            return
        self._websock_server.detach()
        self._thread_executor.shutdown(wait=True, cancel_futures=True)
        self._offline_event_loop.close()
        self._is_disposed = True
