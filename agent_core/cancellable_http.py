""" HTTP connections that another thread can stop at any moment """

# Python can't interrupt a thread that waits for network data. Closing the connection doesn't wake it either.
# Shutting the socket down does: the waiting read returns at once with an error.
# Ollama sends nothing until it has read the whole prompt, which can take many seconds,
# so this is the only way Esc can stop a request during that wait.
from contextlib import contextmanager
import socket
import threading

import httpx


# How often the watcher thread asks whether the user pressed Esc
CANCEL_CHECK_SECONDS = 0.1


class CancellableTransport(httpx.HTTPTransport):
    """ An httpx transport whose open connections can be cut from another thread """

    def __init__(self, **options):
        super().__init__(**options)
        self.cancelled = False
        self._sockets = []
        self._lock = threading.Lock()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if self.cancelled:
            raise self.cancelled_error(request)
        # httpcore calls the trace function at each step of a request.
        # It's documented as a way to watch requests, and here it hands over each new socket.
        request.extensions = {**request.extensions, "trace": self._trace}
        try:
            return super().handle_request(request)
        except httpx.HTTPError:
            # The cut connection fails with a network error, which is reported as a cancel instead
            if self.cancelled:
                raise self.cancelled_error(request) from None
            raise

    def cancelled_error(self, request: httpx.Request) -> Exception:
        """ Return the error a cancelled request raises """
        # A subclass can return another error, for a library that would retry this one
        return httpx.ConnectError("The request was cancelled", request=request)

    def _trace(self, event: str, info: dict) -> None:
        if event != "connection.connect_tcp.complete":
            return
        network_stream = info.get("return_value")
        if network_stream is None:
            return
        connection = network_stream.get_extra_info("socket")
        if connection is None:
            return
        with self._lock:
            self._sockets.append(connection)
            cancelled = self.cancelled
        # A connection that opens after cancel() is cut straight away
        if cancelled:
            shut_down(connection)

    def cancel(self) -> None:
        """ Cut every connection this transport opened, and refuse new requests """
        with self._lock:
            self.cancelled = True
            connections = list(self._sockets)
        for connection in connections:
            shut_down(connection)


def shut_down(connection: socket.socket) -> None:
    """ Wake any thread reading from the socket by shutting both directions down """
    try:
        connection.shutdown(socket.SHUT_RDWR)
    except OSError:
        # The socket is already closed or was never fully connected
        pass


@contextmanager
def cancel_when(should_cancel, transport: CancellableTransport):
    """ Watch should_cancel in a helper thread, and cut the transport's connections when it turns true """
    if should_cancel is None:
        yield
        return
    finished = threading.Event()

    def watch() -> None:
        # Event.wait returns True as soon as the request is finished, which ends the loop
        while not finished.wait(CANCEL_CHECK_SECONDS):
            if should_cancel():
                transport.cancel()
                return

    watcher = threading.Thread(target=watch, name="oceanus-cancel-watcher", daemon=True)
    watcher.start()
    try:
        yield
    finally:
        finished.set()
        watcher.join()
