"""Prepare asyncio wakeup pipes before enforcing the offline SDK boundary.

CPython 3.12 implements socketpair on Windows using a loopback connection.
Allocate the finite local endpoints before blocking connect, sendto and DNS.
No address supplied by an SDK is ever passed to the real network API.
"""
import socket
import sys


def reserve_wakeups(set_attr, cleanup, count=3):
    if sys.platform != 'win32':
        return
    pairs = []

    def close_unused():
        while pairs:
            left, right = pairs.pop()
            left.close()
            right.close()

    cleanup(close_unused)
    for _ in range(count):
        pairs.append(socket.socketpair())

    def take():
        if not pairs:
            raise AssertionError('Unexpected additional event loop')
        return pairs.pop()

    set_attr(socket, 'socketpair', take)
