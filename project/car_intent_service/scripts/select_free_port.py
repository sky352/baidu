#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Select an available car backend port for local startup."""
import argparse
import socket
import sys


def is_port_in_use(port: int) -> bool:
    """Return whether a local TCP port is already accepting connections."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.2)
    try:
        return sock.connect_ex(("127.0.0.1", port)) == 0
    except OSError:
        return True
    finally:
        sock.close()


def can_bind(port: int) -> bool:
    """Return whether the current process can bind a local TCP port."""
    if is_port_in_use(port):
        return False

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("0.0.0.0", port))
    except OSError:
        return False
    finally:
        sock.close()
    return True


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for port selection."""
    parser = argparse.ArgumentParser(description="Select a free service port.")
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--reserved", type=int, required=True)
    return parser.parse_args()


def main() -> int:
    """Select and print an available backend port."""
    args = parse_args()
    if not can_bind(args.reserved):
        return 2

    for port in range(args.start, args.end + 1):
        if port == args.reserved:
            continue
        if can_bind(port):
            print(port)
            return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
