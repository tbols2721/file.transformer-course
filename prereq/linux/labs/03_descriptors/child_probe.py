"""Fixed owned-child protocols, never arbitrary commands or user file access."""
import argparse
import errno
import json
import os
import sys


def inspect(fd, device, inode):
    try:
        st = os.fstat(fd)
    except OSError as error:
        if error.errno != errno.EBADF:
            raise
        return {"state": "closed", "bytes_hex": None, "inheritable": None}
    if (st.st_dev, st.st_ino) != (device, inode):
        return {"state": "wrong_object", "bytes_hex": None, "inheritable": None}
    return {"state": "fixture", "bytes_hex": os.read(fd, 1).hex(),
            "inheritable": os.get_inheritable(fd)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["inspect", "writer", "withhold"])
    parser.add_argument("fd", type=int)
    parser.add_argument("identity", nargs="*", type=int)
    args = parser.parse_args()
    if args.mode == "inspect":
        if len(args.identity) != 2:
            parser.error("inspect requires device and inode")
        print(json.dumps(inspect(args.fd, *args.identity), sort_keys=True))
        return 0
    writer = args.fd
    try:
        if args.mode == "withhold":
            sys.stdin.buffer.read(1)  # deliberate missing acknowledgement; parent owns timeout cleanup
            return 0
        os.write(writer, b"XY")
        os.write(1, b"written\n")
        if sys.stdin.buffer.read(1) != b"C":
            os.write(2, b"unexpected close command\n")
            return 2
        os.close(writer)
        writer = None
        os.write(1, b"closed\n")
        if sys.stdin.buffer.read(1) != b"E":
            os.write(2, b"unexpected exit command\n")
            return 2
        return 0
    finally:
        if writer is not None:
            os.close(writer)


if __name__ == "__main__":
    sys.exit(main())
