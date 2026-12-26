#!/usr/bin/env python3
"""Sends requests to a board running the KMINI firmware and saves its answers.

  python3 tools/uart.py PORT lines.txt answers.jsonl [--limit N] [--no-reset]

lines.txt holds one request per line: request|option|option...
The board is restarted first (RTS pulse), and its start-up lines are printed. Needs pyserial.
Never writes flash.
"""
import json
import sys
import time

import serial


def read_line(port, deadline):
    buf = bytearray()
    while time.monotonic() < deadline:
        chunk = port.read_until(b"\n", 4096)
        if not chunk:
            continue
        buf.extend(chunk)
        if buf.endswith(b"\n"):
            return bytes(buf).strip().decode("utf-8", "replace")
    raise TimeoutError("no answer from the board; last bytes: " + repr(bytes(buf[-120:])))


def main(argv):
    name, src, dst = argv[1], argv[2], argv[3]
    limit = int(argv[argv.index("--limit") + 1]) if "--limit" in argv else None
    lines = [x.rstrip("\n") for x in open(src, encoding="utf-8") if x.strip()][:limit]
    port = serial.Serial()
    port.port, port.baudrate, port.timeout = name, 115200, 0.2
    port.dtr = port.rts = False
    port.open()
    if "--no-reset" not in argv:
        port.rts = True
        time.sleep(0.1)
        port.rts = False
    else:
        port.write(b"!INFO\n")
    deadline = time.monotonic() + 60
    while True:
        text = read_line(port, deadline)
        if "KMINI" in text or "MODEL" in text or "ERROR" in text:
            print(text[text.find("KMINI") if "KMINI-1" in text else 0:], flush=True)
        if "KMINI ERROR" in text:
            raise SystemExit("the board reports an error")
        if "KMINI READY" in text:
            break
    done = 0
    with open(dst, "w", encoding="utf-8") as out:
        for line in lines:
            port.write(line.encode("utf-8") + b"\n")
            start = time.monotonic()
            while True:
                text = read_line(port, start + 180)
                if text.startswith("{"):
                    break
                if "KMINI READY" in text or "Exception" in text or "wdt reset" in text:
                    raise SystemExit("the board restarted during a request: " + text)
            answer = json.loads(text)
            answer["wall_ms"] = round((time.monotonic() - start) * 1000)
            out.write(json.dumps(answer) + "\n")
            out.flush()
            done += 1
            if done <= 5 or done % 50 == 0:
                print(done, text[:200], flush=True)
    print("answers", done)


if __name__ == "__main__":
    main(sys.argv)
