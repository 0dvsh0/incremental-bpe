"""JSON-over-stdio interface. One process owns one revisioned document."""
import argparse
import json
import sys

from . import Engine, IbpeError


def _dispatch(engine, session, req):
    if not isinstance(req, dict):
        raise ValueError("expected a JSON object")
    op = req["op"]
    if op == "encode":
        return {"ids": engine.encode(req["text"]).tolist()}
    if op == "count":
        return {"count": engine.count(req["text"])}
    if op == "decode":
        return {"text": engine.decode(req["ids"], errors="strict")}
    if op == "compact":
        session.compact()
        return {"revision": session.revision, "count": session.token_count}
    if op == "snapshot":
        return {"revision": session.revision, "ids": session.snapshot().tolist()}
    if op == "edit":
        revision, keep, tail = session.edit(req["revision"], req["remove_bytes"], req["append"])
        return {"revision": revision, "keep_ids": keep, "replacement_ids": tail.tolist(),
                "count": session.token_count}
    raise ValueError("expected encode, count, decode, compact, snapshot or edit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("cl100k_base", "o200k_base"), default="cl100k_base")
    parser.add_argument("--backend", choices=("auto", "blood", "tiktoken"), default="auto")
    parser.add_argument("--max-bytes", type=int, help="reject documents above this UTF-8 byte limit")
    args = parser.parse_args()
    with Engine(args.profile, backend=args.backend, max_bytes=args.max_bytes) as engine, engine.open() as session:
        for line in sys.stdin.buffer:
            try:
                result = _dispatch(engine, session, json.loads(line.decode("utf-8")))
            except IbpeError as exc:
                result = {"error": str(exc), "status": exc.status, "revision": session.revision}
            except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
                result = {"error": "invalid request", "revision": session.revision}
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
