"""Windows-compatible Uvicorn entry point for psycopg's async driver."""

import asyncio

import uvicorn


def main() -> None:
    """Run the ASGI server on a selector loop on every platform."""

    config = uvicorn.Config("app.main:app", host="127.0.0.1", port=8000)
    server = uvicorn.Server(config)
    # Recent Uvicorn versions explicitly select ProactorEventLoop on Windows,
    # regardless of WindowsSelectorEventLoopPolicy. psycopg async requires a
    # selector-compatible loop, so choose the loop at Runner construction.
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(server.serve())


if __name__ == "__main__":
    main()
