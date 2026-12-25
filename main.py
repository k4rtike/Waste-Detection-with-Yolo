"""Application entrypoint for running the Waste Detection FastAPI server."""

import os

import uvicorn


def main() -> None:
    """Start the Uvicorn ASGI server."""
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("src.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
