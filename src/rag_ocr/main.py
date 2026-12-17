"""Application entry point for the MCP HTTP server."""

from rag_ocr.logging_setup import configure_logging
from rag_ocr.mcp_server import create_server


def main() -> None:
    configure_logging()
    create_server().run(transport="http", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
