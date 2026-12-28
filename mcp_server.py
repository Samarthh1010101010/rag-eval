"""Expose the retrieval tools over the Model Context Protocol (stdio)."""
from mcp.server.mcpserver import MCPServer

from app.bootstrap import default_index
from src.tools import Toolbox

mcp = MCPServer("literature-search")
_index = None


def _box() -> Toolbox:
    global _index
    _index = _index or default_index()
    return Toolbox(_index)


@mcp.tool()
def search_literature(query: str) -> dict:
    """Search the scientific abstract collection."""
    return _box().search_literature(query)


@mcp.tool()
def get_document(doc_id: str) -> dict:
    """Read one document by id."""
    return _box().get_document(doc_id)


if __name__ == "__main__":
    mcp.run()
