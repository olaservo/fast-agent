"""Serve Bookshop over stdio for the Skills v2 example."""

from mcp_skills_v2 import MCPServer, Skill, Skills

refunds = Skill("refunds", "Process returns", "Check the order and the returns policy.")
shipping = Skill("shipping", "Track a shipment", "Look up the order and read its delivery date.")
skills_extension = Skills(refunds, shipping)
server = MCPServer("Bookshop", extensions=[skills_extension])


@server.tool()
def store_hours() -> str:
    return "9–5"


@skills_extension.tool(skills=[refunds, shipping])
def lookup_order(order_id: str) -> str:
    """Look up an order."""
    return f"Order {order_id}: shipped"


@refunds.tool()
def issue_refund(order_id: str) -> str:
    """Request a refund for a book."""
    return f"Refund requested for order {order_id}"


@skills_extension.resource("shop://policy", skills=[refunds, shipping])
def policy() -> str:
    return "Return a book within 30 days of delivery."


@shipping.resource("shop://orders/{order_id}/delivery")
def delivery_status(order_id: str) -> str:
    return f"Order {order_id} arrives on Friday."


if __name__ == "__main__":
    server.run(transport="stdio")
