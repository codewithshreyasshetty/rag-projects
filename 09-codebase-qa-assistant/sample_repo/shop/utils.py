"""Small formatting helpers."""


def format_rupees(paise: int) -> str:
    """Format an amount in paise as a rupee string like Rs 1,234.50."""
    return f"Rs {paise / 100:,.2f}"


def slugify(name: str) -> str:
    """Lowercase a product name into a URL slug with hyphens."""
    return "-".join(name.lower().split())
