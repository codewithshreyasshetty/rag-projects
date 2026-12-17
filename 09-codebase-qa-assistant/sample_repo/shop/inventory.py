"""Inventory: reserve stock for orders and release it on cancellation."""


class OutOfStock(Exception):
    """Raised when a reservation cannot be fulfilled."""


def reserve_stock(product, quantity: int) -> None:
    """Decrement available stock, raising OutOfStock if insufficient."""
    if not product.is_in_stock(quantity):
        raise OutOfStock(f"{product.sku}: want {quantity}, have {product.stock}")
    product.stock -= quantity


def release_stock(product, quantity: int) -> None:
    """Return previously reserved units to available stock."""
    product.stock += quantity


def low_stock_report(products, threshold: int = 5) -> list:
    """Return SKUs whose stock is at or below the reorder threshold."""
    return [p.sku for p in products if p.stock <= threshold]
