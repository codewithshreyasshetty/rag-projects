"""HTTP handlers wiring models, payments, and inventory together."""
from .inventory import OutOfStock, reserve_stock
from .payments import PaymentError, charge_card


def checkout(order, card_token: str, gateway) -> dict:
    """Reserve stock for every item, charge the card, return a receipt.

    If payment fails, reserved stock is released before re-raising.
    """
    reserved = []
    try:
        for product, quantity in order.items:
            reserve_stock(product, quantity)
            reserved.append((product, quantity))
        charge_id = charge_card(order, card_token, gateway)
    except (OutOfStock, PaymentError):
        for product, quantity in reserved:
            product.stock += quantity
        raise
    return {"order_id": order.order_id, "charge_id": charge_id,
            "total_paise": order.total_paise(), "status": order.status}


def health_check() -> dict:
    """Return service health for load balancers."""
    return {"status": "ok"}
