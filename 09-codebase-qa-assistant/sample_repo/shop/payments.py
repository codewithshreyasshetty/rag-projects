"""Payment processing: charge cards, handle refunds, verify webhooks."""
import hashlib
import hmac


class PaymentError(Exception):
    """Raised when a payment gateway call fails."""


def charge_card(order, card_token: str, gateway) -> str:
    """Charge the order total to a card token and return the charge id.

    Raises PaymentError when the gateway declines the card. On success
    the order is marked paid.
    """
    result = gateway.charge(amount_paise=order.total_paise(), token=card_token)
    if not result.get("ok"):
        raise PaymentError(result.get("error", "card declined"))
    order.mark_paid()
    return result["charge_id"]


def refund_charge(charge_id: str, amount_paise: int, gateway) -> bool:
    """Refund part or all of a previous charge through the gateway."""
    return bool(gateway.refund(charge_id=charge_id, amount_paise=amount_paise).get("ok"))


def verify_webhook_signature(payload: bytes, signature: str, secret: str) -> bool:
    """Check an HMAC-SHA256 webhook signature using constant-time compare."""
    expected = hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)
