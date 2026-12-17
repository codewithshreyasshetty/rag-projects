"""Domain models for the sample shop."""
from dataclasses import dataclass, field


@dataclass
class Product:
    """A sellable item with a price in paise to avoid float rounding."""
    sku: str
    name: str
    price_paise: int
    stock: int = 0

    def is_in_stock(self, quantity: int = 1) -> bool:
        """True when at least `quantity` units are available."""
        return self.stock >= quantity


@dataclass
class Order:
    """A customer order: line items, status, and a computed total."""
    order_id: str
    customer_email: str
    items: list = field(default_factory=list)  # [(Product, quantity)]
    status: str = "pending"

    def total_paise(self) -> int:
        """Sum of price times quantity across all line items."""
        return sum(p.price_paise * q for p, q in self.items)

    def mark_paid(self) -> None:
        """Transition the order from pending to paid."""
        self.status = "paid"
