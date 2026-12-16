"""Immutable backend data store holding customer accounts and order records."""

from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Optional, Tuple

REFERENCE_DATE = date(2026, 12, 1)


@dataclass(frozen=True)
class CustomerRecord:
    """Immutable record representing customer profile and linked orders."""

    customer_id: str
    full_name: str
    email: str
    account_tier: str
    order_ids: Tuple[str, ...]


@dataclass(frozen=True)
class OrderRecord:
    """Immutable record representing order shipment, pricing, and return metadata."""

    order_id: str
    order_date: date
    delivery_date: Optional[date]
    status: str
    carrier: str
    tracking_number: str
    estimated_delivery: str
    items: Tuple[str, ...]
    total_amount_usd: float
    return_window_days: int
    is_final_sale: bool
    refund_status: str


_CUSTOMERS_STORE = {
    "maya.kapoor@example.com": CustomerRecord(
        customer_id="CUST_3001",
        full_name="Maya Kapoor",
        email="maya.kapoor@example.com",
        account_tier="gold",
        order_ids=("ORD_7001", "ORD_7002"),
    ),
    "liam.chen@example.com": CustomerRecord(
        customer_id="CUST_3002",
        full_name="Liam Chen",
        email="liam.chen@example.com",
        account_tier="platinum",
        order_ids=("ORD_7003", "ORD_7004"),
    ),
    "sara.bennett@example.com": CustomerRecord(
        customer_id="CUST_3003",
        full_name="Sara Bennett",
        email="sara.bennett@example.com",
        account_tier="silver",
        order_ids=("ORD_7005",),
    ),
    "dev.nair@example.com": CustomerRecord(
        customer_id="CUST_3004",
        full_name="Dev Nair",
        email="dev.nair@example.com",
        account_tier="gold",
        order_ids=("ORD_7006",),
    ),
    "elena.rossi@example.com": CustomerRecord(
        customer_id="CUST_3005",
        full_name="Elena Rossi",
        email="elena.rossi@example.com",
        account_tier="platinum",
        order_ids=("ORD_7007",),
    ),
    "omar.farooq@example.com": CustomerRecord(
        customer_id="CUST_3006",
        full_name="Omar Farooq",
        email="omar.farooq@example.com",
        account_tier="gold",
        order_ids=("ORD_7008",),
    ),
    "anita.desai@example.com": CustomerRecord(
        customer_id="CUST_3007",
        full_name="Anita Desai",
        email="anita.desai@example.com",
        account_tier="silver",
        order_ids=("ORD_7009",),
    ),
}

_ORDERS_STORE = {
    "ORD_7001": OrderRecord(
        order_id="ORD_7001",
        order_date=date(2026, 11, 1),
        delivery_date=date(2026, 11, 6),
        status="delivered",
        carrier="FedEx Ground",
        tracking_number="FX88412009",
        estimated_delivery="November 6, 2026",
        items=("27 Inch 4K Monitor",),
        total_amount_usd=420.0,
        return_window_days=30,
        is_final_sale=False,
        refund_status="none",
    ),
    "ORD_7002": OrderRecord(
        order_id="ORD_7002",
        order_date=date(2026, 11, 28),
        delivery_date=None,
        status="in_transit",
        carrier="BlueDart Express",
        tracking_number="BD99420118",
        estimated_delivery="December 5, 2026",
        items=("Mechanical Keyboard",),
        total_amount_usd=129.0,
        return_window_days=30,
        is_final_sale=False,
        refund_status="none",
    ),
    "ORD_7003": OrderRecord(
        order_id="ORD_7003",
        order_date=date(2026, 9, 24),
        delivery_date=date(2026, 10, 1),
        status="delivered",
        carrier="DHL Express",
        tracking_number="DH11930455",
        estimated_delivery="October 1, 2026",
        items=("Ergonomic Office Chair",),
        total_amount_usd=349.0,
        return_window_days=30,
        is_final_sale=False,
        refund_status="none",
    ),
    "ORD_7004": OrderRecord(
        order_id="ORD_7004",
        order_date=date(2026, 11, 16),
        delivery_date=None,
        status="in_transit",
        carrier="Delhivery",
        tracking_number="DL44019822",
        estimated_delivery="November 21, 2026",
        items=("USB C Hub",),
        total_amount_usd=69.0,
        return_window_days=30,
        is_final_sale=False,
        refund_status="none",
    ),
    "ORD_7005": OrderRecord(
        order_id="ORD_7005",
        order_date=date(2026, 11, 20),
        delivery_date=date(2026, 11, 24),
        status="delivered",
        carrier="BlueDart Express",
        tracking_number="BD88310499",
        estimated_delivery="November 24, 2026",
        items=("Clearance Studio Headphones",),
        total_amount_usd=59.0,
        return_window_days=30,
        is_final_sale=True,
        refund_status="none",
    ),
    "ORD_7006": OrderRecord(
        order_id="ORD_7006",
        order_date=date(2026, 11, 30),
        delivery_date=None,
        status="processing",
        carrier="Delhivery",
        tracking_number="PENDING",
        estimated_delivery="December 6, 2026",
        items=("Webcam Pro 4K",),
        total_amount_usd=139.0,
        return_window_days=30,
        is_final_sale=False,
        refund_status="none",
    ),
    "ORD_7007": OrderRecord(
        order_id="ORD_7007",
        order_date=date(2026, 11, 10),
        delivery_date=date(2026, 11, 15),
        status="delivered",
        carrier="UPS Ground",
        tracking_number="UP33901288",
        estimated_delivery="November 15, 2026",
        items=("Wireless Trackpad",),
        total_amount_usd=110.0,
        return_window_days=30,
        is_final_sale=False,
        refund_status="refunded",
    ),
    "ORD_7008": OrderRecord(
        order_id="ORD_7008",
        order_date=date(2026, 8, 5),
        delivery_date=date(2026, 8, 10),
        status="delivered",
        carrier="FedEx Ground",
        tracking_number="FX11004422",
        estimated_delivery="August 10, 2026",
        items=("4K Gaming Monitor",),
        total_amount_usd=499.0,
        return_window_days=30,
        is_final_sale=False,
        refund_status="none",
    ),
    "ORD_7009": OrderRecord(
        order_id="ORD_7009",
        order_date=date(2026, 11, 28),
        delivery_date=None,
        status="out_for_delivery",
        carrier="FedEx Ground",
        tracking_number="FX77201933",
        estimated_delivery="December 1, 2026",
        items=("Smart Desk Lamp",),
        total_amount_usd=89.0,
        return_window_days=30,
        is_final_sale=False,
        refund_status="none",
    ),
}

CUSTOMERS = MappingProxyType(_CUSTOMERS_STORE)
ORDERS = MappingProxyType(_ORDERS_STORE)
