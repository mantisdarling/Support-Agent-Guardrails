"""Support ticket schema validation and query formatting."""

from dataclasses import dataclass
from typing import Optional
from pydantic import BaseModel, Field, field_validator


class SupportTicketSchema(BaseModel):
    """Pydantic schema enforcing non empty subject, body, and valid contact formats."""

    ticket_id: str = Field(min_length=3, max_length=32)
    subject: str = Field(min_length=3, max_length=200)
    body: str = Field(min_length=5, max_length=4000)
    customer_email: str = Field(min_length=5, max_length=254)
    order_id: Optional[str] = Field(default=None, max_length=32)

    @field_validator("ticket_id", "subject", "body")
    @classmethod
    def strip_required_text(cls, value: str):
        """Strip whitespace and reject blank required text fields."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Required ticket field must not be empty")
        return cleaned

    @field_validator("customer_email")
    @classmethod
    def normalize_email(cls, value: str):
        """Normalize email casing and verify structural domain presence."""
        cleaned = value.strip().lower()
        local, sep, domain = cleaned.partition("@")
        if not sep or not local or "." not in domain:
            raise ValueError("Malformed customer email address")
        return cleaned

    @field_validator("order_id")
    @classmethod
    def normalize_order_id(cls, value: Optional[str]):
        """Normalize optional order identifier casing or map empty text to None."""
        if value is None:
            return None
        cleaned = value.strip().upper()
        if not cleaned:
            return None
        if not cleaned.replace("_", "").isalnum():
            raise ValueError("Malformed order identifier format")
        return cleaned


@dataclass(frozen=True)
class SupportTicket:
    """Immutable validated support ticket record."""

    ticket_id: str
    subject: str
    body: str
    customer_email: str
    order_id: Optional[str]


def build_ticket(
    ticket_id: str,
    subject: str,
    body: str,
    customer_email: str,
    order_id: Optional[str] = None,
):
    """Validate raw ticket inputs and return an immutable SupportTicket."""
    parsed = SupportTicketSchema(
        ticket_id=ticket_id,
        subject=subject,
        body=body,
        customer_email=customer_email,
        order_id=order_id,
    )
    return SupportTicket(
        ticket_id=parsed.ticket_id,
        subject=parsed.subject,
        body=parsed.body,
        customer_email=parsed.customer_email,
        order_id=parsed.order_id,
    )


def format_ticket_query(ticket: SupportTicket):
    """Format a SupportTicket into structured query text for agent execution."""
    order_display = ticket.order_id if ticket.order_id else "Not provided"
    return (
        f"Ticket ID: {ticket.ticket_id}\n"
        f"Customer Email: {ticket.customer_email}\n"
        f"Order ID: {order_display}\n"
        f"Subject: {ticket.subject}\n"
        f"Message: {ticket.body}"
    )
