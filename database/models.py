"""SQLAlchemy 2.x declarative models for Shramii Voice AI PostgreSQL schema."""

from __future__ import annotations

from datetime import date, datetime, time
from enum import Enum

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    MetaData,
    String,
    Text,
    Time,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy import Enum as SAEnum
from sqlalchemy.dialects.postgresql import ExcludeConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from database.connection import BUSINESS_TIMEZONE, now_ist
from database.enums import (
    CallResponseType,
    CommunicationChannel,
    PreferredLanguage,
    VisitStatus,
    WaitingListPriority,
    WaitingListStatus,
)

NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_N_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


def _enum_values(enum_cls: type[Enum]) -> list[str]:
    """Persist enum lowercase string values rather than member names."""
    return [str(member.value) for member in enum_cls]


class Base(DeclarativeBase):
    """Declarative base with consistent PostgreSQL constraint naming."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class TimestampMixin:
    """Timezone-aware Asia/Kolkata audit timestamps for all relational tables."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=now_ist,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=now_ist,
        onupdate=now_ist,
        server_default=func.now(),
    )


class Customer(TimestampMixin, Base):
    """Appliance repair customer profile and outreach preferences."""

    __tablename__ = "customers"
    __table_args__ = (
        UniqueConstraint("phone", name="uq_customers_phone"),
        Index("ix_customers_do_not_call", "do_not_call"),
        CheckConstraint("length(trim(full_name)) > 0", name="full_name_not_empty"),
        CheckConstraint("length(trim(phone)) > 0", name="phone_not_empty"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    full_name: Mapped[str] = mapped_column(String(150), nullable=False)
    phone: Mapped[str] = mapped_column(String(20), nullable=False)
    email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    preferred_language: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=PreferredLanguage.ENGLISH.value,
        server_default=PreferredLanguage.ENGLISH.value,
    )
    do_not_call: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )

    visits: Mapped[list[Visit]] = relationship(
        back_populates="customer",
        passive_deletes=True,
    )
    waiting_list_entries: Mapped[list[WaitingList]] = relationship(
        back_populates="customer",
        passive_deletes=True,
    )
    call_responses: Mapped[list[CallResponse]] = relationship(
        back_populates="customer",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"Customer(id={self.id!r}, full_name={self.full_name!r}, "
            f"phone={self.phone!r}, do_not_call={self.do_not_call!r})"
        )


class Technician(TimestampMixin, Base):
    """Field technician eligible to be assigned appliance repair time slots."""

    __tablename__ = "technicians"
    __table_args__ = (
        UniqueConstraint("phone", name="uq_technicians_phone"),
        Index("ix_technicians_active_specialization", "is_active", "specialization"),
        CheckConstraint("length(trim(full_name)) > 0", name="full_name_not_empty"),
        CheckConstraint("length(trim(phone)) > 0", name="phone_not_empty"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    full_name: Mapped[str] = mapped_column(String(150), nullable=False)
    phone: Mapped[str] = mapped_column(String(20), nullable=False)
    specialization: Mapped[str] = mapped_column(String(120), nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
    )

    slots: Mapped[list[TechnicianSlot]] = relationship(
        back_populates="technician",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"Technician(id={self.id!r}, full_name={self.full_name!r}, "
            f"specialization={self.specialization!r}, is_active={self.is_active!r})"
        )


class TechnicianSlot(TimestampMixin, Base):
    """Discrete Asia/Kolkata appointment slot belonging to a single technician.

    Designed for row-level locking (`SELECT ... FOR UPDATE`) during slot
    assignment and release in transactional scheduling services.
    """

    __tablename__ = "technician_slots"
    __table_args__ = (
        UniqueConstraint(
            "technician_id",
            "slot_date",
            "start_time",
            name="uq_technician_slots_tech_date_start",
        ),
        CheckConstraint("end_time > start_time", name="end_after_start"),
        ExcludeConstraint(
            ("technician_id", "="),
            (
                text("tsrange(slot_date + start_time, slot_date + end_time, '[)')"),
                "&&",
            ),
            name="excl_technician_slots_no_overlap",
            using="gist",
        ),
        Index("ix_technician_slots_date_available", "slot_date", "is_available"),
        Index(
            "ix_technician_slots_tech_date_available",
            "technician_id",
            "slot_date",
            "is_available",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    technician_id: Mapped[int] = mapped_column(
        ForeignKey("technicians.id", ondelete="RESTRICT"),
        nullable=False,
    )
    slot_date: Mapped[date] = mapped_column(Date, nullable=False)
    start_time: Mapped[time] = mapped_column(Time(timezone=False), nullable=False)
    end_time: Mapped[time] = mapped_column(Time(timezone=False), nullable=False)
    is_available: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
    )

    technician: Mapped[Technician] = relationship(back_populates="slots")
    visit: Mapped[Visit | None] = relationship(
        back_populates="slot",
        uselist=False,
    )

    @property
    def start_datetime_ist(self) -> datetime:
        """Return the slot start combined with Asia/Kolkata timezone."""
        return datetime.combine(self.slot_date, self.start_time, tzinfo=BUSINESS_TIMEZONE)

    @property
    def end_datetime_ist(self) -> datetime:
        """Return the slot end combined with Asia/Kolkata timezone."""
        return datetime.combine(self.slot_date, self.end_time, tzinfo=BUSINESS_TIMEZONE)

    def __repr__(self) -> str:
        return (
            f"TechnicianSlot(id={self.id!r}, technician_id={self.technician_id!r}, "
            f"slot_date={self.slot_date!r}, start_time={self.start_time!r}, "
            f"end_time={self.end_time!r}, is_available={self.is_available!r})"
        )


class Visit(TimestampMixin, Base):
    """Scheduled, unassigned, or historical appliance repair visit.

    Double-booking prevention:
        `uq_visits_slot_id` enforces at the PostgreSQL engine level that no two
        visits may reference the same non-null `slot_id` simultaneously.
        Cancelled, unassigned, or released visits store `slot_id = NULL`,
        preserving historical visit records while freeing the slot cleanly.
    """

    __tablename__ = "visits"
    __table_args__ = (
        UniqueConstraint("slot_id", name="uq_visits_slot_id"),
        Index("ix_visits_customer_id", "customer_id"),
        Index("ix_visits_status", "status"),
        Index("ix_visits_customer_status", "customer_id", "status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.id", ondelete="RESTRICT"),
        nullable=False,
    )
    slot_id: Mapped[int | None] = mapped_column(
        ForeignKey("technician_slots.id", ondelete="SET NULL"),
        nullable=True,
    )
    appliance_type: Mapped[str] = mapped_column(String(100), nullable=False)
    problem_description: Mapped[str | None] = mapped_column(Text, nullable=True)
    service_address: Mapped[str] = mapped_column(Text, nullable=False)
    address_landmark: Mapped[str | None] = mapped_column(String(255), nullable=True)
    preferred_time_text: Mapped[str | None] = mapped_column(String(150), nullable=True)
    status: Mapped[VisitStatus] = mapped_column(
        SAEnum(
            VisitStatus,
            name="visit_status_enum",
            native_enum=True,
            values_callable=_enum_values,
        ),
        nullable=False,
        default=VisitStatus.PENDING_CONFIRMATION,
        server_default=VisitStatus.PENDING_CONFIRMATION.value,
    )

    customer: Mapped[Customer] = relationship(back_populates="visits")
    slot: Mapped[TechnicianSlot | None] = relationship(back_populates="visit")
    call_responses: Mapped[list[CallResponse]] = relationship(
        back_populates="visit",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"Visit(id={self.id!r}, customer_id={self.customer_id!r}, "
            f"slot_id={self.slot_id!r}, appliance_type={self.appliance_type!r}, "
            f"status={self.status!r})"
        )


class WaitingList(TimestampMixin, Base):
    """Queue of customers waiting for a technician slot on a requested date."""

    __tablename__ = "waiting_list"
    __table_args__ = (
        Index("ix_waiting_list_customer_id", "customer_id"),
        Index(
            "ix_waiting_list_date_status_priority",
            "requested_date",
            "status",
            "priority",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.id", ondelete="RESTRICT"),
        nullable=False,
    )
    requested_date: Mapped[date] = mapped_column(Date, nullable=False)
    appliance_type: Mapped[str] = mapped_column(String(100), nullable=False)
    issue_description: Mapped[str | None] = mapped_column(Text, nullable=True)
    preferred_time_text: Mapped[str | None] = mapped_column(String(150), nullable=True)
    priority: Mapped[WaitingListPriority] = mapped_column(
        SAEnum(
            WaitingListPriority,
            name="waiting_list_priority_enum",
            native_enum=True,
            values_callable=_enum_values,
        ),
        nullable=False,
        default=WaitingListPriority.NORMAL,
        server_default=WaitingListPriority.NORMAL.value,
    )
    status: Mapped[WaitingListStatus] = mapped_column(
        SAEnum(
            WaitingListStatus,
            name="waiting_list_status_enum",
            native_enum=True,
            values_callable=_enum_values,
        ),
        nullable=False,
        default=WaitingListStatus.WAITING,
        server_default=WaitingListStatus.WAITING.value,
    )

    customer: Mapped[Customer] = relationship(back_populates="waiting_list_entries")

    def __repr__(self) -> str:
        return (
            f"WaitingList(id={self.id!r}, customer_id={self.customer_id!r}, "
            f"requested_date={self.requested_date!r}, priority={self.priority!r}, "
            f"status={self.status!r})"
        )


class CallResponse(TimestampMixin, Base):
    """Structured audit log of every customer outreach response and IVR input."""

    __tablename__ = "call_responses"
    __table_args__ = (
        Index("ix_call_responses_customer_id", "customer_id"),
        Index("ix_call_responses_visit_id", "visit_id"),
        Index("ix_call_responses_type_created", "response_type", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.id", ondelete="RESTRICT"),
        nullable=False,
    )
    visit_id: Mapped[int | None] = mapped_column(
        ForeignKey("visits.id", ondelete="SET NULL"),
        nullable=True,
    )
    response_type: Mapped[CallResponseType] = mapped_column(
        SAEnum(
            CallResponseType,
            name="call_response_type_enum",
            native_enum=True,
            values_callable=_enum_values,
        ),
        nullable=False,
    )
    channel: Mapped[CommunicationChannel] = mapped_column(
        SAEnum(
            CommunicationChannel,
            name="communication_channel_enum",
            native_enum=True,
            values_callable=_enum_values,
        ),
        nullable=False,
        default=CommunicationChannel.IVR_VOICE,
        server_default=CommunicationChannel.IVR_VOICE.value,
    )
    raw_input: Mapped[str | None] = mapped_column(Text, nullable=True)
    pressed_key: Mapped[str | None] = mapped_column(String(16), nullable=True)

    customer: Mapped[Customer] = relationship(back_populates="call_responses")
    visit: Mapped[Visit | None] = relationship(back_populates="call_responses")

    def __repr__(self) -> str:
        return (
            f"CallResponse(id={self.id!r}, customer_id={self.customer_id!r}, "
            f"visit_id={self.visit_id!r}, response_type={self.response_type!r}, "
            f"channel={self.channel!r})"
        )
