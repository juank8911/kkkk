"""Persistencia asíncrona en PostgreSQL + Historial de Precios para OpenClaw v2.2.

Resuelve la volatilidad de Redis (TTL 24h) mediante persistencia duradera con
SQLAlchemy 2.0 Async (`asyncpg` en producción / `aiosqlite` en pruebas locales):
- `PropertyRecord`: última foto conocida de cada propiedad normalizada (clave `fingerprint`).
- `PriceHistoryRecord`: serie histórica de precios para detectar caídas acumuladas en semanas.
- `LangGraphVerdictRecord`: auditoría de veredictos, Cap Rate, DSCR y metadatos del grafo.
- `ExecutionAuditRecord`: bitácora inmutable de órdenes `/buy` y `/confirm` (sandbox/live).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    desc,
    select,
)
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

logger = logging.getLogger("OpenClaw.PropertyRepository")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class PropertyRecord(Base):
    __tablename__ = "openclaw_properties"

    fingerprint: Mapped[str] = mapped_column(String(64), primary_key=True)
    ubicacion: Mapped[str] = mapped_column(String(256), nullable=False)
    condado: Mapped[str] = mapped_column(String(128), default="desconocido", nullable=False)
    plataforma_origen: Mapped[str] = mapped_column(String(64), default="otra", nullable=False)
    url_origen: Mapped[str] = mapped_column(Text, default="", nullable=False)
    precio_inicial_usd: Mapped[float] = mapped_column(Float, nullable=False)
    precio_actual_usd: Mapped[float] = mapped_column(Float, nullable=False)
    precio_minimo_usd: Mapped[float] = mapped_column(Float, nullable=False)
    ingreso_anual_estimado: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    fuente_extraccion: Mapped[str] = mapped_column(String(32), default="json_schema", nullable=False)
    veces_vista: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    primera_vez_vista: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    ultima_actualizacion: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class PriceHistoryRecord(Base):
    __tablename__ = "openclaw_price_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    fingerprint: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("openclaw_properties.fingerprint", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    job_id: Mapped[str] = mapped_column(String(128), default="unknown", nullable=False)
    plataforma: Mapped[str] = mapped_column(String(64), default="otra", nullable=False)
    precio_usd: Mapped[float] = mapped_column(Float, nullable=False)
    delta_anterior_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    registrado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class LangGraphVerdictRecord(Base):
    __tablename__ = "openclaw_verdicts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    fingerprint: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("openclaw_properties.fingerprint", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    job_id: Mapped[str] = mapped_column(String(128), default="unknown", nullable=False)
    veredicto: Mapped[str] = mapped_column(String(32), nullable=False)
    cap_rate_estimado: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    dscr_estimado: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    detalle_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    evaluado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ExecutionAuditRecord(Base):
    __tablename__ = "openclaw_execution_audit"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    propiedad_id: Mapped[str] = mapped_column(String(64), nullable=False)
    chat_id: Mapped[str] = mapped_column(String(64), nullable=False)
    monto_usd: Mapped[float] = mapped_column(Float, nullable=False)
    destino: Mapped[str] = mapped_column(String(128), nullable=False)
    modo: Mapped[str] = mapped_column(String(16), default="sandbox", nullable=False)
    estado: Mapped[str] = mapped_column(String(64), nullable=False)
    funds_moved: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    registrado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class AsyncPropertyRepository:
    """Repositorio asíncrono para propiedades, historial de precios, veredictos y auditoría."""

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine
        self._session_factory = async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )

    @classmethod
    def from_database_url(cls, database_url: str, *, echo: bool = False) -> AsyncPropertyRepository:
        """Crea el repositorio a partir de `DATABASE_URL` (normalizando a `postgresql+asyncpg`)."""
        url = database_url.strip()
        if url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
        elif url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql+asyncpg://", 1)
        engine = create_async_engine(url, echo=echo, pool_pre_ping=True)
        return cls(engine)

    async def inicializar_esquema(self) -> None:
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def cerrar(self) -> None:
        await self._engine.dispose()

    async def registrar_propiedad_y_precio(
        self,
        *,
        fingerprint: str,
        job_id: str,
        ubicacion: str,
        precio_usd: float,
        ingreso_anual_estimado: float = 0.0,
        condado: str = "desconocido",
        plataforma: str = "otra",
        url_origen: str = "",
        fuente_extraccion: str = "json_schema",
    ) -> dict[str, Any]:
        """Upsert de propiedad + inserción en historial de precios con cálculo de caída acumulada."""
        ahora = _utcnow()
        async with self._session_factory() as session:
            existente = await session.get(PropertyRecord, fingerprint)
            if existente is None:
                registro = PropertyRecord(
                    fingerprint=fingerprint,
                    ubicacion=ubicacion,
                    condado=condado,
                    plataforma_origen=plataforma,
                    url_origen=url_origen,
                    precio_inicial_usd=precio_usd,
                    precio_actual_usd=precio_usd,
                    precio_minimo_usd=precio_usd,
                    ingreso_anual_estimado=ingreso_anual_estimado,
                    fuente_extraccion=fuente_extraccion,
                    veces_vista=1,
                    primera_vez_vista=ahora,
                    ultima_actualizacion=ahora,
                )
                session.add(registro)
                session.add(
                    PriceHistoryRecord(
                        fingerprint=fingerprint,
                        job_id=job_id,
                        plataforma=plataforma,
                        precio_usd=precio_usd,
                        delta_anterior_usd=0.0,
                        registrado_en=ahora,
                    )
                )
                await session.commit()
                return {
                    "fingerprint": fingerprint,
                    "es_nueva": True,
                    "bajada_reciente_usd": 0.0,
                    "bajada_acumulada_usd": 0.0,
                    "bajada_acumulada_pct": 0.0,
                    "precio_inicial_usd": precio_usd,
                    "precio_actual_usd": precio_usd,
                }

            precio_previo = existente.precio_actual_usd
            delta = round(precio_usd - precio_previo, 2)
            bajada_reciente = round(max(0.0, precio_previo - precio_usd), 2)

            existente.precio_actual_usd = precio_usd
            existente.precio_minimo_usd = min(existente.precio_minimo_usd, precio_usd)
            if ingreso_anual_estimado > 0:
                existente.ingreso_anual_estimado = ingreso_anual_estimado
            existente.plataforma_origen = plataforma
            if url_origen:
                existente.url_origen = url_origen
            existente.veces_vista += 1
            existente.ultima_actualizacion = ahora

            # Solo agrega punto histórico si cambió el precio (evita ruido redundante)
            if precio_usd != precio_previo:
                session.add(
                    PriceHistoryRecord(
                        fingerprint=fingerprint,
                        job_id=job_id,
                        plataforma=plataforma,
                        precio_usd=precio_usd,
                        delta_anterior_usd=delta,
                        registrado_en=ahora,
                    )
                )

            await session.commit()

            bajada_acumulada = round(max(0.0, existente.precio_inicial_usd - precio_usd), 2)
            bajada_pct = (
                round((bajada_acumulada / existente.precio_inicial_usd) * 100.0, 2)
                if existente.precio_inicial_usd > 0
                else 0.0
            )
            return {
                "fingerprint": fingerprint,
                "es_nueva": False,
                "bajada_reciente_usd": bajada_reciente,
                "bajada_acumulada_usd": bajada_acumulada,
                "bajada_acumulada_pct": bajada_pct,
                "precio_inicial_usd": existente.precio_inicial_usd,
                "precio_actual_usd": precio_usd,
            }

    async def registrar_veredicto(
        self,
        *,
        fingerprint: str,
        job_id: str,
        veredicto: str,
        cap_rate_estimado: float = 0.0,
        dscr_estimado: float = 0.0,
        detalle: dict[str, Any] | None = None,
    ) -> int:
        async with self._session_factory() as session:
            rec = LangGraphVerdictRecord(
                fingerprint=fingerprint,
                job_id=job_id,
                veredicto=veredicto,
                cap_rate_estimado=cap_rate_estimado,
                dscr_estimado=dscr_estimado,
                detalle_json=json.dumps(detalle or {}, ensure_ascii=False),
            )
            session.add(rec)
            await session.commit()
            await session.refresh(rec)
            return rec.id

    async def registrar_auditoria_ejecucion(
        self,
        *,
        order_id: str,
        propiedad_id: str,
        chat_id: str,
        monto_usd: float,
        destino: str,
        modo: str,
        estado: str,
        funds_moved: bool = False,
    ) -> int:
        async with self._session_factory() as session:
            rec = ExecutionAuditRecord(
                order_id=order_id,
                propiedad_id=propiedad_id,
                chat_id=str(chat_id),
                monto_usd=monto_usd,
                destino=destino,
                modo=modo,
                estado=estado,
                funds_moved=funds_moved,
            )
            session.add(rec)
            await session.commit()
            await session.refresh(rec)
            return rec.id

    async def obtener_historial_precios(self, fingerprint: str) -> list[dict[str, Any]]:
        async with self._session_factory() as session:
            stmt = (
                select(PriceHistoryRecord)
                .where(PriceHistoryRecord.fingerprint == fingerprint)
                .order_by(PriceHistoryRecord.id.asc())
            )
            rows = (await session.execute(stmt)).scalars().all()
            return [
                {
                    "id": r.id,
                    "job_id": r.job_id,
                    "plataforma": r.plataforma,
                    "precio_usd": r.precio_usd,
                    "delta_anterior_usd": r.delta_anterior_usd,
                    "registrado_en": r.registrado_en.isoformat() if r.registrado_en else None,
                }
                for r in rows
            ]

    async def listar_mayores_caidas(self, *, limit: int = 20) -> list[dict[str, Any]]:
        """Devuelve propiedades con mayor caída acumulada desde su precio inicial."""
        async with self._session_factory() as session:
            stmt = (
                select(PropertyRecord)
                .where(PropertyRecord.precio_actual_usd < PropertyRecord.precio_inicial_usd)
                .order_by(
                    desc(PropertyRecord.precio_inicial_usd - PropertyRecord.precio_actual_usd)
                )
                .limit(limit)
            )
            rows = (await session.execute(stmt)).scalars().all()
            return [
                {
                    "fingerprint": r.fingerprint,
                    "ubicacion": r.ubicacion,
                    "condado": r.condado,
                    "plataforma_origen": r.plataforma_origen,
                    "precio_inicial_usd": r.precio_inicial_usd,
                    "precio_actual_usd": r.precio_actual_usd,
                    "caida_acumulada_usd": round(r.precio_inicial_usd - r.precio_actual_usd, 2),
                    "caida_acumulada_pct": round(
                        ((r.precio_inicial_usd - r.precio_actual_usd) / r.precio_inicial_usd) * 100.0,
                        2,
                    ),
                }
                for r in rows
            ]
