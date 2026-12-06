"""Persistencia asíncrona en PostgreSQL + Historial de Precios (`property_repository.py`).

Resuelve la volatilidad del TTL de 24 h en Redis manteniendo historial duradero:
- `properties_v2`: estado actual, precio inicial, precio mínimo histórico y veredicto LangGraph.
- `property_price_history`: serie temporal de precios para detectar caídas acumuladas en semanas.
- `execution_audit_log`: bitácora auditable de órdenes `/buy` y `/confirm` (sandbox/live).

Soporta PostgreSQL asíncrono (`postgresql+asyncpg://...`) vía SQLAlchemy 2.0 `asyncio`
y expone `InMemoryPropertyRepository` con la misma interfaz para pruebas sin red.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

try:
    from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, desc, select
    from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
    from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

    SQLALCHEMY_AVAILABLE = True
except ImportError:  # pragma: no cover - permite pruebas con InMemoryPropertyRepository sin SQLAlchemy
    SQLALCHEMY_AVAILABLE = False


@dataclass
class PriceTrackingResult:
    fingerprint: str
    es_nueva: bool
    precio_actual_usd: float
    precio_inicial_usd: float
    precio_minimo_usd: float
    delta_vs_anterior_usd: float
    caida_acumulada_usd: float
    caida_acumulada_pct: float
    observaciones_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


if SQLALCHEMY_AVAILABLE:

    class Base(DeclarativeBase):
        pass

    class PropertyRecord(Base):
        __tablename__ = "properties_v2"

        fingerprint: Mapped[str] = mapped_column(String(64), primary_key=True)
        ubicacion: Mapped[str] = mapped_column(String(512), nullable=False)
        condado: Mapped[str] = mapped_column(String(128), default="desconocido", nullable=False)
        plataforma_origen: Mapped[str] = mapped_column(String(64), default="otra", nullable=False)
        url_origen: Mapped[str] = mapped_column(String(1024), default="", nullable=False)
        precio_actual_usd: Mapped[float] = mapped_column(Float, nullable=False)
        precio_inicial_usd: Mapped[float] = mapped_column(Float, nullable=False)
        precio_minimo_usd: Mapped[float] = mapped_column(Float, nullable=False)
        ingreso_anual_estimado: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
        cap_rate_estimado: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
        dscr_estimado: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
        veredicto_langgraph: Mapped[str] = mapped_column(String(64), default="pendiente", nullable=False)
        observaciones_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
        primera_vez_visto: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
        ultima_actualizacion: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    class PriceHistoryRecord(Base):
        __tablename__ = "property_price_history"

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        fingerprint: Mapped[str] = mapped_column(
            String(64), ForeignKey("properties_v2.fingerprint", ondelete="CASCADE"), index=True
        )
        plataforma: Mapped[str] = mapped_column(String(64), nullable=False)
        precio_usd: Mapped[float] = mapped_column(Float, nullable=False)
        delta_vs_anterior_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
        caida_acumulada_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
        registrado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)

    class ExecutionAuditRecord(Base):
        __tablename__ = "execution_audit_log"

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        order_id: Mapped[str] = mapped_column(String(128), unique=True, index=True)
        propiedad_id: Mapped[str] = mapped_column(String(128), nullable=False)
        chat_id: Mapped[str] = mapped_column(String(64), nullable=False)
        monto_usd: Mapped[float] = mapped_column(Float, nullable=False)
        destino: Mapped[str] = mapped_column(String(256), nullable=False)
        modo: Mapped[str] = mapped_column(String(32), default="sandbox", nullable=False)
        estado: Mapped[str] = mapped_column(String(64), nullable=False)
        funds_moved: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
        creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)


class AsyncPropertyRepository:
    """Repositorio PostgreSQL asíncrono (SQLAlchemy 2.0 + asyncpg)."""

    def __init__(self, engine: Any) -> None:
        if not SQLALCHEMY_AVAILABLE:
            raise RuntimeError("SQLAlchemy async no está instalado en este entorno.")
        self._engine: AsyncEngine = engine
        self._session_factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    @classmethod
    def from_url(cls, database_url: str, *, echo: bool = False) -> "AsyncPropertyRepository":
        if not SQLALCHEMY_AVAILABLE:
            raise RuntimeError("SQLAlchemy async no está instalado en este entorno.")
        url = database_url.strip()
        if url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
        engine = create_async_engine(url, echo=echo, pool_pre_ping=True)
        return cls(engine)

    async def init_schema(self) -> None:
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def close(self) -> None:
        await self._engine.dispose()

    async def upsert_propiedad_y_registrar_precio(
        self,
        *,
        fingerprint: str,
        ubicacion: str,
        precio_usd: float,
        plataforma: str,
        url_origen: str = "",
        condado: str = "desconocido",
        ingreso_anual_estimado: float = 0.0,
    ) -> PriceTrackingResult:
        now = _utcnow()
        async with self._session_factory() as session:
            prop = await session.get(PropertyRecord, fingerprint)
            if prop is None:
                prop = PropertyRecord(
                    fingerprint=fingerprint,
                    ubicacion=ubicacion,
                    condado=condado,
                    plataforma_origen=plataforma,
                    url_origen=url_origen,
                    precio_actual_usd=precio_usd,
                    precio_inicial_usd=precio_usd,
                    precio_minimo_usd=precio_usd,
                    ingreso_anual_estimado=ingreso_anual_estimado,
                    observaciones_count=1,
                    primera_vez_visto=now,
                    ultima_actualizacion=now,
                )
                session.add(prop)
                session.add(
                    PriceHistoryRecord(
                        fingerprint=fingerprint,
                        plataforma=plataforma,
                        precio_usd=precio_usd,
                        delta_vs_anterior_usd=0.0,
                        caida_acumulada_usd=0.0,
                        registrado_en=now,
                    )
                )
                await session.commit()
                return PriceTrackingResult(
                    fingerprint=fingerprint,
                    es_nueva=True,
                    precio_actual_usd=precio_usd,
                    precio_inicial_usd=precio_usd,
                    precio_minimo_usd=precio_usd,
                    delta_vs_anterior_usd=0.0,
                    caida_acumulada_usd=0.0,
                    caida_acumulada_pct=0.0,
                    observaciones_count=1,
                )

            precio_anterior = prop.precio_actual_usd
            delta = round(precio_usd - precio_anterior, 2)
            caida_acum = round(max(0.0, prop.precio_inicial_usd - precio_usd), 2)
            caida_pct = (
                round((caida_acum / prop.precio_inicial_usd) * 100.0, 2)
                if prop.precio_inicial_usd > 0
                else 0.0
            )

            prop.precio_actual_usd = precio_usd
            prop.precio_minimo_usd = min(prop.precio_minimo_usd, precio_usd)
            if ingreso_anual_estimado > 0:
                prop.ingreso_anual_estimado = ingreso_anual_estimado
            prop.observaciones_count += 1
            prop.ultima_actualizacion = now

            if delta != 0.0:
                session.add(
                    PriceHistoryRecord(
                        fingerprint=fingerprint,
                        plataforma=plataforma,
                        precio_usd=precio_usd,
                        delta_vs_anterior_usd=delta,
                        caida_acumulada_usd=caida_acum,
                        registrado_en=now,
                    )
                )

            await session.commit()
            return PriceTrackingResult(
                fingerprint=fingerprint,
                es_nueva=False,
                precio_actual_usd=prop.precio_actual_usd,
                precio_inicial_usd=prop.precio_inicial_usd,
                precio_minimo_usd=prop.precio_minimo_usd,
                delta_vs_anterior_usd=delta,
                caida_acumulada_usd=caida_acum,
                caida_acumulada_pct=caida_pct,
                observaciones_count=prop.observaciones_count,
            )

    async def registrar_veredicto_langgraph(
        self,
        *,
        fingerprint: str,
        veredicto: str,
        cap_rate_estimado: float = 0.0,
        dscr_estimado: float = 0.0,
    ) -> bool:
        async with self._session_factory() as session:
            prop = await session.get(PropertyRecord, fingerprint)
            if prop is None:
                return False
            prop.veredicto_langgraph = veredicto
            prop.cap_rate_estimado = cap_rate_estimado
            prop.dscr_estimado = dscr_estimado
            prop.ultima_actualizacion = _utcnow()
            await session.commit()
            return True

    async def obtener_historial_precios(self, fingerprint: str, *, limit: int = 50) -> dict[str, Any] | None:
        async with self._session_factory() as session:
            prop = await session.get(PropertyRecord, fingerprint)
            if prop is None:
                return None
            stmt = (
                select(PriceHistoryRecord)
                .where(PriceHistoryRecord.fingerprint == fingerprint)
                .order_by(desc(PriceHistoryRecord.registrado_en))
                .limit(limit)
            )
            rows = (await session.execute(stmt)).scalars().all()
            caida_acum = round(max(0.0, prop.precio_inicial_usd - prop.precio_actual_usd), 2)
            caida_pct = (
                round((caida_acum / prop.precio_inicial_usd) * 100.0, 2)
                if prop.precio_inicial_usd > 0
                else 0.0
            )
            return {
                "fingerprint": prop.fingerprint,
                "ubicacion": prop.ubicacion,
                "condado": prop.condado,
                "precio_inicial_usd": prop.precio_inicial_usd,
                "precio_actual_usd": prop.precio_actual_usd,
                "precio_minimo_usd": prop.precio_minimo_usd,
                "caida_acumulada_usd": caida_acum,
                "caida_acumulada_pct": caida_pct,
                "veredicto_langgraph": prop.veredicto_langgraph,
                "observaciones_count": prop.observaciones_count,
                "history": [
                    {
                        "plataforma": r.plataforma,
                        "precio_usd": r.precio_usd,
                        "delta_vs_anterior_usd": r.delta_vs_anterior_usd,
                        "caida_acumulada_usd": r.caida_acumulada_usd,
                        "registrado_en": r.registrado_en.isoformat(),
                    }
                    for r in rows
                ],
            }

    async def registrar_auditoria_orden(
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
    ) -> dict[str, Any]:
        now = _utcnow()
        async with self._session_factory() as session:
            rec = ExecutionAuditRecord(
                order_id=order_id,
                propiedad_id=propiedad_id,
                chat_id=str(chat_id),
                monto_usd=round(monto_usd, 2),
                destino=destino,
                modo=modo,
                estado=estado,
                funds_moved=funds_moved,
                creado_en=now,
            )
            session.add(rec)
            await session.commit()
            return {
                "order_id": order_id,
                "propiedad_id": propiedad_id,
                "chat_id": str(chat_id),
                "monto_usd": round(monto_usd, 2),
                "destino": destino,
                "modo": modo,
                "estado": estado,
                "funds_moved": funds_moved,
                "creado_en": now.isoformat(),
            }

    async def listar_auditoria_ordenes(self, *, limit: int = 50) -> list[dict[str, Any]]:
        async with self._session_factory() as session:
            stmt = select(ExecutionAuditRecord).order_by(desc(ExecutionAuditRecord.creado_en)).limit(limit)
            rows = (await session.execute(stmt)).scalars().all()
            return [
                {
                    "order_id": r.order_id,
                    "propiedad_id": r.propiedad_id,
                    "chat_id": r.chat_id,
                    "monto_usd": r.monto_usd,
                    "destino": r.destino,
                    "modo": r.modo,
                    "estado": r.estado,
                    "funds_moved": r.funds_moved,
                    "creado_en": r.creado_en.isoformat(),
                }
                for r in rows
            ]


class InMemoryPropertyRepository:
    """Implementación en memoria con la misma interfaz que `AsyncPropertyRepository`."""

    def __init__(self) -> None:
        self._properties: dict[str, dict[str, Any]] = {}
        self._history: dict[str, list[dict[str, Any]]] = {}
        self._audit: list[dict[str, Any]] = []

    async def init_schema(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def upsert_propiedad_y_registrar_precio(
        self,
        *,
        fingerprint: str,
        ubicacion: str,
        precio_usd: float,
        plataforma: str,
        url_origen: str = "",
        condado: str = "desconocido",
        ingreso_anual_estimado: float = 0.0,
    ) -> PriceTrackingResult:
        now_iso = _utcnow().isoformat()
        existing = self._properties.get(fingerprint)
        if existing is None:
            self._properties[fingerprint] = {
                "fingerprint": fingerprint,
                "ubicacion": ubicacion,
                "condado": condado,
                "plataforma_origen": plataforma,
                "url_origen": url_origen,
                "precio_actual_usd": precio_usd,
                "precio_inicial_usd": precio_usd,
                "precio_minimo_usd": precio_usd,
                "ingreso_anual_estimado": ingreso_anual_estimado,
                "cap_rate_estimado": 0.0,
                "dscr_estimado": 0.0,
                "veredicto_langgraph": "pendiente",
                "observaciones_count": 1,
                "primera_vez_visto": now_iso,
                "ultima_actualizacion": now_iso,
            }
            self._history[fingerprint] = [
                {
                    "plataforma": plataforma,
                    "precio_usd": precio_usd,
                    "delta_vs_anterior_usd": 0.0,
                    "caida_acumulada_usd": 0.0,
                    "registrado_en": now_iso,
                }
            ]
            return PriceTrackingResult(
                fingerprint=fingerprint,
                es_nueva=True,
                precio_actual_usd=precio_usd,
                precio_inicial_usd=precio_usd,
                precio_minimo_usd=precio_usd,
                delta_vs_anterior_usd=0.0,
                caida_acumulada_usd=0.0,
                caida_acumulada_pct=0.0,
                observaciones_count=1,
            )

        precio_anterior = existing["precio_actual_usd"]
        delta = round(precio_usd - precio_anterior, 2)
        caida_acum = round(max(0.0, existing["precio_inicial_usd"] - precio_usd), 2)
        caida_pct = (
            round((caida_acum / existing["precio_inicial_usd"]) * 100.0, 2)
            if existing["precio_inicial_usd"] > 0
            else 0.0
        )

        existing["precio_actual_usd"] = precio_usd
        existing["precio_minimo_usd"] = min(existing["precio_minimo_usd"], precio_usd)
        if ingreso_anual_estimado > 0:
            existing["ingreso_anual_estimado"] = ingreso_anual_estimado
        existing["observaciones_count"] += 1
        existing["ultima_actualizacion"] = now_iso

        if delta != 0.0:
            self._history.setdefault(fingerprint, []).insert(
                0,
                {
                    "plataforma": plataforma,
                    "precio_usd": precio_usd,
                    "delta_vs_anterior_usd": delta,
                    "caida_acumulada_usd": caida_acum,
                    "registrado_en": now_iso,
                },
            )

        return PriceTrackingResult(
            fingerprint=fingerprint,
            es_nueva=False,
            precio_actual_usd=existing["precio_actual_usd"],
            precio_inicial_usd=existing["precio_inicial_usd"],
            precio_minimo_usd=existing["precio_minimo_usd"],
            delta_vs_anterior_usd=delta,
            caida_acumulada_usd=caida_acum,
            caida_acumulada_pct=caida_pct,
            observaciones_count=existing["observaciones_count"],
        )

    async def registrar_veredicto_langgraph(
        self,
        *,
        fingerprint: str,
        veredicto: str,
        cap_rate_estimado: float = 0.0,
        dscr_estimado: float = 0.0,
    ) -> bool:
        existing = self._properties.get(fingerprint)
        if existing is None:
            return False
        existing["veredicto_langgraph"] = veredicto
        existing["cap_rate_estimado"] = cap_rate_estimado
        existing["dscr_estimado"] = dscr_estimado
        existing["ultima_actualizacion"] = _utcnow().isoformat()
        return True

    async def obtener_historial_precios(self, fingerprint: str, *, limit: int = 50) -> dict[str, Any] | None:
        prop = self._properties.get(fingerprint)
        if prop is None:
            return None
        caida_acum = round(max(0.0, prop["precio_inicial_usd"] - prop["precio_actual_usd"]), 2)
        caida_pct = (
            round((caida_acum / prop["precio_inicial_usd"]) * 100.0, 2)
            if prop["precio_inicial_usd"] > 0
            else 0.0
        )
        return {
            "fingerprint": prop["fingerprint"],
            "ubicacion": prop["ubicacion"],
            "condado": prop["condado"],
            "precio_inicial_usd": prop["precio_inicial_usd"],
            "precio_actual_usd": prop["precio_actual_usd"],
            "precio_minimo_usd": prop["precio_minimo_usd"],
            "caida_acumulada_usd": caida_acum,
            "caida_acumulada_pct": caida_pct,
            "veredicto_langgraph": prop["veredicto_langgraph"],
            "observaciones_count": prop["observaciones_count"],
            "history": list(self._history.get(fingerprint, []))[:limit],
        }

    async def registrar_auditoria_orden(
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
    ) -> dict[str, Any]:
        entry = {
            "order_id": order_id,
            "propiedad_id": propiedad_id,
            "chat_id": str(chat_id),
            "monto_usd": round(monto_usd, 2),
            "destino": destino,
            "modo": modo,
            "estado": estado,
            "funds_moved": funds_moved,
            "creado_en": _utcnow().isoformat(),
        }
        self._audit.insert(0, entry)
        return entry

    async def listar_auditoria_ordenes(self, *, limit: int = 50) -> list[dict[str, Any]]:
        return list(self._audit[:limit])
