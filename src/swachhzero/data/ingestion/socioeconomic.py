"""Socioeconomic dataset ingestion pipeline.

Queries the World Bank API v2 for development indicators and provides
a curated catalog of environmental / SDG-related indicators.  Produces
Bronze-tier DataRecords for downstream correlation with environmental
monitoring data.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

import httpx
from pydantic import BaseModel, Field

from swachhzero.core.exceptions import DataIngestionError
from swachhzero.core.logging import get_logger
from swachhzero.core.types import (
    DataModality,
    DataRecord,
    DataTier,
)

__all__ = [
    "SocioeconomicIngestor",
    "WorldBankIndicator",
    "SDGDataPoint",
]

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_WORLD_BANK_BASE_URL = "https://api.worldbank.org/v2"
_DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=10.0)
_MAX_PER_PAGE = 1000

# ---------------------------------------------------------------------------
# Indicator catalog
# ---------------------------------------------------------------------------

# Curated catalog of environmental & sustainability indicators available
# through the World Bank API.  Each entry maps a human-friendly key to
# the official World Bank indicator code and a short description.

ENVIRONMENT_INDICATOR_CATALOG: dict[str, dict[str, str]] = {
    "co2_emissions_per_capita": {
        "code": "EN.ATM.CO2E.PC",
        "description": "CO2 emissions (metric tons per capita)",
    },
    "co2_emissions_total": {
        "code": "EN.ATM.CO2E.KT",
        "description": "CO2 emissions (kt)",
    },
    "renewable_energy_pct": {
        "code": "EG.FEC.RNEW.ZS",
        "description": "Renewable energy consumption (% of total final energy consumption)",
    },
    "forest_area_pct": {
        "code": "AG.LND.FRST.ZS",
        "description": "Forest area (% of land area)",
    },
    "access_to_electricity": {
        "code": "EG.ELC.ACCS.ZS",
        "description": "Access to electricity (% of population)",
    },
    "pm25_exposure": {
        "code": "EN.ATM.PM25.MC.M3",
        "description": "PM2.5 air pollution, mean annual exposure (µg/m³)",
    },
    "freshwater_withdrawals": {
        "code": "ER.H2O.FWTL.ZS",
        "description": "Annual freshwater withdrawals, total (% of internal resources)",
    },
    "agricultural_land_pct": {
        "code": "AG.LND.AGRI.ZS",
        "description": "Agricultural land (% of land area)",
    },
    "gdp_per_capita": {
        "code": "NY.GDP.PCAP.CD",
        "description": "GDP per capita (current US$)",
    },
    "population_total": {
        "code": "SP.POP.TOTL",
        "description": "Population, total",
    },
    "urban_population_pct": {
        "code": "SP.URB.TOTL.IN.ZS",
        "description": "Urban population (% of total population)",
    },
    "mortality_rate_under5": {
        "code": "SH.DYN.MORT",
        "description": "Mortality rate, under-5 (per 1,000 live births)",
    },
    "access_to_clean_water": {
        "code": "SH.H2O.SMDW.ZS",
        "description": "People using safely managed drinking water services (% of population)",
    },
    "terrestrial_protected_areas": {
        "code": "ER.LND.PTLD.ZS",
        "description": "Terrestrial protected areas (% of total land area)",
    },
    "marine_protected_areas": {
        "code": "ER.MRN.PTMR.ZS",
        "description": "Marine protected areas (% of territorial waters)",
    },
}


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class WorldBankIndicator(BaseModel):
    """A single World Bank indicator observation."""

    country_code: str = Field(description="ISO 3166-1 alpha-3 country code")
    country_name: str = Field(description="Country name")
    indicator_code: str = Field(description="World Bank indicator ID (e.g. EN.ATM.CO2E.PC)")
    indicator_name: str = Field(description="Human-readable indicator name")
    year: int = Field(description="Observation year")
    value: float | None = Field(
        default=None,
        description="Indicator value (None when data is unavailable)",
    )
    unit: str = Field(default="", description="Unit of measurement")
    decimal: int = Field(default=0, description="Number of decimal places reported")


class SDGDataPoint(BaseModel):
    """A Sustainable Development Goal data point combining multiple indicators."""

    country_code: str = Field(description="ISO 3166-1 alpha-3 country code")
    country_name: str = Field(description="Country name")
    year: int = Field(description="Observation year")
    indicators: dict[str, float | None] = Field(
        default_factory=dict,
        description="Map of indicator key → value for this country/year",
    )
    completeness: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Fraction of requested indicators that have data",
    )


# ---------------------------------------------------------------------------
# Ingestor
# ---------------------------------------------------------------------------


class SocioeconomicIngestor:
    """Ingests socioeconomic and development indicator data from the World Bank.

    Provides methods to fetch individual indicators or a curated set of
    environmental / SDG-related indicators for one or more countries, and
    wraps results into Bronze-tier ``DataRecord`` objects.

    Example::

        ingestor = SocioeconomicIngestor()
        indicators = await ingestor.fetch_world_bank(
            indicator="EN.ATM.CO2E.PC",
            countries=["IND", "USA", "CHN"],
            start_year=2010,
            end_year=2022,
        )
        records = await ingestor.fetch_environmental_indicators(
            countries=["IND", "BRA"],
        )
        await ingestor.close()
    """

    def __init__(
        self,
        *,
        base_url: str = _WORLD_BANK_BASE_URL,
        timeout: httpx.Timeout | None = None,
        source_id: UUID | None = None,
    ) -> None:
        """Initialise the socioeconomic ingestor.

        Args:
            base_url: Base URL for the World Bank API v2.
            timeout: Custom ``httpx.Timeout``.
            source_id: UUID stamped on all produced ``DataRecord`` objects.
        """
        self.source_id = source_id or uuid4()
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            timeout=timeout or _DEFAULT_TIMEOUT,
            follow_redirects=True,
        )
        logger.info(
            "socioeconomic_ingestor_initialized",
            base_url=self._base_url,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def fetch_world_bank(
        self,
        indicator: str,
        countries: list[str],
        start_year: int,
        end_year: int,
    ) -> list[WorldBankIndicator]:
        """Fetch a single World Bank indicator for given countries and years.

        Queries ``/v2/country/{codes}/indicator/{indicator}`` with JSON
        format and paginates through results.

        Args:
            indicator: World Bank indicator code (e.g. ``"EN.ATM.CO2E.PC"``).
            countries: List of ISO 3166-1 alpha-3 country codes.
            start_year: First year of data (inclusive).
            end_year: Last year of data (inclusive).

        Returns:
            List of :class:`WorldBankIndicator` objects.

        Raises:
            DataIngestionError: On HTTP or parsing errors.
        """
        logger.info(
            "worldbank_fetch_start",
            indicator=indicator,
            countries=countries,
            start_year=start_year,
            end_year=end_year,
        )

        country_str = ";".join(countries)
        url = f"{self._base_url}/country/{country_str}/indicator/{indicator}"

        params: dict[str, Any] = {
            "format": "json",
            "date": f"{start_year}:{end_year}",
            "per_page": _MAX_PER_PAGE,
            "page": 1,
        }

        all_items: list[dict[str, Any]] = []

        try:
            while True:
                resp = await self._client.get(url, params=params)
                resp.raise_for_status()
                data = resp.json()

                # World Bank v2 returns a two-element list:
                # [metadata_dict, [data_rows]] or [metadata_dict, null]
                if not isinstance(data, list) or len(data) < 2:
                    break

                metadata = data[0] if isinstance(data[0], dict) else {}
                rows = data[1] if isinstance(data[1], list) else []

                if not rows:
                    break

                all_items.extend(rows)

                total_pages = int(metadata.get("pages", 1))
                current_page = int(metadata.get("page", 1))
                if current_page >= total_pages:
                    break
                params["page"] = current_page + 1

        except httpx.HTTPStatusError as exc:
            raise DataIngestionError(
                f"World Bank request failed (HTTP {exc.response.status_code})",
                details={"url": str(exc.request.url), "status": exc.response.status_code},
            ) from exc
        except httpx.RequestError as exc:
            raise DataIngestionError(
                f"World Bank request error: {exc}",
                details={"url": str(exc.request.url)},
            ) from exc

        indicators = self._parse_wb_rows(all_items)
        logger.info(
            "worldbank_fetch_complete",
            indicator=indicator,
            records=len(indicators),
        )
        return indicators

    async def fetch_environmental_indicators(
        self,
        countries: list[str],
        *,
        start_year: int = 2000,
        end_year: int | None = None,
        indicator_keys: list[str] | None = None,
    ) -> list[DataRecord]:
        """Fetch a curated set of environmental / SDG indicators.

        Iterates over the :data:`ENVIRONMENT_INDICATOR_CATALOG` (or a
        supplied subset) and fetches each indicator from the World Bank,
        producing one ``DataRecord`` per indicator.

        Args:
            countries: ISO 3166-1 alpha-3 country codes.
            start_year: First year (inclusive); defaults to 2000.
            end_year: Last year (inclusive); defaults to current year.
            indicator_keys: Subset of keys from
                :data:`ENVIRONMENT_INDICATOR_CATALOG` to fetch.  ``None``
                means fetch all.

        Returns:
            List of :class:`DataRecord` objects (one per indicator).
        """
        if end_year is None:
            end_year = datetime.utcnow().year

        catalog = ENVIRONMENT_INDICATOR_CATALOG
        if indicator_keys is not None:
            catalog = {k: v for k, v in catalog.items() if k in indicator_keys}

        logger.info(
            "env_indicators_fetch_start",
            countries=countries,
            indicators=list(catalog.keys()),
        )

        records: list[DataRecord] = []

        for key, info in catalog.items():
            code = info["code"]
            try:
                wb_data = await self.fetch_world_bank(
                    indicator=code,
                    countries=countries,
                    start_year=start_year,
                    end_year=end_year,
                )
            except DataIngestionError:
                logger.warning(
                    "env_indicator_fetch_failed",
                    indicator_key=key,
                    indicator_code=code,
                    exc_info=True,
                )
                continue

            if not wb_data:
                continue

            data_payload = [d.model_dump(mode="json") for d in wb_data]

            record = DataRecord(
                source_id=self.source_id,
                modality=DataModality.SOCIOECONOMIC,
                tier=DataTier.BRONZE,
                size_bytes=len(str(data_payload).encode()),
                metadata={
                    "source": "world_bank",
                    "indicator_key": key,
                    "indicator_code": code,
                    "indicator_description": info["description"],
                    "countries": countries,
                    "start_year": start_year,
                    "end_year": end_year,
                    "data_points": len(wb_data),
                    "data": data_payload,
                },
            )
            records.append(record)

        logger.info(
            "env_indicators_fetch_complete",
            records_created=len(records),
        )
        return records

    async def build_sdg_dataset(
        self,
        countries: list[str],
        *,
        start_year: int = 2000,
        end_year: int | None = None,
        indicator_keys: list[str] | None = None,
    ) -> list[SDGDataPoint]:
        """Build a structured SDG dataset pivoted by country and year.

        For every ``(country, year)`` pair, collects all requested
        indicator values into a single :class:`SDGDataPoint`, making it
        convenient for panel-data analysis.

        Args:
            countries: ISO 3166-1 alpha-3 country codes.
            start_year: First year (inclusive).
            end_year: Last year (inclusive); defaults to current year.
            indicator_keys: Indicator keys to include (defaults to all).

        Returns:
            List of :class:`SDGDataPoint` objects.
        """
        if end_year is None:
            end_year = datetime.utcnow().year

        catalog = ENVIRONMENT_INDICATOR_CATALOG
        if indicator_keys is not None:
            catalog = {k: v for k, v in catalog.items() if k in indicator_keys}

        # country_code → year → indicator_key → value
        pivot: dict[str, dict[int, dict[str, float | None]]] = {}
        country_names: dict[str, str] = {}

        for key, info in catalog.items():
            try:
                rows = await self.fetch_world_bank(
                    indicator=info["code"],
                    countries=countries,
                    start_year=start_year,
                    end_year=end_year,
                )
            except DataIngestionError:
                logger.warning("sdg_indicator_failed", key=key, exc_info=True)
                continue

            for row in rows:
                cc = row.country_code
                country_names.setdefault(cc, row.country_name)
                pivot.setdefault(cc, {}).setdefault(row.year, {})[key] = row.value

        # Flatten pivot into SDGDataPoint list
        total_indicators = len(catalog)
        points: list[SDGDataPoint] = []
        for cc, years in sorted(pivot.items()):
            for year, ind_map in sorted(years.items()):
                non_null = sum(1 for v in ind_map.values() if v is not None)
                completeness = non_null / total_indicators if total_indicators else 0.0
                points.append(
                    SDGDataPoint(
                        country_code=cc,
                        country_name=country_names.get(cc, cc),
                        year=year,
                        indicators=ind_map,
                        completeness=round(completeness, 3),
                    )
                )

        logger.info("sdg_dataset_built", data_points=len(points))
        return points

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_wb_rows(rows: list[dict[str, Any]]) -> list[WorldBankIndicator]:
        """Parse raw World Bank API JSON rows into typed models.

        Silently skips rows that cannot be parsed.
        """
        indicators: list[WorldBankIndicator] = []
        for row in rows:
            try:
                country_info = row.get("country", {})
                indicator_info = row.get("indicator", {})

                value_raw = row.get("value")
                value = float(value_raw) if value_raw is not None else None

                year_raw = row.get("date", "0")
                year = int(year_raw) if year_raw else 0

                indicators.append(
                    WorldBankIndicator(
                        country_code=country_info.get("id", ""),
                        country_name=country_info.get("value", ""),
                        indicator_code=indicator_info.get("id", ""),
                        indicator_name=indicator_info.get("value", ""),
                        year=year,
                        value=value,
                        unit=row.get("unit", ""),
                        decimal=int(row.get("decimal", 0)),
                    )
                )
            except (TypeError, ValueError) as exc:
                logger.debug("worldbank_parse_error", error=str(exc))
                continue

        return indicators

    async def close(self) -> None:
        """Close the underlying HTTP client and release resources."""
        await self._client.aclose()
        logger.info("socioeconomic_ingestor_closed")
