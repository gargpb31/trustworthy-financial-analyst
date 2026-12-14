"""Declarative FSI relational schema metadata and cross-dialect DDL generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


SensitivityLevel = Literal["public", "internal", "confidential", "restricted_pii"]


@dataclass(frozen=True)
class ColumnDef:
    """Metadata for a single column in the FSI warehouse."""

    name: str
    data_type: str  # Canonical SQL type: VARCHAR, INTEGER, DOUBLE, DATE, BOOLEAN
    nullable: bool = False
    primary_key: bool = False
    unique: bool = False
    foreign_key: str | None = None  # Format: "target_table.target_column"
    unit: str | None = None  # e.g., "USD", "PCT", "SHARES", "ISO_4217"
    sensitivity: SensitivityLevel = "internal"
    description: str = ""
    sample_values: tuple[str, ...] = ()


@dataclass(frozen=True)
class TableDef:
    """Metadata for a single table in the FSI warehouse."""

    name: str
    table_type: Literal["dimension", "fact"]
    grain: str
    description: str
    columns: tuple[ColumnDef, ...] = field(default_factory=tuple)

    @property
    def primary_keys(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns if c.primary_key)

    @property
    def column_map(self) -> dict[str, ColumnDef]:
        return {c.name: c for c in self.columns}

    @property
    def foreign_keys(self) -> list[tuple[str, str, str]]:
        """Return list of (col_name, target_table, target_col)."""
        fks: list[tuple[str, str, str]] = []
        for col in self.columns:
            if col.foreign_key:
                target_table, target_col = col.foreign_key.split(".", 1)
                fks.append((col.name, target_table, target_col))
        return fks


FSI_TABLES: tuple[TableDef, ...] = (
    TableDef(
        name="dim_legal_entity",
        table_type="dimension",
        grain="One row per regulated banking or asset-management legal entity",
        description="Regulated FSI legal entities, LEIs, jurisdictions, and supervisory regimes.",
        columns=(
            ColumnDef("entity_id", "VARCHAR", primary_key=True, description="Unique legal entity identifier (e.g., LE_US_01)."),
            ColumnDef("lei_code", "VARCHAR", unique=True, description="20-character ISO 17442 Legal Entity Identifier."),
            ColumnDef("entity_name", "VARCHAR", description="Registered legal entity name."),
            ColumnDef("jurisdiction", "VARCHAR", description="Primary regulatory jurisdiction (US, EU, UK, CH, SG).", sample_values=("US", "EU", "UK", "CH", "SG")),
            ColumnDef("regulatory_regime", "VARCHAR", description="Supervisory framework (Basel III, Dodd-Frank, MiFID II, FINMA, MAS).", sample_values=("Basel III", "Dodd-Frank", "MiFID II")),
            ColumnDef("tier", "VARCHAR", description="Entity systemic tier (G-SIB, D-SIB, Regional).", sample_values=("G-SIB", "D-SIB", "Regional")),
            ColumnDef("base_currency", "VARCHAR", unit="ISO_4217", description="Reporting currency code.", sample_values=("USD", "EUR", "GBP", "CHF", "SGD")),
        ),
    ),
    TableDef(
        name="dim_client",
        table_type="dimension",
        grain="One row per institutional or private-wealth client",
        description="Institutional and HNW clients including KYC/AML status, risk tier, and masked tax IDs.",
        columns=(
            ColumnDef("client_id", "VARCHAR", primary_key=True, description="Unique client identifier."),
            ColumnDef("client_name", "VARCHAR", sensitivity="confidential", description="Client legal or fund name."),
            ColumnDef("segment", "VARCHAR", description="Client segment (Asset Manager, Pension Fund, Sovereign Wealth, Corporate Treasury, Private Banking).", sample_values=("Asset Manager", "Pension Fund", "Sovereign Wealth", "Corporate Treasury", "Private Banking")),
            ColumnDef("domicile_country", "VARCHAR", description="ISO-2 country of domicile."),
            ColumnDef("kyc_status", "VARCHAR", description="Current KYC review state (VERIFIED, PENDING_REVIEW, EXPIRED, RESTRICTED).", sample_values=("VERIFIED", "PENDING_REVIEW", "EXPIRED", "RESTRICTED")),
            ColumnDef("risk_rating", "VARCHAR", description="AML/compliance risk tier (LOW, MEDIUM, HIGH, CRITICAL).", sample_values=("LOW", "MEDIUM", "HIGH", "CRITICAL")),
            ColumnDef("relationship_manager", "VARCHAR", sensitivity="confidential", description="Assigned relationship manager name."),
            ColumnDef("tax_id_masked", "VARCHAR", sensitivity="restricted_pii", description="Restricted masked national tax/TIN identifier (governed PII)."),
            ColumnDef("onboarded_date", "DATE", description="Client onboarding date."),
            ColumnDef("primary_entity_id", "VARCHAR", foreign_key="dim_legal_entity.entity_id", description="Primary booking legal entity ID."),
        ),
    ),
    TableDef(
        name="dim_account",
        table_type="dimension",
        grain="One row per custody, trading, cash, or prime-brokerage account",
        description="Client financial accounts booked at a regulated legal entity.",
        columns=(
            ColumnDef("account_id", "VARCHAR", primary_key=True, description="Unique account identifier."),
            ColumnDef("client_id", "VARCHAR", foreign_key="dim_client.client_id", description="Owning client identifier."),
            ColumnDef("entity_id", "VARCHAR", foreign_key="dim_legal_entity.entity_id", description="Booking legal entity identifier."),
            ColumnDef("account_type", "VARCHAR", description="Account product type (Custody, Prime Brokerage, Margin, Cash, Derivatives).", sample_values=("Custody", "Prime Brokerage", "Margin", "Cash", "Derivatives")),
            ColumnDef("currency", "VARCHAR", unit="ISO_4217", description="Account base settlement currency."),
            ColumnDef("status", "VARCHAR", description="Account operational status (ACTIVE, FROZEN, CLOSED).", sample_values=("ACTIVE", "FROZEN", "CLOSED")),
            ColumnDef("opened_date", "DATE", description="Account opening date."),
            ColumnDef("margin_limit_usd", "DOUBLE", unit="USD", description="Approved credit/margin limit in USD."),
        ),
    ),
    TableDef(
        name="dim_instrument",
        table_type="dimension",
        grain="One row per tradable financial security or derivative contract",
        description="Reference data for equities, sovereign/corporate bonds, ETFs, FX forwards, and derivatives.",
        columns=(
            ColumnDef("instrument_id", "VARCHAR", primary_key=True, description="Internal security master identifier."),
            ColumnDef("isin", "VARCHAR", unique=True, description="12-character ISO 6166 ISIN."),
            ColumnDef("ticker", "VARCHAR", description="Market ticker or contract symbol."),
            ColumnDef("instrument_name", "VARCHAR", description="Security or contract descriptive name."),
            ColumnDef("asset_class", "VARCHAR", description="Asset class (Equity, Sovereign Bond, Corporate Bond, ETF, FX Forward, IRS, CDS).", sample_values=("Equity", "Sovereign Bond", "Corporate Bond", "ETF", "FX Forward", "IRS", "CDS")),
            ColumnDef("sector", "VARCHAR", description="GICS sector or sovereign category."),
            ColumnDef("issuer_country", "VARCHAR", description="Issuer domicile ISO-2 country code."),
            ColumnDef("credit_rating", "VARCHAR", description="Composite S&P/Moody's credit rating (AAA to CCC or NR)."),
            ColumnDef("currency", "VARCHAR", unit="ISO_4217", description="Denomination currency."),
            ColumnDef("coupon_rate_pct", "DOUBLE", nullable=True, unit="PCT", description="Annual coupon rate percentage for fixed-income instruments."),
            ColumnDef("maturity_date", "DATE", nullable=True, description="Contractual maturity date for fixed income / derivatives."),
        ),
    ),
    TableDef(
        name="fact_positions",
        table_type="fact",
        grain="One row per (as_of_date, account_id, instrument_id) valuation snapshot",
        description="End-of-period portfolio holdings, market values, unrealized PnL, Basel RWA, and 1-day 99% VaR.",
        columns=(
            ColumnDef("position_id", "VARCHAR", primary_key=True, description="Unique position snapshot ID."),
            ColumnDef("as_of_date", "DATE", description="Valuation snapshot date."),
            ColumnDef("account_id", "VARCHAR", foreign_key="dim_account.account_id", description="Holding account ID."),
            ColumnDef("instrument_id", "VARCHAR", foreign_key="dim_instrument.instrument_id", description="Held instrument ID."),
            ColumnDef("quantity", "DOUBLE", unit="SHARES", description="Position quantity (units/notional)."),
            ColumnDef("market_value_usd", "DOUBLE", unit="USD", description="Mark-to-market position value in USD."),
            ColumnDef("cost_basis_usd", "DOUBLE", unit="USD", description="Historical acquisition cost basis in USD."),
            ColumnDef("unrealized_pnl_usd", "DOUBLE", unit="USD", description="Mark-to-market unrealized profit/loss (market_value_usd - cost_basis_usd)."),
            ColumnDef("accrued_interest_usd", "DOUBLE", unit="USD", description="Accrued coupon interest in USD."),
            ColumnDef("risk_weight_pct", "DOUBLE", unit="PCT", description="Basel III standardized risk weight percentage."),
            ColumnDef("rwa_usd", "DOUBLE", unit="USD", description="Risk-Weighted Assets (market_value_usd * risk_weight_pct / 100)."),
            ColumnDef("var_99_1d_usd", "DOUBLE", unit="USD", description="1-day 99% Value at Risk in USD."),
        ),
    ),
    TableDef(
        name="fact_transactions",
        table_type="fact",
        grain="One row per executed trade, cashflow, or fee transaction",
        description="Trade executions, coupons, dividends, margin calls, and AML surveillance alert flags.",
        columns=(
            ColumnDef("txn_id", "VARCHAR", primary_key=True, description="Unique transaction identifier."),
            ColumnDef("trade_date", "DATE", description="Trade execution date."),
            ColumnDef("settlement_date", "DATE", description="Contractual settlement date."),
            ColumnDef("account_id", "VARCHAR", foreign_key="dim_account.account_id", description="Transacting account ID."),
            ColumnDef("instrument_id", "VARCHAR", foreign_key="dim_instrument.instrument_id", description="Transacted instrument ID."),
            ColumnDef("txn_type", "VARCHAR", description="Transaction type (BUY, SELL, DIVIDEND, COUPON, MARGIN_CALL, FEE).", sample_values=("BUY", "SELL", "DIVIDEND", "COUPON", "MARGIN_CALL", "FEE")),
            ColumnDef("quantity", "DOUBLE", unit="SHARES", description="Transacted units/notional."),
            ColumnDef("price_usd", "DOUBLE", unit="USD", description="Execution unit price in USD."),
            ColumnDef("gross_amount_usd", "DOUBLE", unit="USD", description="Gross transaction value in USD."),
            ColumnDef("commission_usd", "DOUBLE", unit="USD", description="Brokerage/clearing commission in USD."),
            ColumnDef("execution_venue", "VARCHAR", description="Execution venue MIC or OTC desk (XNYS, XLON, XEUR, OTC_DESK)."),
            ColumnDef("counterparty_lei", "VARCHAR", description="Counterparty LEI or clearing house identifier."),
            ColumnDef("flag_aml_alert", "BOOLEAN", description="True if transaction triggered automated AML surveillance."),
        ),
    ),
    TableDef(
        name="fact_financial_metrics",
        table_type="fact",
        grain="One row per (entity_id, fiscal_period) regulatory & financial reporting snapshot",
        description="Quarterly entity-level income, balance sheet, Basel III capital adequacy (CET1, Tier 1), LCR, NPL, and ROE.",
        columns=(
            ColumnDef("metric_id", "VARCHAR", primary_key=True, description="Unique financial metric snapshot ID."),
            ColumnDef("entity_id", "VARCHAR", foreign_key="dim_legal_entity.entity_id", description="Reporting legal entity ID."),
            ColumnDef("fiscal_period", "VARCHAR", description="Fiscal quarter label (e.g., 2025Q4, 2026Q1).", sample_values=("2025Q3", "2025Q4", "2026Q1", "2026Q2")),
            ColumnDef("period_end_date", "DATE", description="Fiscal period end date."),
            ColumnDef("revenue_usd", "DOUBLE", unit="USD", description="Quarterly operating revenue in USD."),
            ColumnDef("ebitda_usd", "DOUBLE", unit="USD", description="Quarterly EBITDA in USD."),
            ColumnDef("net_income_usd", "DOUBLE", unit="USD", description="Quarterly net income in USD."),
            ColumnDef("total_assets_usd", "DOUBLE", unit="USD", description="Total balance sheet assets in USD."),
            ColumnDef("total_debt_usd", "DOUBLE", unit="USD", description="Total financial debt in USD."),
            ColumnDef("tier1_capital_usd", "DOUBLE", unit="USD", description="Basel III Tier 1 regulatory capital in USD."),
            ColumnDef("cet1_ratio_pct", "DOUBLE", unit="PCT", description="Common Equity Tier 1 (CET1) capital ratio percentage."),
            ColumnDef("lcr_pct", "DOUBLE", unit="PCT", description="Basel III Liquidity Coverage Ratio (LCR) percentage."),
            ColumnDef("npl_ratio_pct", "DOUBLE", unit="PCT", description="Non-Performing Loan (NPL) ratio percentage."),
            ColumnDef("roe_pct", "DOUBLE", unit="PCT", description="Annualized Return on Equity percentage."),
        ),
    ),
    TableDef(
        name="fact_compliance_events",
        table_type="fact",
        grain="One row per regulatory, KYC, AML, or risk-limit compliance event",
        description="Compliance alerts, suitability breaches, KYC expirations, and limit violations.",
        columns=(
            ColumnDef("event_id", "VARCHAR", primary_key=True, description="Unique compliance event ID."),
            ColumnDef("event_date", "DATE", description="Date event was raised."),
            ColumnDef("client_id", "VARCHAR", foreign_key="dim_client.client_id", description="Impacted client ID."),
            ColumnDef("account_id", "VARCHAR", nullable=True, foreign_key="dim_account.account_id", description="Impacted account ID (nullable for client-level KYC events)."),
            ColumnDef("rule_code", "VARCHAR", description="Internal/regulatory control rule code (e.g., AML-STR-01, BASEL-LCR-MIN, MIFID-SUIT-04, KYC-EDD-02)."),
            ColumnDef("rule_framework", "VARCHAR", description="Regulatory framework (AML/BSA, Basel III, MiFID II, Dodd-Frank).", sample_values=("AML/BSA", "Basel III", "MiFID II", "Dodd-Frank")),
            ColumnDef("severity", "VARCHAR", description="Alert severity (LOW, MEDIUM, HIGH, CRITICAL).", sample_values=("LOW", "MEDIUM", "HIGH", "CRITICAL")),
            ColumnDef("status", "VARCHAR", description="Workflow status (OPEN, ESCALATED, REMEDIATED, CLOSED).", sample_values=("OPEN", "ESCALATED", "REMEDIATED", "CLOSED")),
            ColumnDef("exposure_usd", "DOUBLE", unit="USD", description="Monetary exposure associated with the compliance event in USD."),
            ColumnDef("summary", "VARCHAR", description="Concise compliance officer summary."),
        ),
    ),
)

TABLE_REGISTRY: dict[str, TableDef] = {t.name: t for t in FSI_TABLES}


def generate_create_table_ddl(table: TableDef, dialect: Literal["duckdb", "sqlite"] = "duckdb") -> str:
    """Generate dialect-compatible CREATE TABLE DDL for DuckDB or SQLite."""
    col_lines: list[str] = []
    fk_lines: list[str] = []

    for col in table.columns:
        sql_type = col.data_type
        if dialect == "sqlite":
            type_map = {
                "VARCHAR": "TEXT",
                "INTEGER": "INTEGER",
                "DOUBLE": "REAL",
                "DATE": "TEXT",
                "BOOLEAN": "INTEGER",
            }
            sql_type = type_map.get(col.data_type, col.data_type)

        parts = [f"    {col.name} {sql_type}"]
        if col.primary_key:
            parts.append("PRIMARY KEY")
        elif not col.nullable:
            parts.append("NOT NULL")
        if col.unique and not col.primary_key:
            parts.append("UNIQUE")
        col_lines.append(" ".join(parts))

        if col.foreign_key:
            target_table, target_col = col.foreign_key.split(".", 1)
            fk_lines.append(f"    FOREIGN KEY ({col.name}) REFERENCES {target_table}({target_col})")

    all_lines = col_lines + fk_lines
    body = ",\n".join(all_lines)
    return f"CREATE TABLE IF NOT EXISTS {table.name} (\n{body}\n);"


def generate_all_ddl(dialect: Literal["duckdb", "sqlite"] = "duckdb") -> list[str]:
    """Return CREATE TABLE statements in dependency-safe topological order."""
    return [generate_create_table_ddl(t, dialect=dialect) for t in FSI_TABLES]
