"""FSI Business Ontology: financial concepts, metric formulas, synonyms, and governance policies."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BusinessConcept:
    """Domain-level FSI concept mapped onto one or more warehouse tables/columns."""

    concept_id: str
    name: str
    category: str  # e.g., "Risk", "Capital Adequacy", "Portfolio", "Compliance", "Financials"
    description: str
    formula_sql: str
    mapped_columns: tuple[str, ...]  # "table.column"
    synonyms: tuple[str, ...] = field(default_factory=tuple)
    regulatory_ref: str | None = None
    related_concepts: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class GovernanceRule:
    """Data governance or regulatory constraint attached to schema elements."""

    rule_id: str
    name: str
    severity: str  # "BLOCK", "WARN", "INFO"
    enforcement: str
    description: str
    target_columns: tuple[str, ...] = field(default_factory=tuple)  # "table.column"
    target_tables: tuple[str, ...] = field(default_factory=tuple)


FSI_CONCEPTS: tuple[BusinessConcept, ...] = (
    BusinessConcept(
        concept_id="aum",
        name="Assets Under Management (AUM)",
        category="Portfolio",
        description="Total mark-to-market valuation of held portfolio positions in USD.",
        formula_sql="SUM(fact_positions.market_value_usd)",
        mapped_columns=("fact_positions.market_value_usd", "fact_positions.as_of_date"),
        synonyms=("aum", "market value", "holdings value", "portfolio value", "mtm value"),
        related_concepts=("unrealized_pnl", "rwa"),
    ),
    BusinessConcept(
        concept_id="unrealized_pnl",
        name="Unrealized Profit and Loss (PnL)",
        category="Portfolio",
        description="Mark-to-market gain or loss relative to acquisition cost basis.",
        formula_sql="SUM(fact_positions.unrealized_pnl_usd)",
        mapped_columns=(
            "fact_positions.unrealized_pnl_usd",
            "fact_positions.market_value_usd",
            "fact_positions.cost_basis_usd",
        ),
        synonyms=("unrealized pnl", "pnl", "mark to market gain", "paper profit", "unrealized gain"),
        related_concepts=("aum",),
    ),
    BusinessConcept(
        concept_id="rwa",
        name="Risk-Weighted Assets (RWA)",
        category="Risk",
        description="Basel III risk-weighted asset exposure calculated from market value and risk weight.",
        formula_sql="SUM(fact_positions.rwa_usd)",
        mapped_columns=("fact_positions.rwa_usd", "fact_positions.risk_weight_pct"),
        synonyms=("rwa", "risk weighted assets", "risk weight", "basel exposure"),
        regulatory_ref="Basel III CRE20",
        related_concepts=("cet1_ratio", "var_99_1d"),
    ),
    BusinessConcept(
        concept_id="var_99_1d",
        name="Value at Risk (1-Day 99% VaR)",
        category="Risk",
        description="1-day 99% confidence portfolio market risk estimate in USD.",
        formula_sql="SUM(fact_positions.var_99_1d_usd)",
        mapped_columns=("fact_positions.var_99_1d_usd",),
        synonyms=("var", "value at risk", "99% var", "market risk"),
        regulatory_ref="Basel III MAR20 / FRTB",
        related_concepts=("rwa", "aum"),
    ),
    BusinessConcept(
        concept_id="cet1_ratio",
        name="Common Equity Tier 1 (CET1) Ratio",
        category="Capital Adequacy",
        description="Core bank solvency ratio measuring Tier 1 common equity over risk-weighted assets.",
        formula_sql="fact_financial_metrics.cet1_ratio_pct",
        mapped_columns=(
            "fact_financial_metrics.cet1_ratio_pct",
            "fact_financial_metrics.tier1_capital_usd",
        ),
        synonyms=("cet1", "cet1 ratio", "tier 1 capital", "capital adequacy", "solvency ratio"),
        regulatory_ref="Basel III CAP10 (min 4.5% + buffers)",
        related_concepts=("rwa", "lcr"),
    ),
    BusinessConcept(
        concept_id="lcr",
        name="Liquidity Coverage Ratio (LCR)",
        category="Capital Adequacy",
        description="High-quality liquid assets relative to 30-day stressed net cash outflows.",
        formula_sql="fact_financial_metrics.lcr_pct",
        mapped_columns=("fact_financial_metrics.lcr_pct",),
        synonyms=("lcr", "liquidity coverage ratio", "liquidity ratio", "basel liquidity"),
        regulatory_ref="Basel III LCR30 (min 100%)",
        related_concepts=("cet1_ratio",),
    ),
    BusinessConcept(
        concept_id="npl_ratio",
        name="Non-Performing Loan (NPL) Ratio",
        category="Credit Risk",
        description="Share of total loans classified as non-performing (>=90 days past due).",
        formula_sql="fact_financial_metrics.npl_ratio_pct",
        mapped_columns=("fact_financial_metrics.npl_ratio_pct",),
        synonyms=("npl", "non-performing loan", "bad loans", "credit impairment"),
        regulatory_ref="EBA / Basel III Credit Risk",
    ),
    BusinessConcept(
        concept_id="roe",
        name="Return on Equity (ROE)",
        category="Financials",
        description="Annualized net income divided by shareholders equity.",
        formula_sql="fact_financial_metrics.roe_pct",
        mapped_columns=("fact_financial_metrics.roe_pct", "fact_financial_metrics.net_income_usd"),
        synonyms=("roe", "return on equity", "profitability"),
    ),
    BusinessConcept(
        concept_id="debt_to_ebitda",
        name="Debt-to-EBITDA Leverage Ratio",
        category="Financials",
        description="Balance sheet total debt divided by operating EBITDA.",
        formula_sql="fact_financial_metrics.total_debt_usd / NULLIF(fact_financial_metrics.ebitda_usd, 0)",
        mapped_columns=("fact_financial_metrics.total_debt_usd", "fact_financial_metrics.ebitda_usd"),
        synonyms=("debt to ebitda", "leverage ratio", "debt ebitda"),
    ),
    BusinessConcept(
        concept_id="aml_alerts",
        name="AML Surveillance Alert Volume",
        category="Compliance",
        description="Trades flagged by automated Anti-Money Laundering surveillance rules.",
        formula_sql="SUM(CASE WHEN fact_transactions.flag_aml_alert THEN fact_transactions.gross_amount_usd ELSE 0 END)",
        mapped_columns=("fact_transactions.flag_aml_alert", "fact_transactions.gross_amount_usd"),
        synonyms=("aml", "aml alert", "anti money laundering", "suspicious trade", "sar"),
        regulatory_ref="BSA / FinCEN / AMLD6",
        related_concepts=("compliance_exposure",),
    ),
    BusinessConcept(
        concept_id="compliance_exposure",
        name="Compliance & Regulatory Breach Exposure",
        category="Compliance",
        description="Monetary exposure tied to KYC, MiFID II, Basel III, or AML compliance events.",
        formula_sql="SUM(fact_compliance_events.exposure_usd)",
        mapped_columns=(
            "fact_compliance_events.exposure_usd",
            "fact_compliance_events.severity",
            "fact_compliance_events.status",
            "fact_compliance_events.rule_framework",
        ),
        synonyms=("compliance event", "regulatory breach", "kyc", "mifid", "suitability", "sanctions"),
        regulatory_ref="MiFID II / BSA / Dodd-Frank",
        related_concepts=("aml_alerts",),
    ),
)

FSI_GOVERNANCE_RULES: tuple[GovernanceRule, ...] = (
    GovernanceRule(
        rule_id="GOV_PII_RESTRICTED",
        name="Restricted PII Column Protection",
        severity="BLOCK",
        enforcement="Disallow selecting or projecting restricted_pii columns in analyst SQL outputs.",
        description="Tax IDs and sensitive personal identifiers must never be surfaced in analytical queries.",
        target_columns=("dim_client.tax_id_masked",),
    ),
    GovernanceRule(
        rule_id="GOV_READONLY_ANALYTICS",
        name="Strict Read-Only Analytical Access",
        severity="BLOCK",
        enforcement="Only read-only SELECT/CTE queries verified by AST sandbox are permitted.",
        description="Prevents warehouse mutation, schema tampering, or file/network exfiltration.",
        target_tables=(
            "dim_legal_entity",
            "dim_client",
            "dim_account",
            "dim_instrument",
            "fact_positions",
            "fact_transactions",
            "fact_financial_metrics",
            "fact_compliance_events",
        ),
    ),
    GovernanceRule(
        rule_id="GOV_CONFIDENTIAL_CLIENT_NAME",
        name="Confidential Client Attribution Notice",
        severity="INFO",
        enforcement="Client names and relationship manager identities are confidential internal data.",
        description="Audit logging recommended when querying client-identifying columns.",
        target_columns=("dim_client.client_name", "dim_client.relationship_manager"),
    ),
)
