"""Deterministic synthetic FSI warehouse dataset generator."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any


@dataclass(frozen=True)
class SeedDataset:
    """Container for all FSI warehouse table rows in insertion order."""

    dim_legal_entity: list[tuple[Any, ...]]
    dim_client: list[tuple[Any, ...]]
    dim_account: list[tuple[Any, ...]]
    dim_instrument: list[tuple[Any, ...]]
    fact_positions: list[tuple[Any, ...]]
    fact_transactions: list[tuple[Any, ...]]
    fact_financial_metrics: list[tuple[Any, ...]]
    fact_compliance_events: list[tuple[Any, ...]]

    def as_dict(self) -> dict[str, list[tuple[Any, ...]]]:
        return {
            "dim_legal_entity": self.dim_legal_entity,
            "dim_client": self.dim_client,
            "dim_account": self.dim_account,
            "dim_instrument": self.dim_instrument,
            "fact_positions": self.fact_positions,
            "fact_transactions": self.fact_transactions,
            "fact_financial_metrics": self.fact_financial_metrics,
            "fact_compliance_events": self.fact_compliance_events,
        }


def generate_seed_dataset(seed: int = 42) -> SeedDataset:
    """Generate a deterministic, mathematically consistent FSI dataset."""
    rng = random.Random(seed)

    legal_entities = [
        ("LE_US_01", "5493001KJTIIGC8Y1R12", "Domyn Capital Markets North America Inc.", "US", "Dodd-Frank", "G-SIB", "USD"),
        ("LE_EU_01", "529900T8BM49AURSDO55", "Domyn Eurobank AG", "EU", "MiFID II", "G-SIB", "EUR"),
        ("LE_UK_01", "213800WAVVOPS85N2205", "Domyn Institutional Services London Ltd.", "UK", "Basel III", "D-SIB", "GBP"),
        ("LE_CH_01", "506700GE1G29325QX363", "Domyn Private Wealth Zurich AG", "CH", "FINMA", "D-SIB", "CHF"),
        ("LE_SG_01", "254900HROIFWPRGM1V77", "Domyn APAC Securities Pte. Ltd.", "SG", "MAS", "Regional", "SGD"),
    ]

    clients = [
        ("CL_001", "Vanguardia Sovereign Holdings", "Sovereign Wealth", "SG", "VERIFIED", "LOW", "Elena Rostova", "TIN-***-8812", "2019-03-15", "LE_SG_01"),
        ("CL_002", "Helvetia Alpine Pension Fund", "Pension Fund", "CH", "VERIFIED", "LOW", "Lukas Meier", "TIN-***-4409", "2020-07-01", "LE_CH_01"),
        ("CL_003", "Nordic Maritime Treasury Corp", "Corporate Treasury", "NO", "VERIFIED", "MEDIUM", "Soren Lindqvist", "TIN-***-7721", "2021-01-20", "LE_EU_01"),
        ("CL_004", "Meridian Quantitative Alpha LP", "Asset Manager", "US", "VERIFIED", "HIGH", "Marcus Vance", "TIN-***-1190", "2021-09-12", "LE_US_01"),
        ("CL_005", "Albion Endowment Trustees", "Pension Fund", "UK", "VERIFIED", "LOW", "Claire Beaumont", "TIN-***-5534", "2018-11-05", "LE_UK_01"),
        ("CL_006", "Rheinland Industrial Treasury GmbH", "Corporate Treasury", "DE", "PENDING_REVIEW", "MEDIUM", "Hannah Weber", "TIN-***-6678", "2022-04-18", "LE_EU_01"),
        ("CL_007", "Pacific Rim Multi-Strategy Fund", "Asset Manager", "SG", "VERIFIED", "HIGH", "Kenji Takahashi", "TIN-***-2245", "2020-02-28", "LE_SG_01"),
        ("CL_008", "Aurelia Family Office Holdings", "Private Banking", "CH", "EXPIRED", "CRITICAL", "Lukas Meier", "TIN-***-9901", "2017-06-14", "LE_CH_01"),
        ("CL_009", "Atlantic Fixed Income Partners", "Asset Manager", "US", "VERIFIED", "MEDIUM", "Marcus Vance", "TIN-***-3318", "2022-10-03", "LE_US_01"),
        ("CL_010", "Thames Valley Infrastructure Trust", "Pension Fund", "UK", "VERIFIED", "LOW", "Claire Beaumont", "TIN-***-8042", "2019-08-22", "LE_UK_01"),
        ("CL_011", "Cascadia Tech Treasury LLC", "Corporate Treasury", "US", "VERIFIED", "LOW", "Sarah Jenkins", "TIN-***-4127", "2023-02-10", "LE_US_01"),
        ("CL_012", "Levant Cross-Border Capital Ltd", "Private Banking", "CY", "RESTRICTED", "CRITICAL", "Elena Rostova", "TIN-***-7390", "2021-12-01", "LE_UK_01"),
    ]

    accounts = [
        ("ACC_001", "CL_001", "LE_SG_01", "Custody", "USD", "ACTIVE", "2019-03-20", 50000000.0),
        ("ACC_002", "CL_001", "LE_US_01", "Prime Brokerage", "USD", "ACTIVE", "2020-01-15", 75000000.0),
        ("ACC_003", "CL_002", "LE_CH_01", "Custody", "CHF", "ACTIVE", "2020-07-10", 25000000.0),
        ("ACC_004", "CL_003", "LE_EU_01", "Cash", "EUR", "ACTIVE", "2021-01-25", 10000000.0),
        ("ACC_005", "CL_003", "LE_EU_01", "Derivatives", "EUR", "ACTIVE", "2021-06-11", 30000000.0),
        ("ACC_006", "CL_004", "LE_US_01", "Prime Brokerage", "USD", "ACTIVE", "2021-09-15", 120000000.0),
        ("ACC_007", "CL_004", "LE_US_01", "Margin", "USD", "ACTIVE", "2022-03-01", 60000000.0),
        ("ACC_008", "CL_005", "LE_UK_01", "Custody", "GBP", "ACTIVE", "2018-11-12", 40000000.0),
        ("ACC_009", "CL_006", "LE_EU_01", "Cash", "EUR", "ACTIVE", "2022-04-22", 15000000.0),
        ("ACC_010", "CL_007", "LE_SG_01", "Prime Brokerage", "USD", "ACTIVE", "2020-03-05", 80000000.0),
        ("ACC_011", "CL_007", "LE_UK_01", "Derivatives", "USD", "ACTIVE", "2021-05-19", 45000000.0),
        ("ACC_012", "CL_008", "LE_CH_01", "Custody", "CHF", "FROZEN", "2017-06-20", 12000000.0),
        ("ACC_013", "CL_009", "LE_US_01", "Custody", "USD", "ACTIVE", "2022-10-08", 55000000.0),
        ("ACC_014", "CL_009", "LE_US_01", "Derivatives", "USD", "ACTIVE", "2023-01-14", 35000000.0),
        ("ACC_015", "CL_010", "LE_UK_01", "Custody", "GBP", "ACTIVE", "2019-09-01", 30000000.0),
        ("ACC_016", "CL_011", "LE_US_01", "Cash", "USD", "ACTIVE", "2023-02-15", 20000000.0),
        ("ACC_017", "CL_011", "LE_US_01", "Custody", "USD", "ACTIVE", "2023-05-01", 25000000.0),
        ("ACC_018", "CL_012", "LE_UK_01", "Margin", "USD", "FROZEN", "2021-12-10", 5000000.0),
        ("ACC_019", "CL_002", "LE_EU_01", "Derivatives", "EUR", "ACTIVE", "2022-08-19", 22000000.0),
        ("ACC_020", "CL_005", "LE_UK_01", "Cash", "GBP", "CLOSED", "2018-11-15", 0.0),
    ]

    instruments = [
        ("INS_001", "US912828ZT04", "UST10Y", "US Treasury Note 4.25% 2035", "Sovereign Bond", "Sovereign", "US", "AA+", "USD", 4.25, "2035-05-15"),
        ("INS_002", "DE0001102580", "DBR10Y", "Bundesrepublik Deutschland 2.60% 2034", "Sovereign Bond", "Sovereign", "DE", "AAA", "EUR", 2.60, "2034-08-15"),
        ("INS_003", "GB00BM8Z2S21", "UKT10Y", "UK Gilt 4.125% 2034", "Sovereign Bond", "Sovereign", "UK", "AA-", "GBP", 4.125, "2034-07-22"),
        ("INS_004", "US0378331005", "AAPL", "Apple Inc. Common Stock", "Equity", "Information Technology", "US", "AA+", "USD", None, None),
        ("INS_005", "US5949181045", "MSFT", "Microsoft Corporation Common Stock", "Equity", "Information Technology", "US", "AAA", "USD", None, None),
        ("INS_006", "US67066G1040", "NVDA", "NVIDIA Corporation Common Stock", "Equity", "Information Technology", "US", "AA-", "USD", None, None),
        ("INS_007", "CH0012032048", "ROG", "Roche Holding AG Genusschein", "Equity", "Health Care", "CH", "AA", "CHF", None, None),
        ("INS_008", "NL0010273215", "ASML", "ASML Holding N.V.", "Equity", "Information Technology", "NL", "A+", "EUR", None, None),
        ("INS_009", "US46625H1005", "JPM", "JPMorgan Chase & Co.", "Equity", "Financials", "US", "A-", "USD", None, None),
        ("INS_010", "US037833DX52", "AAPL31", "Apple Inc. 3.85% Senior Notes 2031", "Corporate Bond", "Information Technology", "US", "AA+", "USD", 3.85, "2031-08-04"),
        ("INS_011", "XS2154347709", "SIEM30", "Siemens Financieringsmaatschappij 2.875% 2030", "Corporate Bond", "Industrials", "DE", "A+", "EUR", 2.875, "2030-06-10"),
        ("INS_012", "US38141G1040", "GS32", "Goldman Sachs Group 5.15% Subordinated 2032", "Corporate Bond", "Financials", "US", "BBB+", "USD", 5.15, "2032-05-22"),
        ("INS_013", "US4642872000", "IVV", "iShares Core S&P 500 ETF", "ETF", "Broad Equity", "US", "NR", "USD", None, None),
        ("INS_014", "IE00B4L5Y983", "IWDA", "iShares Core MSCI World UCITS ETF", "ETF", "Broad Equity", "IE", "NR", "USD", None, None),
        ("INS_015", "OTC_FX_EURUSD", "EURUSD_3M", "EUR/USD 3M Forward Contract", "FX Forward", "Currency", "US", "NR", "USD", None, "2026-06-30"),
        ("INS_016", "OTC_IRS_USD5Y", "USD_IRS_5Y", "USD SOFR 5Y Interest Rate Swap", "IRS", "Rates", "US", "AA-", "USD", 4.10, "2031-03-31"),
        ("INS_017", "OTC_CDS_IG42", "CDX_IG42", "CDX North America IG Series 42 5Y", "CDS", "Credit", "US", "BBB+", "USD", 1.00, "2029-12-20"),
        ("INS_018", "US345370CX61", "F29", "Ford Motor Credit 6.80% Notes 2029", "Corporate Bond", "Consumer Discretionary", "US", "BB+", "USD", 6.80, "2029-11-07"),
    ]

    risk_weights = {
        "Sovereign Bond": 0.0,
        "Equity": 100.0,
        "Corporate Bond": 50.0,
        "ETF": 100.0,
        "FX Forward": 20.0,
        "IRS": 20.0,
        "CDS": 150.0,
    }

    active_accounts = [a for a in accounts if a[5] != "CLOSED"]
    positions: list[tuple[Any, ...]] = []
    pos_idx = 1

    for snapshot_date in ("2025-12-31", "2026-03-31"):
        for acc in active_accounts:
            acc_id = acc[0]
            acc_type = acc[3]
            # Deterministic slice of 2-3 instruments per account
            chosen_indices = rng.sample(range(len(instruments)), k=3 if acc_type in ("Custody", "Prime Brokerage") else 2)
            for idx in chosen_indices:
                ins = instruments[idx]
                ins_id = ins[0]
                asset_class = ins[4]
                qty = float(rng.randint(500, 25000))
                unit_price = rng.uniform(45.0, 520.0)
                mv = round(qty * unit_price, 2)
                pnl_factor = rng.uniform(-0.14, 0.24)
                cb = round(mv / (1.0 + pnl_factor), 2)
                upnl = round(mv - cb, 2)
                accrued = round(mv * (ins[9] or 0.0) / 100.0 * 0.25, 2) if asset_class in ("Sovereign Bond", "Corporate Bond") else 0.0
                rw = risk_weights[asset_class]
                if ins[7] == "BB+":
                    rw = 100.0
                rwa = round(abs(mv) * rw / 100.0, 2)
                var_99 = round(abs(mv) * rng.uniform(0.008, 0.042), 2)
                positions.append((
                    f"POS_{pos_idx:04d}",
                    snapshot_date,
                    acc_id,
                    ins_id,
                    qty,
                    mv,
                    cb,
                    upnl,
                    accrued,
                    rw,
                    rwa,
                    var_99,
                ))
                pos_idx += 1

    # Generate 110 transactions across Q4 2025 - Q1 2026
    transactions: list[tuple[Any, ...]] = []
    venues = ("XNYS", "XLON", "XEUR", "OTC_DESK")
    counterparties = (
        "5493006K8N7Y5Z4L1M22",
        "7LTWFZYICNSX8D621K86",
        "BFXS5XCH7N0Y05NIXW11",
        "J4CP7ZV0ZA2N7R3J1X99",
    )
    start_dt = date(2025, 10, 1)
    for txn_idx in range(1, 111):
        acc = accounts[rng.randrange(len(accounts) - 1)]  # avoid CLOSED account ACC_020 for recent trades
        ins = instruments[rng.randrange(len(instruments))]
        trade_dt = start_dt + timedelta(days=rng.randint(0, 180))
        settle_dt = trade_dt + timedelta(days=2)
        txn_type = rng.choices(
            ("BUY", "SELL", "DIVIDEND", "COUPON", "MARGIN_CALL", "FEE"),
            weights=(38, 32, 10, 10, 5, 5),
            k=1,
        )[0]
        qty = float(rng.randint(100, 15000))
        price = round(rng.uniform(40.0, 510.0), 2)
        if txn_type in ("DIVIDEND", "COUPON", "FEE"):
            gross = round(qty * rng.uniform(0.5, 4.0), 2)
        else:
            gross = round(qty * price, 2)
        commission = round(gross * rng.uniform(0.0002, 0.0012), 2) if txn_type in ("BUY", "SELL") else 0.0
        venue = "OTC_DESK" if ins[4] in ("FX Forward", "IRS", "CDS") else rng.choice(venues)
        cpty = rng.choice(counterparties)
        # AML flag more likely on high-value OTC or frozen/high-risk clients
        flag_aml = (
            (acc[0] in ("ACC_012", "ACC_018") and gross > 400000.0)
            or (venue == "OTC_DESK" and gross > 3800000.0)
        )
        transactions.append((
            f"TXN_{txn_idx:04d}",
            trade_dt.isoformat(),
            settle_dt.isoformat(),
            acc[0],
            ins[0],
            txn_type,
            qty,
            price,
            gross,
            commission,
            venue,
            cpty,
            flag_aml,
        ))

    # Financial & Regulatory Metrics per Legal Entity per Quarter
    quarters = (
        ("2025Q3", "2025-09-30"),
        ("2025Q4", "2025-12-31"),
        ("2026Q1", "2026-03-31"),
        ("2026Q2", "2026-06-30"),
    )
    entity_base = {
        "LE_US_01": (4.8e9, 420.0e9, 13.8, 128.0, 0.85, 13.4),
        "LE_EU_01": (3.6e9, 365.0e9, 14.5, 141.0, 1.42, 11.2),
        "LE_UK_01": (2.2e9, 210.0e9, 13.1, 118.0, 1.15, 12.1),
        "LE_CH_01": (1.7e9, 155.0e9, 16.2, 152.0, 0.48, 14.8),
        "LE_SG_01": (1.1e9, 98.0e9, 11.9, 104.5, 0.92, 12.9),  # LE_SG_01 LCR close to 100% regulatory threshold
    }
    financial_metrics: list[tuple[Any, ...]] = []
    met_idx = 1
    for q_idx, (q_label, q_end) in enumerate(quarters):
        for le in legal_entities:
            le_id = le[0]
            base_rev, base_assets, base_cet1, base_lcr, base_npl, base_roe = entity_base[le_id]
            rev = round(base_rev * (1.0 + 0.025 * q_idx + rng.uniform(-0.02, 0.03)), 2)
            ebitda = round(rev * rng.uniform(0.34, 0.42), 2)
            net_inc = round(ebitda * rng.uniform(0.58, 0.68), 2)
            assets = round(base_assets * (1.0 + 0.015 * q_idx), 2)
            debt = round(assets * rng.uniform(0.18, 0.26), 2)
            tier1 = round(assets * rng.uniform(0.055, 0.075), 2)
            cet1 = round(base_cet1 + rng.uniform(-0.35, 0.45), 2)
            lcr = round(base_lcr + rng.uniform(-3.0, 4.0), 2)
            npl = round(max(0.2, base_npl + rng.uniform(-0.12, 0.15)), 2)
            roe = round(base_roe + rng.uniform(-0.8, 0.9), 2)
            financial_metrics.append((
                f"MET_{met_idx:04d}",
                le_id,
                q_label,
                q_end,
                rev,
                ebitda,
                net_inc,
                assets,
                debt,
                tier1,
                cet1,
                lcr,
                npl,
                roe,
            ))
            met_idx += 1

    compliance_events = [
        ("EVT_0001", "2025-11-04", "CL_008", None, "KYC-EDD-02", "AML/BSA", "CRITICAL", "ESCALATED", 12450000.0, "Enhanced Due Diligence expired >90 days for offshore family office."),
        ("EVT_0002", "2025-11-18", "CL_012", "ACC_018", "AML-STR-01", "AML/BSA", "CRITICAL", "OPEN", 4850000.0, "Unusual rapid cross-border margin transfers flagged for SAR review."),
        ("EVT_0003", "2025-12-02", "CL_004", "ACC_006", "RISK-VAR-LIM", "Dodd-Frank", "HIGH", "REMEDIATED", 9200000.0, "Intraday 99% VaR utilization exceeded prime brokerage soft limit."),
        ("EVT_0004", "2025-12-19", "CL_006", None, "KYC-PER-01", "MiFID II", "MEDIUM", "OPEN", 0.0, "Annual beneficial ownership attestation pending renewal."),
        ("EVT_0005", "2026-01-08", "CL_007", "ACC_010", "AML-OTC-05", "AML/BSA", "HIGH", "ESCALATED", 5600000.0, "High-notional OTC FX forward structuring pattern detected."),
        ("EVT_0006", "2026-01-22", "CL_003", "ACC_005", "MIFID-SUIT-04", "MiFID II", "MEDIUM", "CLOSED", 1800000.0, "MiFID II derivatives appropriateness disclosure confirmed post-trade."),
        ("EVT_0007", "2026-02-03", "CL_004", "ACC_007", "MARGIN-CALL-03", "Dodd-Frank", "HIGH", "REMEDIATED", 6400000.0, "Initial margin shortfall cured within T+1 collateral window."),
        ("EVT_0008", "2026-02-17", "CL_001", "ACC_002", "BASEL-CONC-02", "Basel III", "LOW", "CLOSED", 3100000.0, "Single-name sovereign concentration advisory noted."),
        ("EVT_0009", "2026-03-04", "CL_012", None, "SANCTION-SCR-01", "AML/BSA", "CRITICAL", "ESCALATED", 5000000.0, "Account frozen pending beneficial owner sanctions screening."),
        ("EVT_0010", "2026-03-11", "CL_009", "ACC_014", "MIFID-BESTEX-02", "MiFID II", "LOW", "CLOSED", 750000.0, "Best-execution benchmark variance review completed."),
        ("EVT_0011", "2026-03-19", "CL_007", "ACC_011", "RISK-CDS-04", "Basel III", "MEDIUM", "OPEN", 4150000.0, "Counterparty credit valuation adjustment (CVA) threshold watch."),
        ("EVT_0012", "2026-03-27", "CL_008", "ACC_012", "KYC-FROZEN-01", "AML/BSA", "CRITICAL", "OPEN", 11900000.0, "Outbound custody settlement blocked while KYC status is EXPIRED."),
    ]

    return SeedDataset(
        dim_legal_entity=legal_entities,
        dim_client=clients,
        dim_account=accounts,
        dim_instrument=instruments,
        fact_positions=positions,
        fact_transactions=transactions,
        fact_financial_metrics=financial_metrics,
        fact_compliance_events=compliance_events,
    )
