
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ==================================================
# INVESTGUARD AI
# PHASE 11: STREAMLIT DASHBOARD
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
DATA_DIR = BASE_DIR / "data"
BULK_DIR = RESULTS_DIR / "bulk"

st.set_page_config(
    page_title="InvestGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# 1. APPLICATION STYLING
# ==================================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.22);
    border-radius: 12px;
    padding: 16px;
}

[data-testid="stMetricLabel"] {
    font-size: 14px;
}

[data-testid="stSidebar"] {
    border-right: 1px solid rgba(128,128,128,0.15);
}

h1 {
    letter-spacing: -1px;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# 2. LOAD DATA
# ==================================================

@st.cache_data(ttl=300)
def read_csv(filename):

    path = RESULTS_DIR / filename

    if not path.exists():
        raise FileNotFoundError(str(path))

    return pd.read_csv(path)


try:

    latest = read_csv(
        "latest_company_metrics.csv"
    )

    panel = read_csv(
        "financial_panel_dataset.csv"
    )

    iqi = read_csv(
        "investment_quality_scores.csv"
    )

    peers = read_csv(
        "latest_peer_comparisons.csv"
    )

    anomalies = read_csv(
        "anomaly_detection_results.csv"
    )

    iqi_details = read_csv(
        "iqi_component_details.csv"
    )

    sensitivity = read_csv(
        "iqi_weight_sensitivity.csv"
    )

    model_summary = read_csv(
        "anomaly_model_summary.csv"
    )

    master = pd.read_csv(
        DATA_DIR / "company_master.csv"
    )

except Exception as e:

    st.error(
        f"Required dataset unavailable: {e}"
    )

    st.stop()


for frame in [latest, panel, iqi, peers, anomalies]:

    if "Fiscal_Period" in frame.columns:

        frame["Fiscal_Period"] = (
            pd.to_datetime(
                frame["Fiscal_Period"],
                errors="coerce"
            ).dt.strftime("%Y-%m-%d")
        )


# ==================================================
# 3. UTILITIES
# ==================================================

def valid(value):

    try:
        return math.isfinite(float(value))

    except (TypeError, ValueError):
        return False


def fmt(value, suffix="", decimals=2):

    if not valid(value):
        return "N/A"

    return f"{float(value):,.{decimals}f}{suffix}"


def label(text):

    return str(text).replace("_", " ")


def select_row(frame, ticker, period=None):

    selected = frame[
        frame["Ticker"] == ticker
    ]

    if period is not None:

        if "Fiscal_Period" in selected.columns:

            selected = selected[
                selected["Fiscal_Period"] == period
            ]

    if selected.empty:
        return {}

    return selected.iloc[0].to_dict()


def show_table(frame):

    if frame.empty:

        st.info("No eligible data available.")

    else:

        st.dataframe(
            frame,
            use_container_width=True,
            hide_index=True
        )


def show_metric_grid(row, metrics, columns=3):

    cols = st.columns(columns)

    for i, (field, title, suffix) in enumerate(metrics):

        with cols[i % columns]:

            st.metric(
                title,
                fmt(row.get(field), suffix)
            )


def bar_colour(score):

    if not valid(score):
        return "#999999"

    if score >= 75:
        return "#16A34A"

    if score >= 60:
        return "#2563EB"

    if score >= 45:
        return "#D97706"

    return "#DC2626"


@st.cache_data(ttl=300)
def load_flags(ticker):

    safe = (
        ticker.replace("/", "_")
        .replace("\\", "_")
    )

    path = BULK_DIR / f"{safe}_flags.csv"

    if not path.exists():
        return None

    try:

        return pd.read_csv(path)

    except pd.errors.EmptyDataError:

        return pd.DataFrame()


def trend_chart(
    historical,
    fields,
    title,
    y_label
):

    available = [

        field for field in fields

        if field in historical.columns

    ]

    if not available:

        st.info("Historical data unavailable.")

        return

    chart = historical[
        ["Fiscal_Period"] + available
    ].copy()

    for field in available:

        chart[field] = pd.to_numeric(
            chart[field],
            errors="coerce"
        )

    chart = chart.melt(

        id_vars="Fiscal_Period",

        var_name="Metric",

        value_name="Value"

    ).dropna(subset=["Value"])

    if chart.empty:

        st.info("No usable historical observations.")

        return

    chart["Metric"] = chart["Metric"].map(label)

    fig = px.line(

        chart,

        x="Fiscal_Period",

        y="Value",

        color="Metric",

        markers=True,

        title=title

    )

    fig.update_layout(

        height=350,

        xaxis_title="Financial period",

        yaxis_title=y_label,

        legend_title_text=""

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==================================================
# 4. SIDEBAR
# ==================================================

st.sidebar.title("🛡️ InvestGuard AI")

st.sidebar.caption(
    "Financial Statement Analysis & "
    "Forensic Accounting"
)

st.sidebar.markdown("---")

page = st.sidebar.radio(

    "Navigation",

    [

        "Market Screener",

        "Company Overview",

        "Financial Analysis",

        "Forensic Intelligence",

        "Industry Benchmarking",

        "Machine Learning",

        "AI Financial Analyst",

        "Methodology & Data"

    ]

)

industries = sorted(
    master["industry_group"]
    .dropna()
    .unique()
)

industry = st.sidebar.selectbox(

    "Select industry",

    industries,

    index=(
        industries.index("IT & Technology")
        if "IT & Technology" in industries
        else 0
    )

)

industry_master = master[

    master["industry_group"] == industry

].copy()

ticker_options = (
    industry_master["ticker"].tolist()
)

company_names = dict(

    zip(

        master["ticker"],

        master["company_name"]

    )

)

ticker = st.sidebar.selectbox(

    "Select company",

    ticker_options,

    index=(
        ticker_options.index("INFY.NS")
        if "INFY.NS" in ticker_options
        else 0
    ),

    format_func=lambda x:

        f"{company_names.get(x, x)} ({x})"

)

st.sidebar.markdown("---")

if st.sidebar.button(
    "Reload local datasets",
    use_container_width=True
):

    st.cache_data.clear()
    st.rerun()

st.sidebar.caption(

    "Research and educational screening tool. "
    "Not a recommendation to buy or sell securities."

)

# ==================================================
# 5. SELECTED COMPANY DATA
# ==================================================

company = select_row(latest, ticker)

period = company.get("Fiscal_Period")

quality = select_row(iqi, ticker, period)

anomaly = select_row(anomalies, ticker, period)

historical = panel[

    panel["Ticker"] == ticker

].sort_values("Fiscal_Period")

company_peers = peers[

    (peers["Ticker"] == ticker)

    &

    (peers["Fiscal_Period"] == period)

].copy()

flags = load_flags(ticker)

component_details = iqi_details[

    iqi_details["Ticker"] == ticker

].copy()

# ==================================================
# 6. MARKET SCREENER
# ==================================================

if page == "Market Screener":

    st.title("InvestGuard AI")

    st.caption(

        "Financial intelligence, forensic screening "
        "and peer-based analysis for retail investors"

    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Companies",
        latest["Ticker"].nunique()
    )

    b.metric(
        "Industries",
        latest["Industry"].nunique()
    )

    c.metric(
        "Company-year observations",
        len(panel)
    )

    d.metric(
        "Companies with IQI",
        iqi["IQI"].notna().sum()
    )

    st.divider()

    st.subheader("Financial Quality Screener")

    search = st.text_input(
        "Search company or ticker"
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        selected_industries = st.multiselect(

            "Industries",

            industries,

            default=industries

        )

    with c2:

        minimum_iqi = st.slider(

            "Minimum IQI",

            0, 100, 0

        )

    with c3:

        minimum_drs = st.slider(

            "Minimum data reliability",

            0, 100, 0

        )

    anomaly_only = st.checkbox(
        "Show only ML-flagged companies"
    )

    include_unscored = st.checkbox(
        "Include companies with unavailable IQI",
        value=True
    )

    screen = iqi[

        iqi["Industry"].isin(
            selected_industries
        )

    ].copy()

    score_mask = screen["IQI"].ge(
        minimum_iqi
    )

    if include_unscored:

        score_mask = (
            score_mask
            | screen["IQI"].isna()
        )

    screen = screen[
        score_mask
        & screen["DRS"].ge(minimum_drs)
    ]

    if search:

        screen = screen[

            screen["Company_Name"]

            .astype(str)

            .str.contains(
                search,
                case=False,
                regex=False
            )

            |

            screen["Ticker"]

            .astype(str)

            .str.contains(
                search,
                case=False,
                regex=False
            )

        ]

    if anomaly_only:

        screen = screen[

            screen["Anomaly_Status"]
            == "Flagged"

        ]

    screen = screen.sort_values(

        "IQI",

        ascending=False,

        na_position="last"

    )

    columns = [

        "Company_Name",

        "Ticker",

        "Industry",

        "IQI",

        "DRS",

        "Quality_Classification",

        "Anomaly_Status",

        "Red_Flag_Count"

    ]

    st.write(
        f"Companies matching filters: {len(screen)}"
    )

    show_table(
        screen[columns].round(2)
    )

    st.download_button(

        "Download screener results",

        screen.to_csv(index=False),

        file_name="InvestGuard_Screener.csv",

        mime="text/csv"

    )

    st.subheader(
        "Industry-level financial quality"
    )

    industry_scores = (

        iqi.groupby("Industry")

        .agg(

            Average_IQI=("IQI", "mean"),

            Companies=("IQI", "count")

        )

        .reset_index()

        .sort_values("Average_IQI")

    )

    fig = px.bar(

        industry_scores,

        x="Average_IQI",

        y="Industry",

        orientation="h",

        color="Average_IQI",

        color_continuous_scale="Blues",

        range_x=[0, 100]

    )

    fig.update_layout(
        height=450,
        coloraxis_showscale=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(

        "IQI rankings reflect our proposed financial "
        "screening methodology, not expected returns."

    )


# ==================================================
# 7. COMPANY OVERVIEW
# ==================================================

elif page == "Company Overview":

    st.title(
        company_names.get(ticker, ticker)
    )

    st.caption(
        f"{ticker} | {industry} | "
        f"Financial period: {period}"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Investment Quality Index",
        fmt(quality.get("IQI"), "/100")
    )

    b.metric(
        "Data Reliability Score",
        fmt(quality.get("DRS"), "/100")
    )

    c.metric(
        "Industry rank",
        fmt(
            quality.get("Industry_Rank"),
            decimals=0
        )
    )

    d.metric(
        "Forensic flags",
        fmt(
            quality.get("Red_Flag_Count"),
            decimals=0
        )
    )

    st.write(

        "**Financial classification:**",

        quality.get(
            "Quality_Classification",
            "Unavailable"
        )

    )

    st.write(

        "**Data classification:**",

        quality.get(
            "Reliability_Classification",
            "Unavailable"
        )

    )

    st.write(

        "**Anomaly status:**",

        quality.get(
            "Anomaly_Status",
            "Unavailable"
        )

    )

    st.divider()

    st.subheader("IQI Component Analysis")

    component_weights = {

        "Earnings_Quality": 25,

        "Cash_Flow_Quality": 20,

        "Financial_Stability": 20,

        "Forensic_Integrity": 20,

        "Operating_Performance": 10,

        "Valuation": 5

    }

    for component, weight in component_weights.items():

        value = quality.get(component)

        st.write(

            f"**{label(component)}** "

            f"({weight}% weight) — "

            f"{fmt(value, '/100')}"

        )

        if valid(value):

            st.progress(

                max(
                    0.0,
                    min(1.0, float(value) / 100)
                )

            )

        else:

            st.caption(
                "Insufficient component data"
            )

    st.caption(

        "Available IQI component weight: "

        + fmt(

            quality.get(
                "IQI_Weight_Coverage_Pct"
            ),

            "%"

        )

    )

    with st.expander(
        "View underlying IQI submetric calculations"
    ):

        show_table(
            component_details.round(2)
        )

    st.divider()

    st.subheader("Key Financial Indicators")

    show_metric_grid(

        company,

        [

            ("ROE_Pct", "ROE", "%"),

            ("ROCE_Pct", "ROCE", "%"),

            ("ROIC_Pct", "ROIC", "%"),

            ("CFO_PAT", "CFO / Profit", "x"),

            ("Debt_Equity", "Debt / Equity", "x"),

            ("Current_Ratio", "Current ratio", "x"),

            ("Operating_Margin_Pct",
             "Operating margin", "%"),

            ("Revenue_CAGR_3Y_Pct",
             "Revenue CAGR", "%"),

            ("FCF_Margin_Pct",
             "Free cash flow margin", "%")

        ]

    )

    st.divider()

    st.subheader("Market Valuation")

    st.caption(

        f"Market price date: "

        f"{company.get('Price_Date', 'Unavailable')}"

    )

    if company.get("Valuation_Status") == (
        "Verified currency alignment"
    ):

        show_metric_grid(

            company,

            [

                ("PE", "Annual P/E", "x"),

                ("PB", "P/B", "x"),

                ("EV_EBITDA_Proxy",
                 "EV / EBITDA proxy", "x"),

                ("Price_Sales",
                 "Price / Sales", "x"),

                ("Earnings_Yield_Pct",
                 "Earnings yield", "%"),

                ("FCF_Yield_Pct",
                 "Free cash flow yield", "%")

            ]

        )

    else:

        st.warning(

            "Valuation unavailable or "

            "currency alignment not verified."

        )

    st.caption(

        "Valuation metrics use the latest annual "
        "financial statements and recorded market prices."

    )

    st.subheader("Financial Warnings")

    if flags is None:

        st.warning(
            "Forensic warning file unavailable."
        )

    elif flags.empty:

        st.info(

            "No warnings triggered by the "

            "current screening rules."

        )

    else:

        for _, flag in flags.iterrows():

            message = (

                f"{flag.get('Flag', 'Warning')} — "

                f"{flag.get('Interpretation', '')}"

            )

            if flag.get("Severity") == "High":

                st.error(message)

            else:

                st.warning(message)


# ==================================================
# 8. FINANCIAL ANALYSIS
# ==================================================

elif page == "Financial Analysis":

    st.title("Financial Statement Analysis")

    st.caption(
        company_names.get(ticker, ticker)
    )

    tabs = st.tabs([

        "Profitability",

        "Growth",

        "Liquidity & Leverage",

        "Cash Flow",

        "Working Capital",

        "Modified DuPont",

        "All Ratios"

    ])

    with tabs[0]:

        show_metric_grid(

            company,

            [

                ("Gross_Margin_Pct",
                 "Gross margin", "%"),

                ("EBITDA_Margin_Pct",
                 "EBITDA margin", "%"),

                ("Net_Profit_Margin_Pct",
                 "Net margin", "%"),

                ("ROE_Pct", "ROE", "%"),

                ("ROCE_Pct", "ROCE", "%"),

                ("ROIC_Pct", "ROIC", "%")

            ]

        )

        trend_chart(

            historical,

            ["ROE_Pct", "ROCE_Pct", "ROIC_Pct"],

            "Historical returns on capital",

            "Return (%)"

        )

        trend_chart(

            historical,

            [

                "Gross_Margin_Pct",

                "Operating_Margin_Pct",

                "Net_Profit_Margin_Pct"

            ],

            "Historical profit margins",

            "Margin (%)"

        )

    with tabs[1]:

        show_metric_grid(

            company,

            [

                ("Revenue_Growth_Pct",
                 "Revenue growth", "%"),

                ("PAT_Growth_Pct",
                 "Profit growth", "%"),

                ("CFO_Growth_Pct",
                 "Operating cash flow growth", "%")

            ]

        )

        trend_chart(

            historical,

            [

                "Revenue_Growth_Pct",

                "PAT_Growth_Pct",

                "CFO_Growth_Pct"

            ],

            "Growth and earnings divergence",

            "Growth (%)"

        )

        currency = company.get(
            "Financial_Currency"
        )

        st.caption(
            f"Statement currency: {currency}"
        )

        trend_chart(

            historical,

            [

                "Raw_Revenue",

                "Raw_PAT",

                "Raw_CFO"

            ],

            "Historical financial performance",

            "Reported currency units"

        )

    with tabs[2]:

        show_metric_grid(

            company,

            [

                ("Current_Ratio",
                 "Current ratio", "x"),

                ("Quick_Ratio",
                 "Quick ratio", "x"),

                ("Debt_Equity",
                 "Debt / Equity", "x"),

                ("Interest_Coverage",
                 "Interest coverage", "x"),

                ("Net_Debt_EBITDA",
                 "Net debt / EBITDA", "x"),

                ("CFO_Debt",
                 "CFO / Debt", "x")

            ]

        )

        trend_chart(

            historical,

            ["Current_Ratio", "Quick_Ratio"],

            "Liquidity trends",

            "Ratio"

        )

        trend_chart(

            historical,

            ["Debt_Equity", "Net_Debt_EBITDA"],

            "Leverage trends",

            "Ratio"

        )

    with tabs[3]:

        show_metric_grid(

            company,

            [

                ("CFO_PAT",
                 "CFO / PAT", "x"),

                ("FCF_PAT",
                 "FCF / PAT", "x"),

                ("Accruals_Assets_Pct",
                 "Accruals / Assets", "%"),

                ("Capex_Coverage",
                 "Capex coverage", "x"),

                ("CFO_Margin_Pct",
                 "CFO margin", "%"),

                ("FCF_Margin_Pct",
                 "FCF margin", "%")

            ]

        )

        trend_chart(

            historical,

            ["Raw_PAT", "Raw_CFO", "Raw_FCF"],

            "Profit versus cash generation",

            "Reported currency units"

        )

        trend_chart(

            historical,

            ["CFO_PAT", "FCF_PAT"],

            "Historical cash conversion",

            "Ratio"

        )

    with tabs[4]:

        show_metric_grid(

            company,

            [

                ("DSO_Days",
                 "Receivables days", " days"),

                ("DIO_Days",
                 "Inventory days", " days"),

                ("DPO_Days",
                 "Payables days", " days"),

                ("CCC_Days",
                 "Cash conversion cycle", " days"),

                ("Inventory_Turnover",
                 "Inventory turnover", "x"),

                ("Receivables_Turnover",
                 "Receivables turnover", "x")

            ]

        )

        trend_chart(

            historical,

            ["DSO_Days", "DIO_Days",
             "DPO_Days", "CCC_Days"],

            "Working capital efficiency",

            "Days"

        )

        st.caption(

            "DPO uses cost of goods sold as a "

            "proxy for purchases. Missing inventory "

            "values are not assumed to be zero."

        )

    with tabs[5]:

        st.subheader(
            "Five-factor Modified DuPont Analysis"
        )

        st.latex(

            r"ROE = "

            r"\frac{PAT}{PBT}"

            r"\times\frac{PBT}{EBIT}"

            r"\times\frac{EBIT}{Sales}"

            r"\times\frac{Sales}{Assets}"

            r"\times\frac{Assets}{Equity}"

        )

        factors = [

            ("Tax_Burden",
             "Tax burden", "x"),

            ("Interest_Burden",
             "Interest burden", "x"),

            ("EBIT_Margin_Pct",
             "EBIT margin", "%"),

            ("Asset_Turnover",
             "Asset turnover", "x"),

            ("Equity_Multiplier",
             "Equity multiplier", "x")

        ]

        show_metric_grid(
            company,
            factors,
            columns=5
        )

        a, b, c = st.columns(3)

        a.metric(

            "Direct ROE",

            fmt(company.get("ROE_Pct"), "%")

        )

        b.metric(

            "DuPont ROE",

            fmt(company.get("DuPont_ROE_Pct"), "%")

        )

        c.metric(

            "Reconciliation",

            fmt(

                company.get(
                    "DuPont_Reconciliation"
                ),

                " pp",

                4

            )

        )

        reconciliation = company.get(
            "DuPont_Reconciliation"
        )

        if valid(reconciliation):

            if abs(float(reconciliation)) <= 0.01:

                st.success(
                    "DuPont reconciliation passed."
                )

            else:

                st.warning(
                    "DuPont reconciliation requires review."
                )

        trend_chart(

            historical,

            ["ROE_Pct", "DuPont_ROE_Pct"],

            "Historical ROE reconciliation",

            "ROE (%)"

        )

    with tabs[6]:

        st.subheader(
            "Complete historical financial dataset"
        )

        show_table(
            historical.round(4)
        )

        st.download_button(

            "Download company financial data",

            historical.to_csv(index=False),

            file_name=f"{ticker}_Financials.csv",

            mime="text/csv"

        )


# ==================================================
# 9. FORENSIC INTELLIGENCE
# ==================================================

elif page == "Forensic Intelligence":

    st.title("Forensic Intelligence Centre")

    st.caption(
        company_names.get(ticker, ticker)
    )

    beneish = company.get(
        "Beneish_M_Score"
    )

    altman = company.get(
        "Altman_Z_Double_Prime"
    )

    piotroski = company.get(
        "Piotroski_F_Score"
    )

    if valid(piotroski):

        piotroski_text = fmt(
            piotroski, "/9", 0
        )

    else:

        minimum = company.get(
            "Piotroski_Minimum_Score"
        )

        maximum = company.get(
            "Piotroski_Maximum_Score"
        )

        if valid(minimum) and valid(maximum):

            piotroski_text = (

                f"{int(minimum)}–"

                f"{int(maximum)}/9"

            )

        else:

            piotroski_text = "N/A"

    a, b, c = st.columns(3)

    a.metric(
        "Beneish M-Score",
        fmt(beneish)
    )

    b.metric(
        "Altman Z″-Score",
        fmt(altman)
    )

    c.metric(
        "Piotroski F-Score",
        piotroski_text
    )

    tabs = st.tabs([

        "Beneish",

        "Altman",

        "Piotroski",

        "Forensic Red Flags"

    ])

    with tabs[0]:

        st.subheader(
            "Earnings Manipulation Screening"
        )

        st.write(

            company.get(

                "Beneish_Status",

                "Unavailable"

            )

        )

        st.write(

            "Available components:",

            fmt(

                company.get(
                    "Beneish_Components"
                ),

                "/8",

                0

            )

        )

        if valid(beneish):

            if beneish > -2.22:

                st.warning(

                    "Score exceeds the selected "

                    "manipulation screening cutoff."

                )

            else:

                st.info(

                    "Score is below the selected "

                    "screening cutoff."

                )

        trend_chart(

            historical,

            ["Beneish_M_Score"],

            "Historical Beneish M-Score",

            "M-Score"

        )

        st.caption(

            "Cutoff: -2.22. A screening result "

            "does not establish or rule out fraud. "

            "Disclosed accounting proxies may be used."

        )

    with tabs[1]:

        st.subheader(
            "Financial Distress Screening"
        )

        st.write(

            company.get(

                "Altman_Status",

                "Unavailable"

            )

        )

        st.markdown("""

| Z″-Score | Screening zone |
|---|---|
| Below 1.10 | Distress zone |
| 1.10–2.60 | Grey zone |
| Above 2.60 | Safe zone |

""")

        trend_chart(

            historical,

            ["Altman_Z_Double_Prime"],

            "Historical financial distress score",

            "Z″-Score"

        )

        st.caption(

            "Conventional thresholds are not calibrated "

            "default probabilities for Indian companies."

        )

    with tabs[2]:

        st.subheader(
            "Fundamental Financial Strength"
        )

        st.metric(

            "Available signals",

            fmt(

                company.get(
                    "Piotroski_Available_Signals"
                ),

                "/9",

                0

            )

        )

        st.write(

            company.get(
                "Piotroski_Status",
                "Unavailable"
            )

        )

        trend_chart(

            historical,

            [

                "Piotroski_Minimum_Score",

                "Piotroski_Maximum_Score"

            ],

            "Historical possible score range",

            "F-Score points"

        )

        st.caption(

            "Incomplete scores are shown as ranges. "

            "Missing signals are not assumed to fail."

        )

    with tabs[3]:

        if flags is None:

            st.warning(
                "Forensic warning file unavailable."
            )

        elif flags.empty:

            st.info(

                "No flags were triggered "

                "under the existing rules."

            )

        else:

            for _, flag in flags.iterrows():

                if flag.get("Severity") == "High":

                    st.error(
                        flag.get("Flag", "Warning")
                    )

                else:

                    st.warning(
                        flag.get("Flag", "Warning")
                    )

                st.write(
                    flag.get("Interpretation", "")
                )

            show_table(flags)


# ==================================================
# 10. INDUSTRY BENCHMARKING
# ==================================================

elif page == "Industry Benchmarking":

    st.title("Industry Benchmarking")

    st.caption(

        f"{company_names.get(ticker, ticker)} "

        f"| {industry}"

    )

    selected_metrics = [

        "ROE_Pct",

        "ROCE_Pct",

        "ROIC_Pct",

        "Operating_Margin_Pct",

        "Revenue_CAGR_3Y_Pct",

        "CFO_Margin_Pct"

    ]

    comparison = company_peers[

        company_peers["Metric"].isin(
            selected_metrics
        )

    ].copy()

    if not comparison.empty:

        chart_data = comparison[[

            "Metric",

            "Company_Value",

            "Industry_Median"

        ]].melt(

            id_vars="Metric",

            var_name="Series",

            value_name="Value"

        )

        chart_data["Metric"] = (
            chart_data["Metric"].map(label)
        )

        fig = px.bar(

            chart_data,

            x="Metric",

            y="Value",

            color="Series",

            barmode="group",

            title="Company vs Industry Median"

        )

        fig.update_layout(

            height=450,

            yaxis_title="Percentage (%)",

            xaxis_title=""

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    st.subheader(
        "Relative Financial Performance"
    )

    directional = company_peers.dropna(

        subset=["Performance_Percentile"]

    ).copy()

    if not directional.empty:

        directional = directional.sort_values(
            "Performance_Percentile"
        )

        fig = px.bar(

            directional,

            x="Performance_Percentile",

            y="Metric",

            orientation="h",

            color="Performance_Percentile",

            color_continuous_scale="RdYlGn",

            range_x=[0, 100]

        )

        fig.add_vline(

            x=50,

            line_dash="dash"

        )

        fig.update_layout(

            height=max(
                400,
                len(directional) * 24
            ),

            coloraxis_showscale=False

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    columns = [

        "Metric",

        "Company_Value",

        "Industry_Median",

        "Industry_Q25",

        "Industry_Q75",

        "Performance_Percentile",

        "Peer_Count",

        "Relative_Status"

    ]

    show_table(
        company_peers[columns].round(3)
    )

    st.caption(

        "Peer percentiles exclude the selected company. "

        "Industry summary statistics include the "

        "eligible cohort. Cohorts are aligned by the "

        "calendar year of fiscal year-end."

    )


# ==================================================
# 11. MACHINE LEARNING
# ==================================================

elif page == "Machine Learning":

    st.title("Financial Anomaly Detection")

    st.caption(

        "Industry-specific Isolation Forest"

    )

    a, b, c = st.columns(3)

    a.metric(
        "Models trained",
        len(model_summary)
    )

    b.metric(
        "Companies assessed",
        anomalies["Ticker"].nunique()
    )

    flagged_count = (

        anomalies["Is_Anomaly"]

        .astype(str)

        .str.lower()

        .isin(["true", "1", "yes"])

        .sum()

    )

    c.metric(

        "Companies flagged",

        int(flagged_count)

    )

    st.subheader(
        company_names.get(ticker, ticker)
    )

    if not anomaly:

        st.warning(

            "No eligible anomaly model "

            "assessment for this company."

        )

    else:

        score = anomaly.get(
            "Anomaly_Percentile"
        )

        a, b = st.columns(2)

        a.metric(

            "Anomaly percentile",

            fmt(score, "/100")

        )

        b.metric(

            "Peer group size",

            fmt(
                anomaly.get("Peer_Count"),
                decimals=0
            )

        )

        is_flagged = str(

            anomaly.get("Is_Anomaly")

        ).lower() in ["true", "1", "yes"]

        if is_flagged:

            st.warning(

                "Financial profile flagged as unusual."

            )

        else:

            st.info(

                "Not flagged by the current model."

            )

        try:

            details = json.loads(

                anomaly.get("Details", "{}")

            )

        except (TypeError, ValueError):

            details = {}

        unusual = pd.DataFrame(

            details.get(

                "top_unusual_features",

                []

            )

        )

        st.subheader(
            "Most unusual observed financial metrics"
        )

        if not unusual.empty:

            fig = px.bar(

                unusual,

                x="robust_deviation",

                y="feature",

                orientation="h",

                color="robust_deviation",

                color_continuous_scale="RdBu"

            )

            fig.update_layout(

                height=350,

                xaxis_title="Robust peer deviation"

            )

            st.plotly_chart(

                fig,

                use_container_width=True

            )

            show_table(
                unusual.round(3)
            )

        st.caption(

            "These deviations are descriptive peer "

            "comparisons, not causal model attributions."

        )

        with st.expander("Model diagnostics"):

            st.json(details)

    st.subheader(
        "Industry anomaly distribution"
    )

    sector_anomalies = anomalies[

        anomalies["Industry"] == industry

    ].copy()

    if not sector_anomalies.empty:

        fig = px.bar(

            sector_anomalies.sort_values(
                "Anomaly_Percentile",
                ascending=False
            ),

            x="Ticker",

            y="Anomaly_Percentile",

            color="Is_Anomaly",

            range_y=[0, 100]

        )

        fig.update_layout(height=450)

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    with st.expander(
        "Model training summary"
    ):

        show_table(
            model_summary.round(2)
        )

    st.info(

        "Isolation Forest detects unusual financial "

        "profiles. Anomaly percentiles are not fraud "

        "probabilities. Models are exploratory "

        "and assessed in-sample."

    )


# ==================================================
# 12. AI FINANCIAL ANALYST
# ==================================================


elif page == "AI Financial Analyst":

    st.title("AI Financial Analyst")

    st.caption(
        "Explainable rule-based financial expert system"
    )

    st.info(
        "This analyst combines financial screening rules, "
        "forensic accounting, industry benchmarks and "
        "machine learning signals. No external generative "
        "AI service is required."
    )

    report_path = (
        RESULTS_DIR / "rule_based_ai_reports.json"
    )

    @st.cache_data(ttl=300)
    def load_expert_reports():

        with report_path.open(
            "r", encoding="utf-8"
        ) as file:

            return json.load(file)

    try:

        reports = load_expert_reports()

    except Exception as e:

        st.error(
            f"Expert system reports unavailable: {e}"
        )

        st.stop()

    report = reports.get(ticker)

    if report is None:

        st.warning(
            "No expert assessment is available "
            "for this company."
        )

        st.stop()

    if str(report.get("Fiscal_Period")) != str(period):

        st.warning(
            "The expert assessment and current financial "
            "dataset refer to different reporting periods. "
            "Regenerate the expert reports."
        )

        st.stop()

    st.header(
        report.get("Company_Name", ticker)
    )

    st.caption(
        f"{ticker} | "
        f"{report.get('Industry', '')} | "
        f"Financial period: {report.get('Fiscal_Period')}"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Investment Quality Index",
        fmt(report.get("IQI"), "/100")
    )

    b.metric(
        "Data Reliability Score",
        fmt(report.get("DRS"), "/100")
    )

    c.metric(
        "Financial strengths",
        report.get("Strengths", 0)
    )

    d.metric(
        "High-priority findings",
        report.get("High_Priority_Findings", 0)
    )

    st.divider()

    st.subheader("Executive Financial Assessment")

    st.write(
        report.get("Summary", "")
    )

    findings = report.get("Findings", [])

    high = [
        item for item in findings
        if item.get("Severity") == "High"
    ]

    review = [
        item for item in findings
        if item.get("Severity") == "Review"
    ]

    strengths = [
        item for item in findings
        if item.get("Severity") == "Strength"
    ]

    tabs = st.tabs([

        "Priority Concerns",

        "Review Findings",

        "Financial Strengths",

        "Investigation Plan",

        "Evidence & Audit Trail"

    ])

    def render_finding(finding):

        severity = finding.get("Severity")

        title = finding.get("Title", "")

        if severity == "High":

            st.error(title)

        elif severity == "Review":

            st.warning(title)

        else:

            st.success(title)

        st.caption(
            f"Rule: {finding.get('Rule_ID')} | "
            f"Category: {finding.get('Category')}"
        )

        st.write(
            finding.get("Interpretation", "")
        )

        evidence = finding.get("Evidence", {})

        if evidence:

            evidence_frame = pd.DataFrame({

                "Financial Evidence": list(evidence.keys()),

                "Observed Value": list(evidence.values())

            })

            st.dataframe(

                evidence_frame,

                hide_index=True,

                use_container_width=True

            )

        st.markdown("**Suggested investigation**")

        st.write(
            finding.get("Investigation", "")
        )

        st.divider()

    with tabs[0]:

        if not high:

            st.info(
                "No high-priority rule was triggered "
                "by the available financial inputs."
            )

        for finding in high:

            render_finding(finding)

    with tabs[1]:

        if not review:

            st.info(
                "No additional review findings."
            )

        for finding in review:

            render_finding(finding)

    with tabs[2]:

        if not strengths:

            st.info(
                "No strength rule was triggered."
            )

        for finding in strengths:

            render_finding(finding)

    with tabs[3]:

        st.subheader(
            "Retail Investor Investigation Checklist"
        )

        priorities = report.get(
            "Investigation_Priorities", []
        )

        if priorities:

            for index, action in enumerate(
                priorities
            ):

                st.checkbox(

                    action,

                    key=f"investigation_{ticker}_{index}"

                )

        else:

            st.info(
                "No specific investigation priority "
                "was triggered by the current rules."
            )

        st.caption(
            "These are due-diligence suggestions, "
            "not investment recommendations."
        )

    with tabs[4]:

        st.subheader(
            "Transparent Financial Reasoning"
        )

        if findings:

            audit = pd.DataFrame(findings)

            columns = [

                "Rule_ID",

                "Category",

                "Severity",

                "Title",

                "Interpretation"

            ]

            st.dataframe(

                audit[columns],

                hide_index=True,

                use_container_width=True

            )

        with st.expander(
            "Complete structured expert assessment"
        ):

            st.json(report)

    st.divider()

    st.subheader("Download Analyst Report")

    report_lines = [

        "INVESTGUARD AI",

        "RULE-BASED FINANCIAL EXPERT ASSESSMENT",

        "",

        f"Company: {report.get('Company_Name')}",

        f"Ticker: {ticker}",

        f"Industry: {report.get('Industry')}",

        f"Financial period: {report.get('Fiscal_Period')}",

        "",

        "EXECUTIVE ASSESSMENT",

        report.get("Summary", ""),

        ""

    ]

    for finding in findings:

        report_lines.extend([

            f"{finding.get('Severity')} | "
            f"{finding.get('Title')}",

            f"Rule: {finding.get('Rule_ID')}",

            finding.get("Interpretation", ""),

            "Financial evidence:"

        ])

        for name, value in finding.get(
            "Evidence", {}
        ).items():

            report_lines.append(
                f"  {name}: {value}"
            )

        report_lines.extend([

            "Investigation: " +

            finding.get("Investigation", ""),

            ""

        ])

    report_lines.append("LIMITATIONS")

    report_lines.extend(
        report.get("Limitations", [])
    )

    report_text = "\n".join(report_lines)

    c1, c2 = st.columns(2)

    c1.download_button(

        "Download analyst report",

        data=report_text,

        file_name=f"{ticker}_Expert_Assessment.txt",

        mime="text/plain",

        use_container_width=True

    )

    c2.download_button(

        "Download structured evidence",

        data=json.dumps(

            report,

            indent=2,

            ensure_ascii=False

        ),

        file_name=f"{ticker}_Expert_Evidence.json",

        mime="application/json",

        use_container_width=True

    )

    with st.expander(
        "Expert system methodology and limitations"
    ):

        st.markdown(
            "The analyst uses an explicit financial "
            "knowledge base and conditional inference "
            "rules. Multiple signals are combined to "
            "produce company-specific interpretations."
        )

        for limitation in report.get(
            "Limitations", []
        ):

            st.write("- " + limitation)

        st.write(
            "**Method:**",
            report.get("Method")
        )

        st.write(
            "**Engine version:**",
            report.get("Version")
        )

        st.write(
            "**Generated at:**",
            report.get("Generated_At")
        )

        st.write(
            "**External API calls:**",
            report.get("External_API_Calls", 0)
        )

        st.caption(
            "This is a deterministic expert system, "
            "not a large language model."
        )

# ==================================================
# METHODOLOGY AND DATA
# ==================================================

elif page == "Methodology & Data":

    st.title("Methodology & Data Quality")

    st.subheader("Analytical Architecture")

    st.markdown("""

1. Dynamic financial data retrieval
2. Currency normalisation
3. Financial ratio calculation
4. Automatic threshold screening
5. Forensic accounting models
6. Industry-specific Isolation Forest
7. Peer benchmarking
8. Investment Quality Index
9. Data Reliability Score
10. Rule-based expert system interpretation

""")

    st.subheader(
        "Investment Quality Index Methodology"
    )

    weights = pd.DataFrame({

        "Component": [

            "Earnings Quality",

            "Cash Flow Quality",

            "Financial Stability",

            "Forensic Integrity",

            "Operating Performance",

            "Valuation"

        ],

        "Weight": [25, 20, 20, 20, 10, 5]

    })

    fig = px.pie(

        weights,

        names="Component",

        values="Weight",

        hole=0.55

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader(
        "Data Reliability Score"
    )

    st.markdown("""

| Dimension | Weight |
|---|---:|
| Financial screening completeness | 30% |
| Historical coverage | 20% |
| Forensic model completeness | 20% |
| Snapshot freshness | 15% |
| Currency alignment | 10% |
| DuPont reconciliation | 5% |

""")

    st.caption(

        "DRS measures completeness and internal "

        "consistency, not independently audited accuracy."

    )

    st.subheader(
        "IQI Weight Sensitivity"
    )

    company_sensitivity = sensitivity[

        sensitivity["Ticker"] == ticker

    ].copy()

    if not company_sensitivity.empty:

        fig = px.bar(

            company_sensitivity,

            x="Scenario",

            y="IQI",

            color="Scenario",

            range_y=[0, 100]

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

        show_table(
            company_sensitivity.round(2)
        )

    st.subheader(
        "Selected Company Data Provenance"
    )

    provenance = pd.DataFrame({

        "Field": [

            "Financial data source",

            "Financial period",

            "Financial reporting currency",

            "Market price date",

            "Currency conversion status",

            "Snapshot fetched at",

            "Stale data at collection"

        ],

        "Value": [

            "Yahoo Finance",

            str(period),

            str(company.get(
                "Financial_Currency"
            )),

            str(company.get(
                "Price_Date"
            )),

            str(company.get(
                "Valuation_Status"
            )),

            str(company.get(
                "Source_Fetched_At"
            )),

            str(company.get(
                "Stale_Data"
            ))

        ]

    })

    show_table(provenance)

    st.subheader("Important Limitations")

    st.markdown("""

- Financial data originates from a third-party provider.
- Screening thresholds and IQI weights are proposed
  research assumptions.
- Financial scores are not stock-return forecasts.
- Accounting proxies may affect forensic model scores.
- Missing observations can reduce analytical coverage.
- Industry anomaly detection is exploratory.
- Historical comparisons are not point-in-time backtests.
- Market values reflect the recorded snapshot date.
- No screening result establishes the presence
  or absence of fraud.

""")

# ==================================================
# 14. APPLICATION FOOTER
# ==================================================

st.divider()

st.caption(

    "InvestGuard AI | FSAFA Working with AI Project | "

    "IIM Ranchi | Academic Prototype"

)

st.caption(

    "For financial research and educational use. "

    "Not a recommendation to buy or sell securities."

)
