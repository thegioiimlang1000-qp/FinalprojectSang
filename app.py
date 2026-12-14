"""
Nestlé MILO SEA | Smart Demand & Inventory Portal (Yogyakarta, Indonesia)

Run:  streamlit run app.py

Data (first one found is used):
  1. milo_sea_50skus.csv             flat file: sales/inventory log + SKU attributes
  2. Milo_SEA_Data_Dictionary.xlsx   sheets SKU_Master + Sales_Inventory_Log

Optional AI model: milo_demand_model.pkl -> dict {"model", "features", "sku_mapping"}
If it is missing or cannot be loaded, the app falls back to a moving-average baseline.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import Bounds, LinearConstraint, milp

try:
    import joblib
except ImportError:
    joblib = None
try:
    import shap
except ImportError:
    shap = None

# ----------------------------------------------------------------------------
# 0. Config & look
# ----------------------------------------------------------------------------
DATA_CSV = "milo_sea_50skus.csv"
DATA_XLSX = "Milo_SEA_Data_Dictionary.xlsx"
MODEL_PKL = "milo_demand_model.pkl"
HORIZON = 7

RENAME = {
    "SKU_Name": "Product_Name",
    "Selling_Price_IDR": "Selling_Price",
    "Unit_Cost_IDR": "Unit_Cost",
    "Actual_Selling_Price_IDR": "Actual_Price",
}
REQUIRED = ["Date", "SKU_ID", "Units_Sold", "Closing_Stock", "Selling_Price", "Unit_Cost"]
# Used only when the data has no pack-size columns: (units per carton, MOQ in cartons)
CARTON_DEFAULTS = {"UHT Liquid": (36, 5), "Powder": (24, 3), "Sachet": (24, 4), "Cereal": (12, 3)}
PANDAS_MONTH_END = "ME" if tuple(int(x) for x in pd.__version__.split(".")[:2]) >= (2, 2) else "M"

GREEN, RED, AMBER, BLUE = "#00A650", "#DC2626", "#F59E0B", "#2563EB"
PALETTE = [GREEN, BLUE, AMBER, "#7C3AED", "#14B8A6", "#EF4444", "#64748B"]
ALERT_COLORS = {"🚨 LOW STOCK": RED, "⚠️ OVERSTOCK": AMBER, "✅ SAFE": GREEN}

st.set_page_config(page_title="MILO SEA | Demand & Inventory", page_icon="🟢", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1450px;}
html, body, [class*="css"] {font-size: 16px;}
.hero {background: linear-gradient(120deg,#005E33 0%,#00A650 100%); border-radius: 20px;
       padding: 28px 34px; margin-bottom: 20px; box-shadow: 0 6px 18px rgba(0,94,51,.25);}
.hero-title {color:#fff; font-size: 2.1rem; font-weight: 800; line-height: 1.2;}
.hero-sub {color:#E6F6EC; font-size: 1.05rem; margin-top: 6px;}
.pill {display:inline-block; background: rgba(255,255,255,.2); color:#fff; border-radius: 999px;
       padding: 5px 14px; margin: 14px 8px 0 0; font-size: .9rem; font-weight: 600;}
.kpi {border-radius: 18px; padding: 18px 22px; height: 100%; border: 1px solid rgba(0,0,0,.05);}
.kpi .label {font-size: .95rem; font-weight: 700; letter-spacing: .2px;}
.kpi .value {font-size: 2.3rem; font-weight: 800; line-height: 1.2; margin: 4px 0;}
.kpi .sub {font-size: .9rem; opacity: .85;}
.kpi.green {background:#E3F5EA; color:#0A4A27;}  .kpi.blue {background:#E4EEFC; color:#0E3A75;}
.kpi.red {background:#FDE8E8; color:#7F1313;}    .kpi.amber {background:#FFF1D6; color:#6F4300;}
.section-title {font-size: 1.25rem; font-weight: 800; margin: 6px 0 2px 0;}
button[data-baseweb="tab"] {font-size: 1.02rem; font-weight: 700; padding: 12px 18px;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(0,0,0,.08);}
</style>
""",
    unsafe_allow_html=True,
)


def style_fig(fig, height=430, unified=False):
    """One consistent, readable chart style."""
    fig.update_layout(
        height=height,
        font=dict(size=14),
        margin=dict(l=10, r=10, t=70, b=10),
        title=dict(font=dict(size=19), x=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        hovermode="x unified" if unified else "closest",
        colorway=PALETTE,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(0,0,0,.08)")
    return fig


def fmt_idr(x):
    if abs(x) >= 1e9:
        return f"IDR {x / 1e9:,.2f} B"
    if abs(x) >= 1e6:
        return f"IDR {x / 1e6:,.1f} M"
    return f"IDR {x:,.0f}"


def kpi(label, value, sub, tone):
    st.markdown(
        f'<div class="kpi {tone}"><div class="label">{label}</div><div class="value">{value}</div>'
        f'<div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


COLS = {
    "SKU_ID": st.column_config.TextColumn("SKU"),
    "Product_Name": st.column_config.TextColumn("Product", width="large"),
    "Category": st.column_config.TextColumn("Category"),
    "Closing_Stock": st.column_config.NumberColumn("Stock (units)", format="%d"),
    "Reorder_Point": st.column_config.NumberColumn("Reorder point", format="%.0f"),
    "Pred_Daily_Demand": st.column_config.NumberColumn("Demand / day", format="%.1f"),
    "Pred_7d_Demand": st.column_config.NumberColumn("Next 7 days", format="%d"),
    "Rolling_Mean_7d": st.column_config.NumberColumn("Last 7d avg", format="%.1f"),
    "Days_of_Stock_Left": st.column_config.ProgressColumn("Days of cover", min_value=0, max_value=60, format="%.0f d"),
    "Overstock_Days": st.column_config.NumberColumn("Overstock limit (d)", format="%d"),
    "Stock_Alert": st.column_config.TextColumn("Status"),
    "Excess_Units": st.column_config.NumberColumn("Excess units", format="%d"),
    "Recommended_Cartons": st.column_config.NumberColumn("Cartons", format="%d"),
    "Recommended_Qty": st.column_config.NumberColumn("Units", format="%d"),
    "Ideal_Restock_Qty": st.column_config.NumberColumn("Units needed", format="%d"),
    "Order_Cost_IDR": st.column_config.NumberColumn("Cost (IDR)", format="%,d"),
    "Expected_Profit_IDR": st.column_config.NumberColumn("Profit (IDR)", format="%,d"),
}


# ----------------------------------------------------------------------------
# 1. Data & model loading
# ----------------------------------------------------------------------------
@st.cache_data
def load_data():
    """Returns (df, source, notes)."""
    notes = []
    if Path(DATA_CSV).exists():
        raw, source = pd.read_csv(DATA_CSV), DATA_CSV
    elif Path(DATA_XLSX).exists():
        log = pd.read_excel(DATA_XLSX, sheet_name="Sales_Inventory_Log")
        master = pd.read_excel(DATA_XLSX, sheet_name="SKU_Master")
        raw, source = log.merge(master, on="SKU_ID", how="left"), DATA_XLSX
    else:
        return None, None, []

    df = raw.rename(columns=RENAME).copy()
    if any(c not in df.columns for c in REQUIRED):
        return df, source, notes

    df["Date"] = pd.to_datetime(df["Date"])
    if "Product_Name" not in df.columns:
        df["Product_Name"] = df["SKU_ID"]
    if "Category" not in df.columns:
        df["Category"] = "Unknown"
        notes.append("Column 'Category' not found, set to 'Unknown'.")
    if "Lead_Time_Days" not in df.columns:
        df["Lead_Time_Days"] = 3
        notes.append("Column 'Lead_Time_Days' not found, assumed 3 days.")

    # Pack sizes: needed to order in whole cartons
    missing_pack = [c for c in ("Units_Per_Carton", "MOQ_Cartons") if c not in df.columns]
    if missing_pack:
        filled = False
        if Path(DATA_XLSX).exists():
            try:
                m = pd.read_excel(DATA_XLSX, sheet_name="SKU_Master")[["SKU_ID"] + missing_pack]
                ids = df[["SKU_ID"]].drop_duplicates().merge(m, on="SKU_ID", how="left")
                if ids[missing_pack].notna().all().all():
                    df = df.merge(m, on="SKU_ID", how="left")
                    filled = True
                    notes.append(f"Pack sizes ({', '.join(missing_pack)}) were taken from SKU_Master in {DATA_XLSX}.")
            except Exception:
                pass
        if not filled:
            if "Units_Per_Carton" in missing_pack:
                df["Units_Per_Carton"] = df["Category"].map(lambda c: CARTON_DEFAULTS.get(c, (1, 1))[0])
            if "MOQ_Cartons" in missing_pack:
                df["MOQ_Cartons"] = df["Category"].map(lambda c: CARTON_DEFAULTS.get(c, (1, 1))[1])
            notes.append(
                "Your data has no Units_Per_Carton / MOQ_Cartons, so ASSUMED pack sizes by category are used "
                "(UHT 36/5, Powder 24/3, Sachet 24/4, Cereal 12/3 = units per carton / MOQ cartons). "
                "Add the real columns to the CSV to replace them."
            )

    # Flags
    if "Is_Promo" not in df.columns:
        df["Is_Promo"] = df["Promo_Flag"].astype(str).str.upper().eq("Y").astype(int) if "Promo_Flag" in df.columns else 0
    df["Event_Flag"] = df["Event_Flag"].fillna("None").astype(str) if "Event_Flag" in df.columns else "None"
    if "Is_Peak_Event" not in df.columns:
        df["Is_Peak_Event"] = (df["Event_Flag"] != "None").astype(int)

    # Prices, demand, stockout handling
    if "Actual_Price" not in df.columns:
        disc = df["Promo_Discount_Pct"] if "Promo_Discount_Pct" in df.columns else 0
        df["Actual_Price"] = df["Selling_Price"] * (1 - disc)
    if "True_Demand" in df.columns:
        df["Demand"], df["Stockout_Flag"] = df["True_Demand"], 0
    else:
        df["Demand"] = df["Units_Sold"]
        if "Stockout_Flag" not in df.columns:
            df["Stockout_Flag"] = (df["Closing_Stock"] <= 0).astype(int)
    df["Revenue"] = df["Units_Sold"] * df["Actual_Price"]
    df["Profit"] = df["Units_Sold"] * (df["Actual_Price"] - df["Unit_Cost"])
    return df, source, notes


@st.cache_resource
def load_model():
    """(artifact, error). Never raises, so a broken pickle cannot crash the app."""
    if joblib is None or not Path(MODEL_PKL).exists():
        return None, None
    try:
        return joblib.load(MODEL_PKL), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


@st.cache_resource
def load_explainer():
    art, _ = load_model()
    if art is None or shap is None:
        return None
    try:
        return shap.TreeExplainer(art["model"])
    except Exception:
        return None


df, data_source, load_notes = load_data()
if df is None:
    st.error(f"No data found. Put `{DATA_CSV}` or `{DATA_XLSX}` in the same folder as app.py.")
    st.stop()
missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    st.error(f"Your data is missing required columns: {missing}")
    st.stop()

artifact, model_error = load_model()
explainer = load_explainer()
using_ai_model = artifact is not None

# ----------------------------------------------------------------------------
# 2. Base tables
# ----------------------------------------------------------------------------
latest_date = df["Date"].max()
attrs = (
    df.sort_values("Date").groupby("SKU_ID").last()
    [["Product_Name", "Category", "Selling_Price", "Unit_Cost", "Units_Per_Carton", "MOQ_Cartons", "Lead_Time_Days"]]
    .reset_index()
)
attrs["Unit_Profit"] = attrs["Selling_Price"] - attrs["Unit_Cost"]

daily = df.groupby(["Date", "SKU_ID"], as_index=False).agg(
    Units_Sold=("Units_Sold", "sum"), Demand=("Demand", "sum"), Closing_Stock=("Closing_Stock", "sum"),
    Stockout=("Stockout_Flag", "max"), Is_Promo=("Is_Promo", "max"), Is_Peak_Event=("Is_Peak_Event", "max"),
    Event_Flag=("Event_Flag", "first"), Revenue=("Revenue", "sum"), Profit=("Profit", "sum"),
)
daily = daily.merge(attrs[["SKU_ID", "Product_Name", "Category"]], on="SKU_ID", how="left")
valid_daily = daily[daily["Stockout"] == 0]  # stockout days understate true demand

# ----------------------------------------------------------------------------
# 3. Sidebar
# ----------------------------------------------------------------------------
st.sidebar.markdown("## ⚙️ Controls")
all_categories = sorted(attrs["Category"].dropna().unique())
with st.sidebar.expander("🔎 Filter", expanded=True):
    selected_category = st.multiselect("Product category", options=all_categories, default=all_categories)
with st.sidebar.expander("🔮 What-if (next 7 days)", expanded=True):
    sim_promo = st.checkbox("Promotion / discount", value=False)
    sim_peak = st.checkbox("Peak event (back-to-school, payday, Ramadan)", value=False)
    if not using_ai_model:
        promo_uplift = st.number_input("Assumed promo uplift (x)", 1.0, 3.0, 1.20, 0.05)
        peak_uplift = st.number_input("Assumed peak-event uplift (x)", 1.0, 3.0, 1.30, 0.05)
    else:
        promo_uplift = peak_uplift = 1.0
with st.sidebar.expander("🚦 Alert rules", expanded=False):
    safety_days = st.number_input("Safety stock (days)", 0, 14, 2)
    overstock_days_general = st.number_input("Overstock limit (days)", 5, 120, 30)
    overstock_days_uht = st.number_input("Overstock limit, UHT liquid (days)", 5, 120, 21)
with st.sidebar.expander("💰 Restock budget", expanded=True):
    budget_idr = st.number_input("Available capital (IDR)", min_value=1_000_000, max_value=500_000_000,
                                 value=10_000_000, step=1_000_000)


# ----------------------------------------------------------------------------
# 4. Forecasting (next 7 days, day by day)
# ----------------------------------------------------------------------------
def baseline_forecast(skus):
    rows, cut = [], latest_date - pd.Timedelta(days=14)
    for sku in skus:
        s_all = daily[daily["SKU_ID"] == sku]
        s = valid_daily[valid_daily["SKU_ID"] == sku]
        recent = s[s["Date"] > cut]
        if recent.empty:
            recent = s_all[s_all["Date"] > cut]
        normal = recent[recent["Is_Promo"] == 0]
        base = (normal if len(normal) else recent)["Demand"].mean()
        base = 0.0 if pd.isna(base) else float(base)
        dow = {}
        if s["Date"].nunique() >= 28:
            overall = s["Demand"].mean()
            if overall > 0:
                dow = (s.groupby(s["Date"].dt.dayofweek)["Demand"].mean() / overall).to_dict()
        for k in range(1, HORIZON + 1):
            d = latest_date + pd.Timedelta(days=k)
            val = base * dow.get(d.dayofweek, 1.0) * (promo_uplift if sim_promo else 1.0) * (peak_uplift if sim_peak else 1.0)
            rows.append({"SKU_ID": sku, "Date": d, "Pred": max(0.0, val)})
    return pd.DataFrame(rows), None, []


def model_forecast(skus):
    model, features, sku_mapping = artifact["model"], artifact["features"], artifact["sku_mapping"]
    r7 = valid_daily[valid_daily["Date"] > latest_date - pd.Timedelta(days=7)].groupby("SKU_ID")["Demand"].mean()
    r14 = valid_daily[valid_daily["Date"] > latest_date - pd.Timedelta(days=14)].groupby("SKU_ID")["Demand"].mean()
    base = attrs[attrs["SKU_ID"].isin(skus)].assign(
        Rolling_Mean_7d=lambda x: x["SKU_ID"].map(r7).fillna(0),
        Rolling_Mean_14d=lambda x: x["SKU_ID"].map(r14).fillna(0),
        SKU_Code=lambda x: x["SKU_ID"].map(sku_mapping).fillna(-1),
    )
    calendar = ["DayOfWeek", "DayOfMonth", "Month", "Is_Weekend", "Is_Promo", "Is_Peak_Event"]
    gaps = [f for f in features if f not in set(base.columns) | set(calendar)]

    frames, first_X = [], None
    for k in range(1, HORIZON + 1):
        d = latest_date + pd.Timedelta(days=k)
        # one assign() call instead of many single-column inserts
        X = base.assign(DayOfWeek=d.dayofweek, DayOfMonth=d.day, Month=d.month, Is_Weekend=int(d.dayofweek >= 5),
                        Is_Promo=int(sim_promo), Is_Peak_Event=int(sim_peak))
        Xf = X.set_index("SKU_ID").reindex(columns=features, fill_value=0).astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            pred = np.maximum(0.0, model.predict(Xf))
        frames.append(pd.DataFrame({"SKU_ID": Xf.index, "Date": d, "Pred": pred}))
        if k == 1:
            first_X = Xf
    return pd.concat(frames, ignore_index=True), first_X, gaps


all_skus = attrs["SKU_ID"].tolist()
shap_X, feature_gaps = None, []
if using_ai_model:
    try:
        forecast, shap_X, feature_gaps = model_forecast(all_skus)
    except Exception as exc:
        st.warning(f"The AI model could not run ({exc}). Using the moving-average baseline instead.")
        using_ai_model = False
        forecast, shap_X, feature_gaps = baseline_forecast(all_skus)
else:
    forecast, shap_X, feature_gaps = baseline_forecast(all_skus)

# ----------------------------------------------------------------------------
# 5. Inventory rules
# ----------------------------------------------------------------------------
latest_stock = daily.loc[daily["Date"] == latest_date, ["SKU_ID", "Closing_Stock"]]
snap = attrs.merge(latest_stock, on="SKU_ID", how="left").fillna({"Closing_Stock": 0})
snap = snap.merge(forecast.groupby("SKU_ID")["Pred"].sum().rename("Pred_7d_Raw"), on="SKU_ID", how="left").fillna({"Pred_7d_Raw": 0})
snap["Pred_Daily_Demand"] = snap["Pred_7d_Raw"] / HORIZON
snap["Pred_7d_Demand"] = np.ceil(snap["Pred_7d_Raw"] - 1e-9).astype(int)
for n in (7, 14):
    snap[f"Rolling_Mean_{n}d"] = snap["SKU_ID"].map(
        valid_daily[valid_daily["Date"] > latest_date - pd.Timedelta(days=n)].groupby("SKU_ID")["Demand"].mean()
    ).fillna(0)

snap["Reorder_Point"] = snap["Pred_Daily_Demand"] * (snap["Lead_Time_Days"] + safety_days)
snap["Overstock_Days"] = np.where(snap["Category"] == "UHT Liquid", overstock_days_uht, overstock_days_general)
pos = snap["Pred_Daily_Demand"] > 0
snap["Days_of_Stock_Left"] = np.where(pos, snap["Closing_Stock"] / snap["Pred_Daily_Demand"].where(pos), np.nan)
is_low = (snap["Closing_Stock"] <= 0) | (snap["Closing_Stock"] < snap["Reorder_Point"])
is_over = snap["Closing_Stock"] > snap["Pred_Daily_Demand"] * snap["Overstock_Days"]
snap["Stock_Alert"] = np.select([is_low, is_over], ["🚨 LOW STOCK", "⚠️ OVERSTOCK"], default="✅ SAFE")
snap["Ideal_Restock_Qty"] = np.ceil(
    np.maximum(0, snap["Pred_7d_Raw"] + snap["Pred_Daily_Demand"] * safety_days - snap["Closing_Stock"])
).astype(int)

filtered_daily = daily[daily["Category"].isin(selected_category)]
filtered_snap = snap[snap["Category"].isin(selected_category)].copy()

# ----------------------------------------------------------------------------
# 6. Header, KPIs, what needs attention
# ----------------------------------------------------------------------------
engine = "AI model" if using_ai_model else "Moving-average baseline"
st.markdown(
    f"""<div class="hero">
  <div class="hero-title">🟢 Nestlé MILO SEA · Smart Demand &amp; Inventory</div>
  <div class="hero-sub">Know what will sell next week, what to reorder now, and where cash is stuck in stock.</div>
  <span class="pill">📍 Yogyakarta, Indonesia</span>
  <span class="pill">📅 Data up to {latest_date:%d %b %Y}</span>
  <span class="pill">📦 {len(filtered_snap)} SKUs</span>
  <span class="pill">🤖 {engine}</span>
</div>""",
    unsafe_allow_html=True,
)

n_total = max(1, len(filtered_snap))
n_low = int((filtered_snap["Stock_Alert"] == "🚨 LOW STOCK").sum())
n_over = int((filtered_snap["Stock_Alert"] == "⚠️ OVERSTOCK").sum())
n_safe = n_total - n_low - n_over

k1, k2, k3, k4 = st.columns(4)
with k1:
    kpi("Historical revenue", fmt_idr(filtered_daily["Revenue"].sum()), f"{daily['Date'].nunique()} days of history", "green")
with k2:
    kpi("Forecast: next 7 days", f"{int(filtered_snap['Pred_7d_Demand'].sum()):,} units", "expected sales volume", "blue")
with k3:
    kpi("🚨 Low stock", f"{n_low} SKUs", f"{n_low / n_total:.0%} of SKUs · reorder now", "red")
with k4:
    kpi("⚠️ Overstock", f"{n_over} SKUs", f"{n_over / n_total:.0%} of SKUs · {n_safe} are healthy", "amber")
st.write("")

# Data notes: one place instead of several captions
notes = list(load_notes)
if model_error:
    notes.append(f"Could not load `{MODEL_PKL}` ({model_error}); using the moving-average forecast. Check requirements.txt.")
elif not using_ai_model:
    notes.append("No trained model loaded; forecasts use a weekday-adjusted moving average.")
if feature_gaps:
    notes.append(f"The AI model expects features that are not in your data and were set to 0: {feature_gaps}. Forecasts may be off.")
if daily["Date"].nunique() < 56:
    notes.append(f"Only {daily['Date'].nunique()} days of history: forecasts need at least 8 weeks (ideally 1+ year).")
if n_low / n_total > 0.7:
    notes.append("Most SKUs are flagged LOW STOCK. Check that Closing_Stock and Units_Sold use the same unit "
                 "(units vs cartons) and that Lead_Time_Days is realistic.")
if notes:
    with st.expander(f"ℹ️ Data notes ({len(notes)})", expanded=any("LOW STOCK" in n or "expects" in n for n in notes)):
        for n in notes:
            st.markdown(f"- {n}")

st.markdown('<div class="section-title">What needs attention</div>', unsafe_allow_html=True)
pa, pb = st.columns(2)
with pa:
    with st.container(border=True):
        st.markdown("**🚨 Order now: running out first**")
        low = filtered_snap[filtered_snap["Stock_Alert"] == "🚨 LOW STOCK"].sort_values("Days_of_Stock_Left").head(6)
        if low.empty:
            st.success("No SKU is below its reorder point.")
        else:
            st.dataframe(low[["Product_Name", "Closing_Stock", "Reorder_Point", "Days_of_Stock_Left"]],
                         column_config=COLS, hide_index=True, width="stretch")
with pb:
    with st.container(border=True):
        st.markdown("**⚠️ Too much stock: cash tied up**")
        over = filtered_snap[filtered_snap["Stock_Alert"] == "⚠️ OVERSTOCK"].assign(
            Excess_Units=lambda d: (d["Closing_Stock"] - d["Pred_Daily_Demand"] * d["Overstock_Days"]).round()
        ).sort_values("Excess_Units", ascending=False).head(6)
        if over.empty:
            st.success("No SKU is above its overstock limit.")
        else:
            st.dataframe(over[["Product_Name", "Closing_Stock", "Excess_Units", "Days_of_Stock_Left"]],
                         column_config=COLS, hide_index=True, width="stretch")
st.write("")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["📊 Sales", "🤖 Forecast", "📦 Inventory", "💰 Restock plan", "🏆 ABC", "🎯 Promo impact"]
)

# ----------------------------------------------------------------------------
# TAB 1: Sales
# ----------------------------------------------------------------------------
with tab1:
    st.subheader("Sales trend & category performance")
    granularity = st.radio("View by", ["Daily", "Weekly", "Monthly"], index=1, horizontal=True)
    freq_map = {"Daily": "D", "Weekly": "W", "Monthly": PANDAS_MONTH_END}
    trend = (
        filtered_daily.set_index("Date")
        .groupby([pd.Grouper(freq=freq_map[granularity]), "Category"])["Units_Sold"].sum().reset_index()
    )
    fig = px.line(trend, x="Date", y="Units_Sold", color="Category",
                  markers=trend["Date"].nunique() <= 60, title=f"{granularity} units sold by category")
    fig.update_traces(line=dict(width=3))
    st.plotly_chart(style_fig(fig, 440, unified=True), width="stretch")

    ca, cb = st.columns(2)
    with ca:
        top = filtered_daily.groupby("Product_Name")["Units_Sold"].sum().nlargest(10).reset_index()
        fig = px.bar(top, x="Units_Sold", y="Product_Name", orientation="h", title="Top 10 best-sellers (units)",
                     color_discrete_sequence=[GREEN])
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, yaxis_title=None, xaxis_title=None)
        st.plotly_chart(style_fig(fig, 460), width="stretch")
    with cb:
        share = filtered_daily.groupby("Category")["Revenue"].sum().reset_index()
        fig = px.pie(share, names="Category", values="Revenue", hole=0.55, title="Revenue share by format",
                     color_discrete_sequence=PALETTE)
        fig.update_traces(textinfo="label+percent", textfont_size=14)
        st.plotly_chart(style_fig(fig, 460), width="stretch")

# ----------------------------------------------------------------------------
# TAB 2: Forecast
# ----------------------------------------------------------------------------
with tab2:
    st.subheader("7-day demand forecast")
    options = (filtered_snap["SKU_ID"] + " - " + filtered_snap["Product_Name"]).tolist()
    if not options:
        st.info("No SKUs match the current filter.")
    else:
        selected = st.selectbox("Choose a product", options)
        sku_id = selected.split(" - ")[0]
        row = filtered_snap[filtered_snap["SKU_ID"] == sku_id].iloc[0]

        hist = daily[daily["SKU_ID"] == sku_id].tail(42)
        fc = forecast[forecast["SKU_ID"] == sku_id]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["Date"], y=hist["Units_Sold"], mode="lines+markers", name="Actual",
                                 line=dict(color=BLUE, width=3)))
        fig.add_trace(go.Scatter(x=fc["Date"], y=fc["Pred"], mode="lines+markers", name="Forecast",
                                 line=dict(color=GREEN, width=3, dash="dash")))
        fig.update_layout(title=f"{row['Product_Name']}: actual vs next 7 days", yaxis_title="Units per day")
        st.plotly_chart(style_fig(fig, 420, unified=True), width="stretch")

        pct = (row["Pred_Daily_Demand"] - row["Rolling_Mean_14d"]) / max(1.0, row["Rolling_Mean_14d"]) * 100
        direction = f"rise {pct:.1f}%" if pct > 3 else (f"fall {abs(pct):.1f}%" if pct < -3 else "stay stable")
        drivers = []
        if explainer is not None and shap_X is not None and sku_id in shap_X.index:
            labels = {"Is_Promo": "Active promotion", "Is_Peak_Event": "Peak season / event", "Is_Weekend": "Weekend shopping",
                      "Rolling_Mean_7d": "Recent 7-day momentum", "Month": "Seasonality"}
            vals = np.array(explainer.shap_values(shap_X.loc[[sku_id]])).reshape(-1)
            cutoff = max(0.1, 0.05 * row["Pred_Daily_Demand"])
            for feat, val in zip(shap_X.columns, vals):
                if feat in labels and abs(val) >= cutoff:
                    drivers.append(f"**{labels[feat]}** ({'+' if val > 0 else ''}{val:.1f} units/day)")
        else:
            if sim_promo:
                drivers.append("**Promotion simulation**")
            if sim_peak:
                drivers.append("**Peak-event simulation**")
        st.info(
            f"💡 **{row['Product_Name']}** is forecast to sell **{row['Pred_Daily_Demand']:.1f} units/day** "
            f"(**{row['Pred_7d_Demand']:.0f} units** over 7 days), expected to **{direction}** versus its 14-day average. "
            f"**Main drivers:** {', '.join(drivers) if drivers else 'normal baseline demand'}."
        )

    st.dataframe(filtered_snap[["SKU_ID", "Product_Name", "Category", "Rolling_Mean_7d", "Pred_Daily_Demand", "Pred_7d_Demand"]],
                 column_config=COLS, width="stretch", hide_index=True)

# ----------------------------------------------------------------------------
# TAB 3: Inventory
# ----------------------------------------------------------------------------
with tab3:
    st.subheader("Inventory status")
    st.caption(f"🚨 Low = stock below daily demand × (lead time + {safety_days} safety days).  "
               f"⚠️ Overstock = more than {overstock_days_general} days of demand ({overstock_days_uht} for UHT liquid).")
    statuses = list(ALERT_COLORS)
    pick = st.multiselect("Show", statuses, default=statuses)
    view = filtered_snap[filtered_snap["Stock_Alert"].isin(pick)]
    st.dataframe(view[["SKU_ID", "Product_Name", "Category", "Closing_Stock", "Reorder_Point", "Pred_Daily_Demand",
                       "Days_of_Stock_Left", "Overstock_Days", "Stock_Alert"]],
                 column_config=COLS, width="stretch", hide_index=True)
    chart = view.assign(Days=view["Days_of_Stock_Left"].fillna(90).clip(upper=90)).sort_values("Days")
    if len(chart):
        fig = px.bar(chart, x="Days", y="SKU_ID", color="Stock_Alert", orientation="h",
                     title="Days of stock left (capped at 90)", color_discrete_map=ALERT_COLORS,
                     height=max(420, 22 * len(chart) + 120))
        fig.update_layout(yaxis_title=None, xaxis_title="Days")
        st.plotly_chart(style_fig(fig, max(420, 22 * len(chart) + 120)), width="stretch")

# ----------------------------------------------------------------------------
# TAB 4: Restock plan (integer knapsack)
# ----------------------------------------------------------------------------
with tab4:
    st.subheader(f"Profit-maximising restock plan · budget {budget_idr:,.0f} IDR")
    st.caption("Picks whole cartons per SKU to maximise total profit within the budget. Each SKU is capped at its "
               "7-day need + safety stock − current stock, and must reach its MOQ if ordered. Change the budget in the sidebar.")
    need = filtered_snap.copy()
    need["Cartons_Max"] = np.floor(need["Ideal_Restock_Qty"] / need["Units_Per_Carton"]).astype(int)
    eligible = need[(need["Cartons_Max"] >= need["MOQ_Cartons"]) & (need["Cartons_Max"] > 0)].reset_index(drop=True)
    skipped = int((need["Ideal_Restock_Qty"] > 0).sum() - len(eligible))

    if eligible.empty:
        st.success("No SKU currently needs restocking at or above its MOQ.")
    else:
        n = len(eligible)
        carton_cost = (eligible["Unit_Cost"] * eligible["Units_Per_Carton"]).to_numpy(float)
        carton_profit = (eligible["Unit_Profit"] * eligible["Units_Per_Carton"]).to_numpy(float)
        mx, moq = eligible["Cartons_Max"].to_numpy(float), eligible["MOQ_Cartons"].to_numpy(float)
        c = np.concatenate([-carton_profit, np.zeros(n)])
        cons = [
            LinearConstraint(np.concatenate([carton_cost, np.zeros(n)]).reshape(1, -1), -np.inf, budget_idr),
            LinearConstraint(np.hstack([np.eye(n), -np.diag(mx)]), -np.inf, 0),
            LinearConstraint(np.hstack([np.eye(n), -np.diag(moq)]), 0, np.inf),
        ]
        res = milp(c, constraints=cons, integrality=np.ones(2 * n),
                   bounds=Bounds(np.zeros(2 * n), np.concatenate([mx, np.ones(n)])), options={"time_limit": 20})
        if not res.success or res.x is None:
            st.error(f"The optimizer could not find a plan: {res.message}")
        else:
            eligible["Recommended_Cartons"] = np.round(res.x[:n]).astype(int)
            eligible["Recommended_Qty"] = eligible["Recommended_Cartons"] * eligible["Units_Per_Carton"]
            eligible["Order_Cost_IDR"] = eligible["Recommended_Cartons"] * carton_cost
            eligible["Expected_Profit_IDR"] = eligible["Recommended_Cartons"] * carton_profit
            approved = eligible[eligible["Recommended_Cartons"] > 0].sort_values("Expected_Profit_IDR", ascending=False)
            spent = approved["Order_Cost_IDR"].sum()

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Capital allocated", fmt_idr(spent), border=True)
            m2.metric("Budget used", f"{spent / budget_idr:.0%}", border=True)
            m3.metric("Expected profit", f"+{fmt_idr(approved['Expected_Profit_IDR'].sum())}", border=True)
            m4.metric("SKUs to order", f"{len(approved)} of {n}", border=True)

            cols = ["SKU_ID", "Product_Name", "Stock_Alert", "Closing_Stock", "Ideal_Restock_Qty", "Recommended_Cartons",
                    "Recommended_Qty", "Order_Cost_IDR", "Expected_Profit_IDR"]
            st.dataframe(approved[cols], column_config=COLS, width="stretch", hide_index=True)
            st.download_button("⬇️ Download plan (CSV)", approved[cols].to_csv(index=False).encode("utf-8"),
                               file_name="restock_plan.csv", mime="text/csv")
            if len(approved):
                fig = px.bar(approved, x="Expected_Profit_IDR", y="Product_Name", orientation="h",
                             title="Expected profit by SKU in the plan", color_discrete_sequence=[GREEN])
                fig.update_layout(yaxis={"categoryorder": "total ascending"}, yaxis_title=None, xaxis_title="IDR")
                st.plotly_chart(style_fig(fig, max(360, 36 * len(approved) + 120)), width="stretch")
    if skipped > 0:
        st.caption(f"{skipped} SKU(s) need stock but the need is below one MOQ, so they cannot be ordered this cycle.")

# ----------------------------------------------------------------------------
# TAB 5: ABC
# ----------------------------------------------------------------------------
with tab5:
    st.subheader("ABC analysis by profit")
    abc = filtered_daily.groupby(["SKU_ID", "Product_Name", "Category"], as_index=False)["Profit"].sum()
    abc = abc[abc["Profit"] > 0].sort_values("Profit", ascending=False).reset_index(drop=True)
    if abc.empty:
        st.info("No profit data in the current selection.")
    else:
        abc["Profit_Share"] = abc["Profit"] / abc["Profit"].sum()
        abc["Cumulative_Share"] = abc["Profit_Share"].cumsum()
        before = abc["Cumulative_Share"] - abc["Profit_Share"]
        abc["ABC_Class"] = np.select([before < 0.80, before < 0.95], ["A", "B"], default="C")
        for col, cls in zip(st.columns(3), ("A", "B", "C")):
            sub = abc[abc["ABC_Class"] == cls]
            col.metric(f"Class {cls}", f"{len(sub)} SKUs", f"{sub['Profit_Share'].sum():.0%} of profit", delta_color="off", border=True)
        fig = go.Figure()
        fig.add_bar(x=abc["SKU_ID"], y=abc["Profit"], name="Profit (IDR)",
                    marker_color=abc["ABC_Class"].map({"A": GREEN, "B": AMBER, "C": RED}))
        fig.add_scatter(x=abc["SKU_ID"], y=abc["Cumulative_Share"], name="Cumulative share", yaxis="y2",
                        mode="lines+markers", line=dict(color="#111827", width=2))
        fig.update_layout(title="Pareto: which SKUs make the profit", yaxis=dict(title="Profit (IDR)"),
                          yaxis2=dict(title="Cumulative share", overlaying="y", side="right", range=[0, 1.05], tickformat=".0%"))
        st.plotly_chart(style_fig(fig, 440), width="stretch")
        st.dataframe(abc, width="stretch", hide_index=True, column_config={
            "Profit": st.column_config.NumberColumn("Profit (IDR)", format="%,d"),
            "Profit_Share": st.column_config.ProgressColumn("Share", min_value=0, max_value=float(abc["Profit_Share"].max()), format="percent"),
            "Cumulative_Share": st.column_config.NumberColumn("Cumulative", format="percent"),
            "ABC_Class": "Class"})

# ----------------------------------------------------------------------------
# TAB 6: Promo & event impact
# ----------------------------------------------------------------------------
with tab6:
    st.subheader("Promotion & event impact")
    vd = filtered_daily[filtered_daily["Stockout"] == 0]
    total = vd.groupby("Date", as_index=False).agg(Units_Sold=("Units_Sold", "sum"), SKUs_on_Promo=("Is_Promo", "sum"))
    st.plotly_chart(style_fig(px.line(total, x="Date", y="Units_Sold", title="Total units sold per day",
                                      color_discrete_sequence=[BLUE]), 360, unified=True), width="stretch")
    st.plotly_chart(style_fig(px.bar(total, x="Date", y="SKUs_on_Promo", title="SKUs on promotion per day",
                                     color_discrete_sequence=[AMBER]), 280), width="stretch")

    avg = vd.groupby(["SKU_ID", "Product_Name", "Category", "Is_Promo"])["Demand"].mean().unstack("Is_Promo")
    if {0, 1}.issubset(avg.columns):
        up = avg.dropna(subset=[0, 1])
        up = up[up[0] > 0].copy()
        up["Promo_Uplift_Pct"] = (up[1] / up[0] - 1) * 100
        up = up.reset_index().rename(columns={0: "Avg_Normal_Day", 1: "Avg_Promo_Day"})
        if len(up):
            fig = px.bar(up.sort_values("Promo_Uplift_Pct"), x="Promo_Uplift_Pct", y="Product_Name", orientation="h",
                         color="Category", title="Promo uplift % (promo-day vs normal-day demand)", color_discrete_sequence=PALETTE)
            st.plotly_chart(style_fig(fig, max(380, 26 * len(up) + 120)), width="stretch")
            st.dataframe(up.round(1), width="stretch", hide_index=True)
            st.caption("With few promo days per SKU these numbers are indicative, not statistically reliable.")
        else:
            st.info("No SKU has both promo and normal days yet.")
    else:
        st.info("Not enough promo vs normal days to measure uplift yet.")

    ev = vd.groupby("Event_Flag")["Demand"].mean().reset_index()
    if len(ev) > 1:
        st.plotly_chart(style_fig(px.bar(ev, x="Event_Flag", y="Demand", title="Average demand per SKU-day by event",
                                         color_discrete_sequence=[GREEN]), 360), width="stretch")
    else:
        st.caption("Event impact (Ramadan, Lebaran, school holidays) appears once the log contains event days.")
