"""
Nestlé MILO SEA | Smart Demand & Inventory Portal (Yogyakarta, Indonesia)

Run:  streamlit run app.py

Data sources (first one found is used):
  1. milo_sea_50skus.csv               (flat file: log + SKU attributes)
  2. Milo_SEA_Data_Dictionary.xlsx     (sheets: SKU_Master + Sales_Inventory_Log)

Optional AI model:
  milo_demand_model.pkl  -> dict with keys "model", "features", "sku_mapping"
  If the model file (or joblib/shap) is missing, the app falls back to a
  weekday-adjusted moving-average baseline so the dashboard still works.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import Bounds, LinearConstraint, milp

try:
    import joblib
except ImportError:  # optional
    joblib = None
try:
    import shap
except ImportError:  # optional
    shap = None

# ----------------------------------------------------------------------------
# 0. Config
# ----------------------------------------------------------------------------
DATA_CSV = "milo_sea_50skus.csv"
DATA_XLSX = "Milo_SEA_Data_Dictionary.xlsx"
MODEL_PKL = "milo_demand_model.pkl"
HORIZON = 7  # forecast horizon in days (Business Rule 1)

# Maps the Excel data-dictionary column names to the names used inside this app.
RENAME = {
    "SKU_Name": "Product_Name",
    "Selling_Price_IDR": "Selling_Price",
    "Unit_Cost_IDR": "Unit_Cost",
    "Actual_Selling_Price_IDR": "Actual_Price",
}
REQUIRED = ["Date", "SKU_ID", "Units_Sold", "Closing_Stock", "Selling_Price", "Unit_Cost"]
PANDAS_MONTH_END = "ME" if tuple(int(x) for x in pd.__version__.split(".")[:2]) >= (2, 2) else "M"

st.set_page_config(
    page_title="Nestlé MILO SEA | AI Demand & Inventory System",
    page_icon="🟢",
    layout="wide",
)


# ----------------------------------------------------------------------------
# 1. Data & model loading
# ----------------------------------------------------------------------------
@st.cache_data
def load_data():
    """Load and normalise the sales / inventory log. Returns (df, source, notes)."""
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
        return df, source, notes  # main() reports the missing columns

    df["Date"] = pd.to_datetime(df["Date"])

    # Optional attributes -> defaults (with a visible note)
    defaults = {"Category": "Unknown", "Units_Per_Carton": 1, "MOQ_Cartons": 1, "Lead_Time_Days": 3}
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val
            notes.append(f"Column '{col}' not found, defaulted to {val}.")
    if "Product_Name" not in df.columns:
        df["Product_Name"] = df["SKU_ID"]

    # Flags
    if "Is_Promo" not in df.columns:
        df["Is_Promo"] = (
            df["Promo_Flag"].astype(str).str.upper().eq("Y").astype(int) if "Promo_Flag" in df.columns else 0
        )
    df["Event_Flag"] = df["Event_Flag"].fillna("None").astype(str) if "Event_Flag" in df.columns else "None"
    if "Is_Peak_Event" not in df.columns:
        df["Is_Peak_Event"] = (df["Event_Flag"] != "None").astype(int)

    # Prices, demand, stockout handling
    if "Actual_Price" not in df.columns:
        disc = df["Promo_Discount_Pct"] if "Promo_Discount_Pct" in df.columns else 0
        df["Actual_Price"] = df["Selling_Price"] * (1 - disc)
    if "True_Demand" in df.columns:
        df["Demand"] = df["True_Demand"]
        df["Stockout_Flag"] = 0  # true demand is not censored
    else:
        df["Demand"] = df["Units_Sold"]
        if "Stockout_Flag" not in df.columns:
            df["Stockout_Flag"] = (df["Closing_Stock"] <= 0).astype(int)
    df["Revenue"] = df["Units_Sold"] * df["Actual_Price"]
    df["Profit"] = df["Units_Sold"] * (df["Actual_Price"] - df["Unit_Cost"])
    return df, source, notes


@st.cache_resource
def load_model():
    if joblib is None or not Path(MODEL_PKL).exists():
        return None
    return joblib.load(MODEL_PKL)


@st.cache_resource
def load_explainer():
    artifact = load_model()
    if artifact is None or shap is None:
        return None
    try:
        return shap.TreeExplainer(artifact["model"])
    except Exception:
        return None


df, data_source, load_notes = load_data()
if df is None:
    st.error(f"No data found. Put `{DATA_CSV}` or `{DATA_XLSX}` in the same folder as app.py.")
    st.stop()
missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    st.error(f"Data is missing required columns: {missing}")
    st.stop()

artifact = load_model()
explainer = load_explainer()
using_ai_model = artifact is not None

# ----------------------------------------------------------------------------
# 2. Base tables
# ----------------------------------------------------------------------------
latest_date = df["Date"].max()

attrs = (
    df.sort_values("Date")
    .groupby("SKU_ID")
    .last()[["Product_Name", "Category", "Selling_Price", "Unit_Cost", "Units_Per_Carton", "MOQ_Cartons", "Lead_Time_Days"]]
    .reset_index()
)
attrs["Unit_Profit"] = attrs["Selling_Price"] - attrs["Unit_Cost"]

# One row per Date x SKU (safe if the log has several locations)
daily = df.groupby(["Date", "SKU_ID"], as_index=False).agg(
    Units_Sold=("Units_Sold", "sum"),
    Demand=("Demand", "sum"),
    Closing_Stock=("Closing_Stock", "sum"),
    Stockout=("Stockout_Flag", "max"),
    Is_Promo=("Is_Promo", "max"),
    Is_Peak_Event=("Is_Peak_Event", "max"),
    Event_Flag=("Event_Flag", "first"),
    Revenue=("Revenue", "sum"),
    Profit=("Profit", "sum"),
)
daily = daily.merge(attrs[["SKU_ID", "Product_Name", "Category"]], on="SKU_ID", how="left")
valid_daily = daily[daily["Stockout"] == 0]  # stockout days understate true demand

# ----------------------------------------------------------------------------
# 3. Sidebar: filters, what-if, rule parameters, budget
# ----------------------------------------------------------------------------
st.sidebar.header("⚙️ Control Panel & Simulation")
all_categories = sorted(attrs["Category"].dropna().unique())
selected_category = st.sidebar.multiselect("Filter Product Category", options=all_categories, default=all_categories)

st.sidebar.subheader("What-if (next 7 days)")
sim_promo = st.sidebar.checkbox("Simulate Promo (+Discount)", value=False)
sim_peak = st.sidebar.checkbox("Simulate Peak Event (Back-to-School / Payday / Ramadan)", value=False)
if not using_ai_model:
    promo_uplift = st.sidebar.number_input("Assumed promo uplift (x)", 1.0, 3.0, 1.20, 0.05)
    peak_uplift = st.sidebar.number_input("Assumed peak-event uplift (x)", 1.0, 3.0, 1.30, 0.05)
else:
    promo_uplift = peak_uplift = 1.0

st.sidebar.subheader("Alert rules")
safety_days = st.sidebar.number_input("Safety stock (days)", 0, 14, 2)
overstock_days_general = st.sidebar.number_input("Overstock threshold (days)", 5, 120, 30)
overstock_days_uht = st.sidebar.number_input("Overstock threshold, UHT liquid (days)", 5, 120, 21)

st.sidebar.subheader("Restock budget")
budget_idr = st.sidebar.number_input(
    "Available Restock Capital (IDR)", min_value=1_000_000, max_value=500_000_000, value=10_000_000, step=1_000_000
)


# ----------------------------------------------------------------------------
# 4. Forecasting (next 7 days, day by day)
# ----------------------------------------------------------------------------
def baseline_forecast(skus):
    """Weekday-adjusted moving average on non-stockout, non-promo days."""
    rows = []
    recent_cut = latest_date - pd.Timedelta(days=14)
    for sku in skus:
        s_all = daily[daily["SKU_ID"] == sku]
        s = valid_daily[valid_daily["SKU_ID"] == sku]
        recent = s[s["Date"] > recent_cut]
        if recent.empty:
            recent = s_all[s_all["Date"] > recent_cut]
        normal = recent[recent["Is_Promo"] == 0]
        base = (normal if len(normal) else recent)["Demand"].mean()
        base = 0.0 if pd.isna(base) else float(base)

        dow_factor = {}
        if s["Date"].nunique() >= 28:  # need ~4 weeks to trust a weekday pattern
            overall = s["Demand"].mean()
            if overall > 0:
                dow_factor = (s.groupby(s["Date"].dt.dayofweek)["Demand"].mean() / overall).to_dict()

        for k in range(1, HORIZON + 1):
            d = latest_date + pd.Timedelta(days=k)
            val = base * dow_factor.get(d.dayofweek, 1.0)
            val *= promo_uplift if sim_promo else 1.0
            val *= peak_uplift if sim_peak else 1.0
            rows.append({"SKU_ID": sku, "Date": d, "Pred": max(0.0, val)})
    return pd.DataFrame(rows), None


def model_forecast(skus):
    """Run the trained model once per forecast day. Returns (forecast, features of day 1)."""
    model, features, sku_mapping = artifact["model"], artifact["features"], artifact["sku_mapping"]
    r7 = valid_daily[valid_daily["Date"] > latest_date - pd.Timedelta(days=7)].groupby("SKU_ID")["Demand"].mean()
    r14 = valid_daily[valid_daily["Date"] > latest_date - pd.Timedelta(days=14)].groupby("SKU_ID")["Demand"].mean()
    base = attrs[attrs["SKU_ID"].isin(skus)].copy()
    base["Rolling_Mean_7d"] = base["SKU_ID"].map(r7).fillna(0)
    base["Rolling_Mean_14d"] = base["SKU_ID"].map(r14).fillna(0)
    base["SKU_Code"] = base["SKU_ID"].map(sku_mapping).fillna(-1)

    frames, first_X = [], None
    for k in range(1, HORIZON + 1):
        d = latest_date + pd.Timedelta(days=k)
        X = base.copy()
        X["DayOfWeek"], X["DayOfMonth"], X["Month"] = d.dayofweek, d.day, d.month
        X["Is_Weekend"] = int(d.dayofweek >= 5)
        X["Is_Promo"] = int(sim_promo)
        X["Is_Peak_Event"] = int(sim_peak)
        Xf = X.set_index("SKU_ID").reindex(columns=features, fill_value=0).astype(float)
        pred = np.maximum(0.0, model.predict(Xf))
        frames.append(pd.DataFrame({"SKU_ID": Xf.index, "Date": d, "Pred": pred}))
        if k == 1:
            first_X = Xf
    return pd.concat(frames, ignore_index=True), first_X


all_skus = attrs["SKU_ID"].tolist()
shap_X = None
if using_ai_model:
    try:
        forecast, shap_X = model_forecast(all_skus)
    except Exception as exc:  # fall back rather than crash the demo
        st.warning(f"AI model failed ({exc}); using the moving-average baseline instead.")
        using_ai_model = False
        forecast, shap_X = baseline_forecast(all_skus)
else:
    forecast, shap_X = baseline_forecast(all_skus)

# ----------------------------------------------------------------------------
# 5. Inventory rules (Business Rules 2, 3, 4)
# ----------------------------------------------------------------------------
latest_stock = daily.loc[daily["Date"] == latest_date, ["SKU_ID", "Closing_Stock"]]
snap = attrs.merge(latest_stock, on="SKU_ID", how="left").fillna({"Closing_Stock": 0})
snap = snap.merge(forecast.groupby("SKU_ID")["Pred"].sum().rename("Pred_7d_Raw"), on="SKU_ID", how="left").fillna({"Pred_7d_Raw": 0})
snap["Pred_Daily_Demand"] = snap["Pred_7d_Raw"] / HORIZON
snap["Pred_7d_Demand"] = np.ceil(snap["Pred_7d_Raw"] - 1e-9)
snap["Rolling_Mean_7d"] = snap["SKU_ID"].map(
    valid_daily[valid_daily["Date"] > latest_date - pd.Timedelta(days=7)].groupby("SKU_ID")["Demand"].mean()
).fillna(0)
snap["Rolling_Mean_14d"] = snap["SKU_ID"].map(
    valid_daily[valid_daily["Date"] > latest_date - pd.Timedelta(days=14)].groupby("SKU_ID")["Demand"].mean()
).fillna(0)

# Rule 2: Low stock  ->  Closing < daily demand x lead time + safety stock (days x daily demand)
snap["Reorder_Point"] = snap["Pred_Daily_Demand"] * (snap["Lead_Time_Days"] + safety_days)
# Rule 3: Overstock  ->  Closing > threshold days of forecast demand (UHT liquid is tighter)
snap["Overstock_Days"] = np.where(snap["Category"] == "UHT Liquid", overstock_days_uht, overstock_days_general)
snap["Days_of_Stock_Left"] = np.where(
    snap["Pred_Daily_Demand"] > 0, snap["Closing_Stock"] / snap["Pred_Daily_Demand"].where(snap["Pred_Daily_Demand"] > 0), np.nan
)
is_low = (snap["Closing_Stock"] <= 0) | (snap["Closing_Stock"] < snap["Reorder_Point"])
is_over = snap["Closing_Stock"] > snap["Pred_Daily_Demand"] * snap["Overstock_Days"]
snap["Stock_Alert"] = np.select([is_low, is_over], ["🚨 LOW STOCK", "⚠️ OVERSTOCK"], default="✅ SAFE")

# Rule 4 input: never order beyond 7-day demand + safety stock - current stock
snap["Ideal_Restock_Qty"] = np.ceil(
    np.maximum(0, snap["Pred_7d_Raw"] + snap["Pred_Daily_Demand"] * safety_days - snap["Closing_Stock"])
).astype(int)

# Category filter applied to every view
filtered_daily = daily[daily["Category"].isin(selected_category)]
filtered_snap = snap[snap["Category"].isin(selected_category)].copy()
filtered_forecast = forecast[forecast["SKU_ID"].isin(filtered_snap["SKU_ID"])]

# ----------------------------------------------------------------------------
# 6. Header & KPIs
# ----------------------------------------------------------------------------
st.title("🟢 Nestlé MILO SEA — Smart Demand & Inventory Portal")
st.markdown(
    f"**Distributor Hub:** Yogyakarta, Indonesia | **Data Snapshot:** `{latest_date:%Y-%m-%d}` | "
    f"**Active SKUs:** `{len(filtered_snap)}` | **Forecast engine:** "
    f"`{'AI model' if using_ai_model else 'Moving-average baseline'}` | **Source:** `{data_source}`"
)
for note in load_notes:
    st.caption(f"ℹ️ {note}")
if not using_ai_model:
    st.caption("ℹ️ No trained model loaded, so forecasts use a weekday-adjusted moving average. Drop `milo_demand_model.pkl` next to app.py to switch to the AI model.")
history_days = daily["Date"].nunique()
if history_days < 56:
    st.warning(f"Only {history_days} days of history loaded. Forecasts become reliable with at least 8 weeks (ideally 1+ year to capture Ramadan / Lebaran).")

total_rev = filtered_daily["Revenue"].sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Historical Revenue", f"IDR {total_rev / 1e6:,.1f} M")
c2.metric("Predicted 7-Day Demand", f"{int(filtered_snap['Pred_7d_Demand'].sum()):,} units")
c3.metric("Low Stock Alerts", f"{(filtered_snap['Stock_Alert'] == '🚨 LOW STOCK').sum()} SKUs", delta="Action Needed", delta_color="inverse")
c4.metric("Overstock / Expiry Risk", f"{(filtered_snap['Stock_Alert'] == '⚠️ OVERSTOCK').sum()} SKUs", delta="Monitor Date", delta_color="off")
st.divider()

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 1. Sales & Performance",
    "🤖 2. 7-Day Forecast & Explainer",
    "📦 3. Inventory Alerts",
    "💰 4. Budget Restock Optimizer",
    "🏆 5. ABC Analysis",
    "🎯 6. Promo & Event Impact",
])

# ----------------------------------------------------------------------------
# TAB 1: Sales performance
# ----------------------------------------------------------------------------
with tab1:
    st.subheader("Sales Trend & Category Performance")
    granularity = st.radio("Time aggregation:", ["Daily", "Weekly", "Monthly"], horizontal=True)
    freq_map = {"Daily": "D", "Weekly": "W", "Monthly": PANDAS_MONTH_END}
    trend = (
        filtered_daily.set_index("Date")
        .groupby([pd.Grouper(freq=freq_map[granularity]), "Category"])["Units_Sold"]
        .sum()
        .reset_index()
    )
    st.plotly_chart(
        px.line(trend, x="Date", y="Units_Sold", color="Category", markers=True, title=f"{granularity} units sold by category"),
        width="stretch",
    )
    ca, cb = st.columns(2)
    with ca:
        top = filtered_daily.groupby("Product_Name")["Units_Sold"].sum().nlargest(10).reset_index()
        fig = px.bar(top, x="Units_Sold", y="Product_Name", orientation="h", title="Top 10 best-selling MILO SKUs")
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, width="stretch")
    with cb:
        share = filtered_daily.groupby("Category")["Revenue"].sum().reset_index()
        st.plotly_chart(px.pie(share, names="Category", values="Revenue", title="Revenue share by format"), width="stretch")

# ----------------------------------------------------------------------------
# TAB 2: Forecast + explanation
# ----------------------------------------------------------------------------
with tab2:
    st.subheader("7-Day Demand Forecast")
    options = (filtered_snap["SKU_ID"] + " - " + filtered_snap["Product_Name"]).tolist()
    if not options:
        st.info("No SKUs match the current filter.")
    else:
        selected = st.selectbox("Select SKU:", options)
        sku_id = selected.split(" - ")[0]
        row = filtered_snap[filtered_snap["SKU_ID"] == sku_id].iloc[0]

        hist = daily[daily["SKU_ID"] == sku_id].tail(28)
        fc = forecast[forecast["SKU_ID"] == sku_id]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["Date"], y=hist["Units_Sold"], mode="lines+markers", name="Actual units sold"))
        fig.add_trace(go.Scatter(x=fc["Date"], y=fc["Pred"], mode="lines+markers", name="Forecast", line=dict(dash="dash")))
        fig.update_layout(title=f"{row['Product_Name']}: actual vs 7-day forecast", yaxis_title="Units / day")
        st.plotly_chart(fig, width="stretch")

        pct_diff = (row["Pred_Daily_Demand"] - row["Rolling_Mean_14d"]) / max(1.0, row["Rolling_Mean_14d"]) * 100
        direction = f"increase by {pct_diff:.1f}%" if pct_diff > 3 else (f"decrease by {abs(pct_diff):.1f}%" if pct_diff < -3 else "remain stable")

        drivers = []
        if explainer is not None and shap_X is not None and sku_id in shap_X.index:
            labels = {
                "Is_Promo": "Active promotion / discount",
                "Is_Peak_Event": "Peak season (back-to-school / payday)",
                "Is_Weekend": "Weekend shopping",
                "Rolling_Mean_7d": "Recent 7-day sales momentum",
                "Month": "Annual seasonality",
            }
            vals = np.array(explainer.shap_values(shap_X.loc[[sku_id]])).reshape(-1)
            cutoff = max(0.1, 0.05 * row["Pred_Daily_Demand"])  # relative, so slow SKUs still get drivers
            for feat, val in zip(shap_X.columns, vals):
                if feat in labels and abs(val) >= cutoff:
                    drivers.append(f"**{labels[feat]}** ({'+' if val > 0 else ''}{val:.1f} units/day)")
        else:
            if sim_promo:
                drivers.append(f"**Promo simulation** (x{promo_uplift:.2f})" if not using_ai_model else "**Promo simulation**")
            if sim_peak:
                drivers.append(f"**Peak-event simulation** (x{peak_uplift:.2f})" if not using_ai_model else "**Peak-event simulation**")
        driver_text = ", ".join(drivers) if drivers else "Baseline daily consumer demand"

        st.info(
            f"💡 **Forecast for {row['Product_Name']}:** about **{row['Pred_Daily_Demand']:.1f} units/day** "
            f"({row['Pred_7d_Demand']:.0f} units over the next 7 days), expected to **{direction}** versus the 14-day average. "
            f"**Key drivers:** {driver_text}."
        )

    st.dataframe(
        filtered_snap[["SKU_ID", "Product_Name", "Category", "Rolling_Mean_7d", "Pred_Daily_Demand", "Pred_7d_Demand"]].round(1),
        width="stretch",
        hide_index=True,
    )

# ----------------------------------------------------------------------------
# TAB 3: Inventory alerts
# ----------------------------------------------------------------------------
with tab3:
    st.subheader("Inventory Monitoring & Dynamic Alerts")
    st.caption(
        f"Low stock: stock < daily demand x (lead time + {safety_days} safety days). "
        f"Overstock: stock > {overstock_days_general} days of demand ({overstock_days_uht} days for UHT liquid)."
    )
    statuses = ["🚨 LOW STOCK", "⚠️ OVERSTOCK", "✅ SAFE"]
    pick = st.multiselect("Filter by alert status:", statuses, default=statuses)
    view = filtered_snap[filtered_snap["Stock_Alert"].isin(pick)]
    st.dataframe(
        view[["SKU_ID", "Product_Name", "Category", "Closing_Stock", "Reorder_Point", "Pred_Daily_Demand",
              "Days_of_Stock_Left", "Overstock_Days", "Stock_Alert"]].round(1),
        width="stretch",
        hide_index=True,
    )
    chart = view.assign(Days_Shown=view["Days_of_Stock_Left"].fillna(120).clip(upper=120)).sort_values("Days_Shown")
    if len(chart):
        fig = px.bar(
            chart, x="Days_Shown", y="SKU_ID", color="Stock_Alert", orientation="h", title="Days of stock left (capped at 120)",
            color_discrete_map={"🚨 LOW STOCK": "#d62728", "⚠️ OVERSTOCK": "#ff7f0e", "✅ SAFE": "#2ca02c"},
            height=max(400, 18 * len(chart)),
        )
        st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------
# TAB 4: Budget-constrained restock (integer knapsack via MILP)
# ----------------------------------------------------------------------------
with tab4:
    st.subheader(f"Profit-Maximizing Restock Plan (Budget: {budget_idr:,.0f} IDR)")
    st.markdown(
        "Chooses whole **cartons** per SKU to maximise total profit `(Selling_Price - Unit_Cost)` while spending at most the budget. "
        "Each SKU is capped at its 7-day need (+ safety stock) minus current stock, and must meet its MOQ if selected. "
        "Adjust the budget in the sidebar."
    )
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
        mx = eligible["Cartons_Max"].to_numpy(float)
        moq = eligible["MOQ_Cartons"].to_numpy(float)

        # variables: x_i = cartons (integer), y_i = 1 if SKU i is ordered (binary)
        c = np.concatenate([-carton_profit, np.zeros(n)])
        constraints = [
            LinearConstraint(np.concatenate([carton_cost, np.zeros(n)]).reshape(1, -1), -np.inf, budget_idr),
            LinearConstraint(np.hstack([np.eye(n), -np.diag(mx)]), -np.inf, 0),   # x <= max * y
            LinearConstraint(np.hstack([np.eye(n), -np.diag(moq)]), 0, np.inf),   # x >= MOQ * y
        ]
        res = milp(
            c, constraints=constraints, integrality=np.ones(2 * n),
            bounds=Bounds(np.zeros(2 * n), np.concatenate([mx, np.ones(n)])), options={"time_limit": 20},
        )
        if not res.success or res.x is None:
            st.error(f"Optimizer could not find a plan: {res.message}")
        else:
            eligible["Recommended_Cartons"] = np.round(res.x[:n]).astype(int)
            eligible["Recommended_Qty"] = eligible["Recommended_Cartons"] * eligible["Units_Per_Carton"]
            eligible["Order_Cost_IDR"] = eligible["Recommended_Cartons"] * carton_cost
            eligible["Expected_Profit_IDR"] = eligible["Recommended_Cartons"] * carton_profit
            approved = eligible[eligible["Recommended_Cartons"] > 0].sort_values("Expected_Profit_IDR", ascending=False)

            m1, m2, m3, m4 = st.columns(4)
            spent = approved["Order_Cost_IDR"].sum()
            m1.metric("Capital Allocated", f"{spent:,.0f} IDR")
            m2.metric("Budget Used", f"{spent / budget_idr:.0%}")
            m3.metric("Expected Profit", f"+{approved['Expected_Profit_IDR'].sum():,.0f} IDR")
            m4.metric("SKUs Ordered", f"{len(approved)} / {n} eligible")

            cols = ["SKU_ID", "Product_Name", "Stock_Alert", "Closing_Stock", "Ideal_Restock_Qty", "Recommended_Cartons",
                    "Recommended_Qty", "Order_Cost_IDR", "Expected_Profit_IDR"]
            st.dataframe(approved[cols].round(0), width="stretch", hide_index=True)
            st.download_button("Download restock plan (CSV)", approved[cols].to_csv(index=False).encode("utf-8"),
                               file_name="restock_plan.csv", mime="text/csv")
            if len(approved):
                st.plotly_chart(
                    px.bar(approved, x="Expected_Profit_IDR", y="SKU_ID", orientation="h", title="Expected profit by ordered SKU")
                    .update_layout(yaxis={"categoryorder": "total ascending"}),
                    width="stretch",
                )
    if skipped > 0:
        st.caption(f"{skipped} SKU(s) need stock but their need is below one MOQ, so they are not orderable this cycle.")

# ----------------------------------------------------------------------------
# TAB 5: ABC analysis (by cumulative profit)
# ----------------------------------------------------------------------------
with tab5:
    st.subheader("ABC Classification by Profit Contribution")
    abc = filtered_daily.groupby(["SKU_ID", "Product_Name", "Category"], as_index=False)["Profit"].sum()
    abc = abc[abc["Profit"] > 0].sort_values("Profit", ascending=False).reset_index(drop=True)
    if abc.empty:
        st.info("No profit data in the current selection.")
    else:
        abc["Profit_Share"] = abc["Profit"] / abc["Profit"].sum()
        abc["Cumulative_Share"] = abc["Profit_Share"].cumsum()
        before = abc["Cumulative_Share"] - abc["Profit_Share"]
        abc["ABC_Class"] = np.select([before < 0.80, before < 0.95], ["A", "B"], default="C")

        k1, k2, k3 = st.columns(3)
        for col, cls in zip((k1, k2, k3), ("A", "B", "C")):
            sub = abc[abc["ABC_Class"] == cls]
            col.metric(f"Class {cls}", f"{len(sub)} SKUs", f"{sub['Profit_Share'].sum():.0%} of profit", delta_color="off")

        fig = go.Figure()
        fig.add_bar(x=abc["SKU_ID"], y=abc["Profit"], name="Profit (IDR)",
                    marker_color=abc["ABC_Class"].map({"A": "#2ca02c", "B": "#ff7f0e", "C": "#d62728"}))
        fig.add_scatter(x=abc["SKU_ID"], y=abc["Cumulative_Share"], name="Cumulative share", yaxis="y2", mode="lines+markers")
        fig.update_layout(
            title="Pareto chart: profit by SKU",
            yaxis=dict(title="Profit (IDR)"),
            yaxis2=dict(title="Cumulative share", overlaying="y", side="right", range=[0, 1.05], tickformat=".0%"),
            legend=dict(orientation="h"),
        )
        st.plotly_chart(fig, width="stretch")
        st.dataframe(abc.round(3), width="stretch", hide_index=True)

# ----------------------------------------------------------------------------
# TAB 6: Promo & event impact
# ----------------------------------------------------------------------------
with tab6:
    st.subheader("Promotion & Event Impact on Demand")
    vd = filtered_daily[filtered_daily["Stockout"] == 0]

    total = vd.groupby("Date", as_index=False).agg(Units_Sold=("Units_Sold", "sum"), SKUs_on_Promo=("Is_Promo", "sum"))
    fig = px.line(total, x="Date", y="Units_Sold", markers=True, title="Total units sold (non-stockout SKU-days)")
    st.plotly_chart(fig, width="stretch")
    st.plotly_chart(px.bar(total, x="Date", y="SKUs_on_Promo", title="Number of SKUs on promotion per day"), width="stretch")

    avg = vd.groupby(["SKU_ID", "Product_Name", "Category", "Is_Promo"])["Demand"].mean().unstack("Is_Promo")
    if {0, 1}.issubset(avg.columns):
        uplift = avg.dropna(subset=[0, 1]).copy()
        uplift = uplift[uplift[0] > 0]
        uplift["Promo_Uplift_Pct"] = (uplift[1] / uplift[0] - 1) * 100
        uplift = uplift.reset_index().rename(columns={0: "Avg_Normal_Day", 1: "Avg_Promo_Day"})
        if len(uplift):
            st.plotly_chart(
                px.bar(uplift.sort_values("Promo_Uplift_Pct"), x="Promo_Uplift_Pct", y="SKU_ID", orientation="h",
                       color="Category", title="Promo uplift % by SKU (promo-day vs normal-day average demand)"),
                width="stretch",
            )
            st.dataframe(uplift.round(1), width="stretch", hide_index=True)
            st.caption("With only a couple of promo days per SKU these figures are indicative, not statistically reliable.")
        else:
            st.info("No SKU has both promo and normal days yet.")
    else:
        st.info("Not enough promo vs normal days to measure uplift yet.")

    ev = vd.groupby("Event_Flag")["Demand"].mean().reset_index()
    if len(ev) > 1:
        st.plotly_chart(px.bar(ev, x="Event_Flag", y="Demand", title="Average demand per SKU-day by event"), width="stretch")
    else:
        st.caption("Event impact (Ramadan / Lebaran / School holiday) will appear once the log contains event days.")
