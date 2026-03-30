import streamlit as st
import pandas as pd
import json
import os
import forecast as engine

st.set_page_config(page_title="One Futureworld AI Planner", layout="wide")

st.markdown("""
    <style>
    [data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.1);
        padding: 15px; border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.2);
    }
    [data-testid="stMetricLabel"] { font-weight: bold; }
    </style>
""", unsafe_allow_html=True)

st.title("📦 One Futureworld: Bose Predictive Inventory")

# ═════════════════════════════════════════════════════════════════
# PLANNING CYCLE
# System goes live at Start of 2026. No incoming shipments.
# Manager confirms orders each cycle, then uploads next week's
# actuals to advance the ordering point.
# ═════════════════════════════════════════════════════════════════

WAREHOUSE_STATE_FILE = "warehouse_state.json"

# ── Session state ─────────────────────────────────────────────────
if "cycle_confirmed" not in st.session_state:
    st.session_state.cycle_confirmed = False
if "overrides" not in st.session_state:
    st.session_state.overrides = {}
if "expected_week" not in st.session_state:
    st.session_state.expected_week = 1

# ── Determine ordering point from uploaded actuals ────────────────
try:
    all_data      = pd.read_csv("input.csv")
    uploaded_2026 = all_data[all_data["Year"] == 2026]
    last_uploaded = int(uploaded_2026["Week_Num"].max()) if len(uploaded_2026) > 0 else 0
except Exception:
    last_uploaded = 0

# order_week=0  →  "Start of 2026", forecast W01 onwards
# order_week=N  →  actuals up to WN uploaded, forecast W(N+1) onwards
order_week    = last_uploaded
order_label   = "Start of 2026" if order_week == 0 else f"2026-W{order_week:02d}"
delivery_start = order_week + 1   # always correct: 0+1=1, 1+1=2, etc.

# ── Auto-advance cycle if new actuals uploaded ────────────────────
if last_uploaded >= st.session_state.expected_week and st.session_state.cycle_confirmed:
    st.session_state.cycle_confirmed = False
    st.session_state.overrides       = {}
    st.session_state.expected_week   = last_uploaded + 1

# ─────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────
st.sidebar.image(
    "https://upload.wikimedia.org/wikipedia/commons/thumb/0/0c/Bose_logo.svg/1920px-Bose_logo.svg.png", width=100
)
st.sidebar.markdown("---")
st.sidebar.markdown("### 📅 Planning Cycle")

if st.session_state.cycle_confirmed:
    st.sidebar.success(
        f"✅ **Orders confirmed** at `{order_label}`.\n\n"
        f"Upload **2026-W{st.session_state.expected_week:02d}** actuals to unlock the next forecast."
    )
elif order_week == 0:
    st.sidebar.info(
        "**System live — Start of 2026.**\n\n"
        "Review the AI forecast, confirm all product orders, "
        "then upload W01 actuals to begin Week 1."
    )
else:
    st.sidebar.info(
        f"**Ordering point:** `{order_label}`\n\n"
        "Confirm all orders, then upload next week's actuals."
    )

# ── Upload actuals ────────────────────────────────────────────────
st.sidebar.header("🔄 Upload Actuals")

upload_blocked = not st.session_state.cycle_confirmed and last_uploaded > 0
if upload_blocked:
    st.sidebar.warning(
        f"Confirm all orders first before uploading next week's actuals."
    )

uploaded_file = st.sidebar.file_uploader(
    f"Upload 2026-W{st.session_state.expected_week:02d} actuals (CSV)",
    type="csv",
    disabled=upload_blocked,
)

if uploaded_file is not None:
    new_data = pd.read_csv(uploaded_file)

    # Append to input.csv
    try:
        existing = pd.read_csv("input.csv")
        merged   = pd.concat([existing, new_data], ignore_index=True)
        merged   = merged.drop_duplicates(subset=["Year", "Week_Num", "Product"], keep="last")
        merged   = merged.sort_values(["Product", "Year", "Week_Num"]).reset_index(drop=True)
        merged.to_csv("input.csv", index=False)
    except FileNotFoundError:
        new_data.to_csv("input.csv", index=False)

    weeks = sorted(new_data["Week_Num"].unique())
    st.sidebar.success(f"✅ Week(s) {weeks} uploaded.")

    # ── Update warehouse state respecting lead times ───────────────
    # warehouse_state structure per product:
    #   on_hand:  units physically in warehouse now
    #   pipeline: list of {qty, arrives_week} — orders placed, not yet arrived
    #
    # On each upload:
    #   1. For each uploaded week, move arriving orders into on_hand
    #   2. Subtract actual sales from on_hand
    #   3. Add newly confirmed order to pipeline with correct arrival week

    lead_times = engine.SUPPLIER_CONFIG["lead_time_weeks"]

    try:
        with open(WAREHOUSE_STATE_FILE, "r") as f:
            warehouse_state = json.load(f)
    except FileNotFoundError:
        # First upload — initialise from config, empty pipeline
        warehouse_state = {
            prod: {
                "on_hand":  engine.WAREHOUSE_CONFIG["current_stock"].get(prod, 0),
                "pipeline": [],   # list of {"qty": N, "arrives_week": W}
            }
            for prod in engine.WAREHOUSE_CONFIG["current_stock"]
        }

    confirmed_orders = st.session_state.overrides
    uploaded_week    = int(new_data["Week_Num"].max())

    for prod in warehouse_state:
        state        = warehouse_state[prod]
        on_hand      = state["on_hand"]
        pipeline     = state.get("pipeline", [])

        # Step 1: receive any orders that arrive this week or earlier
        still_pending = []
        for order in pipeline:
            if order["arrives_week"] <= uploaded_week:
                on_hand += order["qty"]   # stock lands in warehouse
            else:
                still_pending.append(order)
        pipeline = still_pending

        # Step 2: subtract actual sales this week
        prod_actuals  = new_data[new_data["Product"] == prod]
        actual_demand = int(prod_actuals["Retailer_PO_After_Events"].sum()) \
                        if len(prod_actuals) > 0 else 0
        on_hand = max(0, on_hand - actual_demand)

        # Step 3: add newly confirmed order to pipeline with correct arrival week
        confirmed_qty = int(confirmed_orders.get(prod, {}).get("final_qty", 0))
        lt            = lead_times.get(prod, 2)
        if confirmed_qty > 0:
            pipeline.append({
                "qty":          confirmed_qty,
                "arrives_week": uploaded_week + lt,   # arrives lead_time weeks later
            })

        # Incoming = sum of all pipeline orders (for display in MRP)
        incoming_total = sum(o["qty"] for o in pipeline)

        warehouse_state[prod] = {
            "on_hand":  on_hand,
            "pipeline": pipeline,
            "incoming": incoming_total,   # convenience field read by forecast.py
        }

    with open(WAREHOUSE_STATE_FILE, "w") as f:
        json.dump(warehouse_state, f)

    # Advance cycle
    new_last = int(new_data["Week_Num"].max())
    st.session_state.expected_week   = new_last + 1
    st.session_state.cycle_confirmed = False
    st.session_state.overrides       = {}
    st.cache_data.clear()
    st.rerun()

# ─────────────────────────────────────────────────────────────────
# LOAD ENGINE
# ─────────────────────────────────────────────────────────────────
@st.cache_data
def get_mrp_data():
    return engine.run_inventory_engine()

try:
    mrp_df = get_mrp_data()
except ValueError as e:
    st.error(f"⚠️ **Data Error:** {e}")
    st.info("Replace `input.csv` with the full 2021–2025 history file, then re-upload actuals.")
    st.stop()

# Pre-fill overrides
for _, row in mrp_df.iterrows():
    prod = row["product"]
    if prod not in st.session_state.overrides:
        st.session_state.overrides[prod] = {
            "final_qty": float(row["recommended_order"]),
            "confirmed": False,
        }

# ── Product selector ──────────────────────────────────────────────
st.sidebar.header("⚙️ Control Panel")
product_list     = mrp_df["product"].unique()
selected_product = st.sidebar.selectbox("Select Product", product_list)

pending = [p for p, v in st.session_state.overrides.items() if not v["confirmed"]]
if pending:
    st.sidebar.warning(f"⏳ {len(pending)} product(s) not yet confirmed")
else:
    st.sidebar.success("✅ All products confirmed")

p_data  = mrp_df[mrp_df["product"] == selected_product].iloc[0]
horizon = int(p_data["forecast_horizon_weeks"])

delivery_end   = delivery_start + horizon - 1
delivery_label = f"2026-W{delivery_start:02d} → 2026-W{delivery_end:02d}"

# ─────────────────────────────────────────────────────────────────
# CYCLE LOCKED — waiting screen
# ─────────────────────────────────────────────────────────────────
if st.session_state.cycle_confirmed:
    st.header("⏳ Waiting for Next Week's Actuals")
    st.success(
        f"All orders confirmed at **{order_label}**. "
        f"Upload **2026-W{st.session_state.expected_week:02d}** actuals to unlock the next forecast."
    )

    st.divider()
    st.subheader("📋 Confirmed Order Plan")
    summary_rows = []
    for _, row in mrp_df.iterrows():
        prod      = row["product"]
        entry     = st.session_state.overrides.get(prod, {})
        final_qty = entry.get("final_qty", row["recommended_order"])
        hw        = int(row["forecast_horizon_weeks"])
        summary_rows.append({
            "Product":        prod,
            "Order At":       order_label,
            "Delivery":       f"2026-W{delivery_start:02d} → 2026-W{delivery_start+hw-1:02d}",
            "Final Order":    int(final_qty),
            "AI Recommended": int(row["recommended_order"]),
            "Override?":      "✏️ Yes" if int(final_qty) != int(row["recommended_order"]) else "—",
            "Stockout Risk":  row["stockout_risk"],
            "Ageing Risk":    row["ageing_risk"],
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    # Download
    st.divider()
    export_rows = []
    for _, row in mrp_df.iterrows():
        prod      = row["product"]
        final_qty = st.session_state.overrides[prod]["final_qty"]
        hw        = int(row["forecast_horizon_weeks"])
        export_rows.append({
            "Product":                prod,
            "Order_At":               order_label,
            "Delivery_Window":        f"2026-W{delivery_start:02d} to 2026-W{delivery_start+hw-1:02d}",
            "Forecast_Horizon_Weeks": hw,
            "On_Hand":                row["on_hand"],
            "Incoming":               row["incoming"],
            "Forecast_LT_Total":      row["forecast_lt"],
            "Avg_Weekly_Demand":      row["avg_weekly_demand"],
            "Safety_Stock":           row["safety_stock"],
            "Net_Requirement":        row["net_requirement"],
            "AI_Recommended_Order":   int(row["recommended_order"]),
            "Final_Order":            int(final_qty),
            "Manager_Overrode":       int(final_qty) != int(row["recommended_order"]),
            "Stockout_Risk":          row["stockout_risk"],
            "Overstock_Risk":         row["overstock_risk"],
            "Ageing_Risk":            row["ageing_risk"],
            "Discount_Rate_Pct":      int(row["discount_rate"] * 100),
            "Discount_Saving_$":      row["discount_saving"],
            "Holding_Cost_LT_$":      row["holding_cost_lt"],
        })

    export_df = pd.DataFrame(export_rows)
    st.download_button(
        label="⬇️ Download Confirmed Plan CSV",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name=f"confirmed_plan_{order_label.replace(' ','_').replace('-','_')}.csv",
        mime="text/csv",
    )
    st.stop()

# ─────────────────────────────────────────────────────────────────
# ACTIVE CYCLE
# ─────────────────────────────────────────────────────────────────
st.header(f"📋 {selected_product} — Order Plan")
st.markdown(
    f"**Ordering point:** `{order_label}` &nbsp;|&nbsp; "
    f"**Lead time:** {horizon} weeks &nbsp;|&nbsp; "
    f"**Delivery window:** `{delivery_label}`"
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Stock On-Hand",    f"{p_data['on_hand']} units")
col2.metric(f"{horizon}W Forecast", f"{p_data['forecast_lt']} units",
            help=f"AI forecasted demand across the {horizon}-week delivery window")
col3.metric("Stockout Risk",    p_data["stockout_risk"])
col4.metric("Ageing Risk",      p_data["ageing_risk"])

# ─────────────────────────────────────────────────────────────────
# CHART
# ─────────────────────────────────────────────────────────────────
st.divider()
st.subheader("📊 Demand Trend — Last 10 Weeks + Forecast")

try:
    import plotly.graph_objects as go

    hist_df  = pd.read_csv("input.csv")
    hist_df["Event_Remark"] = hist_df["Event_Remark"].fillna("")
    prod_all = hist_df[hist_df["Product"] == selected_product].sort_values(["Year", "Week_Num"])

    actuals_2026 = prod_all[prod_all["Year"] == 2026]
    n_uploaded   = len(actuals_2026)

    pre_2026     = prod_all[prod_all["Year"] < 2026].tail(10 - min(n_uploaded, 10))
    history_rows = pd.concat([pre_2026, actuals_2026], ignore_index=True).tail(10)

    def wlabel(r):
        return f"{int(r['Year'])}-W{int(r['Week_Num']):02d}"

    history_labels = history_rows.apply(wlabel, axis=1).tolist()
    history_vals   = history_rows["Retailer_PO_After_Events"].tolist()
    history_types  = [
        "Uploaded Actual" if int(r["Year"]) == 2026 else "Historical Actual"
        for _, r in history_rows.iterrows()
    ]

    # ── Forecast weeks ────────────────────────────────────────────
    fc_weeks = list(range(delivery_start, delivery_end + 1))

    if engine.forecast_2026 is None:
        engine._build_forecast_2026()

    forecast_df   = engine.forecast_2026
    forecast_prod = forecast_df[forecast_df["Product"] == selected_product].sort_values("Week_Num")

    existing_fc_weeks = set(forecast_prod["Week_Num"].tolist())
    missing_weeks     = [w for w in fc_weeks if w not in existing_fc_weeks]

    if missing_weeks:
        extra_rows = []
        lag1 = float(actuals_2026.iloc[-1]["Retailer_PO_After_Events"]) if n_uploaded > 0 \
               else float(prod_all.iloc[-1]["Retailer_PO_After_Events"])
        lag2 = float(actuals_2026.iloc[-2]["Retailer_PO_After_Events"]) if n_uploaded >= 2 \
               else float(prod_all.iloc[-2]["Retailer_PO_After_Events"])
        base_po = lag1
        for wk in missing_weeks:
            quarter      = engine.quarter_from_week(wk)
            event_remark = engine.detect_event_remark(2026, wk, selected_product)
            future_row   = pd.DataFrame([{
                "Year": 2026, "Quarter": quarter, "Week_Num": wk,
                "Product": selected_product, "Base_PO_Before_Events": base_po,
                "Event_Remark": event_remark, "Lag1": lag1, "Lag2": lag2,
            }])
            proc = engine.prepare_single_row_for_prediction(
                future_row, engine.scaler, engine.metadata
            )
            pred = float(engine.model.predict(proc)[0])
            extra_rows.append({"Week_Num": wk, "Forecast_PO": round(pred, 2)})
            lag2 = lag1; lag1 = pred; base_po = pred
        forecast_prod = pd.concat(
            [forecast_prod[["Week_Num", "Forecast_PO"]], pd.DataFrame(extra_rows)],
            ignore_index=True
        ).sort_values("Week_Num")

    forecast_prod   = forecast_prod[forecast_prod["Week_Num"].isin(fc_weeks)]
    forecast_labels = [f"2026-W{w:02d}" for w in forecast_prod["Week_Num"].tolist()]
    forecast_vals   = [round(v, 0) for v in forecast_prod["Forecast_PO"].tolist()]

    on_hand      = int(p_data["on_hand"])
    incoming     = int(p_data["incoming"])
    rec_order    = int(p_data["recommended_order"])
    safety_stock = int(p_data["safety_stock"])

    # ── Time-aware stock depletion ────────────────────────────────
    def deplete_with_arrivals(start_stock, demands, shipment_qty, arrival_week):
        stock = start_stock
        out   = []
        for i, d in enumerate(demands):
            wk = i + 1
            if arrival_week is not None and wk == arrival_week:
                stock += shipment_qty
            stock = max(0, stock - d)
            out.append(round(stock, 0))
        return out

    stock_onhand   = deplete_with_arrivals(on_hand, forecast_vals, 0,        None)
    stock_incoming = deplete_with_arrivals(on_hand, forecast_vals, incoming,  horizon)

    all_labels = history_labels + forecast_labels
    fig = go.Figure()

    # Historical bars — grey
    hist_only_labels = [l for l, t in zip(history_labels, history_types) if t == "Historical Actual"]
    hist_only_vals   = [v for v, t in zip(history_vals,   history_types) if t == "Historical Actual"]
    if hist_only_labels:
        fig.add_trace(go.Bar(
            name="2025 History",
            x=hist_only_labels, y=hist_only_vals,
            marker_color="rgba(150,150,150,0.5)",
            text=[f"{int(v)}" for v in hist_only_vals],
            textposition="outside",
        ))

    # Uploaded 2026 actuals — green
    live_labels = [l for l, t in zip(history_labels, history_types) if t == "Uploaded Actual"]
    live_vals   = [v for v, t in zip(history_vals,   history_types) if t == "Uploaded Actual"]
    if live_labels:
        fig.add_trace(go.Bar(
            name="Uploaded Actuals (2026)",
            x=live_labels, y=live_vals,
            marker_color="rgba(0,204,150,0.85)",
            text=[f"{int(v)}" for v in live_vals],
            textposition="outside",
        ))

    # Forecast bars — red
    if forecast_labels:
        fig.add_trace(go.Bar(
            name="AI Forecast",
            x=forecast_labels, y=forecast_vals,
            marker_color="rgba(239,85,59,0.75)",
            text=[f"{int(v)}" for v in forecast_vals],
            textposition="outside",
        ))

    # Stock depletion lines
    if forecast_labels:
        fig.add_trace(go.Scatter(
            name=f"Stock: On-Hand ({on_hand}u)",
            x=forecast_labels, y=stock_onhand,
            mode="lines+markers",
            line=dict(color="#636EFA", dash="dot", width=2),
            marker=dict(size=6),
        ))
        if incoming > 0:
            fig.add_trace(go.Scatter(
                name=f"Stock: + Incoming {incoming}u (arrives W{horizon:02d})",
                x=forecast_labels, y=stock_incoming,
                mode="lines+markers",
                line=dict(color="#AB63FA", dash="dash", width=2),
                marker=dict(size=6),
            ))
        if rec_order > 0:
            final_stock = stock_incoming[-1] if (incoming > 0 and stock_incoming) \
                          else (stock_onhand[-1] if stock_onhand else on_hand)
            fig.add_annotation(
                x=forecast_labels[-1],
                y=float(final_stock) + float(rec_order),
                text=f"📦 +{rec_order}u order arrives next cycle",
                showarrow=True, arrowhead=2, ax=0, ay=-40,
                font=dict(size=10, color="#19D3F3"),
                arrowcolor="#19D3F3",
            )

    # Safety stock floor
    fig.add_hline(
        y=safety_stock, line_dash="longdash", line_color="#FFA15A", line_width=1.5,
        annotation_text=f"Safety Stock: {safety_stock}u",
        annotation_position="bottom right",
    )

    # "You are here" divider — between last history bar and first forecast bar
    if history_labels and forecast_labels:
        x_idx = len(history_labels) - 1
        fig.add_shape(
            type="line",
            x0=x_idx + 0.5, x1=x_idx + 0.5,
            y0=0, y1=1, xref="x", yref="paper",
            line=dict(color="white", width=2),
        )
        fig.add_annotation(
            x=x_idx + 0.5, y=1.02,
            xref="x", yref="paper",
            text=f"📍 {order_label} — Order now",
            showarrow=False,
            font=dict(size=11, color="white"),
        )

    # Event labels on forecast bars
    for _, fc_row in forecast_prod.iterrows():
        wk  = int(fc_row["Week_Num"])
        evt = engine.detect_event_remark(2026, wk, selected_product)
        if evt:
            fig.add_annotation(
                x=f"2026-W{wk:02d}",
                y=float(fc_row["Forecast_PO"]) * 1.14,
                text=f"🎉 {evt}", showarrow=False,
                font=dict(size=10, color="orange"),
            )

    # Event labels on uploaded actuals
    for _, row in history_rows[history_rows["Year"] == 2026].iterrows():
        evt = str(row["Event_Remark"])
        if evt and evt != "nan":
            fig.add_annotation(
                x=wlabel(row),
                y=float(row["Retailer_PO_After_Events"]) * 1.14,
                text=f"🎉 {evt}", showarrow=False,
                font=dict(size=10, color="lightgreen"),
            )

    fig.update_layout(
        barmode="overlay",
        xaxis=dict(title="Week", categoryorder="array", categoryarray=all_labels),
        yaxis_title="Units",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
        margin=dict(t=90, b=40),
        height=480,
    )

    st.plotly_chart(fig, use_container_width=True)

    if incoming > 0:
        st.caption(
            f"Blue dotted = on-hand ({on_hand}u) depleting · "
            f"Purple dashed = including incoming {incoming}u arriving W{delivery_start+horizon-1:02d} · "
            f"📦 = recommended order of {rec_order}u arriving next cycle."
        )
    else:
        st.caption(
            f"Blue dotted = on-hand ({on_hand}u) depleting week by week. "
            f"No incoming shipments this cycle. "
            + (f"📦 = recommended order of {rec_order}u arrives after W{delivery_end:02d}." if rec_order > 0 else "")
        )

except Exception as e:
    st.info(f"Chart unavailable: {e}")

# ─────────────────────────────────────────────────────────────────
# DECISION SUPPORT
# ─────────────────────────────────────────────────────────────────
st.divider()
st.subheader("🤖 AI Decision Support")

rec_qty = float(p_data["recommended_order"])

if rec_qty == 0:
    st.success(
        f"✅ **No order required.** On-hand ({p_data['on_hand']}u) covers "
        f"the {horizon}-week delivery window."
    )
else:
    st.info(
        f"**AI Recommendation:** Order **{int(rec_qty)} units** — "
        f"placed at `{order_label}`, delivered across **{delivery_label}**."
    )

already_confirmed = st.session_state.overrides[selected_product]["confirmed"]
current_override  = st.session_state.overrides[selected_product]["final_qty"]

manager_qty = st.number_input(
    "Manager Override (units):",
    min_value=0.0,
    value=current_override,
    step=10.0,
    disabled=already_confirmed,
    help="Locked after confirming.",
    key=f"input_{selected_product}",
)

if not already_confirmed:
    st.session_state.overrides[selected_product]["final_qty"] = manager_qty

delta = int(manager_qty - rec_qty)
if already_confirmed:
    st.caption(f"✅ Order confirmed at {int(manager_qty)} units.")
elif delta > 0:
    st.caption(f"📈 +{delta} units above AI recommendation")
elif delta < 0:
    st.caption(f"📉 {abs(delta)} units below AI recommendation")
else:
    st.caption("✅ Matching AI recommendation")

if not already_confirmed:
    impact = engine.evaluate_override(p_data, manager_qty)
    risk_col1, risk_col2 = st.columns(2)
    with risk_col1:
        st.write(f"**Stockout Risk:** {impact['new_stockout_risk']}")
        st.write(f"**Overstock Risk:** {impact['new_overstock_risk']}")
    with risk_col2:
        st.write(f"**Discount Savings:** ${impact['discount_saving']:,.2f}")
        st.write(f"**Holding Cost ({horizon}W):** ${impact['holding_cost_lt']:,.2f}")
    for warning in impact["override_warnings"]:
        st.warning(warning)

if not already_confirmed:
    if st.button(f"✅ Confirm Order for {selected_product}", type="primary"):
        st.session_state.overrides[selected_product]["confirmed"] = True
        st.session_state.overrides[selected_product]["final_qty"] = manager_qty
        qty_label = f"{int(manager_qty)} units" if manager_qty > 0 else "No order"
        st.success(f"**{selected_product}** locked: {qty_label} — delivery {delivery_label}.")
        st.rerun()
else:
    st.info(f"✅ {selected_product} confirmed. Switch products to confirm remaining ones.")

# ─────────────────────────────────────────────────────────────────
# FULL PLAN SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────
st.divider()
st.subheader("📋 Full Order Plan — All Products")

summary_rows = []
for _, row in mrp_df.iterrows():
    prod      = row["product"]
    entry     = st.session_state.overrides.get(prod, {})
    final_qty = entry.get("final_qty", row["recommended_order"])
    confirmed = entry.get("confirmed", False)
    hw        = int(row["forecast_horizon_weeks"])
    summary_rows.append({
        "Product":           prod,
        "Order At":          order_label,
        "Delivery":          f"2026-W{delivery_start:02d} → 2026-W{delivery_start+hw-1:02d}",
        "Lead Time (wks)":   hw,
        "On Hand":           row["on_hand"],
        "Incoming":          row["incoming"],
        f"Forecast ({hw}W)": row["forecast_lt"],
        "AI Rec. Order":     int(row["recommended_order"]),
        "Manager Order":     int(final_qty),
        "Override?":         "✏️ Yes" if int(final_qty) != int(row["recommended_order"]) else "—",
        "Status":            "✅ Confirmed" if confirmed else "⏳ Pending",
        "Stockout Risk":     row["stockout_risk"],
        "Ageing Risk":       row["ageing_risk"],
    })

st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────────
# LOCK CYCLE & EXPORT
# ─────────────────────────────────────────────────────────────────
st.divider()
all_confirmed = all(v["confirmed"] for v in st.session_state.overrides.values())

if not all_confirmed:
    st.info(f"Confirm all {len(pending)} remaining product(s) to lock and export.")
else:
    st.success(
        f"✅ All confirmed at **{order_label}**. "
        f"Export then upload **2026-W{st.session_state.expected_week:02d}** actuals to continue."
    )

col1, col2 = st.columns([1, 3])
with col1:
    if st.button("🚀 Lock Cycle & Export Plan", disabled=not all_confirmed, type="primary"):
        export_rows = []
        for _, row in mrp_df.iterrows():
            prod      = row["product"]
            final_qty = st.session_state.overrides[prod]["final_qty"]
            hw        = int(row["forecast_horizon_weeks"])
            export_rows.append({
                "Product":                prod,
                "Order_At":               order_label,
                "Delivery_Window":        f"2026-W{delivery_start:02d} to 2026-W{delivery_start+hw-1:02d}",
                "Forecast_Horizon_Weeks": hw,
                "On_Hand":                row["on_hand"],
                "Incoming":               row["incoming"],
                "Forecast_LT_Total":      row["forecast_lt"],
                "Avg_Weekly_Demand":      row["avg_weekly_demand"],
                "Safety_Stock":           row["safety_stock"],
                "Net_Requirement":        row["net_requirement"],
                "AI_Recommended_Order":   int(row["recommended_order"]),
                "Final_Order":            int(final_qty),
                "Manager_Overrode":       int(final_qty) != int(row["recommended_order"]),
                "Stockout_Risk":          row["stockout_risk"],
                "Overstock_Risk":         row["overstock_risk"],
                "Ageing_Risk":            row["ageing_risk"],
                "Discount_Rate_Pct":      int(row["discount_rate"] * 100),
                "Discount_Saving_$":      row["discount_saving"],
                "Holding_Cost_LT_$":      row["holding_cost_lt"],
            })

        export_df = pd.DataFrame(export_rows)
        fname = f"confirmed_plan_{order_label.replace(' ', '_')}.csv"
        export_df.to_csv(fname, index=False)
        st.session_state.cycle_confirmed = True
        st.balloons()
        st.rerun()
