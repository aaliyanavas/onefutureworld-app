import io
import math
import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# ─────────────────────────────────────────────────────────────────
# MODULE-LEVEL GLOBALS (populated by _initialise())
# These are set once when the module is first imported via app.py,
# or when running directly in terminal mode.
# ─────────────────────────────────────────────────────────────────
model      = None
scaler     = None
metadata   = None
database   = None
forecast_2026 = None   # exposed so app.py can read it for the trend chart

# ═════════════════════════════════════════════════════════════════
# SECTION 1–8  MODEL TRAINING  (wrapped so import is side-effect-free)
# ═════════════════════════════════════════════════════════════════

def _load_and_train(csv_path="input.csv"):
    """
    Load input.csv, clean it, engineer lag features, train the
    LinearRegression model, and return everything the rest of the
    module needs.  Called once at import time (or when data refreshes).
    """
    global model, scaler, metadata, database

    # 1. Load
    db = pd.read_csv(csv_path)
    db = db.dropna(axis=1, how="all")

    # 2. Basic cleanup
    if "Date" in db.columns:
        db = db.drop(columns=["Date"])
    db = db.sort_values(by=["Product", "Year", "Week_Num"]).reset_index(drop=True)

    # 3. Lag features
    db["Lag1"] = db.groupby("Product")["Retailer_PO_After_Events"].shift(1)
    db["Lag2"] = db.groupby("Product")["Retailer_PO_After_Events"].shift(2)
    db = db.dropna().reset_index(drop=True)

    # 4. Train / test split
    train_df = db[db["Year"] <= 2024].copy()
    test_df  = db[db["Year"] == 2025].copy()

    # Guard: if either split is empty, input.csv is missing historical data
    # (most likely caused by uploading a new-data file that overwrote the full history)
    if len(train_df) == 0 or len(test_df) == 0:
        raise ValueError(
            f"input.csv is missing historical data — "
            f"train rows: {len(train_df)}, test rows: {len(test_df)}. "
            f"Years found: {sorted(db['Year'].unique())}. "
            f"The file may have been overwritten with only new actuals. "
            f"Restore the full input.csv (2021–2025 history) and re-upload."
        )

    target_col  = "Retailer_PO_After_Events"
    X_train_raw = train_df.drop(columns=[target_col])
    y_train     = train_df[target_col]
    X_test_raw  = test_df.drop(columns=[target_col])
    y_test      = test_df[target_col]

    # 5. Preprocess
    X_train, X_test, _scaler, _metadata = _preprocess(X_train_raw, X_test_raw)

    # 6. Train
    _model = LinearRegression()
    _model.fit(X_train, y_train)

    database = db
    model    = _model
    scaler   = _scaler
    metadata = _metadata

    return _model, _scaler, _metadata, db, X_test, y_test


def _preprocess(X_train, X_test):
    numeric_cols     = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    _scaler = MinMaxScaler(feature_range=(0, 1))

    X_train_num = pd.DataFrame(
        _scaler.fit_transform(X_train[numeric_cols]),
        columns=numeric_cols, index=X_train.index
    )
    X_test_num = pd.DataFrame(
        _scaler.transform(X_test[numeric_cols]),
        columns=numeric_cols, index=X_test.index
    )

    X_train_cat = pd.get_dummies(X_train[categorical_cols], drop_first=True, dtype=int)
    X_test_cat  = pd.get_dummies(X_test[categorical_cols],  drop_first=True, dtype=int)
    X_test_cat  = X_test_cat.reindex(columns=X_train_cat.columns, fill_value=0)

    _metadata = {
        "numeric_cols":    numeric_cols,
        "categorical_cols": categorical_cols,
        "train_cat_cols":  X_train_cat.columns.tolist(),
    }

    X_train_processed = pd.concat([X_train_num, X_train_cat], axis=1)
    X_test_processed  = pd.concat([X_test_num,  X_test_cat],  axis=1)

    return X_train_processed, X_test_processed, _scaler, _metadata


def prepare_single_row_for_prediction(row_df, _scaler, _metadata):
    numeric_cols   = _metadata["numeric_cols"]
    categorical_cols = _metadata["categorical_cols"]
    train_cat_cols = _metadata["train_cat_cols"]

    row_num = pd.DataFrame(
        _scaler.transform(row_df[numeric_cols]),
        columns=numeric_cols, index=row_df.index
    )
    row_cat = pd.get_dummies(row_df[categorical_cols], drop_first=True, dtype=int)
    row_cat = row_cat.reindex(columns=train_cat_cols, fill_value=0)

    return pd.concat([row_num, row_cat], axis=1)


# ═════════════════════════════════════════════════════════════════
# SECTION 9  EVENT & LAUNCH HELPERS
# ═════════════════════════════════════════════════════════════════

def detect_event_remark(year, week, product):
    remarks = []
    if week in [5, 6]:  remarks.append("Chinese New Year")
    if week == 7:       remarks.append("Valentine's Day")
    if week == 12:      remarks.append("IT Show")
    if week == 35:      remarks.append("COMEX")
    if week == 45:      remarks.append("11.11 Sales")
    if week == 47:      remarks.append("Black Friday / Cyber Monday")
    if week == 51:      remarks.append("Christmas Sales")
    return "; ".join(remarks)


def quarter_from_week(week):
    if 1 <= week <= 13:  return "Q1"
    if 14 <= week <= 26: return "Q2"
    if 27 <= week <= 39: return "Q3"
    return "Q4"


# Historical launch uplift profiles per product.
HISTORICAL_LAUNCH_PROFILES = {
    "Headphones": [
        [1.405, 1.516, 1.542, 1.504],
        [1.322, 1.408, 1.342, 1.452, 1.435],
        [1.383, 1.308, 1.375],
        [1.156, 1.155, 1.165],
    ],
    "True Wireless": [
        [1.449, 1.430, 1.477, 1.445],
        [1.452, 1.517, 1.431, 1.464, 1.437],
        [1.264, 1.253, 1.210, 1.268],
        [1.185, 1.168, 1.171],
    ],
    "Soundbars": [
        [1.265, 1.308, 1.294, 1.293, 1.333],
        [1.217, 1.265, 1.261, 1.208],
    ],
    "Speakers": [
        [1.200, 1.185, 1.170, 1.155],
    ],
}

# Edit this list to add confirmed upcoming launches.
UPCOMING_LAUNCHES = [
    # {
    #     "product":     "Headphones",
    #     "launch_name": "Bose QuietComfort Ultra Headphones Gen 3",
    #     "start_week":  28,
    #     "start_year":  2026,
    # },
]


def predict_launch_uplift_profile(product):
    profiles = HISTORICAL_LAUNCH_PROFILES.get(product, [])
    if not profiles:
        return [1.15, 1.12, 1.10]

    durations = [len(p) for p in profiles]
    predicted_duration = int(round(sum(durations) / len(durations)))
    max_len = max(durations)
    padded  = [p + [p[-1]] * (max_len - len(p)) for p in profiles]

    n = len(padded)
    weights = list(range(1, n + 1))

    weighted_profile = []
    for week_idx in range(predicted_duration):
        week_uplifts = [padded[i][week_idx] for i in range(n)]
        w_avg = sum(w * u for w, u in zip(weights, week_uplifts)) / sum(weights)
        weighted_profile.append(w_avg)

    decay = 0.95
    return [round(u * decay, 4) for u in weighted_profile]


def get_launch_uplift_for_week(product, year, week_num):
    for launch in UPCOMING_LAUNCHES:
        if launch["product"] != product or launch["start_year"] != year:
            continue
        profile = predict_launch_uplift_profile(product)
        launch_weeks = list(range(launch["start_week"],
                                  launch["start_week"] + len(profile)))
        if week_num in launch_weeks:
            week_index = week_num - launch["start_week"]
            return profile[week_index], launch["launch_name"]
    return 1.0, ""


# ═════════════════════════════════════════════════════════════════
# SECTION 10  2026 FORECAST GENERATION
# ═════════════════════════════════════════════════════════════════

def _build_forecast_2026():
    """
    Generate the 2026 forecast DataFrame and expose it globally.
    Each product is forecast across its own lead-time horizon
    (e.g. Soundbars = 5 weeks, Headphones = 2 weeks) so the
    demand signal and recommended order both reflect the real
    planning window the manager needs to cover.
    """
    global forecast_2026

    full_df = database.copy()
    forecast_results = []

    for product in full_df["Product"].unique():
        product_df = full_df[full_df["Product"] == product].sort_values(
            by=["Year", "Week_Num"]
        ).copy()

        lag1    = float(product_df.iloc[-1]["Retailer_PO_After_Events"])
        lag2    = float(product_df.iloc[-2]["Retailer_PO_After_Events"])
        base_po = float(product_df.iloc[-1]["Base_PO_Before_Events"])

        # Use this product's lead time as the forecast horizon
        lead_weeks = SUPPLIER_CONFIG["lead_time_weeks"].get(product, 3)

        for week_ahead in range(1, lead_weeks + 1):
            week_num     = week_ahead
            quarter      = quarter_from_week(week_num)
            event_remark = detect_event_remark(2026, week_num, product)

            future_row = pd.DataFrame([{
                "Year": 2026, "Quarter": quarter, "Week_Num": week_num,
                "Product": product, "Base_PO_Before_Events": base_po,
                "Event_Remark": event_remark, "Lag1": lag1, "Lag2": lag2,
            }])

            future_processed = prepare_single_row_for_prediction(future_row, scaler, metadata)
            pred = float(model.predict(future_processed)[0])

            launch_uplift, launch_name = get_launch_uplift_for_week(product, 2026, week_num)
            if launch_uplift > 1.0:
                pred = pred * launch_uplift
                if launch_name and launch_name not in event_remark:
                    event_remark = (event_remark + "; " + launch_name).strip("; ")

            forecast_results.append({
                "Year": 2026, "Quarter": quarter, "Week_Num": week_num,
                "Product": product, "Forecast_PO": round(pred, 2),
                "Event_Remark": event_remark,
                "Forecast_Horizon_Weeks": lead_weeks,   # carried through for app.py chart
            })

            lag2    = lag1
            lag1    = pred
            base_po = pred

    fc = pd.DataFrame(forecast_results)
    fc.to_csv("forecast_2026.csv", index=False)

    # Merge lead-time-horizon totals per product
    totals = (
        fc.groupby("Product", as_index=False)["Forecast_PO"]
        .sum()
        .rename(columns={"Forecast_PO": "Forecast_LT_Total"})
    )
    forecast_2026 = fc.merge(totals, on="Product", how="left")
    return forecast_2026


# ═════════════════════════════════════════════════════════════════
# SECTION 11a  WAREHOUSE / SUPPLIER CONFIG
# ═════════════════════════════════════════════════════════════════

WAREHOUSE_CONFIG = {
    "total_capacity": 5000,
    "current_stock": {
        # On-hand at start of 2026-W01, after W52 2025 demand consumed.
        # W51 snapshot minus W52 actual sales (from input.csv):
        #   Headphones:    420 - 141 = 279
        #   Speakers:      310 - 105 = 205
        #   True Wireless: 550 - 186 = 364
        #   Soundbars:     160 -  52 = 108
        "Headphones":    279,
        "Speakers":      205,
        "True Wireless": 364,
        "Soundbars":     108,
    },
    "incoming_shipments": {
        # No pending shipments at start of 2026 — clean slate.
        # First order placed by the manager in the app will be
        # the first incoming, arriving lead_time weeks later.
        "Headphones":    0,
        "Speakers":      0,
        "True Wireless": 0,
        "Soundbars":     0,
    },
}

SUPPLIER_CONFIG = {
    "lead_time_weeks": {
        "Headphones":    2,
        "True Wireless": 2,
        "Speakers":      3,
        "Soundbars":     5,
    },
    "moq": {
        "Headphones":   100,
        "Speakers":      80,
        "True Wireless": 120,
        "Soundbars":     50,
    },
    "bulk_discounts": {
        "Headphones":    [(300, 0.10), (200, 0.06), (100, 0.03)],
        "Speakers":      [(250, 0.10), (160, 0.06), (80,  0.03)],
        "True Wireless": [(350, 0.10), (240, 0.06), (120, 0.03)],
        "Soundbars":     [(150, 0.10), (100, 0.06), (50,  0.03)],
    },
    "base_unit_cost": {
        "Headphones":   320,
        "Speakers":     180,
        "True Wireless": 250,
        "Soundbars":    420,
    },
}

INVENTORY_CONFIG = {
    "weekly_holding_cost_pct": 0.005,
    "max_shelf_weeks":         8,
    "safety_stock_weeks":      1,
}


# ═════════════════════════════════════════════════════════════════
# SECTION 11b  MRP CORE
# ═════════════════════════════════════════════════════════════════

def get_bulk_discount(product, order_qty):
    tiers = SUPPLIER_CONFIG["bulk_discounts"].get(product, [])
    for min_qty, discount in sorted(tiers, key=lambda x: -x[0]):
        if order_qty >= min_qty:
            return discount
    return 0.0


def _load_warehouse_state():
    """
    Load warehouse state from warehouse_state.json if it exists
    (written by app.py after each actuals upload), otherwise fall
    back to the hardcoded WAREHOUSE_CONFIG defaults.
    """
    import json, os
    path = "warehouse_state.json"
    if os.path.exists(path):
        with open(path, "r") as f:
            state = json.load(f)
        return {
            "current_stock":      {p: v["on_hand"]  for p, v in state.items()},
            "incoming_shipments": {p: v["incoming"] for p, v in state.items()},
            "total_capacity":     WAREHOUSE_CONFIG["total_capacity"],
        }
    return WAREHOUSE_CONFIG


def compute_mrp(product, forecast_lt_total, horizon_weeks=None):
    """
    horizon_weeks — the number of weeks the forecast covers (= lead time).
    Passed in from run_inventory_engine. Falls back to config lead time if omitted.
    All MRP quantities and holding costs are expressed over this horizon.
    """
    wh         = _load_warehouse_state()
    on_hand    = wh["current_stock"].get(product, 0)
    incoming   = wh["incoming_shipments"].get(product, 0)
    capacity   = wh["total_capacity"]
    moq        = SUPPLIER_CONFIG["moq"].get(product, 0)
    lead_weeks = SUPPLIER_CONFIG["lead_time_weeks"].get(product, 2)
    unit_cost  = SUPPLIER_CONFIG["base_unit_cost"].get(product, 0)
    hold_pct   = INVENTORY_CONFIG["weekly_holding_cost_pct"]
    max_shelf  = INVENTORY_CONFIG["max_shelf_weeks"]
    safety_wks = INVENTORY_CONFIG["safety_stock_weeks"]

    horizon = horizon_weeks if horizon_weeks is not None else lead_weeks

    # Safety stock = 10% of the forecast horizon total
    # Using a percentage of forecast rather than a full week of demand prevents
    # chronic over-ordering when stock already covers the horizon adequately.
    safety_stock      = math.ceil(forecast_lt_total * 0.10)
    avg_weekly_demand = forecast_lt_total / horizon

    # projected_available = on_hand + incoming
    # We do NOT subtract demand_during_lead here because the forecast horizon
    # already equals the lead time — subtracting it would double-count that demand
    # and cause chronic over-ordering even when stock is sufficient.
    projected_available = on_hand + incoming
    net_requirement     = max(0, forecast_lt_total + safety_stock - projected_available)
    net_requirement     = math.ceil(net_requirement)

    if net_requirement > 0 and net_requirement < moq:
        recommended_order = moq
    elif net_requirement == 0:
        recommended_order = 0
    else:
        recommended_order = net_requirement

    # Nudge up to next bulk discount tier if within 30 units
    if recommended_order > 0:
        for min_qty, _ in sorted(SUPPLIER_CONFIG["bulk_discounts"].get(product, []), key=lambda x: x[0]):
            if 0 < min_qty - recommended_order <= 30:
                recommended_order = min_qty
                break

    # Warehouse capacity check
    total_in_wh = sum(wh["current_stock"].values())
    if total_in_wh + recommended_order > capacity:
        recommended_order = min(recommended_order, max(0, capacity - total_in_wh))

    discount_rate    = get_bulk_discount(product, recommended_order)
    effective_cost   = unit_cost * (1 - discount_rate)
    discount_saving  = round(recommended_order * unit_cost * discount_rate, 2)
    # Holding cost expressed over the actual forecast horizon (not a fixed 3W)
    holding_cost_lt  = round(recommended_order * effective_cost * hold_pct * horizon, 2)

    DEMAND_THRESHOLDS = {
        "Headphones":    {"low": 95,  "normal": 130, "high": 180, "peak": 230},
        "Speakers":      {"low": 71,  "normal": 95,  "high": 120, "peak": 150},
        "True Wireless": {"low": 128, "normal": 173, "high": 220, "peak": 280},
        "Soundbars":     {"low": 34,  "normal": 48,  "high": 60,  "peak": 72},
    }
    t = DEMAND_THRESHOLDS.get(product, {"low": 0, "normal": 0, "high": 0, "peak": 0})
    if   avg_weekly_demand >= t["peak"]:   demand_tier = "PEAK"
    elif avg_weekly_demand >= t["high"]:   demand_tier = "HIGH"
    elif avg_weekly_demand >= t["normal"]: demand_tier = "NORMAL"
    else:                                  demand_tier = "LOW"

    # Stockout risk: based on on_hand ONLY — incoming is still in transit,
    # not available to fulfil orders yet.
    coverage_weeks = on_hand / avg_weekly_demand if avg_weekly_demand > 0 else 99
    if coverage_weeks >= horizon:
        stockout_risk = "LOW"
    elif coverage_weeks >= horizon * 0.75:
        stockout_risk = "MEDIUM"
    else:
        stockout_risk = "HIGH"

    post_horizon_stock = on_hand + incoming + recommended_order - forecast_lt_total
    overstock_weeks    = post_horizon_stock / avg_weekly_demand if avg_weekly_demand > 0 else 0
    if   overstock_weeks > max_shelf:       overstock_risk = "HIGH"
    elif overstock_weeks > max_shelf / 2:   overstock_risk = "MEDIUM"
    else:                                   overstock_risk = "LOW"

    if   overstock_weeks > max_shelf:       ageing_risk = "HIGH"
    elif overstock_weeks > max_shelf * 0.6: ageing_risk = "MEDIUM"
    else:                                   ageing_risk = "LOW"

    warnings = []
    if recommended_order == 0 and stockout_risk != "LOW":
        warnings.append("⚠ No reorder triggered but stockout risk is non-trivial — review manually.")
    if recommended_order > net_requirement and recommended_order == moq:
        warnings.append(f"ℹ Order raised to MOQ ({moq} units) — supplier minimum applies.")
    if discount_rate > 0:
        warnings.append(f"✓ Bulk discount applied: {int(discount_rate*100)}% off → saves ${discount_saving:,.2f}.")
    if overstock_risk == "HIGH":
        warnings.append("⚠ HIGH overstock risk — consider reducing order or spreading delivery.")
    if ageing_risk == "HIGH":
        warnings.append("⚠ HIGH ageing risk — excess stock may sit beyond electronics shelf-life window.")
    if stockout_risk == "HIGH":
        warnings.append("🚨 HIGH stockout risk — order urgently or expedite existing shipment.")
    if total_in_wh + recommended_order > capacity * 0.9:
        warnings.append("⚠ Warehouse nearing capacity (>90%) — check space before confirming order.")

    return {
        "product":              product,
        "on_hand":              on_hand,
        "incoming":             incoming,
        "forecast_horizon_weeks": horizon,
        "forecast_lt":          round(forecast_lt_total, 1),  # total over the horizon
        "avg_weekly_demand":    round(avg_weekly_demand, 1),
        "safety_stock":         safety_stock,
        "net_requirement":      net_requirement,
        "recommended_order":    recommended_order,
        "demand_tier":          demand_tier,
        "stockout_risk":        stockout_risk,
        "overstock_risk":       overstock_risk,
        "ageing_risk":          ageing_risk,
        "discount_rate":        discount_rate,
        "discount_saving":      discount_saving,
        "holding_cost_lt":      holding_cost_lt,   # renamed from holding_cost_3w
        "warnings":             warnings,
    }


# ═════════════════════════════════════════════════════════════════
# SECTION 11c  OVERRIDE EVALUATOR
# ═════════════════════════════════════════════════════════════════

def evaluate_override(mrp_result, manager_qty):
    product           = mrp_result["product"]
    on_hand           = mrp_result["on_hand"]
    incoming          = mrp_result["incoming"]
    forecast_lt       = mrp_result["forecast_lt"]
    horizon           = mrp_result["forecast_horizon_weeks"]
    avg_weekly_demand = mrp_result["avg_weekly_demand"]
    recommended_order = mrp_result["recommended_order"]
    unit_cost         = SUPPLIER_CONFIG["base_unit_cost"].get(product, 0)
    hold_pct          = INVENTORY_CONFIG["weekly_holding_cost_pct"]
    max_shelf         = INVENTORY_CONFIG["max_shelf_weeks"]
    lead_weeks        = SUPPLIER_CONFIG["lead_time_weeks"].get(product, 2)
    moq               = SUPPLIER_CONFIG["moq"].get(product, 0)

    delta            = manager_qty - recommended_order
    discount_rate    = get_bulk_discount(product, manager_qty)
    effective_cost   = unit_cost * (1 - discount_rate)
    discount_saving  = round(manager_qty * unit_cost * discount_rate, 2)
    holding_cost_lt  = round(manager_qty * effective_cost * hold_pct * horizon, 2)

    coverage_weeks = on_hand / avg_weekly_demand if avg_weekly_demand > 0 else 99
    if coverage_weeks >= horizon:
        new_stockout_risk = "LOW"
    elif coverage_weeks >= horizon * 0.75:
        new_stockout_risk = "MEDIUM"
    else:
        new_stockout_risk = "HIGH"

    post_horizon_stock = on_hand + incoming + manager_qty - forecast_lt
    overstock_weeks    = post_horizon_stock / avg_weekly_demand if avg_weekly_demand > 0 else 0
    if   overstock_weeks > max_shelf:       new_overstock_risk = "HIGH"
    elif overstock_weeks > max_shelf / 2:   new_overstock_risk = "MEDIUM"
    else:                                   new_overstock_risk = "LOW"

    if   overstock_weeks > max_shelf:       new_ageing_risk = "HIGH"
    elif overstock_weeks > max_shelf * 0.6: new_ageing_risk = "MEDIUM"
    else:                                   new_ageing_risk = "LOW"

    override_warnings = []
    if manager_qty > 0 and manager_qty < moq:
        override_warnings.append(f"🚨 Override qty ({int(manager_qty)}) is below MOQ ({moq}) — supplier may reject this order.")
    if new_stockout_risk == "HIGH":
        override_warnings.append("🚨 Override increases STOCKOUT risk — retailer orders may go unfulfilled.")
    if new_overstock_risk == "HIGH":
        override_warnings.append("⚠ Override increases OVERSTOCK risk — working capital tied up in slow stock.")
    if new_ageing_risk == "HIGH":
        override_warnings.append("⚠ Override increases AGEING risk — excess units may become obsolete.")
    if delta > 0 and discount_rate > mrp_result["discount_rate"]:
        override_warnings.append(f"✓ Override unlocks a better bulk discount: {int(discount_rate*100)}% off.")

    return {
        "manager_qty":        manager_qty,
        "delta_vs_system":    delta,
        "new_stockout_risk":  new_stockout_risk,
        "new_overstock_risk": new_overstock_risk,
        "new_ageing_risk":    new_ageing_risk,
        "discount_rate":      discount_rate,
        "discount_saving":    discount_saving,
        "holding_cost_lt":    holding_cost_lt,
        "override_warnings":  override_warnings,
    }


# ═════════════════════════════════════════════════════════════════
# PUBLIC API — called by app.py
# ═════════════════════════════════════════════════════════════════

def run_inventory_engine(csv_path="input.csv"):
    """
    Train model, generate 2026 forecast, run MRP for all products.
    Returns a DataFrame with one row per product — all columns app.py needs.
    Also sets the module-level `forecast_2026` for the trend chart.
    """
    _load_and_train(csv_path)
    _build_forecast_2026()

    # Each product's total spans its own lead-time horizon (not a fixed 3W)
    forecast_summary = (
        forecast_2026.groupby("Product", as_index=False)
        .agg(
            Forecast_LT_Total=("Forecast_PO", "sum"),
            forecast_horizon_weeks=("Forecast_Horizon_Weeks", "first"),
        )
    )

    mrp_results = []
    for _, row in forecast_summary.iterrows():
        res = compute_mrp(
            row["Product"],
            row["Forecast_LT_Total"],
            horizon_weeks=int(row["forecast_horizon_weeks"]),
        )
        mrp_results.append(res)

    return pd.DataFrame(mrp_results)


# ═════════════════════════════════════════════════════════════════
# TERMINAL MODE  (python forecast.py)
# ═════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Running in terminal mode...")

    _load_and_train()
    _build_forecast_2026()

    print("\n2026 Lead-Time Horizon Forecast:")
    print(forecast_2026)

    # ── MRP Report ────────────────────────────────────────────────
    forecast_summary = (
        forecast_2026.groupby("Product", as_index=False)
        .agg(
            Forecast_LT_Total=("Forecast_PO", "sum"),
            forecast_horizon_weeks=("Forecast_Horizon_Weeks", "first"),
        )
    )
    mrp_plans = {
        row["Product"]: compute_mrp(
            row["Product"], row["Forecast_LT_Total"],
            horizon_weeks=int(row["forecast_horizon_weeks"])
        )
        for _, row in forecast_summary.iterrows()
    }

    W = 70
    print("\n" + "=" * W)
    print("   MRP PLANNING REPORT  |  2026 Lead-Time Horizon  (Distributor View)")
    print("=" * W)
    for product, m in mrp_plans.items():
        hw = m["forecast_horizon_weeks"]
        print(f"\n  ┌── {product} " + "─" * (W - 7 - len(product)))
        print(f"  │  Warehouse stock  : {m['on_hand']} units on-hand  +  {m['incoming']} incoming")
        print(f"  │  {hw}W Forecast       : {m['forecast_lt']} units  (avg {m['avg_weekly_demand']}/wk)  [{m['demand_tier']}]")
        print(f"  │  Safety stock     : {m['safety_stock']} units  |  Net requirement: {m['net_requirement']} units")
        print(f"  │  ➤ RECOMMENDED ORDER : {m['recommended_order']} units")
        disc_str = f"  (bulk discount: {int(m['discount_rate']*100)}%,  saves ${m['discount_saving']:,.2f})" if m["discount_rate"] > 0 else ""
        print(f"  │  Holding cost ({hw} wks) : ${m['holding_cost_lt']:,.2f}{disc_str}")
        print(f"  │  Risk: Stockout → {m['stockout_risk']:<6} | Overstock → {m['overstock_risk']:<6} | Ageing → {m['ageing_risk']}")
        for w in m["warnings"]:
            print(f"  │  {w}")
        print(f"  └" + "─" * (W - 3))

    total_units  = sum(m["recommended_order"] for m in mrp_plans.values())
    total_saving = sum(m["discount_saving"]    for m in mrp_plans.values())
    print(f"\n   TOTAL recommended order : {total_units} units")
    print(f"   TOTAL bulk discount savings : ${total_saving:,.2f}")
    print("=" * W)

    # ── Interactive Manager Override ──────────────────────────────
    print("\n" + "=" * W)
    print("   DECISION SUPPORT — MANAGER OVERRIDE")
    print("   Press Enter to accept the system recommendation,")
    print("   or type a different quantity to see the risk impact.")
    print("=" * W)

    override_results = {}
    for product, m in mrp_plans.items():
        rec = m["recommended_order"]
        print(f"\n  {product}  |  System recommendation: {rec} units")
        raw = input(f"  ➤ Your order quantity (Enter = accept {rec}): ").strip()

        if raw == "" or raw == str(rec):
            override_results[product] = {"accepted": True, "final_qty": rec}
            print(f"  ✓ Accepted: {rec} units.")
        else:
            try:
                manager_qty = int(raw)
                ov = evaluate_override(m, manager_qty)
                override_results[product] = {"accepted": False, "final_qty": manager_qty, "override": ov}
                delta_str = f"+{ov['delta_vs_system']}" if ov["delta_vs_system"] >= 0 else str(ov["delta_vs_system"])
                print(f"  Override: {manager_qty} units  ({delta_str} vs system)")
                print(f"  Risk  →  Stockout: {ov['new_stockout_risk']}  |  Overstock: {ov['new_overstock_risk']}  |  Ageing: {ov['new_ageing_risk']}")
                print(f"  Holding: ${ov['holding_cost_lt']:,.2f}  |  Discount saving: ${ov['discount_saving']:,.2f}")
                for w in ov["override_warnings"]:
                    print(f"  {w}")
            except ValueError:
                print(f"  ⚠ Invalid — keeping system recommendation of {rec} units.")
                override_results[product] = {"accepted": True, "final_qty": rec}

    # ── Final plan & CSV save ─────────────────────────────────────
    print("\n" + "=" * W)
    print("   FINAL CONFIRMED ORDER PLAN")
    print("=" * W)
    grand_total = 0
    for product, res in override_results.items():
        tag = "SYSTEM" if res["accepted"] else "OVERRIDE"
        print(f"  {product:<16}  {res['final_qty']:>5} units  [{tag}]")
        grand_total += res["final_qty"]
    print(f"  {'─'*40}")
    print(f"  {'TOTAL':<16}  {grand_total:>5} units")
    print("=" * W + "\n")

    out_df = pd.DataFrame([
        {
            "Product":                p,
            "On_Hand":                m["on_hand"],
            "Incoming":               m["incoming"],
            "Forecast_Horizon_Weeks": m["forecast_horizon_weeks"],
            "Forecast_LT_Total":      m["forecast_lt"],
            "Avg_Weekly_Demand":      m["avg_weekly_demand"],
            "Safety_Stock":           m["safety_stock"],
            "Net_Requirement":        m["net_requirement"],
            "Recommended_Order":      m["recommended_order"],
            "Final_Order":            override_results[p]["final_qty"],
            "Manager_Overrode":       not override_results[p]["accepted"],
            "Demand_Tier":            m["demand_tier"],
            "Stockout_Risk":          m["stockout_risk"],
            "Overstock_Risk":         m["overstock_risk"],
            "Ageing_Risk":            m["ageing_risk"],
            "Discount_Rate_Pct":      int(m["discount_rate"] * 100),
            "Discount_Saving_$":      m["discount_saving"],
            "Holding_Cost_LT_$":      m["holding_cost_lt"],
        }
        for p, m in mrp_plans.items()
    ])
    out_df.to_csv("mrp_plan_2026.csv", index=False)
    print("MRP plan saved to: mrp_plan_2026.csv")
