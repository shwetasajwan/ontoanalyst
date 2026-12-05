"""
Analysis Runners
================
Each function receives (df, detected) and renders directly into Streamlit.
Libraries used per analysis:
  - Forecasting      : Prophet (auto seasonality) with 90% confidence bands
  - Seasonality      : statsmodels STL decomposition
  - Regression       : sklearn RandomForest + LinearRegression + feature importance
  - Segmentation     : sklearn KMeans + elbow method + PCA scatter + radar chart
  - Anomaly          : sklearn IsolationForest + Z-score overlay
  - Market basket    : mlxtend Apriori + association_rules
  - CLV              : lifetimes BG/NBD + Gamma-Gamma (falls back to simple if sparse)
  - RFM              : pure pandas quartile scoring
  - Everything else  : pandas + plotly
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from core.semantic import get_columns_of_type

BLUE   = "#378ADD"
TEAL   = "#1D9E75"
AMBER  = "#EF9F27"
CORAL  = "#D85A30"
PURPLE = "#7F77DD"
RED    = "#E24B4A"
GRAY   = "#888780"
SEQ    = px.colors.qualitative.Set2


# ── helpers ────────────────────────────────────────────────────────────────

def _first(detected, *types):
    for t in types:
        cols = get_columns_of_type(detected, t)
        if cols:
            return cols[0]
    return None

def _all(detected, *types):
    result = []
    for t in types:
        result.extend(get_columns_of_type(detected, t))
    return result

def _to_numeric(series):
    if series.dtype == object:
        series = series.astype(str).str.replace(r"[\$,€£¥\s]", "", regex=True)
    return pd.to_numeric(series, errors="coerce")

def _parse_dates(series):
    try:
        return pd.to_datetime(series)
    except Exception:
        return series

def _monthly(df, date_col, value_col):
    df = df.copy()
    df[date_col]  = _parse_dates(df[date_col])
    df[value_col] = _to_numeric(df[value_col])
    df = df.dropna(subset=[date_col, value_col])
    df["_period"] = df[date_col].dt.to_period("M").dt.to_timestamp()
    return df.groupby("_period")[value_col].sum().reset_index().rename(
        columns={"_period": "ds", value_col: "y"}
    )

def _encode_categoricals(df, cat_cols):
    from sklearn.preprocessing import LabelEncoder
    df = df.copy()
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
    return df


# ══════════════════════════════════════════════════════════════════════════
#  1. SALES TREND
# ══════════════════════════════════════════════════════════════════════════

def run_sales_trend(df, detected):
    st.markdown("### Sales Trend Analysis")
    date_col  = _first(detected, "temporal")
    money_col = _first(detected, "monetary")
    cat_col   = _first(detected, "category")

    if not date_col or not money_col:
        st.error(f"Sales trend needs a date column and a monetary column. Detected — date: {date_col}, monetary: {money_col}")
        return

    ts = _monthly(df, date_col, money_col)

    if ts.empty or ts["y"].dropna().empty:
        st.error(f"Could not build a time series from '{date_col}' and '{money_col}'. "
                 f"Check that '{money_col}' contains numeric values.")
        st.write("Sample values:", df[money_col].head(5).tolist())
        return

    ts["MoM_pct"]  = ts["y"].pct_change() * 100
    ts["Rolling3"] = ts["y"].rolling(3, min_periods=1).mean()

    peak_idx    = ts["y"].idxmax()
    worst_idx   = ts["y"].idxmin()
    peak_month  = str(ts.loc[peak_idx, "ds"])[:7]
    worst_month = str(ts.loc[worst_idx, "ds"])[:7]
    avg_growth  = ts["MoM_pct"].mean()
    direction   = "growing" if avg_growth > 0 else "declining"
    total_rev   = ts["y"].sum()
    peak_val    = ts.loc[peak_idx, "y"]
    worst_val   = ts.loc[worst_idx, "y"]
    # Friendly label: prefer "revenue" over raw column name if column isn't already "revenue"
    rev_label   = "revenue" if money_col.lower() != "revenue" else money_col

    st.info(
        f"This chart shows monthly **{rev_label}** aggregated from **{date_col}** across **{len(ts)} months**. "
        f"Total {rev_label} over the period: **{total_rev:,.0f}**. "
        f"Average month-over-month change: **{avg_growth:+.1f}%** — the trend is **{direction}**. "
        f"Best month: **{peak_month}** ({peak_val:,.0f}). "
        f"Weakest month: **{worst_month}** ({worst_val:,.0f}) — gap of {peak_val - worst_val:,.0f} between peak and trough. "
        f"The orange line smooths out month-to-month noise; if it slopes upward the underlying trend is positive regardless of individual dips."
        + (f" The category bar below shows which **{cat_col}** drives the most {rev_label}." if cat_col else "")
    )
    st.divider()

    st.markdown(f"**Monthly {rev_label} over time**")
    st.caption(
        f"Blue bars = total {rev_label} per month. "
        f"Orange line = 3-month rolling average (smooths out noise). "
        f"Look for: consistent upward slope (growth), regular dips at the same time each year (seasonality), "
        f"or a sudden drop/spike (one-off event worth investigating)."
    )
    fig = go.Figure()
    fig.add_trace(go.Bar(x=ts["ds"], y=ts["y"], name=rev_label.capitalize(),
                         marker_color=BLUE, opacity=0.7))
    fig.add_trace(go.Scatter(x=ts["ds"], y=ts["Rolling3"],
                             name="3-month rolling avg",
                             line=dict(color=CORAL, width=2)))
    fig.update_layout(title=f"Monthly {rev_label}", xaxis_title="Month",
                      yaxis_title=rev_label.capitalize(), legend_orientation="h")
    st.plotly_chart(fig, use_container_width=True)

    peak_idx = ts["y"].idxmax()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Total {rev_label}", f"{ts['y'].sum():,.0f}")
    c2.metric("Peak month",          str(ts.loc[peak_idx, "ds"])[:7])
    c3.metric("Avg MoM growth",      f"{ts['MoM_pct'].mean():.1f}%")
    c4.metric("Best MoM jump",       f"{ts['MoM_pct'].max():.1f}%")

    if cat_col:
        df2 = df.copy()
        df2[money_col] = _to_numeric(df2[money_col])
        cat_rev = df2.groupby(cat_col)[money_col].sum().reset_index().sort_values(money_col, ascending=False)
        top_cat   = cat_rev.iloc[0][cat_col]
        top_val   = cat_rev.iloc[0][money_col]
        top_share = top_val / cat_rev[money_col].sum() * 100
        st.markdown(f"**{rev_label.capitalize()} by {cat_col}**")
        st.caption(
            f"Total {rev_label} broken down by {cat_col} across the entire period. "
            f"**{top_cat}** is the top contributor at {top_val:,.0f} ({top_share:.0f}% of total). "
            f"Bars are sorted highest to lowest — use this to prioritise which categories to invest in or investigate."
        )
        fig2 = px.bar(cat_rev, x=cat_col, y=money_col, color=cat_col,
                      color_discrete_sequence=SEQ, title=f"{rev_label.capitalize()} by {cat_col}")
        fig2.update_layout(showlegend=False, xaxis_tickangle=-35)
        st.plotly_chart(fig2, use_container_width=True)

    # Clean table: format Month as YYYY-MM, no datetime suffix
    table = ts.copy()
    table["Month"]   = table["ds"].dt.strftime("%Y-%m")
    table["Revenue"] = table["y"].round(0).astype(int)
    table["MoM %"]   = table["MoM_pct"].round(1)
    table["Rolling avg"] = table["Rolling3"].round(0).astype(int)
    st.markdown("**Monthly data table**")
    st.caption("Month-by-month breakdown. MoM % = change vs prior month. Rolling avg = 3-month average.")
    st.dataframe(table[["Month","Revenue","MoM %","Rolling avg"]], use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  2. FORECASTING — Prophet
# ══════════════════════════════════════════════════════════════════════════

def run_forecasting(df, detected):
    from prophet import Prophet

    st.markdown("### Demand / Sales Forecasting")
    date_col  = _first(detected, "temporal")
    money_col = _first(detected, "monetary")

    if not date_col or not money_col:
        st.warning(f"Forecasting needs a date and a revenue column. Detected — date: {date_col}, monetary: {money_col}")
        return

    ts = _monthly(df, date_col, money_col)

    if len(ts) < 4:
        st.warning("Need at least 4 monthly data points for forecasting.")
        return

    n_months = st.slider("Months to forecast ahead", 1, 24, 6)

    last_val   = ts["y"].iloc[-1]
    first_val  = ts["y"].iloc[0]
    overall_chg = ((last_val - first_val) / first_val * 100) if first_val else 0
    st.info(
        f"Forecasting **{money_col}** using **{len(ts)} months** of history from **{date_col}**. "
        f"Revenue moved from {first_val:,.0f} to {last_val:,.0f} over this period "
        f"({overall_chg:+.1f}% overall change). "
        f"Prophet will project the next **{n_months} months** with a 90% confidence band. "
        f"The component charts at the bottom show how much of the forecast is driven by trend vs seasonality."
    )
    # st.divider()
    # st.info("Fitting Prophet model — this may take a few seconds…")
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                daily_seasonality=False, interval_width=0.90,
                changepoint_prior_scale=0.05)
    m.fit(ts)
    future   = m.make_future_dataframe(periods=n_months, freq="MS")
    forecast = m.predict(future)

    merged     = forecast[["ds","yhat","yhat_lower","yhat_upper"]].merge(ts, on="ds", how="left")
    historical = merged[merged["y"].notna()]
    future_df  = merged[merged["y"].isna()]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=historical["ds"], y=historical["y"],
                             name="Actual", mode="lines+markers",
                             line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Scatter(x=future_df["ds"], y=future_df["yhat"],
                             name="Forecast", mode="lines+markers",
                             line=dict(color=CORAL, width=2, dash="dot")))
    fig.add_trace(go.Scatter(
        x=pd.concat([future_df["ds"], future_df["ds"][::-1]]),
        y=pd.concat([future_df["yhat_upper"], future_df["yhat_lower"][::-1]]),
        fill="toself", fillcolor="rgba(216,90,48,0.15)",
        line=dict(color="rgba(0,0,0,0)"), name="90% confidence"))
    fig.update_layout(title="Prophet forecast with 90% confidence interval",
                      legend_orientation="h")
    st.plotly_chart(fig, use_container_width=True)

    out = future_df[["ds","yhat","yhat_lower","yhat_upper"]].copy()
    out.columns = ["Month","Forecast","Lower bound","Upper bound"]
    st.dataframe(out.round(2), use_container_width=True)

    st.subheader("Trend & seasonality components")
    st.pyplot(m.plot_components(forecast), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  3. SEASONALITY — statsmodels STL
# ══════════════════════════════════════════════════════════════════════════

def run_seasonality_analysis(df, detected):
    from statsmodels.tsa.seasonal import STL

    st.markdown("### Seasonality Analysis")
    date_col  = _first(detected, "temporal")
    money_col = _first(detected, "monetary")
    ts = _monthly(df, date_col, money_col).set_index("ds")["y"]

    if len(ts) < 6:
        st.warning("Need at least 6 monthly observations for STL decomposition.")
        return

    period = min(12, len(ts) // 2)
    result = STL(ts, period=period, robust=True).fit()

    seasonal_strength = result.seasonal.std() / (result.seasonal.std() + result.resid.std() + 1e-9)
    peak_month_num    = result.seasonal.groupby(result.seasonal.index.month).mean().idxmax()
    peak_month_name   = pd.Timestamp(f"2000-{peak_month_num:02d}-01").strftime("%B")
    st.info(
        f"STL decomposition of **{money_col}** over **{len(ts)} months** from **{date_col}**. "
        f"Seasonal strength score: **{seasonal_strength:.2f}** "
        f"({'strong — clear repeating pattern' if seasonal_strength > 0.5 else 'moderate' if seasonal_strength > 0.2 else 'weak — mostly trend/noise driven'}). "
        f"The strongest seasonal month is typically **{peak_month_name}**. "
        f"The residual panel shows unexplained variance — large spikes indicate one-off events."
    )
    st.divider()
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                        subplot_titles=["Observed","Trend","Seasonal","Residual"])
    for i, (comp, col) in enumerate(zip(
        [ts, result.trend, result.seasonal, result.resid],
        [BLUE, TEAL, AMBER, GRAY]
    ), 1):
        fig.add_trace(go.Scatter(x=comp.index, y=comp.values,
                                 mode="lines", line=dict(color=col)), row=i, col=1)
    fig.update_layout(height=650, showlegend=False, title="STL decomposition")
    st.plotly_chart(fig, use_container_width=True)

    seasonal_df = pd.DataFrame({"Month": result.seasonal.index.month,
                                 "Effect": result.seasonal.values})
    peak = seasonal_df.groupby("Month")["Effect"].mean().reset_index()
    peak["Month name"] = pd.to_datetime(peak["Month"], format="%m").dt.strftime("%b")
    fig2 = px.bar(peak, x="Month name", y="Effect",
                  color="Effect", color_continuous_scale="RdYlGn",
                  title="Average seasonal effect by month")
    st.plotly_chart(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  4. REGRESSION — sklearn RandomForest + LinearRegression
# ══════════════════════════════════════════════════════════════════════════

def run_regression_modeling(df, detected):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    st.markdown("### Regression / Predictive Modeling")
    num_cols = _all(detected, "numeric", "monetary", "quantity", "satisfaction")
    cat_cols = _all(detected, "category", "channel", "demographic", "geographic")

    if not num_cols:
        st.warning("No numeric columns found.")
        return

    target_col  = st.selectbox("Select target variable", num_cols)
    feature_num = [c for c in num_cols if c != target_col]
    use_cat     = st.multiselect("Include categorical features (optional)", cat_cols)

    df2 = df[feature_num + use_cat + [target_col]].copy()
    for c in feature_num + [target_col]:
        df2[c] = _to_numeric(df2[c])
    df2 = _encode_categoricals(df2, use_cat)
    df2 = df2.dropna()

    if len(df2) < 30:
        st.warning("Not enough rows after filtering.")
        return

    X = df2[feature_num + use_cat]
    y = df2[target_col]

    rf       = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf_cv    = cross_val_score(rf, X, y, cv=5, scoring="r2")
    rf.fit(X, y)

    st.info(
        f"Predicting **{target_col}** from **{len(X.columns)} features** ({', '.join(X.columns)}). "
        f"Random Forest cross-validated R² = **{rf_cv.mean():.3f}** (±{rf_cv.std():.3f}). "
        + ("The model explains most of the variation — strong predictive signal. ✅" if rf_cv.mean() > 0.6 else
           "The model explains moderate variation — some signal but also noise. ⚠️" if rf_cv.mean() > 0.3 else
           "Low R² — the selected features don't strongly predict this target. Consider a different target or more features.")
        + " Feature importance (below) ranks which variables drive predictions most."
    )
    st.divider()
    imp = pd.DataFrame({"Feature": X.columns,
                         "Importance": rf.feature_importances_}).sort_values("Importance")
    fig = px.bar(imp, x="Importance", y="Feature", orientation="h",
                 color="Importance", color_continuous_scale="Blues",
                 title=f"Random Forest feature importance  |  R² = {rf_cv.mean():.3f} ± {rf_cv.std():.3f}")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    pipe  = Pipeline([("sc", StandardScaler()), ("lr", LinearRegression())])
    lr_cv = cross_val_score(pipe, X, y, cv=5, scoring="r2")
    pipe.fit(X, y)
    coef = pd.DataFrame({"Feature": X.columns,
                          "Coefficient": pipe.named_steps["lr"].coef_,
                          "Abs": np.abs(pipe.named_steps["lr"].coef_)}).sort_values("Abs")
    fig2 = px.bar(coef, x="Coefficient", y="Feature", orientation="h",
                  color="Coefficient", color_continuous_scale="RdBu",
                  title=f"Linear regression coefficients  |  R² = {lr_cv.mean():.3f}")
    fig2.update_layout(showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

    y_pred = rf.predict(X)
    fig3 = px.scatter(x=y, y=y_pred, labels={"x": "Actual", "y": "Predicted"},
                      opacity=0.5, trendline="ols",
                      color_discrete_sequence=[PURPLE],
                      title="Actual vs predicted (Random Forest)")
    fig3.add_shape(type="line", x0=y.min(), y0=y.min(), x1=y.max(), y1=y.max(),
                   line=dict(color=GRAY, dash="dash"))
    st.plotly_chart(fig3, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  5. SEGMENTATION — KMeans + elbow + PCA + radar
# ══════════════════════════════════════════════════════════════════════════

def run_customer_segmentation(df, detected):
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    st.markdown("### Customer Segmentation")
    num_cols = _all(detected, "numeric", "monetary", "quantity")
    cat_cols = _all(detected, "category", "demographic", "channel")

    use_num = st.multiselect("Numeric features", num_cols, default=num_cols[:4])
    use_cat = st.multiselect("Categorical features (optional)", cat_cols)

    df2 = df[use_num + use_cat].copy()
    for c in use_num:
        df2[c] = _to_numeric(df2[c])
    df2 = _encode_categoricals(df2, use_cat)
    df2 = df2.dropna()

    if len(df2) < 10:
        st.warning("Not enough rows after cleaning.")
        return

    X = StandardScaler().fit_transform(df2)

    inertias = []
    k_range  = range(2, min(11, len(df2) // 5))
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)

    fig_e = px.line(x=list(k_range), y=inertias, markers=True,
                    labels={"x": "k", "y": "Inertia"},
                    color_discrete_sequence=[TEAL],
                    title="Elbow method — pick k at the bend")
    st.plotly_chart(fig_e, use_container_width=True)

    k  = st.slider("Number of segments", 2, min(10, len(df2) // 5), 4)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    df2["Segment"] = "Segment " + pd.Series(labels).astype(str)

    seg_sizes = pd.Series(labels).value_counts().sort_index()
    st.info(
        f"K-Means clustering with **k={k}** segments across **{len(df2):,} rows** "
        f"using features: **{', '.join(use_num + use_cat)}**. "
        f"Segment sizes: {', '.join([f'Segment {i}: {v}' for i,v in seg_sizes.items()])}. "
        f"The radar chart shows each segment's average profile — look for segments that are distinctly high or low on key features."
    )
    st.divider()
    sizes = df2["Segment"].value_counts().reset_index()
    sizes.columns = ["Segment", "Count"]
    st.plotly_chart(px.pie(sizes, names="Segment", values="Count",
                           color_discrete_sequence=SEQ, hole=0.35),
                    use_container_width=True)

    profile = df2.groupby("Segment")[use_num].mean().round(2)
    st.subheader("Segment profiles")
    st.dataframe(profile, use_container_width=True)

    if len(use_num) >= 3:
        norm = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)
        fig_r = go.Figure()
        for seg in norm.index:
            vals = norm.loc[seg].tolist() + [norm.loc[seg].tolist()[0]]
            cats = use_num + [use_num[0]]
            fig_r.add_trace(go.Scatterpolar(r=vals, theta=cats, fill="toself", name=seg))
        st.markdown("**Segment radar chart**")
        st.caption("Each coloured polygon is a segment. Axes are the numeric features, normalised 0–1. A segment that bulges outward on an axis is above average on that feature. Compare shapes to understand how segments differ — e.g. one segment might be high-spend but low-frequency.")
        fig_r.update_layout(title="Radar chart — segment shape",
                            polar=dict(radialaxis=dict(visible=True, range=[0, 1])))
        st.plotly_chart(fig_r, use_container_width=True)

    if X.shape[1] >= 2:
        pca    = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X)
        pca_df = pd.DataFrame({"PC1": coords[:,0], "PC2": coords[:,1],
                                "Segment": df2["Segment"]})
        st.markdown("**PCA projection (2D)**")
        st.caption("PCA compresses all features into 2 dimensions so you can visually check cluster separation. Well-separated blobs of colour = clean segments. Overlapping blobs = segments share similar characteristics on the chosen features — consider using more/different features or a lower k.")
        st.plotly_chart(px.scatter(pca_df, x="PC1", y="PC2", color="Segment",
                                   color_discrete_sequence=SEQ, opacity=0.65,
                                   title="PCA projection (2D)"),
                        use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  6. ANOMALY DETECTION — IsolationForest
# ══════════════════════════════════════════════════════════════════════════

def run_anomaly_detection(df, detected):
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    st.markdown("### Anomaly / Outlier Detection")
    num_cols = _all(detected, "numeric", "monetary", "quantity")
    df2 = df[num_cols].copy()
    for c in num_cols:
        df2[c] = _to_numeric(df2[c])
    df2 = df2.dropna()

    if len(df2) < 20:
        st.warning("Not enough rows for anomaly detection.")
        return

    contamination = st.slider("Expected anomaly rate (%)", 1, 20, 5) / 100
    X      = StandardScaler().fit_transform(df2)
    iso    = IsolationForest(contamination=contamination, random_state=42)
    labels = iso.fit_predict(X)
    df2["Anomaly"] = np.where(labels == -1, "Anomaly", "Normal")
    df2["score"]   = iso.decision_function(X)

    n_anom = (labels == -1).sum()
    st.info(
        f"Isolation Forest scanned **{len(df2):,} rows** across **{len(num_cols)} numeric columns** "
        f"({', '.join(num_cols)}) and flagged **{n_anom} anomalies** ({n_anom/len(df2)*100:.1f}% of data). "
        f"The score distribution below shows how 'isolated' each point is — lower scores = more anomalous. "
        f"Box plots highlight which columns the anomalies are most extreme in."
    )
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total rows",         len(df2))
    c2.metric("Anomalies detected", n_anom)
    c3.metric("Anomaly rate",       f"{n_anom/len(df2)*100:.1f}%")

    st.plotly_chart(px.histogram(df2, x="score", color="Anomaly",
                                 color_discrete_map={"Normal": TEAL, "Anomaly": RED},
                                 nbins=40, barmode="overlay", opacity=0.7,
                                 title="Anomaly score (lower = more anomalous)"),
                    use_container_width=True)

    st.markdown("**Column-level breakdown of anomalies**")
    st.caption("Each box compares Normal vs Anomaly rows for that column. Red boxes shifted far from the green box show which column values are most extreme in flagged rows — this tells you what makes an anomaly unusual.")
    for col in num_cols[:4]:
        st.plotly_chart(px.box(df2, x="Anomaly", y=col, color="Anomaly",
                               color_discrete_map={"Normal": BLUE, "Anomaly": RED},
                               title=col),
                        use_container_width=True)

    st.subheader("Anomalous rows")
    st.dataframe(df2[df2["Anomaly"] == "Anomaly"].drop(columns=["score","Anomaly"]).head(50),
                 use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  7. MARKET BASKET — mlxtend Apriori
# ══════════════════════════════════════════════════════════════════════════

def run_market_basket(df, detected):
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder

    st.markdown("### Market Basket Analysis")
    txn_col  = _first(detected, "transaction_id")
    prod_col = _first(detected, "product_id")

    if not txn_col or not prod_col:
        st.error("Needs both a transaction ID and product ID column.")
        return

    min_support    = st.slider("Min support",    0.01, 0.20, 0.02, 0.01)
    min_confidence = st.slider("Min confidence", 0.10, 0.90, 0.30, 0.05)
    min_lift       = st.slider("Min lift",       1.0,  5.0,  1.2,  0.1)

    with st.spinner("Running Apriori…"):
        baskets   = df.groupby(txn_col)[prod_col].apply(list).tolist()
        te        = TransactionEncoder()
        basket_df = pd.DataFrame(te.fit(baskets).transform(baskets), columns=te.columns_)
        freq      = apriori(basket_df, min_support=min_support, use_colnames=True)

    if freq.empty:
        st.warning("No frequent itemsets found. Try lowering support.")
        return

    rules = association_rules(freq, metric="lift", min_threshold=min_lift)
    rules = rules[rules["confidence"] >= min_confidence].sort_values("lift", ascending=False)

    c1, c2, c3 = st.columns(3)
    c1.metric("Frequent itemsets", len(freq))
    c2.metric("Association rules", len(rules))
    c3.metric("Max lift", f"{rules['lift'].max():.2f}" if not rules.empty else "—")

    if rules.empty:
        st.warning("No rules met the thresholds.")
        return

    top_rule = rules.iloc[0]
    top_ant  = ", ".join(list(top_rule["antecedents"]))
    top_con  = ", ".join(list(top_rule["consequents"]))
    st.info(
        f"Apriori found **{len(freq)} frequent itemsets** and **{len(rules)} association rules** "
        f"from **{len(baskets):,} transactions** across **{len(te.columns_)} products**. "
        f"Top rule by lift: customers who buy **{top_ant}** also buy **{top_con}** "
        f"(lift = {top_rule['lift']:.2f}, confidence = {top_rule['confidence']:.0%}). "
        f"Lift > 1 means co-purchase is more likely than by chance — the higher the lift, the stronger the association."
    )
    st.divider()
    display = rules[["antecedents","consequents","support","confidence","lift"]].copy()
    display["antecedents"] = display["antecedents"].apply(lambda x: ", ".join(list(x)))
    display["consequents"] = display["consequents"].apply(lambda x: ", ".join(list(x)))
    st.dataframe(display.head(30).round(4), use_container_width=True)

    st.plotly_chart(px.scatter(rules.head(50), x="support", y="confidence",
                               size="lift", color="lift",
                               color_continuous_scale="Viridis",
                               hover_data=["antecedents","consequents"],
                               title="Support vs confidence (bubble = lift)"),
                    use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  8. RFM — pandas
# ══════════════════════════════════════════════════════════════════════════

def run_rfm(df, detected):
    st.markdown("### RFM Analysis (Recency, Frequency, Monetary)")
    st.info(
        "Scores each customer on three dimensions: how recently they purchased (Recency), how often they purchase (Frequency), and how much they spend (Monetary). Each dimension is split into quartiles (1–4) and the scores are combined to classify customers into segments like Champions, Loyal, At Risk, and Lost. This is a proven framework for prioritising retention efforts and personalising outreach."
    )
    st.divider()
    # ── Column auto-detection with manual override ─────────────────────────
    auto_cust  = _first(detected, "customer_id")
    auto_date  = _first(detected, "temporal")
    auto_money = _first(detected, "monetary")

    all_cols = list(df.columns)
    text_cols    = [c for c in all_cols if df[c].dtype == object or str(df[c].dtype) == "string"]
    date_like    = [c for c in all_cols if "date" in c.lower() or "time" in c.lower() or "dt" in c.lower() or "day" in c.lower()]
    numeric_cols = [c for c in all_cols if pd.api.types.is_numeric_dtype(df[c])]

    with st.expander("⚙️ Column mapping (auto-detected — click to override)", expanded=(not auto_cust or not auto_date or not auto_money)):
        col1, col2, col3 = st.columns(3)
        cust_col = col1.selectbox(
            "Customer ID column",
            options=["(none)"] + all_cols,
            index=(["(none)"] + all_cols).index(auto_cust) if auto_cust in all_cols else 0,
            key="rfm_cust"
        )
        date_col = col2.selectbox(
            "Date column",
            options=["(none)"] + all_cols,
            index=(["(none)"] + all_cols).index(auto_date) if auto_date in all_cols else 0,
            key="rfm_date"
        )
        money_col = col3.selectbox(
            "Revenue / monetary column",
            options=["(none)"] + all_cols,
            index=(["(none)"] + all_cols).index(auto_money) if auto_money in all_cols else 0,
            key="rfm_money"
        )

    if "(none)" in [cust_col, date_col, money_col]:
        st.warning(
            f"RFM needs a **customer ID**, a **date**, and a **revenue** column.  \n"
            f"Auto-detected — customer: `{auto_cust}`, date: `{auto_date}`, revenue: `{auto_money}`.  \n"
            f"Use the expander above to set them manually if detection was wrong."
        )
        return

    # ── Build per-customer RFM table ───────────────────────────────────────
    df2 = df[[cust_col, date_col, money_col]].copy()
    df2[date_col]  = _parse_dates(df2[date_col])
    df2[money_col] = _to_numeric(df2[money_col])
    df2 = df2.dropna(subset=[cust_col, date_col, money_col])

    if df2.empty:
        st.error(
            f"After cleaning, no rows remain. Check that `{date_col}` contains parseable "
            f"dates and `{money_col}` contains numeric values."
        )
        st.write("Sample raw values — date:", df[date_col].dropna().head(3).tolist(),
                 " | money:", df[money_col].dropna().head(3).tolist())
        return

    n_customers = df2[cust_col].nunique()
    st.caption(f"Building RFM from **{len(df2):,} transactions** across **{n_customers:,} customers**")

    snapshot = df2[date_col].max() + pd.Timedelta(days=1)
    rfm = df2.groupby(cust_col).agg(
        Recency  =(date_col,  lambda x: (snapshot - x.max()).days),
        Frequency=(date_col,  "count"),
        Monetary =(money_col, "sum"),
    ).reset_index()

    # ── Quartile scoring with graceful fallback ────────────────────────────
    for col, asc in [("Recency", False), ("Frequency", True), ("Monetary", True)]:
        n_unique = rfm[col].nunique()
        n_bins   = min(4, n_unique)          # can't have more bins than unique values
        try:
            if n_bins < 2:
                rfm[f"{col}_Score"] = 2
            else:
                labels = list(range(n_bins, 0, -1)) if not asc else list(range(1, n_bins + 1))
                rfm[f"{col}_Score"] = pd.qcut(
                    rfm[col], n_bins, labels=labels, duplicates="drop"
                ).astype(int)
        except Exception:
            rfm[f"{col}_Score"] = 2

    max_score = rfm["Recency_Score"].max()   # adapt thresholds to actual score range

    def _seg(r):
        rs, fs, ms = r["Recency_Score"], r["Frequency_Score"], r["Monetary_Score"]
        hi = max_score
        if rs >= hi     and fs >= hi     and ms >= hi:     return "Champion"
        if rs >= hi - 1 and fs >= hi - 1:                  return "Loyal"
        if rs >= hi:                                        return "Recent"
        if fs >= hi - 1 and ms >= hi - 1:                  return "Potential loyalist"
        if rs <= 2      and fs >= hi - 1:                   return "At risk"
        if rs == 1      and fs == 1:                        return "Lost"
        return "Others"

    rfm["Segment"] = rfm.apply(_seg, axis=1)

    # ── Charts & metrics ───────────────────────────────────────────────────
    seg_counts = rfm["Segment"].value_counts().reset_index()
    seg_counts.columns = ["Segment", "count"]

    fig = px.pie(seg_counts, names="Segment", values="count",
                 color_discrete_sequence=SEQ, hole=0.35,
                 title="RFM customer segments")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**RFM customer segments**")
    c1, c2, c3, c4 = st.columns(4)
    for label, col in zip(["Champion","Loyal","At risk","Lost"], [c1,c2,c3,c4]):
        col.metric(label, int((rfm["Segment"] == label).sum()))

    seg_summary = rfm.groupby("Segment")[["Recency","Frequency","Monetary"]].mean().round(1)
    st.dataframe(seg_summary, use_container_width=True)

    # Only plot scatter if Monetary has variance (avoids flat/empty chart)
    if rfm["Monetary"].nunique() > 1 and rfm["Frequency"].nunique() > 1:
        plot_df = rfm[rfm["Monetary"] > 0].copy()
        plot_df["_size"] = plot_df["Monetary"].clip(upper=plot_df["Monetary"].quantile(0.95))
        st.markdown("**Customer scatter — Frequency vs Monetary**")
        st.caption("Each dot is a customer. X = how often they buy, Y = how much they spend. Colour = recency score (green = recently active, red = dormant). Top-right green dots are Champions — buy often, spend a lot, still active. Top-right red dots are high-value customers drifting away — priority for win-back.")
        st.plotly_chart(px.scatter(
            plot_df, x="Frequency", y="Monetary",
            color="Recency_Score", size="_size",
            color_continuous_scale="RdYlGn",
            hover_data=[cust_col, "Segment"], opacity=0.6,
            title="Frequency vs monetary (colour = recency score)"
        ), use_container_width=True)

    # ── Bar: avg monetary by segment ───────────────────────────────────────
    seg_bar = rfm.groupby("Segment")["Monetary"].mean().reset_index().sort_values("Monetary", ascending=False)
    st.markdown("**Average revenue per customer by segment**")
    st.caption("Mean total spend for each RFM segment. Use this to quantify the revenue gap between best and worst segments and size the opportunity in each retention tier.")
    st.plotly_chart(px.bar(seg_bar, x="Segment", y="Monetary",
                           color="Monetary", color_continuous_scale="Blues",
                           title="Average revenue per customer by segment"),
                    use_container_width=True)

    with st.expander("Full RFM table"):
        st.dataframe(rfm.sort_values("Monetary", ascending=False), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  9. CLV — lifetimes BG/NBD + Gamma-Gamma
# ══════════════════════════════════════════════════════════════════════════

def run_clv_analysis(df, detected):
    st.markdown("### Customer Lifetime Value (CLV)")
    st.info(
        "Estimates how much revenue each customer is expected to generate over their relationship with the business. When enough repeat purchase data exists, it uses the BG/NBD model (Beta-Geometric / Negative Binomial Distribution) to predict future purchase frequency, combined with the Gamma-Gamma model to estimate expected spend per transaction. Without sufficient repeat data it falls back to historical revenue totals. CLV helps you decide how much to invest in acquiring and retaining different customer types."
    )
    st.divider()
    try:
        from lifetimes import BetaGeoFitter, GammaGammaFitter
        from lifetimes.utils import summary_data_from_transaction_data
        HAS_LIFETIMES = True
    except ImportError:
        HAS_LIFETIMES = False

    cust_col  = _first(detected, "customer_id")
    date_col  = _first(detected, "temporal")
    money_col = _first(detected, "monetary")

    if not money_col or not date_col:
        st.warning(f"CLV needs a monetary and date column. Detected — monetary: {money_col}, date: {date_col}")
        return

    df2 = df.copy()
    df2[date_col]  = _parse_dates(df2[date_col])
    df2[money_col] = _to_numeric(df2[money_col])

    if not cust_col:
        st.info("No customer ID column found — showing aggregate revenue analysis instead.")
        clv_agg = df2[[money_col]].dropna()
        c1, c2, c3 = st.columns(3)
        c1.metric("Total revenue",   f"{clv_agg[money_col].sum():,.2f}")
        c2.metric("Avg order value", f"{clv_agg[money_col].mean():.2f}")
        c3.metric("Total orders",    f"{len(clv_agg):,}")
        st.plotly_chart(px.histogram(clv_agg, x=money_col, nbins=40,
                                     color_discrete_sequence=[PURPLE],
                                     title="Revenue per order distribution"),
                        use_container_width=True)
        return

    df2 = df2.dropna(subset=[cust_col, date_col, money_col])

    if HAS_LIFETIMES and df2[cust_col].nunique() > 50:
        st.info("Using BG/NBD + Gamma-Gamma model (lifetimes library).")
        summary = summary_data_from_transaction_data(
            df2, cust_col, date_col, money_col,
            observation_period_end=df2[date_col].max()
        )
        bgf = BetaGeoFitter(penalizer_coef=0.01)
        bgf.fit(summary["frequency"], summary["recency"], summary["T"])
        summary["pred_90d"] = bgf.conditional_expected_number_of_purchases_up_to_time(
            90, summary["frequency"], summary["recency"], summary["T"]
        )
        repeat = summary[summary["frequency"] > 0]
        if len(repeat) > 10:
            ggf = GammaGammaFitter(penalizer_coef=0.01)
            ggf.fit(repeat["frequency"], repeat["monetary_value"])
            summary.loc[repeat.index, "exp_avg_rev"] = ggf.conditional_expected_average_profit(
                repeat["frequency"], repeat["monetary_value"]
            )
        summary["clv_90d"] = summary["pred_90d"] * summary.get("exp_avg_rev", summary["monetary_value"])

        c1, c2, c3 = st.columns(3)
        c1.metric("Avg predicted purchases (90d)", f"{summary['pred_90d'].mean():.2f}")
        c2.metric("Median CLV (90d)",              f"{summary['clv_90d'].median():.2f}")
        c3.metric("Top 10% CLV threshold",         f"{summary['clv_90d'].quantile(0.9):.2f}")

        st.plotly_chart(px.histogram(summary, x="clv_90d", nbins=40,
                                     color_discrete_sequence=[PURPLE],
                                     title="Predicted 90-day CLV per customer"),
                        use_container_width=True)
        st.subheader("Top 20 by CLV")
        st.dataframe(summary.nlargest(20, "clv_90d")[["frequency","recency","monetary_value","clv_90d"]].round(2),
                     use_container_width=True)
    else:
        st.info("Using historical CLV (simple method).")
        clv = df2.groupby(cust_col).agg(
            Total_Revenue=(money_col, "sum"),
            Purchases    =(money_col, "count"),
            Avg_Order    =(money_col, "mean"),
        ).reset_index()

        c1, c2, c3 = st.columns(3)
        c1.metric("Avg revenue / customer", f"{clv['Total_Revenue'].mean():.2f}")
        c2.metric("Avg order value",        f"{clv['Avg_Order'].mean():.2f}")
        c3.metric("Avg purchases",          f"{clv['Purchases'].mean():.1f}")

        st.plotly_chart(px.histogram(clv, x="Total_Revenue", nbins=40,
                                     color_discrete_sequence=[PURPLE],
                                     title="Revenue distribution per customer"),
                        use_container_width=True)
        st.dataframe(clv.nlargest(20, "Total_Revenue").round(2), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  10. CORRELATION
# ══════════════════════════════════════════════════════════════════════════

def run_correlation_analysis(df, detected):
    st.markdown("### Correlation Analysis")
    num_cols = _all(detected, "numeric", "monetary", "quantity", "satisfaction")
    df2 = df[num_cols].copy()
    for c in num_cols:
        df2[c] = _to_numeric(df2[c])
    df2 = df2.dropna(axis=1, how="all")

    method = st.radio("Correlation method", ["pearson", "spearman"], horizontal=True)
    corr   = df2.corr(method=method)

    # Dynamic description
    strong = [(corr.columns[i], corr.columns[j], round(corr.iloc[i,j],2))
              for i in range(len(corr.columns))
              for j in range(i+1, len(corr.columns))
              if abs(corr.iloc[i,j]) > 0.4]
    strong.sort(key=lambda x: -abs(x[2]))
    desc_extra = (f" Strongest relationship: **{strong[0][0]}** vs **{strong[0][1]}** (r = {strong[0][2]:+.2f})."
                  if strong else " No strong correlations (|r| > 0.4) found — variables appear mostly independent.")
    st.info(
        f"Showing {method} correlation across **{len(num_cols)} numeric columns** ({', '.join(num_cols)}). "
        f"Each cell shows the relationship between two variables — values near +1 mean they rise together, "
        f"near -1 mean one rises as the other falls, near 0 means no linear link." + desc_extra
    )
    st.divider()
    st.plotly_chart(px.imshow(corr, color_continuous_scale="RdBu_r",
                              zmin=-1, zmax=1, text_auto=".2f", aspect="auto",
                              title=f"{method.capitalize()} correlation matrix"),
                    use_container_width=True)

    pairs = []
    for i in range(len(corr.columns)):
        for j in range(i + 1, len(corr.columns)):
            r = corr.iloc[i, j]
            if abs(r) > 0.4:
                pairs.append({"Column A": corr.columns[i], "Column B": corr.columns[j],
                               "r": round(r, 3)})
    if pairs:
        pdf = pd.DataFrame(pairs).sort_values("r", key=abs, ascending=False)
        st.dataframe(pdf, use_container_width=True)
        row = pdf.iloc[0]
        st.markdown(f"**Scatter: {row['Column A']} vs {row['Column B']} (r = {row['r']:+.3f})**")
        st.caption(f"Each dot is one row. The OLS trendline shows the average relationship. A tight cluster around the line = strong correlation. A wide scatter = weak correlation even if r is moderate. Outliers far from the line may be worth investigating individually.")
        st.plotly_chart(px.scatter(df2, x=row["Column A"], y=row["Column B"],
                                   trendline="ols", opacity=0.5,
                                   color_discrete_sequence=[PURPLE],
                                   title=f"Strongest correlation: {row['Column A']} vs {row['Column B']}"),
                        use_container_width=True)
    else:
        st.info("No correlations found above |r| = 0.4.")


# ══════════════════════════════════════════════════════════════════════════
#  11. DISTRIBUTION
# ══════════════════════════════════════════════════════════════════════════

def run_distribution_analysis(df, detected):
    st.markdown("### Distribution & Descriptive Statistics")
    num_cols = _all(detected, "numeric", "monetary", "quantity", "satisfaction")
    df2 = df[num_cols].copy()
    for c in num_cols:
        df2[c] = _to_numeric(df2[c])

    skewed = [c for c in num_cols if abs(df2[c].dropna().skew()) > 1]
    st.info(
        f"Analysing **{len(num_cols)} numeric columns**: {', '.join(num_cols)}. "
        f"The table below shows mean, median, std dev, min/max and quartiles for each. "
        + (f"Columns **{', '.join(skewed)}** appear skewed (|skewness| > 1) — their histograms will show a long tail. " if skewed else "")
        + "Box plots at the bottom show spread and flag outliers as points beyond the whiskers."
    )
    st.divider()
    st.dataframe(df2.describe().round(3), use_container_width=True)

    cols = st.columns(2)
    for i, col in enumerate(num_cols[:8]):
        series = df2[col].dropna()
        if series.empty:
            continue
        fig = px.histogram(series, nbins=40, title=col,
                           color_discrete_sequence=[BLUE if i % 2 == 0 else TEAL])
        fig.update_layout(showlegend=False, height=260)
        cols[i % 2].plotly_chart(fig, use_container_width=True)

    st.plotly_chart(px.box(df2, title="Box plots — outlier overview",
                           color_discrete_sequence=SEQ),
                    use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  12. GEOGRAPHIC
# ══════════════════════════════════════════════════════════════════════════

def run_geographic_analysis(df, detected):
    st.markdown("### Geographic / Regional Analysis")
    geo_col   = _first(detected, "geographic")
    money_col = _first(detected, "monetary")
    qty_col   = _first(detected, "quantity")

    df2       = df.copy()
    value_col = money_col or qty_col
    if value_col:
        df2[value_col] = _to_numeric(df2[value_col])

    grouped = df2.groupby(geo_col).agg(
        Total  =(value_col, "sum")  if value_col else (geo_col, "count"),
        Average=(value_col, "mean") if value_col else (geo_col, "count"),
        Count  =(geo_col,  "count"),
    ).reset_index().sort_values("Total", ascending=False)

    top_region   = grouped.iloc[0][geo_col]
    top_total    = grouped.iloc[0]["Total"]
    avg_valid    = grouped["Average"].dropna()
    top_avg_row  = grouped.loc[avg_valid.idxmax()] if not avg_valid.empty else grouped.iloc[0]
    n_regions    = len(grouped)
    metric_label = value_col or "transactions"
    st.info(
        f"This chart shows **{metric_label}** broken down by **{geo_col}** across {n_regions} regions. "
        f"**{top_region}** leads in total {metric_label} ({top_total:,.0f}). "
        f"**{top_avg_row[geo_col]}** has the highest average per transaction ({top_avg_row['Average']:,.1f}), "
        f"which may indicate a premium or high-value market. "
        f"Look for regions with high average but low total — they are underserved opportunities."
    )
    st.divider()
    st.markdown(f"**Total {metric_label} by {geo_col}**")
    st.caption(f"Absolute total — shows which {geo_col} contributes most overall. Sorted left-to-right highest to lowest.")
    st.plotly_chart(px.bar(grouped, x=geo_col, y="Total",
                           color="Total", color_continuous_scale="Teal",
                           title=f"Total by {geo_col}"),
                    use_container_width=True)
    st.markdown(f"**Average {metric_label} per transaction by {geo_col}**")
    st.caption(f"Average per row — a region with high average but low total has fewer but higher-value transactions. Compare with the chart above to spot under-served premium markets.")
    st.plotly_chart(px.bar(grouped, x=geo_col, y="Average",
                           color="Average", color_continuous_scale="Blues",
                           title=f"Average by {geo_col}"),
                    use_container_width=True)
    st.markdown("**Full data table**")
    st.dataframe(grouped.round(2), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  13. CATEGORY PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════

def run_category_performance(df, detected):
    st.markdown("### Category Performance Analysis")
    cat_col   = _first(detected, "category")
    money_col = _first(detected, "monetary")
    qty_col   = _first(detected, "quantity")
    sat_col   = _first(detected, "satisfaction")

    df2 = df.copy()
    agg = {}
    if money_col:
        df2[money_col] = _to_numeric(df2[money_col]); agg["Revenue"]    = (money_col, "sum")
    if qty_col:
        df2[qty_col]   = _to_numeric(df2[qty_col]);   agg["Quantity"]   = (qty_col,   "sum")
    if sat_col:
        df2[sat_col]   = _to_numeric(df2[sat_col]);   agg["Avg Rating"] = (sat_col,   "mean")
    agg["Count"] = (cat_col, "count")

    grouped  = df2.groupby(cat_col).agg(**agg).reset_index()
    sort_col = "Revenue" if "Revenue" in grouped else "Count"
    grouped  = grouped.sort_values(sort_col, ascending=False)

    n_cats    = len(grouped)
    top_cat   = grouped.iloc[0][cat_col]
    top_val   = grouped.iloc[0][sort_col]
    top3_pct  = grouped.head(3)[sort_col].sum() / grouped[sort_col].sum() * 100 if grouped[sort_col].sum() > 0 else 0
    st.info(
        f"Comparing **{n_cats} {cat_col}** categories by **{sort_col.lower()}**. "
        f"**{top_cat}** is the top performer with {top_val:,.0f}. "
        f"The top 3 categories account for **{top3_pct:.0f}%** of total {sort_col.lower()}. "
        f"The Pareto chart (cumulative % line) shows how many categories you need to cover 80% of {sort_col.lower()}."
        + (" The bubble chart compares revenue vs satisfaction to spot quality vs growth opportunities." if sat_col else "")
    )
    st.divider()
    if "Revenue" in grouped:
        grouped["Cumulative %"] = grouped["Revenue"].cumsum() / grouped["Revenue"].sum() * 100
        st.markdown("**Revenue by category — Pareto chart**")
        st.caption(f"Bars show total revenue per category (left axis). The red line is the cumulative % — where it crosses 80% shows how many categories drive 80% of revenue (the 80/20 rule). Categories to the right of that point are long-tail contributors.")
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=grouped[cat_col], y=grouped["Revenue"],
                             name="Revenue", marker_color=AMBER), secondary_y=False)
        fig.add_trace(go.Scatter(x=grouped[cat_col], y=grouped["Cumulative %"],
                                 name="Cumulative %", mode="lines+markers",
                                 line=dict(color=RED)), secondary_y=True)
        fig.update_yaxes(title_text="Revenue", secondary_y=False)
        fig.update_yaxes(title_text="Cumulative %", range=[0,110], secondary_y=True)
        fig.update_layout(title="Pareto chart", xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)

    if "Avg Rating" in grouped and "Revenue" in grouped:
        st.markdown("**Revenue vs average rating — opportunity matrix**")
        st.caption("Each bubble is a category. Size = number of transactions. Top-right = high revenue AND high satisfaction (star performers). Bottom-right = high revenue but low satisfaction (quality risk). Top-left = high satisfaction but low revenue (growth opportunity). Bottom-left = low on both (review or retire).")
        st.plotly_chart(px.scatter(grouped, x="Revenue", y="Avg Rating",
                                   size="Count", text=cat_col,
                                   color="Revenue", color_continuous_scale="Viridis",
                                   title="Revenue vs avg rating"),
                        use_container_width=True)

    st.dataframe(grouped.round(2), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  14. SATISFACTION
# ══════════════════════════════════════════════════════════════════════════

def run_satisfaction_analysis(df, detected):
    st.markdown("### Customer Satisfaction Analysis")
    sat_col  = _first(detected, "satisfaction")
    cat_col  = _first(detected, "category")
    chan_col = _first(detected, "channel")
    dem_cols = _all(detected, "demographic")

    if not sat_col:
        st.warning("No satisfaction or rating column found in this dataset.")
        return

    df2 = df.copy()
    df2[sat_col] = _to_numeric(df2[sat_col])
    df2 = df2.dropna(subset=[sat_col])

    sat_mean   = df2[sat_col].mean()
    sat_median = df2[sat_col].median()
    sat_min    = df2[sat_col].min()
    sat_max    = df2[sat_col].max()
    group_cols = [c for c in [cat_col, chan_col] + dem_cols[:2] if c]
    st.info(
        f"Analysing **{sat_col}** across **{len(df2):,} responses**. "
        f"Scores range from {sat_min:.0f} to {sat_max:.0f} with a mean of **{sat_mean:.2f}** and median of **{sat_median:.2f}**. "
        + (f"Mean vs median difference of {abs(sat_mean-sat_median):.2f} suggests a skewed distribution. " if abs(sat_mean-sat_median) > 0.3 else "Mean and median are close — scores are fairly symmetric. ")
        + (f"Charts below break scores down by: **{', '.join(group_cols)}**." if group_cols else "")
    )
    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean",     f"{df2[sat_col].mean():.2f}")
    c2.metric("Median",   f"{df2[sat_col].median():.2f}")
    c3.metric("Std dev",  f"{df2[sat_col].std():.2f}")
    c4.metric("Responses", len(df2))

    st.markdown("**Score distribution**")
    st.caption(f"How {sat_col} scores are spread across all responses. A single peak = consistent experience. Two peaks (bimodal) = two very different customer groups. A left skew = more low scores than expected.")
    st.plotly_chart(px.histogram(df2, x=sat_col, nbins=20,
                                 color_discrete_sequence=[PURPLE],
                                 title="Satisfaction distribution"),
                    use_container_width=True)

    for group_col in [cat_col, chan_col] + dem_cols[:2]:
        if group_col:
            avg = df2.groupby(group_col)[sat_col].mean().reset_index()
            avg.columns = [group_col, "Mean score"]
            avg = avg.sort_values("Mean score", ascending=False)
            best  = avg.iloc[0][group_col]
            worst = avg.iloc[-1][group_col]
            st.markdown(f"**Average {sat_col} by {group_col}**")
            st.caption(f"Mean score per {group_col}. **{best}** scores highest; **{worst}** lowest. Low-scoring groups are priority areas for service improvement.")
            st.plotly_chart(px.bar(avg, x=group_col, y="Mean score",
                                   color="Mean score", color_continuous_scale="RdYlGn",
                                   title=f"Avg satisfaction by {group_col}"),
                            use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  15. DISCOUNT EFFECTIVENESS
# ══════════════════════════════════════════════════════════════════════════

def run_discount_effectiveness(df, detected):
    st.markdown("### Discount / Promotion Effectiveness")
    money_col = _first(detected, "monetary")
    cat_col   = _first(detected, "category")

    # ── Pick the best discount column ──────────────────────────────────────
    # Prefer: boolean flag > numeric amount > text sensitivity label
    disc_candidates = get_columns_of_type(detected, "discount")
    disc_col = None
    disc_amount_col = None   # separate numeric amount column if present

    for col in disc_candidates:
        if df[col].dtype == bool or pd.api.types.is_bool_dtype(df[col]):
            disc_col = col          # boolean flag — ideal for has/hasn't split
            break
    if not disc_col:
        for col in disc_candidates:
            if pd.api.types.is_numeric_dtype(df[col].dtype):
                disc_col = col
                disc_amount_col = col
                break
    if not disc_col and disc_candidates:
        disc_col = disc_candidates[0]   # text fallback

    if not disc_col or not money_col:
        st.warning("Need a discount column and a revenue column.")
        return

    df2 = df.copy()
    df2[money_col] = _to_numeric(df2[money_col])

    # ── Build Has_Discount flag with clean string labels ───────────────────
    if df2[disc_col].dtype == bool:
        df2["Has_Discount"] = df2[disc_col].map({True: "With discount", False: "No discount"})
    else:
        numeric_disc = _to_numeric(df2[disc_col]).fillna(0)
        df2["Has_Discount"] = (numeric_disc > 0).map({True: "With discount", False: "No discount"})

    cmap = {"With discount": CORAL, "No discount": TEAL}

    disc_rate     = (df2["Has_Discount"] == "With discount").mean() * 100
    with_group    = df2[df2["Has_Discount"] == "With discount"][money_col]
    without_group = df2[df2["Has_Discount"] == "No discount"][money_col]
    with_mean     = with_group.mean()
    without_mean  = without_group.mean()
    all_discounted = without_group.empty

    # ── Overall summary ────────────────────────────────────────────────────
    if all_discounted:
        st.info(
            f"**100% of transactions have a discount** (column: **{disc_col}** — no zero values found). "
            f"There is no undiscounted baseline to compare against, so discount vs no-discount comparison is not applicable. "
            f"The charts below instead analyse how **discount size** relates to **{money_col}** and how discount levels vary across categories."
        )
    else:
        diff_pct  = ((with_mean - without_mean) / without_mean * 100)
        direction = "higher" if diff_pct > 0 else "lower"
        st.info(
            f"**{disc_rate:.1f}%** of transactions used a discount (column: **{disc_col}**). "
            f"Discounted orders average **{with_mean:,.1f}** vs **{without_mean:,.1f}** for non-discounted — "
            f"that is **{abs(diff_pct):.1f}% {direction}**. "
            + ("Discounts appear to attract higher-value orders. ✅" if diff_pct > 5 else
               "Discounts appear to attract lower-value orders — review whether they are necessary. ⚠️" if diff_pct < -5 else
               "Discount and non-discount orders have similar revenue — discounts may not be driving uplift.")
        )
    st.divider()

    # ── Chart 1: Box plot ──────────────────────────────────────────────────
    if not all_discounted:
        st.markdown("**Revenue distribution: discounted vs non-discounted orders**")
        st.caption(
            f"Each box shows the spread of **{money_col}** for its group. "
            f"The line inside is the median, the box covers the middle 50% of orders, "
            f"and whiskers extend to the typical min/max. Overlapping boxes mean similar revenue between groups; "
            f"a clearly higher box means that group tends to generate more."
        )
        st.plotly_chart(px.box(df2, x="Has_Discount", y=money_col,
                               color="Has_Discount", color_discrete_map=cmap,
                               title="Revenue: discount vs no discount"),
                        use_container_width=True)
        comp = df2.groupby("Has_Discount")[money_col].agg(["mean","median","count"]).reset_index()
        comp.columns = ["Group","Mean revenue","Median revenue","Count"]
        st.dataframe(comp.round(2), use_container_width=True)

    # ── Chart 2: Scatter ───────────────────────────────────────────────────
    if disc_amount_col and df2[disc_amount_col].nunique() > 5:
        df2["_disc_num"] = _to_numeric(df2[disc_amount_col])
        disc_revenue_corr = df2["_disc_num"].corr(df2[money_col])
        disc_min = df2["_disc_num"].min()
        disc_max = df2["_disc_num"].max()
        rev_at_low_disc  = df2[df2["_disc_num"] <= df2["_disc_num"].quantile(0.25)][money_col].mean()
        rev_at_high_disc = df2[df2["_disc_num"] >= df2["_disc_num"].quantile(0.75)][money_col].mean()
        st.markdown("**How does discount size relate to revenue?**")
        st.caption(
            f"Each dot is one transaction. X-axis = **{disc_amount_col}** ({disc_min:.0f}–{disc_max:.0f}%), "
            f"Y-axis = **{money_col}**. Correlation r = **{disc_revenue_corr:+.2f}** — "
            + ("positive: higher discounts tend to come with more revenue (expensive items get bigger discounts). "
               if disc_revenue_corr > 0.1 else
               "negative: higher discounts are associated with lower revenue. "
               if disc_revenue_corr < -0.1 else
               "near-zero: discount % alone doesn't predict revenue. ")
            + f"Transactions with low discount (bottom 25%) average **{rev_at_low_disc:,.0f}** in {money_col}; "
            f"high discount (top 25%) average **{rev_at_high_disc:,.0f}**. "
            f"The wide vertical spread means many other factors (product price, category, units sold) dominate."
        )
        st.plotly_chart(px.scatter(df2.dropna(subset=["_disc_num", money_col]),
                                   x="_disc_num", y=money_col,
                                   opacity=0.4, trendline="ols",
                                   labels={"_disc_num": disc_amount_col},
                                   color_discrete_sequence=[PURPLE],
                                   title=f"Discount amount vs revenue (OLS trendline)"),
                        use_container_width=True)

    # ── Chart 3: Usage by category ─────────────────────────────────────────
    if cat_col:
        disc_by_cat = df2.groupby(cat_col)["Has_Discount"].apply(
            lambda x: (x == "With discount").mean()
        ).reset_index()
        disc_by_cat.columns = [cat_col, "Discount rate"]
        disc_by_cat = disc_by_cat.sort_values("Discount rate", ascending=False)
        all_same = disc_by_cat["Discount rate"].nunique() == 1
        max_cat  = disc_by_cat.iloc[0][cat_col]
        min_cat  = disc_by_cat.iloc[-1][cat_col]
        st.markdown(f"**Discount usage rate by {cat_col}**")
        st.caption(
            f"Bar height = share of transactions in that {cat_col} that had a discount applied. "
            + (f"All categories show 100% discount rate — every order in this dataset carries a discount, "
               f"confirming discounting is universal and not targeted. This limits the ability to measure promotional lift."
               if all_same else
               f"**{max_cat}** is discounted most frequently; **{min_cat}** least. "
               f"Categories close to 100% are always discounted — consider whether those are genuine promotions or just standard pricing.")
        )
        st.plotly_chart(px.bar(disc_by_cat, x=cat_col, y="Discount rate",
                               color="Discount rate", color_continuous_scale="Oranges",
                               title=f"Discount usage rate by {cat_col}"),
                        use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  16. CHURN RISK
# ══════════════════════════════════════════════════════════════════════════

def run_churn_analysis(df, detected):
    st.markdown("### Churn Risk Analysis")
    cust_col  = _first(detected, "customer_id")
    date_col  = _first(detected, "temporal")
    money_col = _first(detected, "monetary")

    if not cust_col:
        st.warning("Churn analysis requires a customer ID column. This dataset has none.")
        return
    if not date_col:
        st.warning("Churn analysis requires a date column to track activity over time.")
        return

    df2 = df.copy()
    df2[date_col] = _parse_dates(df2[date_col])
    if money_col:
        df2[money_col] = _to_numeric(df2[money_col])

    snapshot   = df2[date_col].max()
    churn_days = st.slider("Days of inactivity = churned", 30, 365, 90)

    agg_dict = {"Last_Purchase": (date_col, "max"), "Visits": (date_col, "count")}
    if money_col:
        agg_dict["Total_Spend"] = (money_col, "sum")
    cust = df2.groupby(cust_col).agg(**agg_dict).reset_index()
    if "Total_Spend" not in cust.columns:
        cust["Total_Spend"] = 0
    cust["Days_Inactive"] = (snapshot - cust["Last_Purchase"]).dt.days
    cust["Risk"] = pd.cut(cust["Days_Inactive"],
                          bins=[-1, churn_days//3, churn_days*2//3, churn_days, 9999],
                          labels=["Active","At risk","High risk","Churned"])

    n_active   = int((cust["Risk"] == "Active").sum())
    n_risk     = int((cust["Risk"] == "At risk").sum())
    n_high     = int((cust["Risk"] == "High risk").sum())
    n_churned  = int((cust["Risk"] == "Churned").sum())
    churn_rate = (n_high + n_churned) / len(cust) * 100
    st.info(
        f"Tracking **{len(cust):,} customers** via **{cust_col}** and **{date_col}**. "
        f"Inactivity threshold: **{churn_days} days**. "
        f"**{n_active}** Active, **{n_risk}** At Risk, **{n_high}** High Risk, **{n_churned}** Churned. "
        f"Combined high-risk + churned rate: **{churn_rate:.1f}%**. "
        f"Focus immediate retention action on the {n_risk + n_high} At Risk / High Risk customers before they are lost."
    )
    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    for label, col in zip(["Active","At risk","High risk","Churned"], [c1,c2,c3,c4]):
        col.metric(label, int((cust["Risk"] == label).sum()))

    cmap = {"Active": TEAL, "At risk": AMBER, "High risk": CORAL, "Churned": RED}
    st.plotly_chart(px.pie(cust["Risk"].value_counts().reset_index(),
                           names="Risk", values="count",
                           color="Risk", color_discrete_map=cmap,
                           title="Customer risk distribution"),
                    use_container_width=True)

    st.plotly_chart(px.histogram(cust, x="Days_Inactive", color="Risk",
                                 color_discrete_map=cmap, nbins=40, barmode="stack",
                                 title="Days since last purchase"),
                    use_container_width=True)

    st.dataframe(cust[cust["Risk"].isin(["High risk","Churned"])].sort_values("Days_Inactive", ascending=False).head(50),
                 use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  17. STORE PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════

def run_store_performance(df, detected):
    st.markdown("### Store / Branch Performance Analysis")
    store_col = _first(detected, "store_id")
    money_col = _first(detected, "monetary")

    if not store_col:
        st.warning("Store performance analysis requires a store ID column. This dataset has none.")
        return
    if not money_col:
        st.warning("Store performance analysis requires a monetary/revenue column.")
        return

    df2 = df.copy()
    df2[money_col] = _to_numeric(df2[money_col])

    perf = df2.groupby(store_col).agg(
        Revenue     =(money_col, "sum"),
        Avg_Ticket  =(money_col, "mean"),
        Transactions=(store_col, "count"),
    ).reset_index().sort_values("Revenue", ascending=False)

    top_store  = perf.iloc[0][store_col]
    top_rev    = perf.iloc[0]["Revenue"]
    bot_store  = perf.iloc[-1][store_col]
    bot_rev    = perf.iloc[-1]["Revenue"]
    rev_gap    = top_rev / bot_rev if bot_rev > 0 else 0
    st.info(
        f"Comparing **{len(perf)} stores** by **{money_col}**. "
        f"Top performer: **{top_store}** ({top_rev:,.0f}). "
        f"Bottom performer: **{bot_store}** ({bot_rev:,.0f}). "
        f"The top store generates **{rev_gap:.1f}x** more revenue than the bottom. "
        f"The scatter plot maps transaction volume vs average ticket — use it to spot upsell vs footfall opportunities."
    )
    st.divider()
    st.plotly_chart(px.bar(perf.head(25), x=store_col, y="Revenue",
                           color="Revenue", color_continuous_scale="Teal",
                           title="Top 25 stores by revenue"),
                    use_container_width=True)
    st.plotly_chart(px.scatter(perf, x="Transactions", y="Avg_Ticket",
                               size="Revenue", color="Revenue",
                               hover_data=[store_col], color_continuous_scale="Viridis",
                               title="Transactions vs avg ticket"),
                    use_container_width=True)
    st.dataframe(perf.round(2), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  18. PRICE ELASTICITY
# ══════════════════════════════════════════════════════════════════════════

def run_price_elasticity(df, detected):
    st.markdown("### Price Elasticity Analysis")
    money_col = _first(detected, "monetary")
    qty_col   = _first(detected, "quantity")
    cat_col   = _first(detected, "category")

    if not money_col:
        st.warning("Price elasticity requires a price/monetary column.")
        return
    if not qty_col:
        st.warning("Price elasticity requires a quantity/demand column. This dataset has none.")
        return

    df2 = df.copy()
    df2[money_col] = _to_numeric(df2[money_col])
    df2[qty_col]   = _to_numeric(df2[qty_col])
    df2 = df2.dropna(subset=[money_col, qty_col])

    corr_val  = df2[money_col].corr(df2[qty_col])
    price_rng = f"{df2[money_col].min():,.1f} – {df2[money_col].max():,.1f}"
    qty_rng   = f"{df2[qty_col].min():,.1f} – {df2[qty_col].max():,.1f}"
    st.info(
        f"Measuring how **{qty_col}** responds to changes in **{money_col}** across **{len(df2):,} rows**. "
        f"Price range: {price_rng}. Quantity range: {qty_rng}. "
        f"Correlation between price and quantity: **r = {corr_val:+.2f}** — "
        + ("negative correlation confirms elastic demand (price up → quantity down). 📉" if corr_val < -0.2 else
           "positive correlation suggests Giffen-like or bundle behaviour (price up → quantity up). 📈" if corr_val > 0.2 else
           "near-zero correlation — quantity doesn't strongly respond to price in this dataset.")
        + " The decile chart smooths out noise to show the average demand curve."
    )
    st.divider()
    st.plotly_chart(px.scatter(df2, x=money_col, y=qty_col,
                               color=cat_col, trendline="ols", opacity=0.5,
                               color_discrete_sequence=SEQ,
                               title="Price vs quantity (OLS trendline)"),
                    use_container_width=True)

    df2["price_bin"] = pd.qcut(df2[money_col], 10, duplicates="drop").astype(str)
    binned = df2.groupby("price_bin")[qty_col].mean().reset_index()
    st.plotly_chart(px.line(binned, x="price_bin", y=qty_col, markers=True,
                            color_discrete_sequence=[CORAL],
                            title="Avg quantity by price decile"),
                    use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  DISPATCH TABLE
# ══════════════════════════════════════════════════════════════════════════

ANALYSIS_RUNNERS = {
    "sales_trend":           run_sales_trend,
    "forecasting":           run_forecasting,
    "seasonality_analysis":  run_seasonality_analysis,
    "correlation_analysis":  run_correlation_analysis,
    "regression_modeling":   run_regression_modeling,
    "distribution_analysis": run_distribution_analysis,
    "geographic_analysis":   run_geographic_analysis,
    "category_performance":  run_category_performance,
    "rfm_analysis":          run_rfm,
    "customer_segmentation": run_customer_segmentation,
    "market_basket":         run_market_basket,
    "anomaly_detection":     run_anomaly_detection,
    "clv_analysis":          run_clv_analysis,
    "satisfaction_analysis": run_satisfaction_analysis,
    "discount_effectiveness":run_discount_effectiveness,
    "churn_analysis":        run_churn_analysis,
    "store_performance":     run_store_performance,
    "price_elasticity":      run_price_elasticity,
}