import io
import os
import urllib.request
import zipfile

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Zippto Night Owl", layout="wide")

BANDS = ["00-03 (Night)", "04-07", "08-11", "12-15", "16-19", "20-23"]

URL = "https://d2ufls9ug2ki79.cloudfront.net/uploaded/1797833337810-zippto_night_owl_v1.1.zip"

@st.cache_data(show_spinner="Loading and cleaning the official dataset...")
def load():
    raw = os.environ.get("ZIPPTO_ZIP") or io.BytesIO(urllib.request.urlopen(URL, timeout=120).read())
    with zipfile.ZipFile(raw) as z:
        def read(name):
            member = next(m for m in z.namelist() if m.split("/")[-1] == name and "__MACOSX" not in m)
            return pd.read_csv(z.open(member))
        o, stores = read("orders.csv"), read("stores.csv")
        rider, assign = read("cost_rider_by_hour.csv"), read("experiment_assignment.csv")

    # 1. timestamps: rows ending in Z are UTC, convert to IST
    utc = o.created_at.str.endswith("Z")
    ist = pd.to_datetime(o.created_at.str.rstrip("Z").str.replace("T", " "))
    ist[utc] += pd.Timedelta("5h30m")
    o["ist"] = ist
    # 2. one spelling per city
    o["city"] = o.city.str.strip().str.lower().map({
        "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "blr": "Bengaluru",
        "mumbai": "Mumbai", "bombay": "Mumbai", "gurugram": "Gurugram", "gurgaon": "Gurugram",
        "hyderabad": "Hyderabad", "hyd": "Hyderabad"})
    # 3. duplicates, 4. test orders, keep delivered
    o = o.drop_duplicates("order_id")
    df = o[~o.is_test & (o.status == "DELIVERED")].copy()

    launch = pd.Timestamp("2026-09-28")
    df["week"] = (df.ist.dt.normalize() - pd.Timestamp("2026-08-03")).dt.days // 7 + 1
    df["hour"] = df.ist.dt.hour
    cost = rider.set_index("hour").rider_cost_per_order
    df["margin"] = 0.22 * (df.gmv - df.discount) + df.delivery_fee - df.hour.map(cost) - 7
    # night store cost, shared over that city-week's night orders
    since = df.ist >= launch
    night = since & (df.hour < 4)
    days = df[since].groupby("week").ist.apply(lambda t: t.dt.date.nunique())
    open_stores = stores[stores.night_enabled].city.value_counts()
    orders = df[night].groupby(["city", "week"]).size()
    share = {(c, w): open_stores[c] * days[w] * 2300 / n for (c, w), n in orders.items()}
    df.loc[night, "margin"] -= [share[k] for k in zip(df[night].city, df[night].week)]

    df["on_time"] = (df.delivered_minutes <= df.promised_minutes).astype(float).where(df.delivered_minutes.notna())
    df["group"] = df.customer_id.map(assign.set_index("customer_id").experiment_group)
    df["cust"] = df.customer_id
    df["band"] = (df.hour // 4).map(dict(enumerate(BANDS)))
    return df[["cust", "city", "store_id", "week", "band", "group", "gmv", "margin", "on_time"]]

def metrics(g):
    per_customer = g.cust.value_counts()
    return pd.Series({
        "Orders": len(g),
        "GMV (₹)": g.gmv.sum(),
        "AOV (₹)": g.gmv.mean(),
        "Margin/order (₹)": g.margin.mean(),
        "Repeat rate (%)": 100 * (per_customer >= 2).mean(),
        "On-time (%)": 100 * g.on_time.mean(),
    })

df = load()
st.title("Zippto Night Owl: are night orders making money?")

st.sidebar.header("Filters")
def pick(label, options, default=None):
    chosen = st.sidebar.multiselect(label, options, default=default or options)
    return chosen or options

weeks = sorted(df.week.unique().tolist())
f = df[
    df.city.isin(pick("City", sorted(df.city.unique().tolist())))
    & df.band.isin(pick("Hour band", BANDS))
    & df.week.isin(pick("Week (9 = launch)", weeks, [w for w in weeks if w >= 9]))
    & df.group.isin(pick("Experiment group", ["control", "free_delivery"]))
]

if f.empty:
    st.warning("No orders for these filters.")
    st.stop()

cols = st.columns(6)
for col, (name, value) in zip(cols, metrics(f).items()):
    col.metric(name, f"{value:,.0f}" if name in ("Orders", "GMV (₹)") else f"{value:,.2f}")

st.subheader("Weekly trend")
weekly = f.groupby("week")
choice = st.selectbox("Metric", ["Orders", "Margin/order (₹)", "AOV (₹)"])
series = {"Orders": weekly.size(), "Margin/order (₹)": weekly.margin.mean(), "AOV (₹)": weekly.gmv.mean()}
st.line_chart(series[choice])

st.subheader("Drill-down")
level = st.radio("Break down by", ["city", "band", "week", "group"], horizontal=True)
table = pd.DataFrame({k: metrics(g) for k, g in f.groupby(level)}).T
st.dataframe(table.round(2))

city = st.selectbox("See stores inside a city", sorted(f.city.unique().tolist()))
stores = pd.DataFrame({k: metrics(g) for k, g in f[f.city == city].groupby("store_id")}).T
st.dataframe(stores.round(2))

st.caption("Delivered, cleaned orders. Night margin includes store cost, shared over each city-week's night orders. "
           "Refunds are not deducted.")
