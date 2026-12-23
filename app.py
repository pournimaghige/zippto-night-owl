import pandas as pd
import streamlit as st

st.set_page_config(page_title="Zippto Night Owl", layout="wide")

BANDS = ["00-03 (Night)", "04-07", "08-11", "12-15", "16-19", "20-23"]

@st.cache_data
def load():
    df = pd.read_csv("orders_dashboard.csv.gz")
    df["band"] = (df.hour // 4).map(dict(enumerate(BANDS)))
    return df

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
