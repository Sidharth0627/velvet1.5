"""Velvet Streamlit UI. Run from the repository root."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.database import engine_connection, prediction_dates, price_dates
from dashboard.styles import apply_styles, brand, direction_bar

st.set_page_config(page_title="Velvet | Price Intelligence", page_icon="V", layout="wide")
apply_styles()


@st.cache_data(ttl=600, show_spinner=False, max_entries=128)
def call(method, **kwargs):
    # Each cached miss opens its own connection; no shared cursor across users.
    with engine_connection() as engine:
        return getattr(engine, method)(**kwargs)


@st.cache_data(ttl=600, show_spinner=False, max_entries=4)
def catalog_dates(kind, source="M5"):
    return prediction_dates() if kind == "predictions" else price_dates(source)


def pct(value):
    return "—" if value is None else f"{float(value):.2%}"


def money(value, currency="USD"):
    return "—" if value is None else f"{'R$' if currency == 'BRL' else '$'}{float(value):,.2f}"


def choose_date(dates, key, label="Observation week"):
    if not dates:
        st.warning("No matching observation dates are available.")
        return None
    if st.session_state.get(key) not in dates:
        st.session_state[key] = dates[-1]
    return st.selectbox(label, dates, key=key)


def product_picker(prefix, source="M5"):
    search = st.text_input("Search product ID", key=f"{prefix}_search", placeholder="e.g. FOODS_1_001")
    options = call("get_products", search=search, source=source, limit=5000 if source == "M5" else 1000)
    if not options:
        st.info("No matching products. Try a different search.")
        return None, None
    labels = {p["product_id"]: f'{p["original_id"]} · {p["category"] or "Unknown category"}' for p in options}
    product = st.selectbox("Product", list(labels), format_func=labels.get, key=f"{prefix}_product")
    stores = call("get_stores", product_id=product, source=source)
    if not stores:
        st.info("No stores or sellers have observed prices for this product.")
        return None, None
    store_labels = {s["seller_id"]: f'{s["original_id"]} ({s["state"] or "Unknown region"})' for s in stores}
    seller = st.selectbox("Store / seller", list(store_labels), format_func=store_labels.get, key=f"{prefix}_seller")
    return product, seller


def history_chart(history, future=None):
    if not history:
        st.info("No historical prices in this window.")
        return
    frame = pd.DataFrame(history)
    fig = go.Figure(go.Scatter(x=frame["week_start"], y=frame["total_price"], mode="lines+markers", name="Observed price", line=dict(color="#a79af8", width=2.6), marker=dict(size=4)))
    if future:
        frame2 = pd.DataFrame([history[-1], *future])
        fig.add_trace(go.Scatter(x=frame2["week_start"], y=frame2["total_price"], name="Revealed outcome", mode="lines+markers", line=dict(color="#64c7a5", dash="dash", width=2.5)))
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=310, margin=dict(l=10,r=10,t=12,b=10), xaxis_title="Observation week", yaxis_title=frame["currency"].iloc[0], legend=dict(orientation="h", y=1.14), hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)


def comparison(data):
    rows = data.get("stores", [])
    if not rows:
        st.info("No comparable prices for this week.")
        return
    currency = data["currency"]
    st.caption(f"Observed price gap: {money(data['price_gap'], currency)} · {data['week_start']}")
    frame = pd.DataFrame(rows)
    fig = px.bar(frame, x="seller_id", y="total_price", color_discrete_sequence=["#a79af8"], labels={"seller_id":"Store / seller", "total_price":f"Total price ({currency})"})
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=260, margin=dict(l=10,r=10,t=8,b=10))
    st.plotly_chart(fig, use_container_width=True)
    cols = [c for c in ["seller_id", "state", "price", "freight", "total_price", "difference_from_cheapest", "saved_5_pct_probability"] if c in frame]
    if "saved_5_pct_probability" in frame:
        frame["saved_5_pct_probability"] = frame["saved_5_pct_probability"].map(lambda x: pct(x) if pd.notna(x) else "—")
    st.dataframe(frame[cols], hide_index=True, use_container_width=True)


def show_forecast(result, request):
    f = result["forecast"]
    score = f["alert_score"]
    # Original 5% score is the direct model output; path statistics may fall back.
    saved = f.get("saved_5_pct_probability")
    original = f.get("drop_pct") == 5 and saved is not None
    c1,c2 = st.columns(2)
    c3,c4 = st.columns(2)
    c1.metric("Observed price", money(f["current_price"]))
    c2.metric("Saved 5% probability" if original else "Estimated target probability", pct(saved if original else score))
    c3.metric("Expected end price", money(f["expected_end_price"]), delta=f'{f["expected_change_pct"]:+.2f}%')
    c4.metric("Estimated end range (80%)", " – ".join(money(v) for v in f["end_price_range_80"]))
    st.caption(f"As of {f['week_start']} · through {f['forecast_end']} · {f['mode_used'].title()} mode used · {f['historical_windows']:,} overlapping historical windows")
    if original:
        st.caption(f"Historical-path target estimate: {pct(score)}. Alert and suggestion use the path estimate, not a separate saved score.")
    with st.container(border=True):
        st.subheader("Expected price direction")
        st.caption("At the end of the requested period")
        direction_bar(f["direction_probabilities"])
        a,b,c = st.columns(3)
        a.metric("Any drop during window", pct(f["probability_any_drop"]))
        b.metric("Any rise during window", pct(f["probability_any_rise"]))
        c.metric("Return volatility", f'{f["terminal_return_volatility_pct"]:.2f}%')
        if f.get("target_price") is not None:
            st.write(f"Target purchase price: **{money(f['target_price'])}** · End at/below target: **{pct(f.get('probability_end_at_or_below_target'))}**")
        if f.get("price_range") is not None:
            st.write(f"Enter range: **{pct(f.get('probability_in_range'))}** · Drop into range: **{pct(f.get('probability_drop_into_range'))}** · End in range: **{pct(f.get('probability_end_in_range'))}**")
        if f["alert_triggered"]:
            st.success(f"Alert threshold met · {pct(score)} estimated probability")
        else:
            st.info(f"Alert threshold not met · {pct(score)} estimated probability")
        st.caption("Historical heuristic: " + f["suggestion"].replace("_", " ").capitalize())
        if f.get("anchor"):
            anchor = f["anchor"]
            st.caption(f"Saved XGBoost anchor: {anchor['horizon_weeks']} weeks, {pct(anchor['drop_probability'])} · {'Applied' if anchor['applied'] else 'Not applied'}")
        if f.get("model_sensitivity_range"):
            st.caption("Basic–Boosted estimate span: " + " – ".join(pct(v) for v in f["model_sensitivity_range"]) + " (not a confidence interval).")
    for warning in f["warnings"]:
        st.caption(warning)
    if f["requested_mode"] != f["mode_used"]:
        st.warning("Requested mode was unavailable; the engine used Basic mode instead.")
    st.subheader("Historical price")
    replay_key = (f["product_id"],f["seller_id"],f["week_start"],f["horizon_weeks"],f.get("target_price"),str(f.get("price_range")))
    if st.button("Reveal actual historical outcome", key="reveal"):
        st.session_state["velvet_replay"] = (replay_key, call("reveal_outcome", product_id=f["product_id"], seller_id=f["seller_id"], as_of=f["week_start"], horizon_weeks=f["horizon_weeks"], target_price=f.get("target_price"), price_range=f.get("price_range")))
    replay = st.session_state.get("velvet_replay")
    outcome = replay[1] if replay and replay[0] == replay_key else None
    history_chart(result["price_history"], outcome.get("future_prices") if outcome and outcome.get("available") else None)
    if outcome:
        if outcome["available"]:
            st.write(f"Actual minimum: **{money(outcome['minimum_price'])}** · Actual end price: **{money(outcome['end_price'])}**")
            if "target_reached" in outcome:
                st.write("Target reached: **" + ("Yes" if outcome["target_reached"] else "No") + "**")
            if "range_reached" in outcome:
                st.write("Range reached: **" + ("Yes" if outcome["range_reached"] else "No") + "**")
        else:
            st.info(outcome["reason"])
    st.subheader("Cross-store comparison")
    comparison(result["store_comparison"])
    if st.button("Add this forecast to watchlist"):
        watch = st.session_state.setdefault("velvet_watch", [])
        if request not in watch:
            watch.append(request.copy())
            st.success("Added to this session's watchlist.")
        else:
            st.info("This forecast is already on your watchlist.")


def forecast_page():
    st.markdown('<div class="velvet-kicker">Forecast studio</div>', unsafe_allow_html=True)
    st.title("Price forecast")
    st.caption("Choose a historical week, a target and a prediction window. Forecasts use weekly M5 observations, not live retail prices.")
    left,right = st.columns([1,1.8])
    with left:
        with st.container(border=True):
            st.subheader("Forecast settings")
            product,seller = product_picker("forecast")
            if not product:
                return
            mode = st.radio("Forecasting method", ["basic","boosted"], index=1, horizontal=True, format_func=str.title)
            horizon = st.slider("Prediction horizon (weeks)", 1,12,4)
            observed = call("get_available_dates", product_id=product, seller_id=seller)
            anchored = call("get_prediction_dates", product_id=product, seller_id=seller, horizon_weeks=horizon) if mode == "boosted" else []
            if mode == "boosted":
                only_anchored = st.checkbox("Show dates with saved model anchor", value=True)
                dates = anchored if only_anchored and anchored else observed
                if only_anchored and not anchored:
                    st.caption("No dates with this preferred anchor. Basic fallback may be used.")
            else:
                dates = observed
            as_of = choose_date(dates, f"f_date_{product}_{seller}_{mode}_{horizon}")
            if not as_of:
                return
            current = call("get_price_history", product_id=product, seller_id=seller, end_date=as_of, weeks=1)
            if not current:
                st.info("No current price for this selection.")
                return
            price = current[-1]["price"]
            st.metric("Observed price",money(price))
            goal = st.radio("What are you looking for?", ["Specific discount", "Ideal purchase price", "Price range", "Price movement only"], key="forecast_goal_live")
            request = dict(product_id=product,seller_id=seller,as_of=as_of,horizon_weeks=horizon,mode=mode)
            with st.form("target_form"):
                if goal == "Specific discount":
                    request["drop_pct"] = st.slider("Minimum discount (%)",0.0,100.0,5.0,0.5)
                elif goal == "Ideal purchase price":
                    request["ideal_price"] = st.number_input("Ideal purchase price ($)",min_value=0.0,value=round(price*0.95,2),step=0.01,format="%.2f",key=f"ideal_{product}_{seller}")
                elif goal == "Price range":
                    request["price_range"] = (st.number_input("Lower price ($)",min_value=0.0,value=round(price*0.85,2),step=0.01,format="%.2f",key=f"low_{product}_{seller}"),st.number_input("Upper price ($)",min_value=0.0,value=round(price*0.95,2),step=0.01,format="%.2f",key=f"high_{product}_{seller}"))
                request["alert_probability"] = st.slider("Alert threshold (%)",0,100,15)/100
                submitted = st.form_submit_button("Run forecast", type="primary", use_container_width=True)
    with right:
        if submitted:
            st.session_state.pop("velvet_forecast", None)
            st.session_state.pop("velvet_replay", None)
            with st.spinner("Calculating historical forecast…"):
                result = call("get_dashboard_data", **request,history_weeks=52)
            st.session_state["velvet_forecast"] = (request.copy(),result)
        stored = st.session_state.get("velvet_forecast")
        if stored is None:
            st.info("Select your forecast settings and click Run forecast to see the results.")
        else:
            old_request,result = stored
            if old_request != request:
                st.info("Settings have changed. Run forecast to update the results.")
            else:
                show_forecast(result, old_request)


def price_history_page():
    st.title("Price history")
    source = st.radio("Dataset", ["M5","OLIST"], horizontal=True, format_func=lambda x: "Walmart" if x=="M5" else "Olist")
    product,seller = product_picker("history",source)
    if not product:
        return
    as_of = choose_date(call("get_available_dates",product_id=product,seller_id=seller),f"history_date_{product}_{seller}")
    if as_of:
        weeks=st.slider("History window (weeks)",4,156,52)
        history_chart(call("get_price_history",product_id=product,seller_id=seller,end_date=as_of,weeks=weeks))
        st.subheader("Cross-store / seller comparison")
        comparison(call("compare_stores",product_id=product,as_of=as_of))


def opportunities_page():
    st.title("Discount opportunities")
    st.caption("Saved XGBoost estimates for a price drop of at least 5%. Historical observations only.")
    dates = catalog_dates("predictions")
    as_of = choose_date(dates,"opp_date")
    if not as_of:
        return
    c1,c2,c3=st.columns(3)
    horizon=c1.radio("Horizon (weeks)",[1,2,4],index=2,horizontal=True)
    category=c2.selectbox("Category",[None,"FOODS","HOUSEHOLD","HOBBIES"],format_func=lambda x:x or "All categories")
    stores=call("get_stores")
    seller=c3.selectbox("Store",[None]+[s["seller_id"] for s in stores],format_func=lambda x:x or "All stores")
    limit=st.slider("Maximum results",10,100,20,10)
    request=dict(as_of=as_of,horizon_weeks=horizon,category=category,seller_id=seller,limit=limit)
    if st.button("Find opportunities",type="primary"):
        with st.spinner("Ranking saved predictions…"):
            st.session_state["velvet_opp"]=(request,call("get_opportunities",**request))
    stored=st.session_state.get("velvet_opp")
    if stored and stored[0]==request:
        frame=pd.DataFrame(stored[1])
        if frame.empty:
            st.info("No saved predictions for these filters. Try another week or horizon.")
        else:
            frame["drop_probability"]=frame["drop_probability"].map(pct)
            st.dataframe(frame,hide_index=True,use_container_width=True)


def arbitrage_page():
    st.title("Price arbitrage")
    st.caption("Same-product, same-week observed price spreads including freight. These are not guaranteed resale profits.")
    source=st.radio("Dataset",["M5","OLIST"],horizontal=True,format_func=lambda x:"Walmart (USD)" if x=="M5" else "Olist (BRL)")
    as_of=choose_date(catalog_dates("prices",source),f"arb_date_{source}")
    if not as_of:
        return
    minimum=st.number_input("Minimum price gap",min_value=0.0,value=0.01,step=0.25)
    request=dict(as_of=as_of,source=source,minimum_gap=minimum,limit=50)
    if st.button("Find price gaps",type="primary"):
        with st.spinner("Comparing store prices…"):
            st.session_state["velvet_arb"]=(request,call("get_arbitrage_opportunities",**request))
    stored=st.session_state.get("velvet_arb")
    if stored and stored[0]==request:
        frame=pd.DataFrame(stored[1])
        if frame.empty:
            st.info("No price gaps match these filters. Try another observation week.")
        else:
            st.dataframe(frame,hide_index=True,use_container_width=True)
            product=st.selectbox("Inspect stores for a product",frame["product_id"].tolist())
            comparison(call("compare_stores",product_id=product,as_of=as_of))


def watchlist_page():
    st.title("Watchlist")
    st.caption("Add forecasts from the Forecast page. Watchlist is session-only; alerts are displayed in this app, not sent externally.")
    watch=st.session_state.setdefault("velvet_watch",[])
    if not watch:
        st.info("No saved forecasts yet.")
        return
    for i,item in enumerate(watch.copy()):
        a,b=st.columns([5,1])
        a.write(f"**{item['product_id']}** · {item['seller_id']} · {item['as_of']} · {item['horizon_weeks']} weeks · {item['mode'].title()}")
        a.caption(f"Target: {item.get('drop_pct',item.get('ideal_price',item.get('price_range','Movement only')))} · alert {pct(item['alert_probability'])}")
        if b.button("Remove",key=f"remove_watch_{i}"):
            watch.pop(i)
            st.session_state.pop("velvet_watch_result",None)
            st.rerun()
    if st.button("Evaluate saved forecasts",type="primary"):
        with st.spinner("Evaluating watchlist…"):
            st.session_state["velvet_watch_result"]=(watch.copy(),call("get_predictions",watchlist=watch))
    saved=st.session_state.get("velvet_watch_result")
    if saved and saved[0]==watch:
        records=[]
        for row in saved[1]:
            if "error" in row:
                st.warning(f"{row['request'].get('product_id')}: {row['error']}")
            else:
                records.append({"Product":row["product_id"],"Store":row["seller_id"],"Date":row["week_start"],"Probability":pct(row["alert_score"]),"Alert":"Triggered" if row["alert_triggered"] else "Not triggered","Mode":row["mode_used"]})
        if records:
            st.dataframe(pd.DataFrame(records),hide_index=True,use_container_width=True)


with st.sidebar:
    brand()
    page = st.radio("Navigation",["Forecast","Price History","Opportunities","Arbitrage","Watchlist"], label_visibility="collapsed")
    st.divider()
    st.caption("M5 forecasts · historical replay")
    st.caption("Olist · historical comparisons only")
    if st.button("Refresh database cache",use_container_width=True):
        st.cache_data.clear()
        for key in ("velvet_forecast","velvet_replay","velvet_opp","velvet_arb","velvet_watch_result"):
            st.session_state.pop(key,None)
        st.rerun()

try:
    {"Forecast":forecast_page,"Price History":price_history_page,"Opportunities":opportunities_page,"Arbitrage":arbitrage_page,"Watchlist":watchlist_page}[page]()
except Exception as exc:
    st.error(f"Unable to complete this request: {exc}")
    st.caption("Check that Docker PostgreSQL is running, your database credentials are set, and the expected data is loaded.")
