"""Velvet Streamlit UI. Run from the repository root."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.database import engine_connection, prediction_dates, price_dates
from dashboard.styles import apply_styles, brand, direction_bar, section, GREEN, INK, MUTED, GRID

st.set_page_config(page_title="Velvet", page_icon="V", layout="wide", initial_sidebar_state="collapsed")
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


def product_picker(prefix, source="M5", compact=False):
    search_col, product_col, store_col = st.columns([1, 1.4, 1]) if compact else (st, st, st)
    search = search_col.text_input("Search product ID", key=f"{prefix}_search", placeholder="e.g. FOODS_1_001")
    options = call("get_products", search=search, source=source, limit=5000 if source == "M5" else 1000)
    if not options:
        st.info("No matching products. Try a different search.")
        return None, None
    labels = {p["product_id"]: f'{p["original_id"]} · {p["category"] or "Unknown category"}' for p in options}
    product = product_col.selectbox("Product", list(labels), format_func=labels.get, key=f"{prefix}_product")
    stores = call("get_stores", product_id=product, source=source)
    if not stores:
        st.info("No stores or sellers have observed prices for this product.")
        return None, None
    store_labels = {s["seller_id"]: f'{s["original_id"]} ({s["state"] or "Unknown region"})' for s in stores}
    seller = store_col.selectbox("Store / seller", list(store_labels), format_func=store_labels.get, key=f"{prefix}_seller")
    return product, seller


def chart_layout(fig, height=300):
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED, size=12),
                      height=height, margin=dict(l=10, r=16, t=18, b=12),
                      legend=dict(orientation="h", y=1.12), hovermode="x unified")
    fig.update_xaxes(showgrid=False, linecolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickformat=",.2f")
    return fig


def table(frame, currency="USD", height=None):
    config = {
        "product_id": st.column_config.TextColumn("Product ID"),
        "seller_id": st.column_config.TextColumn("Store / seller"),
        "category": st.column_config.TextColumn("Category"),
        "state": st.column_config.TextColumn("Region"),
        "currency": st.column_config.TextColumn("Currency"),
        "sellers": st.column_config.NumberColumn("Sellers", format="%d"),
        "drop_probability": st.column_config.ProgressColumn("Discount probability", min_value=0, max_value=1, format="percent"),
        "saved_5_pct_probability": st.column_config.NumberColumn("Saved 5% probability", format="percent"),
    }
    symbol = "R$" if currency == "BRL" else "$"
    for key, label in {"price":"Item price", "freight":"Shipping", "total_price":"Total price", "difference_from_cheapest":"Above lowest", "lowest_price":"Lowest price", "highest_price":"Highest price", "price_gap":"Price gap"}.items():
        config[key] = st.column_config.NumberColumn(label, format=symbol + "%.2f")
    st.dataframe(frame, hide_index=True, width="stretch", column_config=config,
                 height=height or min(590, 38 + 35 * max(1, len(frame))))


def history_chart(history, future=None, target=None):
    if not history:
        st.info("No historical prices in this window.")
        return
    frame = pd.DataFrame(history)
    currency = frame["currency"].iloc[0]
    symbol = "R$" if currency == "BRL" else "$"
    fig = go.Figure(go.Scatter(x=frame["week_start"], y=frame["total_price"], mode="lines+markers",
        name="Observed price", line=dict(color=GREEN, width=2.4), marker=dict(size=4),
        hovertemplate=symbol+"%{y:,.2f}<extra>Observed</extra>"))
    if future:
        frame2 = pd.DataFrame([history[-1], *future])
        fig.add_trace(go.Scatter(x=frame2["week_start"], y=frame2["total_price"], name="Revealed outcome",
            mode="lines+markers", line=dict(color="#476f9c", dash="dash", width=2.2),
            hovertemplate=symbol+"%{y:,.2f}<extra>Actual outcome</extra>"))
        fig.add_vline(x=history[-1]["week_start"], line_dash="dot", line_color="#9daaa3")
    if target is not None:
        fig.add_hline(y=target, line_dash="dot", line_color="#a47c3e", annotation_text="Target", annotation_position="bottom right")
    chart_layout(fig, 285)
    fig.update_yaxes(tickprefix=symbol, title=None)
    fig.update_xaxes(title=None)
    st.plotly_chart(fig, width="stretch", config={"displaylogo":False,"displayModeBar":False})


def comparison(data):
    rows = data.get("stores", [])
    if not rows:
        st.info("No comparable prices for this week.")
        return
    currency = data["currency"]
    frame = pd.DataFrame(rows)
    a,b,c = st.columns(3)
    a.metric("Lowest total price", money(frame["total_price"].min(), currency))
    b.metric("Highest total price", money(frame["total_price"].max(), currency))
    c.metric("Observed price gap", money(data["price_gap"], currency))
    st.caption(f"{len(rows)} comparable stores / sellers · {data['week_start']} · {currency}")
    low = frame["total_price"].min()
    colors = [GREEN if abs(float(v)-float(low)) < 0.000001 else "#a7b9ae" for v in frame["total_price"]]
    fig = go.Figure(go.Bar(x=frame["seller_id"], y=frame["total_price"], marker_color=colors,
                          hovertemplate="%{x}<br>%{y:,.2f} " + currency + "<extra></extra>"))
    chart_layout(fig, 260)
    fig.update_layout(hovermode="closest", bargap=.35)
    fig.update_yaxes(rangemode="tozero", tickprefix="R$" if currency=="BRL" else "$")
    if frame["seller_id"].str.len().max() > 20:
        fig.update_xaxes(tickvals=frame["seller_id"], ticktext=["Seller " + str(i+1) for i in range(len(frame))])
    st.plotly_chart(fig, width="stretch", config={"displaylogo":False,"displayModeBar":False})
    cols = [c for c in ["seller_id", "state", "price", "freight", "total_price", "difference_from_cheapest", "saved_5_pct_probability"] if c in frame]
    table(frame[cols], currency)


def show_forecast(result, request):
    f = result["forecast"]
    score = f["alert_score"]
    # Original 5% score is the direct model output; path statistics may fall back.
    saved = f.get("saved_5_pct_probability")
    original = f.get("drop_pct") == 5 and saved is not None
    probability_label = "Saved 5% probability" if original else {
        "probability_any_drop": "Chance of any drop",
        "probability_any_rise": "Chance of any rise",
        "probability_in_range": "Chance of entering range",
    }.get(f.get("alert_event"), "Chance of reaching target")
    if f["mode_used"] == "distributional":
        detail = f"{f['distributional_paths']:,} reference paths"
    else:
        detail = f"{f['historical_windows']:,} historical windows"
    with st.container(border=True):
        heading, action = st.columns([3, 1.25], vertical_alignment="center")
        heading.subheader(f"{f['product_id'].removeprefix('M5_')} · {f['seller_id'].removeprefix('M5_')}")
        if action.button("Add to watchlist", width="stretch"):
            watch = st.session_state.setdefault("velvet_watch", [])
            if request not in watch:
                watch.append(request.copy())
                st.toast("Forecast added to watchlist.")
            else:
                st.toast("Already on your watchlist.")
        st.caption(f"{f['week_start']}  →  {f['forecast_end']} · {f['mode_used'].title()} · {detail}")
        st.divider()
        a,b,c = st.columns(3)
        a.metric(probability_label, pct(saved if original else score))
        b.metric("Expected end price", money(f["expected_end_price"]), delta=f'{f["expected_change_pct"]:+.2f}%')
        c.metric("Modeled end range (80%)", " – ".join(money(v) for v in f["end_price_range_80"]))
    if original:
        st.caption(f"Historical-path target estimate: {pct(score)}. Alert and suggestion use the path estimate, not a separate saved score.")
    with st.container(border=True):
        st.subheader("Expected end-of-period price direction")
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
            st.caption(f"Alert not triggered · {pct(score)} estimated vs. {pct(f['alert_probability'])} required")
        st.write("**Signal:** " + f["suggestion"].replace("_", " ").capitalize())
        if f.get("anchor"):
            anchor = f["anchor"]
            st.caption(f"Saved XGBoost anchor: {anchor['horizon_weeks']} weeks, {pct(anchor['drop_probability'])} · {'Applied' if anchor['applied'] else 'Not applied'}")
        if f.get("model_sensitivity_range"):
            st.caption("Basic–Boosted estimate span: " + " – ".join(pct(v) for v in f["model_sensitivity_range"]) + " (not a confidence interval).")
    # Hide the two generic captions requested for removal; retain actionable warnings.
    warnings = [warning for warning in f.get("warnings", [])
                if not warning.lower().startswith((
                    "these are historical weekly-price estimates",
                    "historical weekly-price estimates",
                    "historical windows overlap and are not independent samples",
                ))]
    if warnings:
        for warning in warnings:
            if warning.startswith(("No matching", "Historical paths lack", "XGBoost anchors only", "No reference", "Limited history")):
                st.warning(warning)
        with st.expander("Model details and limitations"):
            for warning in warnings:
                st.caption(warning)
    if f["requested_mode"] != f["mode_used"]:
        st.warning("Requested mode was unavailable; the engine used Basic mode instead.")
    with st.container(border=True):
        history_tab, stores_tab = st.tabs(["Price history", "Store comparison"])
        with history_tab:
            replay_key = (f["product_id"],f["seller_id"],f["week_start"],f["horizon_weeks"],f.get("target_price"),str(f.get("price_range")))
            if st.button("Reveal actual historical outcome", key="reveal"):
                st.session_state["velvet_replay"] = (replay_key, call("reveal_outcome", product_id=f["product_id"], seller_id=f["seller_id"], as_of=f["week_start"], horizon_weeks=f["horizon_weeks"], target_price=f.get("target_price"), price_range=f.get("price_range")))
            replay = st.session_state.get("velvet_replay")
            outcome = replay[1] if replay and replay[0] == replay_key else None
            history_chart(result["price_history"], outcome.get("future_prices") if outcome and outcome.get("available") else None, target=f.get("target_price"))
            if outcome:
                if outcome["available"]:
                    st.write(f"Actual minimum: **{money(outcome['minimum_price'])}** · Actual end price: **{money(outcome['end_price'])}**")
                    if "target_reached" in outcome:
                        st.write("Target reached: **" + ("Yes" if outcome["target_reached"] else "No") + "**")
                    if "range_reached" in outcome:
                        st.write("Range reached: **" + ("Yes" if outcome["range_reached"] else "No") + "**")
                else:
                    st.info(outcome["reason"])
        with stores_tab:
            comparison(result["store_comparison"])


def forecast_page():
    st.title("Price forecast")
    left,right = st.columns([1,2.35], gap="medium")
    with left:
        with st.container(border=True):
            st.subheader("Forecast settings")
            section("Product & observation")
            product,seller = product_picker("forecast")
            if not product:
                return
            modes = call("get_supported_options")["modes"]
            section("Model")
            mode = st.selectbox("Forecasting method", modes, index=modes.index("boosted") if "boosted" in modes else 0, format_func=str.title)
            horizon = st.select_slider("Prediction horizon (weeks)", options=list(range(1,13)), value=4)
            observed = call("get_available_dates", product_id=product, seller_id=seller)
            anchored = call("get_prediction_dates", product_id=product, seller_id=seller, horizon_weeks=horizon) if mode == "boosted" else []
            if mode == "boosted":
                only_anchored = st.checkbox("Show dates with saved model anchor", value=True)
                dates = anchored if only_anchored and anchored else observed
                if only_anchored and not anchored:
                    st.caption("No dates with this preferred anchor. Basic fallback may be used.")
            elif mode == "distributional":
                snapshot_dates = call("get_distributional_dates", product_id=product, seller_id=seller)
                observed_set = set(observed)
                dates = [day for day in snapshot_dates if day in observed_set]
            else:
                dates = observed
            # Retain the last selected week when it is valid for the new method/horizon.
            date_key = f"f_date_{product}_{seller}_{mode}_{horizon}"
            last_key = f"forecast_last_date_{product}_{seller}"
            if st.session_state.get("forecast_active_date_key") != date_key:
                if st.session_state.get(last_key) in dates:
                    st.session_state[date_key] = st.session_state[last_key]
                elif dates:
                    st.session_state[date_key] = dates[-1]
                st.session_state["forecast_active_date_key"] = date_key
            as_of = choose_date(dates, date_key)
            if as_of:
                st.session_state[last_key] = as_of
            if not as_of:
                return
            current = call("get_price_history", product_id=product, seller_id=seller, end_date=as_of, weeks=1)
            if not current:
                st.info("No current price for this selection.")
                return
            price = current[-1]["price"]
            st.markdown(f"Observed price: **{money(price)}**")
            st.divider()
            section("Purchase objective")
            goal = st.selectbox("What are you looking for?", ["Specific discount", "Ideal purchase price", "Price range", "Price movement only"], key="forecast_goal_live")
            request = dict(product_id=product,seller_id=seller,as_of=as_of,horizon_weeks=horizon,mode=mode)
            with st.form("target_form"):
                if goal == "Specific discount":
                    request["drop_pct"] = st.number_input("Minimum discount (%)",0.0,100.0,5.0,0.5)
                elif goal == "Ideal purchase price":
                    request["ideal_price"] = st.number_input("Ideal purchase price ($)",min_value=0.0,value=round(price*0.95,2),step=0.01,format="%.2f",key=f"ideal_{product}_{seller}")
                elif goal == "Price range":
                    request["price_range"] = (st.number_input("Lower price ($)",min_value=0.0,value=round(price*0.85,2),step=0.01,format="%.2f",key=f"low_{product}_{seller}"),st.number_input("Upper price ($)",min_value=0.0,value=round(price*0.95,2),step=0.01,format="%.2f",key=f"high_{product}_{seller}"))
                request["alert_probability"] = st.slider("Alert threshold (%)",0,100,15)/100
                submitted = st.form_submit_button("Run forecast", type="primary", width="stretch")
    with right:
        if submitted:
            st.session_state.pop("velvet_forecast", None)
            st.session_state.pop("velvet_replay", None)
            with st.spinner("Calculating historical forecast…"):
                result = call("get_dashboard_data", **request,history_weeks=52)
            st.session_state["velvet_forecast"] = (request.copy(),result)
        stored = st.session_state.get("velvet_forecast")
        if stored is None:
            with st.container(border=True):
                st.markdown('<div class="velvet-empty">Choose a product, a model and a target to view price estimates.</div>', unsafe_allow_html=True)
                st.subheader("Recent price history")
                history_chart(call("get_price_history", product_id=product, seller_id=seller, end_date=as_of, weeks=52))
        else:
            old_request,result = stored
            if old_request != request:
                st.info("Settings have changed. Run forecast to update the results.")
            else:
                show_forecast(result, old_request)


def price_history_page():
    st.title("Price history")
    with st.container(border=True):
        source = st.radio("Dataset", ["M5","OLIST"], horizontal=True, format_func=lambda x: "Walmart" if x=="M5" else "Olist")
        product,seller = product_picker("history",source,compact=True)
        if not product:
            return
        a,b = st.columns(2)
        with a:
            as_of = choose_date(call("get_available_dates",product_id=product,seller_id=seller),f"history_date_{product}_{seller}")
        with b:
            weeks=st.slider("History window (weeks)",4,156,52)
    if as_of:
        history=call("get_price_history",product_id=product,seller_id=seller,end_date=as_of,weeks=weeks)
        with st.container(border=True):
            st.subheader("Price performance")
            if history:
                currency=history[-1]["currency"]
                vals=[r["total_price"] for r in history]
                a,b,c,d=st.columns(4)
                a.metric("Latest total price",money(vals[-1],currency))
                b.metric("Period low",money(min(vals),currency))
                c.metric("Period high",money(max(vals),currency))
                d.metric("Observed weeks",str(len(vals)))
            history_chart(history)
        with st.container(border=True):
            st.subheader("Cross-store / seller comparison")
            comparison(call("compare_stores",product_id=product,as_of=as_of))


def opportunities_page():
    st.title("Discount opportunities")
    st.caption("Saved XGBoost estimates · at least 5% discount · historical M5 observations")
    with st.container(border=True):
        a,b,c,d = st.columns([1.15,1,1,1])
        with a:
            as_of=choose_date(catalog_dates("predictions"),"opp_date")
        if not as_of:
            return
        horizon=b.selectbox("Horizon (weeks)",[1,2,4],index=2)
        category=c.selectbox("Category",[None,"FOODS","HOUSEHOLD","HOBBIES"],format_func=lambda x:x or "All categories")
        stores=call("get_stores")
        seller=d.selectbox("Store",[None]+[s["seller_id"] for s in stores],format_func=lambda x:x or "All stores")
        a,b=st.columns([3,1],vertical_alignment="bottom")
        limit=a.slider("Maximum results",10,100,20,10)
        request=dict(as_of=as_of,horizon_weeks=horizon,category=category,seller_id=seller,limit=limit)
        if b.button("Find opportunities",type="primary",width="stretch"):
            with st.spinner("Ranking saved predictions…"):
                st.session_state["velvet_opp"]=(request,call("get_opportunities",**request))
    stored=st.session_state.get("velvet_opp")
    if stored and stored[0]==request:
        frame=pd.DataFrame(stored[1])
        if frame.empty:
            st.info("No saved predictions for these filters. Try another week or horizon.")
        else:
            with st.container(border=True):
                st.subheader("Ranked opportunities")
                a,b,c=st.columns(3)
                a.metric("Results",str(len(frame)))
                b.metric("Highest probability",pct(frame["drop_probability"].max()))
                c.metric("Forecast window",f"{horizon} weeks")
                table(frame)
    else:
        st.caption("Run the search to view ranked products.")


def arbitrage_page():
    st.title("Price arbitrage")
    st.caption("Same-product, same-week price spreads including shipping. Not guaranteed resale profits.")
    with st.container(border=True):
        a,b,c=st.columns([1.2,1.2,1])
        source=a.radio("Dataset",["M5","OLIST"],horizontal=True,format_func=lambda x:"Walmart (USD)" if x=="M5" else "Olist (BRL)")
        with b:
            as_of=choose_date(catalog_dates("prices",source),f"arb_date_{source}")
        if not as_of:
            return
        currency="USD" if source=="M5" else "BRL"
        minimum=c.number_input(f"Minimum price gap ({currency})",min_value=0.0,value=0.01,step=0.25)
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
            with st.container(border=True):
                st.subheader("Ranked price spreads")
                a,b,c=st.columns(3)
                a.metric("Results",str(len(frame)))
                b.metric("Largest price gap",money(frame["price_gap"].max(),currency))
                c.metric("Currency",currency)
                table(frame,currency)
            with st.container(border=True):
                st.subheader("Seller comparison")
                product=st.selectbox("Inspect stores for a product",frame["product_id"].tolist())
                comparison(call("compare_stores",product_id=product,as_of=as_of))
    else:
        st.caption("Run the search to compare observed prices.")


def watchlist_page():
    st.title("Watchlist")
    st.caption("Session-only watchlist · in-app alerts")
    watch=st.session_state.setdefault("velvet_watch",[])
    if not watch:
        with st.container(border=True):
            st.markdown('<div class="velvet-empty"><strong>Your watchlist is empty</strong>Add a forecast to track its target and alert threshold.</div>',unsafe_allow_html=True)
            if st.button("Go to Forecast",type="primary"):
                st.session_state["velvet_page"]="Forecast"
                st.rerun()
        return
    with st.container(border=True):
        header, action=st.columns([3,1.4],vertical_alignment="center")
        header.subheader(f"Saved forecasts ({len(watch)})")
        if action.button("Evaluate saved forecasts",type="primary",width="stretch"):
            with st.spinner("Evaluating watchlist…"):
                st.session_state["velvet_watch_result"]=(watch.copy(),call("get_predictions",watchlist=watch))
        st.divider()
        for i,item in enumerate(watch.copy()):
            a,b=st.columns([5,1],vertical_alignment="center")
            a.write(f"**{item['product_id']}** · {item['seller_id']} · {item['as_of']}")
            if "drop_pct" in item:
                target=f"{item['drop_pct']:g}% discount"
            elif "ideal_price" in item:
                target=money(item["ideal_price"])+" target"
            elif "price_range" in item:
                target=" – ".join(money(x) for x in item["price_range"])
            else:
                target="Price movement"
            a.caption(f"{item['mode'].title()} · {item['horizon_weeks']} weeks · {target} · alert {pct(item['alert_probability'])}")
            if b.button("Remove",key=f"remove_watch_{i}",width="stretch"):
                watch.pop(i)
                st.session_state.pop("velvet_watch_result",None)
                st.rerun()
            if i<len(watch)-1:
                st.divider()
    saved=st.session_state.get("velvet_watch_result")
    if saved and saved[0]==watch:
        records=[]
        for row in saved[1]:
            if "error" in row:
                st.warning(f"{row['request'].get('product_id')}: {row['error']}")
            else:
                records.append({"Product":row["product_id"],"Store":row["seller_id"],"Date":row["week_start"],"Probability":row["alert_score"],"Alert":"Triggered" if row["alert_triggered"] else "Not triggered","Mode":row["mode_used"].title()})
        if records:
            with st.container(border=True):
                st.subheader("Alert status")
                a,b=st.columns(2)
                a.metric("Evaluated",str(len(records)))
                b.metric("Alerts triggered",str(sum(r["Alert"]=="Triggered" for r in records)))
                st.dataframe(pd.DataFrame(records),hide_index=True,width="stretch",column_config={"Probability":st.column_config.NumberColumn("Probability",format="percent")})


# A single top navigation keeps the workspace width available for data.
pages=["Forecast","Price History","Opportunities","Arbitrage","Watchlist"]
header, context=st.columns([2,3],vertical_alignment="center")
with header:
    brand()
with context:
    st.markdown('<div class="velvet-context"><strong>Research workspace</strong> &nbsp; / &nbsp; Historical retail data</div>',unsafe_allow_html=True)
page=st.session_state.setdefault("velvet_page","Forecast")
with st.container(key="velvet_nav"):
    nav=st.columns([1,1.2,1.3,1,1,1.05])
    for i,name in enumerate(pages):
        if nav[i].button(name,key=f"nav_{name}",type="primary" if page==name else "secondary",width="stretch"):
            st.session_state["velvet_page"]=name
            st.rerun()
    if nav[-1].button("Refresh data",key="nav_refresh",width="stretch",help="Clear cached database queries"):
        st.cache_data.clear()
        for key in ("velvet_forecast","velvet_replay","velvet_opp","velvet_arb","velvet_watch_result"):
            st.session_state.pop(key,None)
        st.rerun()
st.divider()

try:
    {"Forecast":forecast_page,"Price History":price_history_page,"Opportunities":opportunities_page,"Arbitrage":arbitrage_page,"Watchlist":watchlist_page}[page]()
except Exception as exc:
    st.error(f"Unable to complete this request: {exc}")
    st.caption("Check that Docker PostgreSQL is running, your database credentials are set, and the expected data is loaded.")
