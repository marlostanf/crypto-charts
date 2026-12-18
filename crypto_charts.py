# python -m pip install -U dash plotly pandas requests
import traceback
import requests
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, State, Patch, no_update

SYMBOLS = {"LINK": "LINKUSDT", "BTC": "BTCUSDT", "ETH": "ETHUSDT", "SOL": "SOLUSDT"}
TIMEFRAMES = {"15m": "15m", "1h": "1h", "4h": "4h", "1D": "1d", "1W": "1w", "1M": "1M"}
MAX_CANDLES = 3000        # how far back to load
REFRESH_SECONDS = 10      # live update interval
GAP = 0.01                # half-gap around the divider
DEFAULT_SPLIT = 0.27      # divider height (0 = bottom, 1 = top)

ENDPOINTS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
    "https://api.binance.us/api/v3/klines",
]

CACHE = {}  # (symbol, interval) -> list of raw klines


def fetch_rows(url, symbol, interval, total):
    """Page backwards in chunks of 1000 until we have `total` candles."""
    rows, end = [], None
    while len(rows) < total:
        params = {"symbol": symbol, "interval": interval, "limit": 1000}
        if end:
            params["endTime"] = end
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows = batch + rows
        end = batch[0][0] - 1
        if len(batch) < 1000:
            break
    return rows[-total:]


def get_klines(symbol, interval):
    """Full history on first call, then only new candles on later calls."""
    key = (symbol, interval)
    last_err = None
    for url in ENDPOINTS:
        try:
            if key in CACHE:
                start = CACHE[key][-1][0]  # re-fetch the live candle too
                r = requests.get(url, params={"symbol": symbol, "interval": interval,
                                              "startTime": start, "limit": 1000}, timeout=10)
                r.raise_for_status()
                CACHE[key] = [x for x in CACHE[key] if x[0] < start] + r.json()
            else:
                CACHE[key] = fetch_rows(url, symbol, interval, MAX_CANDLES)
            rows = CACHE[key]
            return pd.DataFrame({
                "time": [pd.Timestamp(x[0], unit="ms").strftime("%Y-%m-%d %H:%M:%S") for x in rows],
                "open": [float(x[1]) for x in rows],
                "high": [float(x[2]) for x in rows],
                "low": [float(x[3]) for x in rows],
                "close": [float(x[4]) for x in rows],
            })
        except Exception as e:
            last_err = f"{url} -> {e}"
    raise RuntimeError(f"All endpoints failed. Last error: {last_err}")


def atr_ratio(df, length=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / length, adjust=False).mean()
    return atr / ((df["high"] + df["low"]) / 2)


app = Dash(__name__, update_title=None)
server = app.server  # needed for online hosting

# Cursor: normal arrow normally, move cursor only while mouse button is held
app.index_string = """<!DOCTYPE html>
<html>
<head>
{%metas%}<title>Crypto Charts</title>{%favicon%}{%css%}
<style>
html, body { background: #111111; }
.js-plotly-plot .nsewdrag { cursor: default !important; }
.js-plotly-plot .nsewdrag:active { cursor: move !important; }
/* dark dropdowns: closed box, text, arrow */
.dash-dropdown, .dash-dropdown-trigger,
.Select-control, .Select-value, .Select-placeholder {
    background: #1e1e1e !important;
    color: #ddd !important;
    border-color: #444 !important;
}
.dash-dropdown *, .Select-value-label, .Select-arrow { color: #ddd !important; }
.dash-dropdown svg { fill: #ddd !important; stroke: #ddd !important; }

/* dark dropdowns: the opened list */
.dash-dropdown-content, .dash-dropdown-options,
.Select-menu-outer, .VirtualizedSelectOption {
    background: #1e1e1e !important;
    color: #ddd !important;
    border-color: #444 !important;
}
.dash-dropdown-option:hover, .dash-dropdown-option[data-highlighted],
.VirtualizedSelectFocusedOption {
    background: #333 !important;
    color: #fff !important;
}
/* button-style selectors */
.pills { display: flex; gap: 6px; }
.pills label {
    margin: 0; padding: 5px 14px; border: 1px solid #444; border-radius: 6px;
    background: #1e1e1e; color: #ddd; cursor: pointer; user-select: none;
    font-family: Consolas, monospace; font-size: 13px;
}
.pills label:hover { background: #333; }
.pills label:has(input:checked) { background: #2962ff; border-color: #2962ff; color: #fff; }
.pills input { display: none; }
</style>
</head>
<body>
{%app_entry%}
<footer>{%config%}{%scripts%}{%renderer%}</footer>
</body>
</html>"""

app.layout = html.Div([
    html.Div([
        dcc.RadioItems(list(SYMBOLS), "LINK", id="symbol", className="pills"),
        html.Div(style={"width": "1px", "height": "24px", "background": "#444"}),
        dcc.RadioItems(list(TIMEFRAMES), "15m", id="tf", className="pills"),
    ], style={"display": "flex", "alignItems": "center", "gap": "16px", "padding": "10px"}),
    html.Pre(id="error", style={"color": "red", "padding": "0 10px"}),
    html.Div([
        # OHLC legend, top-left, horizontal
        html.Div(id="legend", style={
            "position": "absolute", "top": "8px", "left": "70px", "zIndex": 5,
            "pointerEvents": "none", "fontFamily": "Consolas, monospace",
            "fontSize": "13px", "whiteSpace": "nowrap", "color": "#ddd"}),
        dcc.Graph(id="chart", style={"height": "85vh"},
                  config={"scrollZoom": True, "edits": {"shapePosition": True}}),
    ], style={"position": "relative"}),
    dcc.Interval(id="tick", interval=REFRESH_SECONDS * 500),
    dcc.Store(id="split", data=DEFAULT_SPLIT),
    dcc.Store(id="dummy"),
])


@app.callback(Output("chart", "figure"), Output("error", "children"),
              Input("symbol", "value"), Input("tf", "value"), Input("tick", "n_intervals"),
              State("split", "data"))
def update(symbol, tf, _n, split):
    try:
        df = get_klines(SYMBOLS[symbol], TIMEFRAMES[tf])
        df["atrr"] = atr_ratio(df)

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True)
        fig.add_trace(go.Candlestick(
            x=df["time"].tolist(),
            open=df["open"].tolist(), high=df["high"].tolist(),
            low=df["low"].tolist(), close=df["close"].tolist(),
            name=symbol, hoverinfo="none"), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df["time"].tolist(), y=df["atrr"].tolist(),
            name="ATRR", line=dict(color="royalblue"), hoverinfo="none"), row=2, col=1)

        fig.update_layout(
            meta=f"{symbol}/USDT · {tf}",          # read by the legend script
            margin=dict(t=40, l=60, r=60, b=40),
            xaxis_rangeslider_visible=False,
            xaxis=dict(type="date", showspikes=True, spikemode="across",
                       spikethickness=1, spikedash="dot", spikesnap="cursor"),
            xaxis2=dict(type="date", showspikes=True, spikemode="across",
                        spikethickness=1, spikedash="dot", spikesnap="cursor"),
            yaxis=dict(domain=[split + GAP, 1]),
            yaxis2=dict(domain=[0, split - GAP]),
            dragmode="pan",
            hovermode="x",
            template="plotly_dark",
            showlegend=False,
            uirevision=f"{symbol}-{tf}",  # keeps your zoom/pan across live refreshes
        )

        # draggable divider (drag it up/down to resize the panels)
        fig.add_shape(type="line", xref="paper", yref="paper",
                      x0=0, x1=1, y0=split, y1=split,
                      line=dict(color="gray", width=1))
        return fig, ""
    except Exception:
        err = traceback.format_exc()
        print(err)
        return go.Figure(), err


@app.callback(Output("chart", "figure", allow_duplicate=True), Output("split", "data"),
              Input("chart", "relayoutData"), prevent_initial_call=True)
def move_divider(rd):
    if not rd or "shapes[0].y0" not in rd:
        return no_update, no_update
    b = (rd["shapes[0].y0"] + rd.get("shapes[0].y1", rd["shapes[0].y0"])) / 2
    b = min(max(b, 0.1), 0.9)

    p = Patch()
    p["layout"]["yaxis"]["domain"] = [b + GAP, 1]
    p["layout"]["yaxis2"]["domain"] = [0, b - GAP]
    p["layout"]["shapes"][0]["x0"] = 0   # lock the line to full width
    p["layout"]["shapes"][0]["x1"] = 1
    p["layout"]["shapes"][0]["y0"] = b
    p["layout"]["shapes"][0]["y1"] = b
    return p, b


# Runs in the browser: tracks the mouse and fills the legend.
# Mouse positions to the right of the last candle (the "future") show the latest candle.
app.clientside_callback(
    """
    function(fig) {
        const nu = window.dash_clientside.no_update;
        if (!fig || !fig.data || fig.data.length < 2) return nu;
        const c = fig.data[0], a = fig.data[1];
        window.__ohlc = {
            t: c.x.map(s => Date.parse(s.replace(' ', 'T') + 'Z')),
            o: c.open, h: c.high, l: c.low, c: c.close, a: a.y,
            title: (fig.layout && fig.layout.meta) || ''
        };
                const lastPx = c.close[c.close.length - 1];
        const dec = lastPx < 1 ? 4 : 2;
        document.title = ((fig.layout.meta || '').split('/')[0]) + ' $' +
            lastPx.toLocaleString(undefined, {minimumFractionDigits: dec, maximumFractionDigits: dec});
        const fmt = v => {
            const d = v < 1 ? 5 : (v < 100 ? 3 : 2);
            return v.toLocaleString(undefined, {minimumFractionDigits: d, maximumFractionDigits: d});
        };
        window.__render = function(i) {
            const el = document.getElementById('legend');
            const D = window.__ohlc;
            if (!el || !D) return;
            i = Math.max(0, Math.min(D.t.length - 1, i));
            const col = D.c[i] >= D.o[i] ? '#26a69a' : '#ef5350';
            const chg = (D.c[i] - D.o[i]) / D.o[i] * 100;
            const time = new Date(D.t[i]).toISOString().slice(0, 16).replace('T', ' ');
            el.innerHTML =
                '<b>' + D.title + '</b> &nbsp; <span style="color:#999">' + time + '</span> &nbsp; ' +
                '<span style="color:' + col + '">' +
                'O ' + fmt(D.o[i]) + ' &nbsp; H ' + fmt(D.h[i]) + ' &nbsp; L ' + fmt(D.l[i]) +
                ' &nbsp; C ' + fmt(D.c[i]) + ' &nbsp; ' + (chg >= 0 ? '+' : '') + chg.toFixed(2) + '%</span>' +
                ' &nbsp; <span style="color:royalblue">ATRR ' + D.a[i].toFixed(4) + '</span>';
        };
        setTimeout(function() {
            const D = window.__ohlc;
            window.__render(window.__hoverIdx == null ? D.t.length - 1 : window.__hoverIdx);
            const gd = document.querySelector('#chart .js-plotly-plot');
            if (!gd || gd.__legendBound) return;
            gd.__legendBound = true;
            gd.addEventListener('mousemove', function(e) {
                const xa = gd._fullLayout && gd._fullLayout.xaxis;
                if (!xa) return;
                const px = e.clientX - gd.getBoundingClientRect().left - xa._offset;
                const x = xa.p2l(px);                       // time in ms at mouse position
                const T = window.__ohlc.t;
                let lo = 0, hi = T.length - 1;
                while (lo < hi) { const m = (lo + hi + 1) >> 1; if (T[m] <= x) lo = m; else hi = m - 1; }
                let i = lo;
                if (i < T.length - 1 && Math.abs(T[i + 1] - x) < Math.abs(T[i] - x)) i++;
                window.__hoverIdx = i;                      // past the last candle -> last index
                window.__render(i);
            });
            gd.addEventListener('mouseleave', function() {
                window.__hoverIdx = null;
                window.__render(window.__ohlc.t.length - 1);
            });
        }, 100);
        return nu;
    }
    """,
    Output("dummy", "data"), Input("chart", "figure"))


if __name__ == "__main__":
    app.run(debug=False)