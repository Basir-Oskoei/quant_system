from __future__ import annotations
from flask import Flask, jsonify, render_template_string, Response
import pandas as pd
import os
import io

app = Flask(__name__)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Quant Dashboard</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        h1 { color: #2c3e50; }
        table { border-collapse: collapse; width: 60%; margin-bottom: 20px; }
        table, th, td { border: 1px solid #ccc; padding: 8px; }
        th { background-color: #f4f4f4; text-align: left; }
        img { max-width: 95%; border: 1px solid #eee; padding: 6px; }
    </style>
</head>
<body>
    <h1>Quant Dashboard</h1>

    <h2>Performance Metrics</h2>
    <table>
        {% for k, v in metrics.items() %}
        <tr><th>{{k}}</th><td>{{v}}</td></tr>
        {% endfor %}
    </table>

    <h2>Latest Signals</h2>
    <table>
        <tr><th>Symbol</th><th>Target Weight</th></tr>
        {% for row in signals %}
        <tr><td>{{row['Symbol']}}</td><td>{{row['target_weight']}}</td></tr>
        {% endfor %}
    </table>

    <h2>Equity Curve</h2>
    <img src="/equity_chart" alt="Equity Curve">
</body>
</html>
"""

@app.get("/")
def index():
    # Load metrics
    metrics = {}
    if os.path.exists("latest_metrics.csv"):
        df = pd.read_csv("latest_metrics.csv", index_col=0)
        # round floats for display
        metrics = {k: (round(float(v), 4) if pd.api.types.is_number(v) or isinstance(v, (int, float)) else v)
                   for k, v in df.iloc[:, 0].to_dict().items()}

    # Load signals
    signals = []
    if os.path.exists("latest_signals.csv"):
        df = pd.read_csv("latest_signals.csv")
        df = df.rename(columns={df.columns[0]: "Symbol"})
        signals = df.to_dict(orient="records")

    return render_template_string(HTML_TEMPLATE, metrics=metrics, signals=signals)

@app.get("/equity_chart")
def equity_chart():
    if not os.path.exists("equity_curve.csv"):
        return "No equity curve available", 404

    # Lazy import matplotlib only for this route
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv("equity_curve.csv", index_col=0, parse_dates=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df.index, df["equity"])
    ax.set_title("Equity Curve")
    ax.set_ylabel("Portfolio Value")
    ax.grid(True)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Response(buf.getvalue(), mimetype="image/png")

@app.get("/health")
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    import webbrowser
    import threading

    port = 8000
    url = f"http://localhost:{port}"

    # Open browser in a separate thread so Flask can start first
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    app.run(host="0.0.0.0", port=port, debug=False)
