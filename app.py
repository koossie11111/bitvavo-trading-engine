"""Flask webapplicatie voor de Bitvavo Trading Engine."""
import os
from flask import Flask, jsonify, render_template, request
from engine import TradingEngine

app = Flask(__name__)
engine = TradingEngine()
engine.start_scheduler()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify(engine.status())


@app.route("/api/coach-snapshot", methods=["GET"])
def api_coach_snapshot():
    required_token = os.getenv("COACH_API_TOKEN", "").strip()
    if required_token:
        provided = request.headers.get("X-Coach-Token") or request.args.get("token", "")
        if provided != required_token:
            return jsonify({"error": "unauthorized"}), 401
    force_now = request.args.get("now", "").lower() in ("1", "true", "yes")
    snap = engine.build_morning_snapshot() if force_now else engine.get_coach_snapshot(refresh_if_missing=True)
    return jsonify(snap)


@app.route("/api/scan", methods=["POST"])
def api_scan():
    started = engine.start_background_scan(source="manual")
    return jsonify({"ok": True, "started": started, "is_scanning": engine.is_scanning})


@app.route("/api/news/refresh", methods=["POST"])
def api_news_refresh():
    engine.refresh_news(force=True)
    return jsonify({"ok": True, "news": engine.get_news_overview()})


@app.route("/api/ai/propose", methods=["POST"])
def api_ai_propose():
    try:
        res = engine.propose_ai_improvement()
        return jsonify({"ok": True, **res})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/factory/run", methods=["POST"])
def api_factory_run():
    data = request.get_json(silent=True) or {}
    iters = int(data.get("iterations", 250))
    res = engine.run_idea_factory(iterations=iters, promote_best=True)
    return jsonify({"ok": True, **res})


@app.route("/api/strategy/approve", methods=["POST"])
def api_strategy_approve():
    data = request.get_json(silent=True) or {}
    version = int(data.get("version", 0))
    if not version or not engine.approve(version):
        return jsonify({"ok": False, "error": "Ongeldige strategieversie"}), 400
    return jsonify({"ok": True, "active_version": version})


@app.route("/api/strategy/switch", methods=["POST"])
def api_strategy_switch():
    data = request.get_json(silent=True) or {}
    version = data.get("version")
    use_best = bool(data.get("use_best_candidate", False))
    try:
        res = engine.switch_strategy(version=int(version) if version else None, use_best_candidate=use_best)
        return jsonify({"ok": True, **res})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/trade/buy", methods=["POST"])
def api_trade_buy():
    data = request.get_json(silent=True) or {}
    market = data.get("market", "")
    try:
        res = engine.manual_buy(market)
        return jsonify({"ok": True, **res})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/trade/sell", methods=["POST"])
def api_trade_sell():
    data = request.get_json(silent=True) or {}
    market = data.get("market", "")
    try:
        res = engine.manual_sell(market)
        return jsonify({"ok": True, **res})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/health", methods=["GET"])
def api_health():
    return jsonify({"ok": True, "mode": engine.mode, "active_version": engine.active_strategy()[0]})


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    app.run(host="0.0.0.0", port=port)
