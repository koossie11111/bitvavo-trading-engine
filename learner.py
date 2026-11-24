"""Losgekoppeld leer- en diagnoseproces voor Bitvavo Trading Engine.

Draait op afstand tegen de live app via HTTP (/api/improvement-brief,
/api/factory/run, /api/ai/propose en optioneel /api/strategy/switch) zodat
het leerproces losstaat van de trading-cockpit maar er wel mee communiceert.
"""
import argparse
from datetime import datetime, timezone
import json
import os
import time
import urllib.error
import urllib.request

from dotenv import load_dotenv

load_dotenv()


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class LearnerAgent:
    def __init__(self):
        self.app_url = os.getenv("TRADING_APP_URL", "[http://127.0.0.1:8000](http://127.0.0.1:8000)").strip().rstrip("/")
        self.interval_sec = max(900, int(os.getenv("LEARNER_INTERVAL_SEC", "21600")))
        self.factory_iterations = max(40, min(300, int(os.getenv("LEARNER_FACTORY_ITERATIONS", "120"))))
        self.auto_switch = os.getenv("LEARNER_AUTO_SWITCH", "false").strip().lower() in ("1", "true", "yes", "on")
        self.ntfy_topic = os.getenv("NTFY_TOPIC", "").strip()
        self.ntfy_server = os.getenv("NTFY_SERVER", "[https://ntfy.sh](https://ntfy.sh)").strip().rstrip("/")
        self.report_json_path = os.getenv("LEARNER_REPORT_JSON", "learner_report.json")
        self.report_txt_path = os.getenv("LEARNER_REPORT_TXT", "learner_latest.txt")

    def _req(self, method, path, payload=None, timeout=120):
        url = f"{self.app_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"User-Agent": "bitvavo-learner/1.0"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"HTTP {e.code} op {path}: {body[:200]}")

    def _push(self, title, message):
        if not self.ntfy_topic:
            return
        try:
            req = urllib.request.Request(
                f"{self.ntfy_server}/{self.ntfy_topic}",
                data=message.encode("utf-8"),
                headers={"Title": title[:120], "Priority": "default", "Tags": "brain,chart_with_upwards_trend"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5):
                pass
        except Exception:
            pass

    def _decide_actions(self, report_dict):
        actions = []
        stop_stats = (report_dict.get("closed_trades_summary") or {}).get("by_exit_reason") or {}
        stop_pnl = float((stop_stats.get("stop") or {}).get("pnl_eur") or 0.0)
        if stop_pnl < -0.5:
            actions.append("run_factory")

        factory_info = report_dict.get("idea_factory") or {}
        if int(factory_info.get("total_tested") or 0) == 0:
            actions.append("run_factory")

        candidates = report_dict.get("candidates") or []
        active_ver = ((report_dict.get("active_strategy") or {}).get("version"))
        best_cand = candidates[0] if candidates else None
        if self.auto_switch and best_cand and best_cand.get("version") != active_ver:
            if float(best_cand.get("score") or -999) > -0.45:
                actions.append("switch_best_candidate")

        if not actions:
            actions.append("observe_only")
        return actions

    def run_cycle(self):
        brief = self._req("GET", "/api/improvement-brief", timeout=25)
        rep = brief.get("report") or {}
        planned_actions = self._decide_actions(rep)
        executed = []

        if "run_factory" in planned_actions:
            try:
                f_res = self._req(
                    "POST",
                    "/api/factory/run",
                    {"iterations": self.factory_iterations, "promote_best": True},
                    timeout=240,
                )
                executed.append(f"Idea Factory gedraaid ({f_res.get('run_count', self.factory_iterations)} comb.)")
            except Exception as e:
                executed.append(f"Idea Factory fout: {e}")

        if "switch_best_candidate" in planned_actions:
            try:
                s_res = self._req("POST", "/api/strategy/switch", {"best_candidate": True}, timeout=20)
                executed.append(f"Geschakeld naar v{s_res.get('active_version')}")
            except Exception as e:
                executed.append(f"Switch fout: {e}")

        updated_brief = self._req("GET", "/api/improvement-brief", timeout=25) if executed else brief
        summary = {
            "learned_at": now_iso(),
            "app_url": self.app_url,
            "planned_actions": planned_actions,
            "executed": executed,
            "active_strategy": (updated_brief.get("report") or {}).get("active_strategy"),
            "market_context": (updated_brief.get("report") or {}).get("market_context"),
            "actionable_improvements": (updated_brief.get("report") or {}).get("actionable_improvements"),
            "brief_text": updated_brief.get("text", ""),
        }

        with open(self.report_json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        txt = (
            f"=== LEARNER VERSLAG ({summary['learned_at']}) ===\n"
            f"Acties: {', '.join(planned_actions)} | Uitgevoerd: {', '.join(executed) or 'geen'}\n\n"
            f"{summary['brief_text']}\n"
        )
        with open(self.report_txt_path, "w", encoding="utf-8") as f:
            f.write(txt)

        if executed:
            self._push("Learner update", " · ".join(executed))

        print(txt)
        return summary

    def loop(self):
        print(f"Learner gestart voor {self.app_url} (elke {self.interval_sec}s)")
        while True:
            try:
                self.run_cycle()
            except Exception as e:
                print(f"[{now_iso()}] Learner cyclus fout: {e}")
            time.sleep(self.interval_sec)


def main():
    parser = argparse.ArgumentParser(description="Losgekoppeld leerproces voor Bitvavo Trading Engine")
    parser.add_argument("--once", action="store_true", help="Draai één leercyclus en stop")
    args = parser.parse_args()
    agent = LearnerAgent()
    if args.once:
        agent.run_cycle()
    else:
        agent.loop()


if __name__ == "__main__":
    main()
