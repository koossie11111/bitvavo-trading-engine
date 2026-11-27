"""Losgekoppeld leer-, diagnose- en validatieproces voor Bitvavo Trading Engine."""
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
        self.app_url = os.getenv("TRADING_APP_URL", "http://127.0.0.1:8000").strip().rstrip("/")
        self.api_token = os.getenv("API_TOKEN", "").strip()
        self.interval_sec = max(900, int(os.getenv("LEARNER_INTERVAL_SEC", "21600")))
        self.factory_iterations = max(40, min(300, int(os.getenv("LEARNER_FACTORY_ITERATIONS", "120"))))
        self.auto_switch = os.getenv("LEARNER_AUTO_SWITCH", "false").strip().lower() in ("1", "true", "yes", "on")
        self.ntfy_topic = os.getenv("NTFY_TOPIC", "").strip()
        self.ntfy_server = os.getenv("NTFY_SERVER", "https://ntfy.sh").strip().rstrip("/")
        self.report_json_path = os.getenv("LEARNER_REPORT_JSON", "learner_report.json")
        self.report_txt_path = os.getenv("LEARNER_REPORT_TXT", "learner_latest.txt")

    def _req(self, method, path, payload=None, timeout=180):
        url = f"{self.app_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"User-Agent": "bitvavo-learner/1.3"}
        if self.api_token:
            headers["X-API-Key"] = self.api_token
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

    @staticmethod
    def _evaluate_stability(factory_info):
        top_5 = (factory_info or {}).get("top_5") or []
        if not top_5:
            return {
                "passed": False,
                "reason": "Geen Idea Factory resultaten beschikbaar",
                "best": None,
            }
        best = top_5[0]
        oos_trades = int(best.get("oos_trades") or 0)
        oos_dd = float(best.get("oos_dd_pct") or -99.0)
        oos_pnl = float(best.get("oos_pnl_pct") or -99.0)
        pf_oos_trades = int(best.get("pf_oos_trades") or 0)
        pf_oos_dd = float(best.get("pf_oos_dd_pct") or -99.0)
        rec_pnl = float(best.get("recent_pnl_pct") or -99.0)
        score = float(best.get("score") or -99.0)

        divergence = abs(oos_pnl - rec_pnl)
        passed = (
            bool(best.get("robust"))
            and oos_trades >= 15
            and pf_oos_trades >= 6
            and oos_dd > -8.0
            and pf_oos_dd > -8.0
            and oos_pnl > 0.0
            and rec_pnl >= -1.0
            and divergence <= 2.5
            and score > -0.25
        )
        reasons = []
        if not best.get("robust"):
            reasons.append("niet gemarkeerd als robuust")
        if oos_trades < 15:
            reasons.append(f"weinig OOS-trades ({oos_trades}/15)")
        if pf_oos_trades < 6:
            reasons.append(f"weinig portefeuille-OOS trades ({pf_oos_trades}/6)")
        if oos_dd <= -8.0 or pf_oos_dd <= -8.0:
            reasons.append(f"drawdown te groot (OOS {oos_dd}%, PF {pf_oos_dd}%)")
        if oos_pnl <= 0.0:
            reasons.append(f"OOS-rendement nog niet positief ({oos_pnl:+.2f}%)")
        if rec_pnl < -1.0:
            reasons.append(f"recent venster zwak ({rec_pnl:+.2f}%)")
        if divergence > 2.5:
            reasons.append(f"verschil OOS vs recent groot ({divergence:.2f}%)")
        if score <= -0.25:
            reasons.append(f"score onder drempel ({score})")

        return {
            "passed": passed,
            "reason": "Stabiel over OOS, portefeuille en recent venster" if passed else "; ".join(reasons),
            "best": best,
        }

    def _build_hypothesis(self, report_dict, stability):
        mkt = report_dict.get("market_context") or {}
        breadth = float(mkt.get("breadth_pct") or 50.0)
        by_exit = ((report_dict.get("closed_trades_summary") or {}).get("by_exit_reason") or {})
        stop_cnt = int((by_exit.get("stop") or {}).get("count") or 0)
        stop_pnl = float((by_exit.get("stop") or {}).get("pnl_eur") or 0.0)
        trail_pnl = float((by_exit.get("trailing_stop") or {}).get("pnl_eur") or 0.0)

        if breadth < 25.0 and stop_pnl < -0.5:
            return (
                "Bij lage marktbreedte (<25%) en negatief stop-saldo presteren strakkere "
                "trend-filters en range-dips met snelle break-even/trailing beter dan breakouts."
            )
        if stop_cnt >= 10 and stop_pnl < -0.5 and trail_pnl >= 0:
            return (
                "Trailing stops houden winsten vast terwijl gewone stops verlies geven: "
                "prioriteer setups met gecontroleerde instap en vroege winstbescherming."
            )
        if not stability.get("passed"):
            return (
                f"Huidige kandidaat nog niet volledig stabiel ({stability.get('reason')}): "
                "blijf valideren voordat een nieuwe strategie live gezet wordt."
            )
        return "Huidige kandidaat oogt stabiel genoeg om als serieuze optie te beoordelen."

    def _decide_actions(self, report_dict, stability):
        actions = []
        stop_stats = (report_dict.get("closed_trades_summary") or {}).get("by_exit_reason") or {}
        stop_pnl = float((stop_stats.get("stop") or {}).get("pnl_eur") or 0.0)
        factory_info = report_dict.get("idea_factory") or {}
        total_tested = int(factory_info.get("total_tested") or 0)

        if total_tested == 0 or stop_pnl < -0.5 or not stability.get("passed"):
            actions.append("run_factory")

        candidates = report_dict.get("candidates") or []
        active_ver = ((report_dict.get("active_strategy") or {}).get("version"))
        best_cand = candidates[0] if candidates else None
        if (
            self.auto_switch
            and stability.get("passed")
            and best_cand
            and best_cand.get("version") != active_ver
            and float(best_cand.get("score") or -999) > 0.0
        ):
            actions.append("switch_best_candidate")

        if not actions:
            actions.append("observe_only")
        return actions

    def run_cycle(self):
        brief = self._req("GET", "/api/improvement-brief", timeout=25)
        rep = brief.get("report") or {}
        initial_stability = self._evaluate_stability(rep.get("idea_factory"))
        planned_actions = self._decide_actions(rep, initial_stability)
        executed = []

        if "run_factory" in planned_actions:
            try:
                f_res = self._req(
                    "POST",
                    "/api/factory/run",
                    {"iterations": self.factory_iterations, "promote_best": True},
                    timeout=300,
                )
                executed.append(f"Idea Factory gedraaid ({f_res.get('run_count', self.factory_iterations)} comb.)")
            except Exception as e:
                executed.append(f"Idea Factory fout: {e}")

        updated_brief = self._req("GET", "/api/improvement-brief", timeout=25) if executed else brief
        updated_rep = updated_brief.get("report") or rep
        final_stability = self._evaluate_stability(updated_rep.get("idea_factory"))

        if "switch_best_candidate" in planned_actions and final_stability.get("passed"):
            try:
                s_res = self._req("POST", "/api/strategy/switch", {"best_candidate": True}, timeout=20)
                executed.append(f"Geschakeld naar v{s_res.get('active_version')}")
                updated_brief = self._req("GET", "/api/improvement-brief", timeout=25)
                updated_rep = updated_brief.get("report") or updated_rep
            except Exception as e:
                executed.append(f"Switch fout: {e}")

        hypothesis = self._build_hypothesis(updated_rep, final_stability)
        summary = {
            "learned_at": now_iso(),
            "app_url": self.app_url,
            "planned_actions": planned_actions,
            "executed": executed,
            "stability": final_stability,
            "hypothesis": hypothesis,
            "active_strategy": updated_rep.get("active_strategy"),
            "market_context": updated_rep.get("market_context"),
            "actionable_improvements": updated_rep.get("actionable_improvements"),
            "brief_text": updated_brief.get("text", ""),
        }

        with open(self.report_json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        txt = (
            f"=== LEARNER VERSLAG ({summary['learned_at']}) ===\n"
            f"Acties: {', '.join(planned_actions)} | Uitgevoerd: {', '.join(executed) or 'geen'}\n"
            f"Stabiliteit: {'PASS' if final_stability.get('passed') else 'HOLD'} — {final_stability.get('reason')}\n"
            f"Hypothese: {hypothesis}\n\n"
            f"{summary['brief_text']}\n"
        )
        with open(self.report_txt_path, "w", encoding="utf-8") as f:
            f.write(txt)

        if executed:
            self._push("Learner update", f"{hypothesis[:120]} · {' / '.join(executed)}")

        print(txt)
        return summary

    def loop(self, stop_event=None, initial_delay=0):
        print(f"Learner gestart voor {self.app_url} (elke {self.interval_sec}s)")
        wait = stop_event.wait if stop_event else time.sleep
        if initial_delay and wait(initial_delay):
            return
        while not (stop_event and stop_event.is_set()):
            try:
                self.run_cycle()
            except Exception as e:
                print(f"[{now_iso()}] Learner cyclus fout: {e}")
            if wait(self.interval_sec):
                return


class InProcessLearner(LearnerAgent):
    """Draait de learner binnen de app en roept de engine direct aan (geen HTTP/API-token nodig)."""

    def __init__(self, engine):
        super().__init__()
        self.engine = engine
        self.app_url = "in-process"

    def _req(self, method, path, payload=None, timeout=180):
        payload = payload or {}
        if path == "/api/improvement-brief":
            return self.engine.build_improvement_report()
        if path == "/api/factory/run":
            return self.engine.run_idea_factory(
                iterations=payload.get("iterations"), promote_best=payload.get("promote_best", True)
            )
        if path == "/api/strategy/switch":
            return self.engine.switch_strategy(use_best_candidate=bool(payload.get("best_candidate")))
        raise ValueError(f"Onbekend pad voor in-process learner: {path}")

    def _decide_actions(self, report_dict, stability):
        actions = super()._decide_actions(report_dict, stability)
        last_factory = float(self.engine._get("last_factory_ts", "0") or 0)
        if "run_factory" in actions and time.time() - last_factory < self.engine.auto_factory_interval_sec / 2:
            actions.remove("run_factory")
            if not actions:
                actions.append("observe_only")
        return actions

    def run_cycle(self):
        summary = super().run_cycle()
        self.engine.record_learner_summary(summary)
        return summary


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
