def manual_buy(self, market):
        m = str(market).upper().strip()
        if not m.endswith("-EUR") or m in self.excluded or "SHIB" in m:
            raise ValueError(f"Markt {m} is uitgesloten of ongeldig")
        with self.lock:
            open_m = {t["market"] for t in self.open_trades()}
            if m in open_m:
                raise ValueError(f"Er is al een open positie voor {m}")
            if len(open_m) >= self.max_positions:
                raise ValueError(f"Maximum van {self.max_positions} open posities bereikt")
            if self._get("halted") == "1":
                raise ValueError("Daglimiet bereikt; handel is gepauzeerd")
            version, p = self.active_strategy()
            df = add_v2_indicators(self.candles(m, 250, "15m"))
            last = df.iloc[-1]
            price = float(last.close)
            atr_v = float(last.atr) if pd.notna(last.atr) and float(last.atr) > 0 else price * 0.01
            eq = self.equity({m: price})
            opened = self._open(m, price, atr_v, version, p, eq, regime="MANUAL")
            if not opened:
                raise ValueError("Onvoldoende cash of ordergrootte onder minimum")
            return {"market": m, "price": price}

    def manual_sell(self, market):
        m = str(market).upper().strip()
        with self.lock:
            target = next((t for t in self.open_trades() if t["market"] == m), None)
            if not target:
                raise ValueError(f"Geen open positie gevonden voor {m}")
            sig_price = (self.last_signals.get(m) or {}).get("price")
            if sig_price:
                price = float(sig_price)
            else:
                df = self.candles(m, 5, "15m")
                price = float(df.iloc[-1].close)
            self._close(target, price, "manual_sell")
            return {"market": m, "price": price}
