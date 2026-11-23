"""Bitvavo trading engine met multi-regime strategie, RSS-invloedssferen, 5-bot toernooi, Idea Factory en AI-voorstellen."""
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
import random
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

from dotenv import load_dotenv
import numpy as np
import pandas as pd

load_dotenv()


def resolve_db_path():
    if os.getenv("DB_PATH"):
        path = os.environ["DB_PATH"]
    else:
        vol = os.getenv("RAILWAY_VOLUME_MOUNT_PATH", "/data")
        try:
            os.makedirs(vol, exist_ok=True)
            if not os.access(vol, os.W_OK):
                raise OSError("not writable")
            path = os.path.join(vol, "trading.db")
        except OSError:
            path = "trading_memory.db"
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    return path


DB_PATH = resolve_db_path()
API = "https://api.bitvavo.com/v2"
FNG_API = "https://api.alternative.me/fng/?limit=2"

V2_ENGINE = "V2_PRO_REGIME"
V2_LABEL = "V2.0_MULTI_REGIME"
FEE = 0.0025

NEWS_FEEDS = [
    {"source": "CoinDesk", "url": "https://www.coindesk.com/arc/outboundfeeds/rss/", "default_sphere": "Regelgeving & ETF"},
    {"source": "Cointelegraph", "url": "https://cointelegraph.com/rss", "default_sphere": "Adoptie & Sentiment"},
    {"source": "Decrypt", "url": "https://decrypt.co/feed", "default_sphere": "Protocol & Exploits"},
    {"source": "CryptoSlate", "url": "https://cryptoslate.com/feed/", "default_sphere": "Macro & Rente"},
]

SPHERES = [
    "Macro & Rente",
    "Regelgeving & ETF",
    "Protocol & Exploits",
    "Adoptie & Sentiment",
]

SPHERE_KEYWORDS = {
    "Macro & Rente": [
        "fed", "ecb", "interest rate", "inflation", "cpi", "fomc", "powell", "lagarde",
        "recession", "tariff", "treasury", "dollar", "oil", "yield", "macro", "central bank",
    ],
    "Regelgeving & ETF": [
        "sec", "etf", "mica", "regulation", "lawsuit", "court", "approval", "approved",
        "gensler", "blackrock", "fidelity", "institutional", "license", "compliance", "ban",
    ],
    "Protocol & Exploits": [
        "hack", "exploit", "vulnerability", "outage", "halt", "upgrade", "mainnet",
        "fork", "bridge", "drained", "breach", "security", "bug", "validator",
    ],
    "Adoptie & Sentiment": [
        "listing", "listed", "partnership", "adoption", "whale", "surge", "rally",
        "plunge", "crash", "launch", "airdrop", "treasury reserve", "accumulat",
    ],
}

POSITIVE_WORDS = {
    "approve", "approved", "approval", "surge", "rally", "bullish", "inflow", "inflows",
    "adoption", "partnership", "launch", "upgrade", "record", "gain", "soar", "breakout",
    "accumulat", "institutional", "listing", "listed", "greenlight", "boost",
}

NEGATIVE_WORDS = {
    "hack", "hacked", "exploit", "drained", "ban", "banned", "lawsuit", "sue", "sued",
    "crash", "plunge", "bearish", "outflow", "outflows", "halt", "outage", "breach",
    "fraud", "insolvency", "bankrupt", "fine", "crackdown", "tariff", "recession", "liquidation",
}

COIN_ALIASES = {
    "BITCOIN": "BTC",
    "ETHEREUM": "ETH",
    "SOLANA": "SOL",
    "RIPPLE": "XRP",
    "CARDANO": "ADA",
    "CHAINLINK": "LINK",
    "AVALANCHE": "AVAX",
    "POLKADOT": "DOT",
    "DOGECOIN": "DOGE",
    "LITECOIN": "LTC",
    "UNISWAP": "UNI",
    "AAVE": "AAVE",
    "COSMOS": "ATOM",
    "NEAR": "NEAR",
    "APTOS": "APT",
    "ARBITRUM": "ARB",
    "OPTIMISM": "OP",
    "SUI": "SUI",
    "TONCOIN": "TON",
}

DEFAULT_PARAMS_V2 = {
    "engine": V2_ENGINE,
    "adx_trend": 25.0,
    "adx_range": 20.0,
    "rsi_trend_min": 40.0,
    "rsi_trend_max": 62.0,
    "vol_mult_trend": 1.3,
    "rsi_range
