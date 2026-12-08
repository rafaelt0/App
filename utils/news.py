import csv
import datetime
import functools
import html
import http.client
import ipaddress
import json
from pathlib import Path
import socket
import time

from bs4 import BeautifulSoup
import email.utils
import re
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zlib

from utils.assets import asset_metadata, normalize_ticker
from utils.cache import cache_data
from utils.treasury_data import TREASURY_TITLES


# Use issuer names rather than ambiguous shorthand in Google News searches.
TICKER_TO_COMPANY = {
    "PETR3": "Petrobras", "PETR4": "Petrobras",
    "VALE3": "Vale S.A.",
    "ITUB3": "Itaú Unibanco", "ITUB4": "Itaú Unibanco",
    "BBDC3": "Bradesco", "BBDC4": "Bradesco",
    "BBAS3": "Banco do Brasil",
    "WEGE3": "WEG S.A.",
    "MGLU3": "Magazine Luiza",
    "ABEV3": "Ambev",
    "ELET3": "Eletrobras", "ELET6": "Eletrobras",
    "RENT3": "Localiza Rent a Car",
    "LREN3": "Lojas Renner",
    "PRIO3": "PRIO S.A.",
    "HAPV3": "Hapvida",
    "SANB11": "Santander Brasil",
    "VVAR3": "Via Varejo", "BHIA3": "Casas Bahia",
    "GGBR4": "Gerdau",
    "ITSA4": "Itaúsa",
    "SUZB3": "Suzano S.A.",
    "JBSS3": "JBS",
    "UGPA3": "Ultrapar",
    "RADL3": "Raia Drogasil",
    "EQTL3": "Equatorial Energia",
    "CSAN3": "Cosan",
    "CPFE3": "CPFL Energia",
    "SBSP3": "Sabesp",
    "TAEE11": "Taesa",
    "KLBN11": "Klabin",
    # FIIs, US Stocks, REITs, Bonds & Fixed Income
    "HGLG11": "CSHG Logística FII",
    "KNRI11": "Kinea Renda Imobiliária",
    "MXRF11": "Maxi Renda FII",
    "XPML11": "XP Malls FII",
    "VISC11": "Vinci Shopping Centers",
    "BTLG11": "BTG Pactual Logística",
    "KNCR11": "Kinea Rendimentos Imobiliários",
    "KNIP11": "Kinea Índices de Preços",
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "Nvidia",
    "AMZN": "Amazon",
    "GOOGL": "Alphabet Google",
    "GOOG": "Alphabet Google",
    "META": "Meta Platforms",
    "TSLA": "Tesla",
    "BRK-B": "Berkshire Hathaway",
    "JPM": "JPMorgan Chase",
    "V": "Visa Inc",
    "MA": "Mastercard",
    "LLY": "Eli Lilly",
    "AVGO": "Broadcom",
    "WMT": "Walmart",
    "XOM": "Exxon Mobil",
    "UNH": "UnitedHealth",
    "O": "Realty Income REIT",
    "PLD": "Prologis REIT",
    "AMT": "American Tower REIT",
    "EQIX": "Equinix REIT",
    "SPG": "Simon Property Group",
    "WELL": "Welltower REIT",
    "PSA": "Public Storage REIT",
    "DLR": "Digital Realty REIT",
    "VICI": "VICI Properties REIT",
    "VNQ": "Vanguard Real Estate ETF",
    "TLT": "Treasury Bond ETF",
    "IEF": "Treasury Bond ETF",
    "SHY": "Treasury Bond ETF",
    "SGOV": "Treasury Bill ETF",
    "BND": "Vanguard Total Bond ETF",
    "AGG": "US Aggregate Bond ETF",
    "IMAB11": "IMA-B Tesouro IPCA",
    "B5P211": "IMA-B5 Tesouro IPCA",
    "IRFM11": "IRF-M Tesouro Prefixado",
    "LFTS11": "Tesouro Selic ETF",
    "CDI": "Taxa CDI Selic",
    "SELIC": "Taxa Selic Copom",
    "TESOURO-SELIC": "Tesouro Selic",
    "TESOURO-IPCA": "Tesouro IPCA",
    "TESOURO-IPCA-2035": "Tesouro IPCA",
    "TESOURO-IPCA-2045": "Tesouro IPCA",
    "TESOURO-PRE": "Tesouro Prefixado",
    "POUPANCA": "Caderneta de Poupança",
    "SPY": "S&P 500 ETF",
    "VOO": "Vanguard S&P 500",
    "QQQ": "Nasdaq 100 ETF",
    "BOVA11": "Ibovespa BOVA11",
    "IVVB11": "S&P 500 IVVB11",
    "BTC-USD": "Bitcoin",
    "ETH-USD": "Ethereum",
}

# Curated Brazilian financial mastheads: the only BR publishers accepted as news sources.
TRUSTED_NEWS_SOURCES = {
    "valor.globo.com": "Valor Econômico",
    "braziljournal.com": "Brazil Journal",
    "bloomberglinea.com.br": "Bloomberg Línea",
    "estadao.com.br": "Estadão",
    "folha.uol.com.br": "Folha de S.Paulo",
    "oglobo.globo.com": "O Globo",
    "exame.com": "Exame",
    "neofeed.com.br": "NeoFeed",
    "infomoney.com.br": "InfoMoney",
}

# Retail verticals hosted under an approved masthead are rejected before the allowlist match.
_EXCLUDED_TRUSTED_NEWS_DOMAINS = frozenset({"einvestidor.estadao.com.br"})

# Curated English-language global financial publishers for non-BR portfolio assets.
INTERNATIONAL_TRUSTED_NEWS_SOURCES = {
    "reuters.com": "Reuters",
    "bloomberg.com": "Bloomberg",
    "ft.com": "Financial Times",
    "wsj.com": "The Wall Street Journal",
    "cnbc.com": "CNBC",
    "marketwatch.com": "MarketWatch",
    "barrons.com": "Barron's",
}


@functools.lru_cache(maxsize=1)
def _combining_marks() -> dict[int, None]:
    """Codepoints Unicode marks as combining, removed after the NFKD decomposition."""
    return {code: None for code in range(0x110000) if unicodedata.combining(chr(code))}


def _fold_text(value):
    text = unicodedata.normalize("NFKD", str(value or "")).casefold()
    return text.translate(_combining_marks())


def html_to_text(raw: str) -> str:
    """Return collapsed plain text from an HTML fragment."""
    text = str(raw or "")
    if not text.strip():
        return ""
    try:
        text = BeautifulSoup(text, "html.parser").get_text(" ", strip=True)
    except Exception:
        text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def rss_snippet(title: str, description_html: str, provider: str = "") -> str:
    """Return a usable RSS lede without the duplicated Google News title/provider."""
    text = re.sub(r"\s+", " ", html_to_text(description_html)).strip()
    if not text:
        return ""
    heading = re.sub(r"\s+", " ", html_to_text(title)).strip()
    if heading:
        folded_text, folded_heading = _fold_text(text), _fold_text(heading)
        if folded_text.startswith(folded_heading):
            text = text[len(heading):].lstrip(" -–—:")
    publisher = re.sub(r"\s+", " ", html_to_text(provider)).strip()
    if publisher:
        folded_text, folded_publisher = _fold_text(text).rstrip(), _fold_text(publisher)
        if folded_text.endswith(folded_publisher):
            text = text[: len(text) - len(publisher)].rstrip(" -–—:")
    return text.strip()[:1200]


_GOOGLE_NEWS_HOST = "news.google.com"
_GOOGLE_NEWS_ARTICLE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{12,1200}$")
_GOOGLE_NEWS_ARTICLE_PATH_RE = re.compile(r"^/(?:rss/)?articles/([^/?#]+)/?$")
_GOOGLE_NEWS_TS_RE = re.compile(r'data-n-a-ts="(\d+)"')
_GOOGLE_NEWS_SG_RE = re.compile(r'data-n-a-sg="([A-Za-z0-9_-]+)"')
_GOOGLE_NEWS_ARTICLE_URL = (
    "https://news.google.com/rss/articles/{article_id}?oc=5&hl=pt-BR&gl=BR&ceid=BR:pt-419"
)
_GOOGLE_NEWS_BATCH_URL = "https://news.google.com/_/DotsSplashUi/data/batchexecute"
_GOOGLE_NEWS_MAX_BYTES = 1024 * 1024


def google_news_article_id(link: str) -> str | None:
    """Return the opaque Google News article id for a supported link, else ``None``."""
    try:
        parsed = urllib.parse.urlsplit(str(link or "").strip())
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"} or (parsed.hostname or "").lower() != _GOOGLE_NEWS_HOST:
        return None
    match = _GOOGLE_NEWS_ARTICLE_PATH_RE.match(parsed.path or "")
    if not match:
        return None
    article_id = match.group(1)
    return article_id if _GOOGLE_NEWS_ARTICLE_ID_RE.match(article_id) else None


def _response_header(response, name):
    headers = getattr(response, "headers", None)
    if headers is not None:
        try:
            value = headers.get(name)
        except Exception:
            value = None
        if value is not None:
            return value
    getheader = getattr(response, "getheader", None)
    if getheader is not None:
        try:
            return getheader(name, "") or ""
        except Exception:
            return ""
    return ""


def _gunzip_bounded(raw: bytes, max_bytes: int) -> bytes | None:
    """Decompress gzip payload with a strict uncompressed size cap."""
    try:
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        out = decompressor.decompress(raw, max_bytes + 1)
        if len(out) > max_bytes or decompressor.unconsumed_tail:
            return None
        tail = decompressor.flush(max_bytes + 1 - len(out))
        if len(out) + len(tail) > max_bytes or not decompressor.eof:
            return None
        return out + tail
    except (OSError, EOFError, zlib.error):
        return None


def _google_news_request(url, *, data=None, headers=None, deadline=None):
    """Fetch a fixed Google News URL within the remaining deadline."""
    remaining = 3.0 if deadline is None else max(0.5, min(3.0, deadline - time.monotonic()))
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; B3Lab/1.0)",
            "Accept-Encoding": "gzip",
            **(headers or {}),
        },
    )
    with urllib.request.urlopen(request, timeout=remaining) as response:
        encoding = _response_header(response, "Content-Encoding").lower()
        raw = response.read(_GOOGLE_NEWS_MAX_BYTES + 1)
    if deadline is not None and time.monotonic() > deadline:
        return ""
    if len(raw) > _GOOGLE_NEWS_MAX_BYTES:
        return ""
    if "gzip" in encoding:
        raw = _gunzip_bounded(raw, _GOOGLE_NEWS_MAX_BYTES * 2)
        if raw is None:
            return ""
    return raw.decode("utf-8", "replace")


def _find_garturl_url(node, depth=0):
    if depth > 8:
        return ""
    if isinstance(node, str):
        stripped = node.lstrip()
        if stripped.startswith("["):
            try:
                return _find_garturl_url(json.loads(stripped), depth + 1)
            except (json.JSONDecodeError, ValueError):
                return ""
        return ""
    if isinstance(node, dict):
        values = node.values()
    elif isinstance(node, (list, tuple)):
        if len(node) >= 2 and node[0] == "garturlres" and isinstance(node[1], str):
            return node[1]
        values = node
    else:
        return ""
    for value in values:
        found = _find_garturl_url(value, depth + 1)
        if found:
            return found
    return ""


def _parse_garturl_response(raw):
    payload = str(raw or "")
    chunks = payload.split("\n\n", 1)
    if len(chunks) == 2:
        try:
            found = _find_garturl_url(json.loads(chunks[1]))
        except (json.JSONDecodeError, ValueError):
            found = ""
        if found:
            return found
    match = re.search(r'garturlres\\?"?\s*,\s*\\?"(https?://[^"\\]+)', payload)
    return match.group(1) if match else ""


@cache_data(ttl=86400, max_entries=256, persist=True)
def resolve_google_news_url(link: str) -> str:
    """Resolve a Google News article link to its publisher URL, or ``""`` on any failure."""
    try:
        article_id = google_news_article_id(link)
        if not article_id:
            return ""
        deadline = time.monotonic() + 6.0
        page = _google_news_request(
            _GOOGLE_NEWS_ARTICLE_URL.format(article_id=article_id), deadline=deadline
        )
        if not page:
            return ""
        timestamp_match = _GOOGLE_NEWS_TS_RE.search(page)
        signature_match = _GOOGLE_NEWS_SG_RE.search(page)
        if not timestamp_match or not signature_match:
            return ""
        timestamp = int(timestamp_match.group(1))
        signature = signature_match.group(1)
        request_entry = [
            "Fbv4je",
            "[\"garturlreq\",[[\"X\",\"X\",[\"X\",\"X\"],null,null,1,1,\"US:en\",null,1,"
            "null,null,null,null,null,0,1],\"X\",\"X\",1,[1,1,1],1,1,null,0,0,null,0],"
            f"\"{article_id}\",{timestamp},\"{signature}\"]",
        ]
        form = "f.req=" + urllib.parse.quote(json.dumps([[request_entry]]))
        raw = _google_news_request(
            _GOOGLE_NEWS_BATCH_URL,
            data=form.encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded;charset=utf-8"},
            deadline=deadline,
        )
        if not raw:
            return ""
        resolved = _parse_garturl_response(raw)
        if not resolved:
            return ""
        parsed = urllib.parse.urlsplit(resolved)
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in {"http", "https"} or not host or "@" in parsed.netloc:
            return ""
        if host in {"localhost"} or host == _GOOGLE_NEWS_HOST or host.endswith(f".{_GOOGLE_NEWS_HOST}"):
            return ""
        try:
            literal = ipaddress.ip_address(host)
        except ValueError:
            literal = None
        if literal is not None and not literal.is_global:
            return ""
        return resolved
    except Exception:
        return ""


_TRUSTED_PROVIDER_NAMES = {
    **{_fold_text(name): name for name in TRUSTED_NEWS_SOURCES.values()},
    "bloomberg linea brasil": "Bloomberg Línea",
    "folha de sao paulo": "Folha de S.Paulo",
}

_INTERNATIONAL_TRUSTED_PROVIDER_NAMES = {
    **{_fold_text(name): name for name in INTERNATIONAL_TRUSTED_NEWS_SOURCES.values()},
    "reuters.com": "Reuters",
    "bloomberg.com": "Bloomberg",
    "bloomberg news": "Bloomberg",
    "wsj": "The Wall Street Journal",
    "wall street journal": "The Wall Street Journal",
    "the wall street journal": "The Wall Street Journal",
    "barrons": "Barron's",
    "ft": "Financial Times",
}


def _matches_trusted_sources(sources, provider_names, source_url="", provider="", link="",
                             excluded_domains=frozenset()):
    hosts = []
    for candidate in (source_url, link):
        try:
            host = (urllib.parse.urlsplit(str(candidate or "").strip()).hostname or "").lower().removeprefix("www.")
        except ValueError:
            host = ""
        if host:
            hosts.append(host)
    if any(host == domain or host.endswith(f".{domain}") for host in hosts for domain in excluded_domains):
        return False
    if any(host == domain or host.endswith(f".{domain}") for host in hosts for domain in sources):
        return True
    if not str(source_url or "").strip():
        return _fold_text(provider).strip() in provider_names
    return False


def is_trusted_news_source(source_url="", provider="", link=""):
    """Accept only validated Brazilian financial and market news sources."""
    return _matches_trusted_sources(
        TRUSTED_NEWS_SOURCES, _TRUSTED_PROVIDER_NAMES,
        source_url=source_url, provider=provider, link=link,
        excluded_domains=_EXCLUDED_TRUSTED_NEWS_DOMAINS,
    )


def is_trusted_international_news_source(source_url="", provider="", link=""):
    """Accept only validated international/US financial news publishers."""
    return _matches_trusted_sources(
        INTERNATIONAL_TRUSTED_NEWS_SOURCES, _INTERNATIONAL_TRUSTED_PROVIDER_NAMES,
        source_url=source_url, provider=provider, link=link,
    )


_GENERIC_ISSUER_WORDS = {
    "s/a", "s.a", "s.a.", "sa", "on", "pn", "pna", "pnb", "unt",
    "cia", "companhia", "bco", "banco", "brasil", "brasileira",
    "part", "participacoes", "holding", "holdings", "grupo",
    "empreend", "empreendimentos", "investimentos", "invest",
    "energia", "energ", "alimentos", "comercio", "com", "ind", "indl",
    "servicos", "engenharia", "construcao", "industria", "industrias",
    "nacional", "geral", "sul", "norte", "leste", "oeste", "estado", "est",
    "realt", "realty", "prop", "tec", "tech", "educ", "educa", "log",
    "seguri", "seguridade", "met", "armas", "modas", "par",
}

_ISSUER_ALIASES = {
    "PETR": ("petrobras",),
    "VALE": ("vale",),
    "ITUB": ("itau", "itau unibanco"),
    "BBDC": ("bradesco",),
    "BBAS": ("banco do brasil",),
    "BPAC": ("btg pactual", "btg"),
    "SANB": ("santander",),
    "WEGE": ("weg",),
    "MGLU": ("magazine luiza", "magalu"),
    "ABEV": ("ambev",),
    "ELET": ("eletrobras", "axia", "axia3", "axia6"),
    "AXIA": ("axia", "eletrobras", "elet3", "elet6"),
    "RENT": ("localiza",),
    "LREN": ("lojas renner", "renner"),
    "PRIO": ("prio", "petrorio"),
    "HAPV": ("hapvida",),
    "VVAR": ("via varejo", "casas bahia", "bhia3"),
    "BHIA": ("casas bahia",),
    "GGBR": ("gerdau",),
    "GOAU": ("gerdau", "metalurgica gerdau"),
    "ITSA": ("itausa",),
    "SUZB": ("suzano",),
    "JBSS": ("jbs", "jbss32"),
    "UGPA": ("ultrapar",),
    "RADL": ("raia drogasil", "rd saude"),
    "EQTL": ("equatorial",),
    "CSAN": ("cosan",),
    "CPFE": ("cpfl",),
    "SBSP": ("sabesp",),
    "TAEE": ("taesa",),
    "KLBN": ("klabin",),
    "RDOR": ("rede d'or", "rede dor", "rede d or"),
    "VIVT": ("telefonica", "vivo"),
    "TIMS": ("tim",),
    "RAIL": ("rumo",),
    "VBBR": ("vibra",),
    "ASAI": ("assai",),
    "B3SA": ("b3",),
    "EMBR": ("embraer", "embj3"),
    "CCRO": ("ccr", "motiva", "motv3"),
    "MOTV": ("motiva", "ccr", "ccro3"),
    "CPLE": ("copel",),
    "CMIG": ("cemig",),
    "CSNA": ("csn", "siderurgica nacional"),
    "USIM": ("usiminas",),
    "BBSE": ("bb seguridade",),
    "CXSE": ("caixa seguridade",),
    "IRBR": ("irb",),
    "PSSA": ("porto seguro",),
    "COGN": ("cogna",),
    "YDUQ": ("yduqs",),
    "TOTS": ("totvs",),
    "LWSA": ("lwsa", "locaweb"),
    "CYRE": ("cyrela",),
    "MRVE": ("mrv",),
    "EGIE": ("engie",),
    "ENEV": ("eneva",),
    "BRAV": ("brava", "brava energia"),
}

_INTERNATIONAL_ISSUER_ALIASES = {
    "AAPL": ("apple",),
    "MSFT": ("microsoft",),
    "NVDA": ("nvidia",),
    "AMZN": ("amazon",),
    "GOOGL": ("alphabet", "google"),
    "GOOG": ("alphabet", "google"),
    "META": ("meta platforms", "meta"),
    "TSLA": ("tesla",),
    "BRK-B": ("berkshire hathaway", "berkshire"),
    "JPM": ("jpmorgan chase", "jpmorgan", "jp morgan"),
    "V": ("visa inc", "visa"),
    "MA": ("mastercard",),
    "LLY": ("eli lilly", "lilly"),
    "AVGO": ("broadcom",),
    "WMT": ("walmart",),
    "XOM": ("exxon mobil", "exxonmobil", "exxon"),
    "UNH": ("unitedhealth", "unitedhealth group"),
    "O": ("realty income",),
    "DIS": ("walt disney", "disney"),
    "KO": ("coca-cola", "coca cola"),
    "PG": ("procter & gamble", "procter and gamble"),
    "GE": ("ge aerospace", "general electric"),
    "GS": ("goldman sachs",),
    "MS": ("morgan stanley",),
    "HD": ("home depot",),
    "NU": ("nubank", "nu holdings"),
    "TSM": ("tsmc", "taiwan semiconductor"),
    "ASML": ("asml",),
    "NVO": ("novo nordisk",),
    "BTC-USD": ("bitcoin",),
    "ETH-USD": ("ethereum",),
}

_INTERNATIONAL_QUERY_COMPANY = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "Nvidia",
    "AMZN": "Amazon",
    "GOOGL": "Alphabet",
    "GOOG": "Alphabet",
    "META": "Meta Platforms",
    "TSLA": "Tesla",
    "BRK-B": "Berkshire Hathaway",
    "JPM": "JPMorgan Chase",
    "V": "Visa Inc",
    "MA": "Mastercard",
    "LLY": "Eli Lilly",
    "AVGO": "Broadcom",
    "WMT": "Walmart",
    "XOM": "Exxon Mobil",
    "UNH": "UnitedHealth",
    "O": "Realty Income",
    "DIS": "Walt Disney",
    "KO": "Coca-Cola",
    "PG": "Procter & Gamble",
    "GE": "GE Aerospace",
    "GS": "Goldman Sachs",
    "MS": "Morgan Stanley",
    "HD": "Home Depot",
    "NU": "Nubank",
    "TSM": "TSMC",
    "ASML": "ASML",
    "NVO": "Novo Nordisk",
    "BTC-USD": "Bitcoin",
    "ETH-USD": "Ethereum",
}

_NON_ECONOMIC_HEADLINE_TERMS = (
    "futebol", "paulistao", "brasileirao", "campeonato", "torneio",
    "copa do mundo", "olimpiada", "sub-17", "sub-20", "elenco", "superliga",
    "volei", "basquete", "corrida de rua", "maratona", "show", "festival",
    "teatro", "cinema", "exposicao", "carnaval", "forum longevidade",
    "viver mais e melhor", "qualidade de vida", "saude fisica",
    "envelhecer", "envelhecimento",
    "recipe", "recipes", "movie", "movies", "album", "concert",
    "nfl", "nba", "mlb", "premier league", "champions league", "olympics",
    "world cup", "immigration", "passport", "asylum", "migration",
)

_FINANCIAL_CONTEXT_TERMS = (
    "acao", "acoes", "papel", "papeis", "ibovespa", "ibov", "b3", "bolsa",
    "adr", "adrs", "bdr", "bdrs", "dividendo", "dividendos", "jcp", "provento",
    "proventos", "payout", "lucro", "lucra", "prejuizo", "balanco", "resultado",
    "resultados", "trimestre", "1t", "2t", "3t", "4t", "receita", "faturamento",
    "ebitda", "margem", "caixa", "divida", "alavancagem", "capex", "investimento",
    "investimentos", "plano de negocios", "guidance", "projecao", "projecoes",
    "preco-alvo", "recomendacao", "compra", "venda", "neutra", "neutro",
    "analista", "analistas", "mercado", "cotacao", "cotacoes", "alta", "queda",
    "sobe", "sobem", "cai", "caem", "recua", "recuam", "avanca", "avancam",
    "dispara", "despenca", "salta", "tomba", "aquisicao", "fusao",
    "joint venture", "debenture", "debentures", "emissao", "oferta", "ipo",
    "follow-on", "recompra", "cvm", "cade", "aneel", "anp", "bndes",
    "banco central", "selic", "juros", "credito", "inadimplencia", "provisao",
    "provisoes", "tarifa", "leilao", "concessao", "privatizacao", "ceo",
    "cfo", "presidente", "conselho", "diretoria", "governanca", "acordo",
    "contrato", "operacao", "operacoes", "producao", "capacidade", "fabrica",
    "unidade", "planta", "refinaria", "mineracao", "minerio", "petroleo",
    "celulose", "aco", "energia", "saneamento", "varejo", "fii", "fundo",
    "fundos", "carteira", "carteiras",
    # English corporate & financial context terms for international/US feeds.
    "stock", "stocks", "share", "shares", "equity", "equities", "nyse", "nasdaq",
    "wall street", "dividend", "dividends", "buyback", "repurchase",
    "profit", "profits", "loss", "losses", "earnings", "quarter", "quarterly",
    "q1", "q2", "q3", "q4", "revenue", "sales", "margin", "margins",
    "cash flow", "debt", "leverage", "forecast", "outlook", "price target",
    "upgrade", "downgrade", "analyst", "analysts", "market", "markets",
    "rally", "rallies", "surge", "surges", "jump", "jumps", "rise", "rises",
    "gain", "gains", "fall", "falls", "drop", "drops", "slide", "slides",
    "slump", "slumps", "tumble", "tumbles", "plunge", "plunges",
    "acquisition", "merger", "antitrust", "regulator", "regulators",
    "sec", "ftc", "doj", "fed", "federal reserve", "treasury", "bond", "bonds",
    "yield", "yields", "etf", "reit", "filing", "10-q", "10-k",
    "layoff", "layoffs", "buyout", "lawsuit", "sues", "countersues",
    "settlement", "fine", "probe", "probes", "investigation",
    "tariff", "tariffs", "export", "exports", "sanctions",
    "partnership", "deal", "contract", "valuation", "investor", "investors",
    "outperforms", "underperforms", "beat", "beats", "miss", "misses",
    "financial", "financials", "bank", "banking", "payments", "semiconductor",
    "chip", "chips", "cloud", "outage",
)

# Headline terms that still make a sports/culture story financially relevant.
_HEADLINE_FINANCIAL_TERMS = (
    "acao", "acoes", "lucro", "prejuizo", "dividendo", "dividendos",
    "balanco", "resultado", "cotacao", "preco-alvo", "recomendacao", "cvm",
    "stock", "stocks", "share", "shares", "earnings", "profit", "loss",
    "revenue", "dividend", "sec", "buyback", "guidance",
)


@functools.lru_cache(maxsize=1)
def _listed_issuer_index():
    path = Path(__file__).resolve().parent.parent / "acoes-listadas-b3.csv"
    by_ticker, by_root = {}, {}
    try:
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                ticker = (row.get("Ticker") or "").strip().upper()
                if not ticker:
                    continue
                by_ticker[ticker] = (
                    (row.get("Empresa") or "").strip(),
                    (row.get("RazaoSocial") or "").strip(),
                )
                by_root.setdefault(ticker[:4], []).append(ticker.lower())
    except OSError:
        return {}, {}
    return by_ticker, by_root


@functools.lru_cache(maxsize=1024)
def _ticker_aliases(ticker):
    clean = (ticker or "").strip().upper()
    if not clean:
        return ()
    by_ticker, by_root = _listed_issuer_index()
    root = clean[:4]
    aliases = {clean.lower()} if len(clean) > 2 else set()
    if clean in by_ticker:
        aliases.update(by_root.get(root, ()))
    for alias in _ISSUER_ALIASES.get(root, ()) if clean in by_ticker or clean in TICKER_TO_COMPANY else ():
        aliases.add(_fold_text(alias))
    for alias in _INTERNATIONAL_ISSUER_ALIASES.get(clean, ()):
        aliases.add(_fold_text(alias))
    company = TICKER_TO_COMPANY.get(clean) or asset_metadata(clean)["company"].split(" (")[0]
    empresa, _ = by_ticker.get(clean, ("", ""))
    for raw_name in (company, empresa):
        folded = _fold_text(raw_name)
        stripped = " ".join(re.sub(r"\b(?:s/a|s\.a\.?|sa|on|pn|pna|pnb|unt)\b", " ", folded).split())
        if clean not in by_ticker:
            stripped = re.sub(r"\b(?:corporation|corp|inc|ltd|reit)\.?$", "", stripped).strip()
        if stripped and stripped not in _GENERIC_ISSUER_WORDS and len(stripped) >= 3:
            aliases.add(stripped)
        words = [word for word in re.findall(r"[a-z0-9]+", stripped)
                 if word not in _GENERIC_ISSUER_WORDS and len(word) >= 4]
        if len(words) == 1:
            aliases.add(words[0])
    return tuple(sorted(aliases, key=len, reverse=True))


@functools.lru_cache(maxsize=None)
def _term_pattern(term) -> re.Pattern:
    """Word-delimited pattern for one folded term."""
    return re.compile(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])")


@functools.lru_cache(maxsize=None)
def _terms_pattern(terms: tuple[str, ...]) -> re.Pattern:
    """One alternation for a fixed term list; longest first so a prefix cannot shadow a term."""
    ordered = sorted(terms, key=len, reverse=True)
    return re.compile(rf"(?<![a-z0-9])(?:{'|'.join(re.escape(term) for term in ordered)})(?![a-z0-9])")


def _contains_term(folded_text, term):
    return _term_pattern(term).search(folded_text) is not None


def _contains_any(folded_text, terms):
    """Any of a fixed term list occurs as a whole word."""
    return _terms_pattern(tuple(terms)).search(folded_text) is not None


@functools.lru_cache(maxsize=None)
def _short_ticker_pattern(ticker: str) -> re.Pattern:
    """One-letter tickers only count next to a currency sign or in parentheses."""
    return re.compile(rf"\${re.escape(ticker)}\b|\({re.escape(ticker)}\)")


@functools.lru_cache(maxsize=None)
def _comparative_alias_pattern(alias: str) -> re.Pattern:
    """Comparative mentions such as "valendo 14 Petrobras" or "quer um Bradesco"."""
    return re.compile(rf"\b(?:\d+|um|uma|novo|nova)\s+{re.escape(alias)}\b")


_VALE_VERBAL_RE = re.compile(
    r"\b(?:nao\s+|ainda\s+|ja\s+|quanto\s+|mais\s+|menos\s+)?vale\s+"
    r"(?:a\s+pena|mais|menos|quanto|comprar|vender|investir|apostar|entrar|manter|segurar|esperar|conferir|lembrar|destacar|ressaltar|notar|citar|mencionar|encarar|r\$|us\$|\d)"
)

_VISA_NON_COMPANY_RE = re.compile(
    r"\b(?:student|work|tourist|travel|golden|onshore|h-?1b|immigration|entry|residency)\s+visas?\b"
    r"|\bvisa(?:\s*-\s*free|\s+(?:free|fee|fees|restrictions?|policy|policies|rules?|waiver|waivers|ban|bans|overstay|overstays|application|applications|backlog|requirements?))\b"
)

_QUOTE_DIRECTORY_RE = re.compile(
    r"\bstock\s+price,\s+news,\s+quote\s+&\s+history\b"
    r"|\|\s*stock\s+price\s+&\s+latest\s+news\b"
)


def _contains_alias(folded_text, alias):
    text = _VALE_VERBAL_RE.sub(" ", folded_text) if alias == "vale" else folded_text
    if alias == "visa":
        text = _VISA_NON_COMPANY_RE.sub(" ", text)
    return _contains_term(text, alias)


def is_relevant_company_news(ticker, title, summary=""):
    """Keep only articles whose headline or snippet ties to the issuer and its economic activity."""
    clean = (ticker or "").strip().upper()
    if not clean:
        return False
    folded_title = _fold_text(title)
    if not folded_title or _QUOTE_DIRECTORY_RE.search(folded_title):
        return False
    folded_summary = _fold_text(summary)
    combined = f"{folded_title} {folded_summary}".strip()

    def ticker_mentioned(text):
        if len(clean) > 2:
            return _contains_term(text, clean.lower())
        return bool(_short_ticker_pattern(clean.lower()).search(text))

    aliases = _ticker_aliases(clean)
    # Reject comparative mentions such as "valendo 14 Petrobras" or "quer um Bradesco".
    for alias in aliases:
        if _comparative_alias_pattern(alias).search(folded_title):
            if not ticker_mentioned(folded_title):
                return False

    mentioned_in_title = ticker_mentioned(folded_title) or any(_contains_alias(folded_title, alias) for alias in aliases)
    ticker_in_summary = ticker_mentioned(folded_summary)
    if not mentioned_in_title and not ticker_in_summary:
        return False

    has_financial_context = (
        ticker_mentioned(combined)
        or _contains_any(combined, _FINANCIAL_CONTEXT_TERMS)
    )
    if _contains_any(combined, _NON_ECONOMIC_HEADLINE_TERMS):
        if not _contains_any(folded_title, _HEADLINE_FINANCIAL_TERMS):
            return False

    return has_financial_context


def is_international_news_asset(ticker: str) -> bool:
    """Return True for non-Brazilian (US/global) assets that use English international news feeds."""
    clean = normalize_ticker(ticker)
    if not clean or clean in TREASURY_TITLES:
        return False
    by_ticker, _ = _listed_issuer_index()
    if clean in by_ticker:
        return False
    meta = asset_metadata(clean)
    yahoo_symbol = str(meta.get("yahoo_symbol") or "").upper()
    if yahoo_symbol.endswith(".SA"):
        return False
    return str(meta.get("currency") or "BRL").upper() != "BRL"


def build_news_query(ticker):
    """Search exact tickers and issuer names; unknown tickers stay ticker-only."""
    terms = [f'"{ticker}"']
    company = TICKER_TO_COMPANY.get(ticker) or asset_metadata(ticker)["company"].split(" (")[0]
    if ticker in TREASURY_TITLES:
        return f'"Tesouro Direto" "{company}"'
    if company != ticker:
        terms.append(f'"{company}"')
    return " OR ".join(terms)


def build_international_news_query(ticker: str) -> str:
    """Build a bounded English-language Google News query scoped to verified international publishers."""
    clean = normalize_ticker(ticker)
    meta_company = asset_metadata(clean)["company"].split(" (")[0].strip()
    company = _INTERNATIONAL_QUERY_COMPANY.get(clean)
    if not company:
        company = meta_company if meta_company and meta_company != clean else TICKER_TO_COMPANY.get(clean, clean)

    terms = []
    if len(clean) > 2 or company == clean:
        terms.append(f'"{clean}"')
    if company and company != clean and f'"{company}"' not in terms:
        terms.append(f'"{company}"')

    subject = " OR ".join(terms)
    if len(terms) > 1:
        subject = f"({subject})"
    sites = " OR ".join(f"site:{domain}" for domain in INTERNATIONAL_TRUSTED_NEWS_SOURCES)
    return f"{subject} ({sites}) when:7d"


def _site_scoped_market_query(subject, domains):
    """One Google News query bounded to curated domains and the 48-hour market window."""
    sites = " OR ".join(f"site:{domain}" for domain in domains)
    return f"({subject}) ({sites}) when:2d"


def build_brazil_market_news_query():
    """Brazilian market terms scoped to the curated BR mastheads within 48 hours."""
    return _site_scoped_market_query(
        'Ibovespa OR "bolsa brasileira" OR "Banco Central" OR Selic OR "mercado financeiro"',
        TRUSTED_NEWS_SOURCES,
    )


def build_global_market_news_query():
    """Global macro and market terms scoped to the curated global publishers within 48 hours."""
    return _site_scoped_market_query(
        '"Federal Reserve" OR "Wall Street" OR "S&P 500" OR "Treasury yields" OR "interest rates" OR "global markets" OR "stock market"',
        INTERNATIONAL_TRUSTED_NEWS_SOURCES,
    )


NEWS_IMPORTANCE_LABELS = {1: "Baixa", 2: "Média", 3: "Alta"}

_MATERIAL_NEWS_TERMS = (
    "lucro", "prejuizo", "resultado financeiro", "balanco", "dividend",
    "guidance", "projec", "aquisic", "fusao", "venda de ativo",
    "emissao de acoes", "recompra", "recuperacao judicial", "falencia",
    "default", "divida bilionaria", "multa", "processa", "investiga",
    "cvm", "cade", "banco central", "greve", "paralisac", "acidente",
    "vazamento", "rompimento", "interrupcao", "demissao em massa",
    "contrato bilionario", "capex",
    "earnings", "profit", "loss", "revenue", "buyback", "acquisition", "merger",
    "bankruptcy", "lawsuit", "antitrust", "10-q", "10-k", "layoff",
    "investigation", "outage",
)
_CUSTOMER_TERMS = ("cliente", "consumidor", "usuario")
_COMPLAINT_TERMS = (
    "reclama", "critica", "detona", "insatisf", "fala mal", "queixa",
    "reclame aqui", "mau atendimento",
)
_LOW_IMPORTANCE_TERMS = (
    "patrocin", "campanha", "marketing", "promocao de marca",
    "evento esportivo", "campeonato", "torneio", "clube de futebol",
    "copa do mundo", "olimpiada",
)


def rank_news_importance(title, summary=""):
    """Return 1 (low), 2 (medium), or 3 (high) from the headline and any RSS snippet."""
    text = unicodedata.normalize("NFKD", f"{title or ''} {summary or ''}").casefold()
    text = "".join(char for char in text if not unicodedata.combining(char))

    # ponytail: keyword heuristic; replace with a labeled classifier if rankings prove unreliable.
    if any(term in text for term in _MATERIAL_NEWS_TERMS):
        return 3
    if any(term in text for term in _LOW_IMPORTANCE_TERMS) or (
        any(term in text for term in _CUSTOMER_TERMS)
        and any(term in text for term in _COMPLAINT_TERMS)
    ):
        return 1
    return 2


_TRACKING_QUERY_PARAMS = {"fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid"}


def _article_url_key(url):
    try:
        parsed = urllib.parse.urlsplit(str(url).strip())
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            return ""
        if parsed.username is not None or parsed.password is not None:
            return ""
        scheme = parsed.scheme.lower()
        hostname = parsed.hostname.lower()
        port = parsed.port
    except ValueError:
        return ""

    netloc = f"[{hostname}]" if ":" in hostname else hostname
    if port and port != (443 if scheme == "https" else 80):
        netloc += f":{port}"
    query = [
        (key, value)
        for key, value in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in _TRACKING_QUERY_PARAMS
    ]
    return urllib.parse.urlunsplit((
        scheme, netloc, parsed.path.rstrip("/") or "/",
        urllib.parse.urlencode(sorted(query)), "",
    ))


def parse_rss_items(xml_data, now=None, trusted_only=False, source_validator=None):
    """Parse all recent unique entries returned by the feed, newest first."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    cutoff = now - datetime.timedelta(days=7)
    root = ET.fromstring(xml_data)
    candidates = []
    validator = source_validator or is_trusted_news_source

    def text(item, tag):
        node = item.find(tag)
        return node.text.strip() if node is not None and node.text else ""

    for item in root.findall(".//item"):
        title, link, raw_date = text(item, "title"), text(item, "link"), text(item, "pubDate")
        source_node = item.find("source")
        source = source_node.text.strip() if source_node is not None and source_node.text else ""
        source_url = (source_node.attrib.get("url") or "").strip() if source_node is not None else ""
        if source and title.endswith(f" - {source}"):
            title = title[:-len(f" - {source}")]
        if trusted_only and not validator(source_url=source_url, provider=source, link=link):
            continue
        try:
            published = email.utils.parsedate_to_datetime(raw_date)
            if published is None:
                continue
            if published.tzinfo is None:
                published = published.replace(tzinfo=datetime.timezone.utc)
            published = published.astimezone(datetime.timezone.utc)
        except (TypeError, ValueError, OverflowError):
            continue
        if not title or published > now or published < cutoff:
            continue
        description = BeautifulSoup(text(item, "description"), "html.parser").get_text(" ", strip=True)
        candidates.append({"title": title, "link": link, "date": published.strftime("%d/%m/%Y %H:%M UTC"),
                          "published": published, "provider": source, "source_url": source_url,
                          "summary": description[:1200]})

    def normalized(value):
        return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).casefold()).strip()

    unique = []
    seen_urls = set()
    seen_titles_without_url = set()
    for item in sorted(candidates, key=lambda article: article["published"], reverse=True):
        url_key = _article_url_key(item["link"])
        title_key = normalized(item["title"])
        if url_key:
            if url_key in seen_urls:
                continue
            seen_urls.add(url_key)
        else:
            if title_key in seen_titles_without_url:
                continue
            seen_titles_without_url.add(title_key)
        unique.append(item)
    return unique


def recent_rss_sample(items, now):
    """Keep up to 10 newest unique entries per feed after the rolling cutoff."""
    cutoff = now - datetime.timedelta(days=7)
    return [item for item in items if cutoff <= item["published"] <= now][:10]


_NEGATIONS = {"nao", "nunca", "jamais", "sem"}
# Clause boundaries stop a direction verb from pairing with a topic in another clause.
_CLAUSE_BREAK = r"[.!?;:,()]+|\b(?:e|mas|porem|enquanto|com|apos|ao|quando|pois)\b"
# Topic polarity: the subject matter itself is good or bad news ("lucro" good, "prejuizo" bad).
_TOPIC_POLARITY = {
    "lucro": 1, "lucros": 1, "receita": 1, "receitas": 1, "dividendo": 1, "dividendos": 1,
    "jcp": 1, "ebitda": 1, "ganho": 1, "ganhos": 1, "faturamento": 1,
    "prejuizo": -1, "prejuizos": -1, "divida": -1, "dividas": -1, "provisao": -1, "provisoes": -1,
    "custo": -1, "custos": -1, "despesa": -1, "despesas": -1, "inadimplencia": -1, "multa": -1,
    "multas": -1, "alavancagem": -1, "defasagem": -1, "risco": -1, "riscos": -1, "crise": -1,
}
# Direction words move a paired topic up or down; alone they describe the stock's own move.
_DIRECTION_POLARITY = {
    **dict.fromkeys((
        "alta", "altas", "sobe", "subir", "subiu", "subiram", "sobem", "cresce", "crescem",
        "cresceu", "crescimento", "crescimentos", "avanca", "avancam", "avancou", "avanco",
        "dispara", "disparam", "disparou", "salta", "saltam", "saltou", "eleva", "elevam", "elevou",
        "aumenta", "aumentam", "aumentou", "aumento", "aumentos", "supera", "superam", "superou",
        "superaram", "recupera", "recuperam", "recuperou", "recuperacao", "melhora", "melhorou",
        "valoriza", "valorizam", "valorizou", "valorizacao", "ganhou", "forte", "fortes",
    ), 1),
    **dict.fromkeys((
        "cai", "caem", "caiu", "cair", "queda", "quedas", "recua", "recuam", "recuou", "despenca",
        "despencam", "despencou", "despencaram", "despencando", "tomba", "tombam", "tombou",
        "encolhe", "encolhem", "encolheu", "corta", "cortam", "cortou", "reduz", "reduzem", "reduziu",
        "reducao", "reducoes", "diminui", "diminuem", "diminuiu", "perda", "perdas", "perdeu",
        "fraco", "fraca", "fracos", "fracas",
    ), -1),
}
# Terms that carry their own polarity and never pair with a topic or direction.
_STANDALONE_POLARITY = {
    **dict.fromkeys((
        "acordo", "acordos", "aprova", "aprovou", "aprovado", "aprovados", "aprovacao", "expande",
        "expandiu", "expansao", "lider", "lidera", "lideranca", "positivo", "positiva", "positivos",
        "compra", "compras", "eficiencia", "eficiente", "modernizacao", "parceria", "parcerias",
        "descoberta", "descobertas", "recorde", "recordes", "estabilizou", "estabilidade",
        "confortavel", "descarbonizacao",
    ), 1),
    **dict.fromkeys((
        "greve", "greves", "suspende", "suspendeu", "atraso", "atrasos", "pressao", "pressoes",
        "pressiona", "pressionam", "pressionou", "rebaixado", "rebaixada", "rebaixamento",
        "concorrencia", "sofre", "sofreu", "paralisacao", "pessimista",
    ), -1),
}
# A news item about a currency, index, or commodity says nothing about a stock's own move.
_MARKET_TERMS = {
    "dolar", "euro", "cambio", "juros", "selic", "ibovespa", "ibov", "bolsa", "mercado",
    "petroleo", "minerio", "inflacao", "indice", "indices",
}
_OUTCOME_PHRASES = (
    *((phrase, 1) for phrase in (
        "reduz divida", "reduz dividas", "reduz custo", "reduz custos", "reduz inadimplencia",
        "reducao de divida", "reducao de dividas", "reducao de custos", "reducao de custo",
        "queda da inadimplencia", "queda de inadimplencia", "reduzindo divida", "reduz alavancagem",
        "reduzir divida", "reducao de alavancagem", "renegociacao de dividas",
    )),
    *((phrase, -1) for phrase in (
        "aumento de custos", "aumento de despesas", "alta da inadimplencia", "aumento de divida",
        "aumento de dividas", "aumento da inadimplencia", "recuperacao judicial",
    )),
)
_EXPECTATION_NOUNS = (
    "esperado", "esperada", "esperados", "esperadas", "estimativa", "estimativas", "consenso",
    "previsto", "previstos", "previsao", "previsoes", "expectativa", "expectativas",
)
# Longest phrases first so "abaixo do esperado" is consumed before any single word.
_PHRASES = tuple(sorted(
    [(tuple(phrase.split()), "standalone", sign) for phrase, sign in _OUTCOME_PHRASES]
    + [((side, prep, noun), "direction", sign)
       for side, sign in (("abaixo", -1), ("aquem", -1), ("acima", 1))
       for prep in ("do", "da", "de", "dos", "das")
       for noun in _EXPECTATION_NOUNS],
    key=lambda entry: -len(entry[0]),
))


def _index_phrases(phrases):
    """Group phrases by first token, keeping the longest-first priority order."""
    index: dict[str, list] = {}
    for phrase in phrases:
        index.setdefault(phrase[0][0], []).append(phrase)
    return {token: tuple(entries) for token, entries in index.items()}


_PHRASES_BY_FIRST = _index_phrases(_PHRASES)


def _word_entry(word):
    if word in _TOPIC_POLARITY:
        return "topic", _TOPIC_POLARITY[word]
    if word in _DIRECTION_POLARITY:
        return "direction", _DIRECTION_POLARITY[word]
    if word in _STANDALONE_POLARITY:
        return "standalone", _STANDALONE_POLARITY[word]
    return None, 0


def _negated(words, index):
    """A negation within three words flips the term, unless another term sits between them."""
    for previous in reversed(words[max(0, index - 3):index]):
        if previous in _NEGATIONS:
            return True
        if _word_entry(previous)[0]:
            return False
    return False


def _match_phrase(words, index):
    """Longest phrase starting at ``index``, or None when no phrase starts on that word."""
    for phrase in _PHRASES_BY_FIRST.get(words[index], ()):
        tokens = phrase[0]
        if tuple(words[index:index + len(tokens)]) == tokens:
            return phrase
    return None


def _clause_units(words, market):
    """Return (position, polarity, label) units for one clause, in text order."""
    elements = []
    index = 0
    while index < len(words):
        phrase = _match_phrase(words, index)
        if phrase:
            tokens, kind, sign = phrase
            step, label = len(tokens), " ".join(tokens)
        else:
            step, label = 1, words[index]
            kind, sign = _word_entry(label)
            if kind is None:
                index += 1
                continue
        elements.append((index, kind, -sign if _negated(words, index) else sign, label))
        index += step

    # Each direction pairs with its nearest unpaired topic; the pair scores topic x direction.
    topics = [element for element in elements if element[1] == "topic"]
    paired, units = set(), []
    for direction in (element for element in elements if element[1] == "direction"):
        free = [topic for topic in topics if topic[0] not in paired]
        if free:
            topic = min(free, key=lambda element: abs(element[0] - direction[0]))
            paired.update((topic[0], direction[0]))
            first, second = sorted((topic, direction))
            units.append((first[0], topic[2] * direction[2], f"{first[3]} {second[3]}"))
    for position, kind, polarity, label in elements:
        if position in paired or (kind == "direction" and market):
            continue
        units.append((position, polarity, label))
    return sorted(units)


def analise_sentimento_pln(title, summary):
    """Estimate Portuguese financial-news polarity from topics, direction words, and standalone terms."""
    # The title and summary are separate sentences, so they never pair across the boundary.
    text = unicodedata.normalize("NFD", f"{title}. {summary}".lower())
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    matched_positive, matched_negative = [], []
    word_count = len(re.findall(r"[a-z0-9_]+", text))
    for clause in re.split(_CLAUSE_BREAK, text):
        words = re.findall(r"[a-z0-9_]+", clause)
        market = any(word in _MARKET_TERMS for word in words)
        for _, polarity, label in _clause_units(words, market):
            (matched_positive if polarity > 0 else matched_negative).append(label)

    positive_count, negative_count = len(matched_positive), len(matched_negative)
    evidence_count = positive_count + negative_count
    score = (positive_count - negative_count) / evidence_count if evidence_count else 0.0
    # The label must agree with the published score, so it uses the rounded value.
    rounded = round(score, 2)
    sentiment = "Otimista" if rounded >= 0.2 else "Pessimista" if rounded <= -0.2 else "Neutro"
    return {
        "sentiment": sentiment,
        "score": rounded,
        "pos_terms": matched_positive,
        "neg_terms": matched_negative,
        "raw_text_length": word_count,
        "evidence_count": evidence_count,
    }


def sentiment_intensity(score, evidence_count=None):
    """Avoid implying strong confidence from one or zero lexical matches."""
    if evidence_count is not None and evidence_count < 2:
        return "Evidência limitada"
    try:
        intensity = abs(float(score))
    except (TypeError, ValueError):
        return "Baixo"
    if intensity >= 0.8:
        return "Alto"
    if intensity >= 0.6:
        return "Médio-Alto"
    if intensity >= 0.3:
        return "Médio"
    if intensity >= 0.1:
        return "Baixo-Médio"
    return "Baixo"


def has_scoring_evidence(article):
    """Lexicon items with fewer than two evidence terms stay visible but never move the aggregate.

    A single term would otherwise set the 0-100 note alone, because the per-ticker mean
    normalizes away any fractional weight given to the item.
    """
    return article.get("intensity") != "Evidência limitada"


def merge_shared_articles(items):
    """Show a shared story once while retaining every ticker it covers."""
    merged, by_url, by_title = [], {}, {}
    for item in items:
        url_key = _article_url_key(item.get("link", ""))
        title_key = " ".join(
            unicodedata.normalize("NFKC", str(item.get("title", ""))).casefold().split()
        )
        index = by_url.get(url_key) if url_key else None
        if index is None and title_key and not url_key:
            index = by_title.get(title_key)
        if index is None:
            index = len(merged)
            merged.append({**item, "tickers": [item["ticker"]]})
        elif item["ticker"] not in merged[index]["tickers"]:
            merged[index]["tickers"].append(item["ticker"])
        if url_key:
            by_url[url_key] = index
        if title_key and not url_key:
            by_title[title_key] = index
    return merged


def aggregate_ticker_sentiment(items, weights):
    """Weight each covered ticker's mean news score once; report covered portfolio weight."""
    by_ticker = {}
    for item in items:
        by_ticker.setdefault(item["ticker"], []).append(float(item["score"]))
    covered = {ticker: sum(scores) / len(scores) for ticker, scores in by_ticker.items() if scores}
    total_weight = sum(float(weights.get(ticker, 0)) for ticker in covered)
    score = (sum(mean * float(weights.get(ticker, 0)) for ticker, mean in covered.items()) / total_weight
             if total_weight else 0.0)
    portfolio_weight = sum(float(weight) for weight in weights.values())
    return score, total_weight / portfolio_weight if portfolio_weight else 0.0


def ticker_tone_rows(articles, tickers, weights, feed_status):
    """Per-asset observations and contributions in covered-score points."""
    by_ticker = {ticker: [] for ticker in tickers}
    for article in articles:
        for ticker in article["tickers"]:
            if ticker in by_ticker:
                by_ticker[ticker].append(article)
    scored = {ticker: [item for item in items if has_scoring_evidence(item)] for ticker, items in by_ticker.items()}
    covered_weight = sum(float(weights[t]) for t, usable in scored.items() if usable)
    rows = []
    for ticker, items in by_ticker.items():
        usable = scored[ticker]
        mean = sum(item["score"] for item in usable) / len(usable) if usable else None
        rows.append({
            "ticker": ticker,
            "state": "Feed indisponível" if not feed_status.get(ticker) else
                     "Sem notícias nos últimos 7 dias" if not items else
                     "Evidência limitada" if not usable else "Com notícias",
            "count": len(items),
            "positive": sum(item["sentiment"] == "Otimista" for item in items),
            "neutral": sum(item["sentiment"] == "Neutro" for item in items),
            "negative": sum(item["sentiment"] == "Pessimista" for item in items),
            "mean": mean,
            "covered_share": float(weights[ticker]) / covered_weight if covered_weight and usable else None,
            "contribution": 50 * float(weights[ticker]) / covered_weight * mean if covered_weight and usable else None,
        })
    return rows


def _public_address(url):
    """Resolve and pin a public address before connecting (including redirects)."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or "@" in parsed.netloc:
        raise ValueError("Invalid article URL")
    try:
        try:
            literal = ipaddress.ip_address(parsed.hostname)
        except ValueError:
            literal = None
        if literal is not None and not literal.is_global:
            raise ValueError("Non-public article address")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        addresses = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
        ips = [address[4][0] for address in addresses]
        if not ips or any(not ipaddress.ip_address(ip).is_global for ip in ips):
            raise ValueError("Non-public article address")
    except (socket.gaierror, ValueError) as exc:
        raise ValueError("Unsafe article address") from exc
    return parsed, ips[0], port


def _open_article(parsed, ip, port):
    """Use the verified IP for TCP; preserve the hostname for Host and TLS/SNI."""
    class PinnedHTTPS(http.client.HTTPSConnection):
        def connect(self):
            self.sock = socket.create_connection((ip, port), timeout=self.timeout)
            self.sock = self._context.wrap_socket(self.sock, server_hostname=self.host)

    class PinnedHTTP(http.client.HTTPConnection):
        def connect(self):
            self.sock = socket.create_connection((ip, port), timeout=self.timeout)

    cls = PinnedHTTPS if parsed.scheme == "https" else PinnedHTTP
    conn = cls(parsed.hostname, port, timeout=3)
    path = urllib.parse.urlunsplit(("", "", parsed.path or "/", parsed.query, ""))
    conn.request("GET", path, headers={"User-Agent": "Mozilla/5.0", "Accept": "text/html"})
    return conn, conn.getresponse()


def extract_article_text(url, *, deadline=None, min_chars=200):
    """Best-effort publisher paragraphs; never fetch private destinations or unbounded HTML."""
    budget = 12.0 if deadline is None else float(deadline)
    deadline_at = time.monotonic() + budget
    for _ in range(4):
        if time.monotonic() >= deadline_at:
            return ""
        parsed, ip, port = _public_address(url)
        conn = None
        try:
            conn, response = _open_article(parsed, ip, port)
            if response.status in {301, 302, 303, 307, 308}:
                location = response.getheader("Location")
                if not location:
                    return ""
                url = urllib.parse.urljoin(url, location)
                continue
            if response.status != 200 or "text/html" not in response.getheader("Content-Type", "").lower():
                return ""
            chunks, size = [], 0
            while True:
                remaining = deadline_at - time.monotonic()
                if remaining <= 0:
                    return ""
                # A peer trickling data cannot extend the total fetch budget.
                conn.sock.settimeout(min(3, remaining))
                chunk = response.read1(min(65536, 1024 * 1024 + 1 - size))
                if not chunk:
                    break
                chunks.append(chunk)
                size += len(chunk)
                if size > 1024 * 1024:
                    return ""
            body = b"".join(chunks)
            if "gzip" in response.getheader("Content-Encoding", "").lower():
                body = _gunzip_bounded(body, 2 * 1024 * 1024)
                if body is None:
                    return ""
            soup = BeautifulSoup(body, "html.parser")
            root = soup.find("article") or soup.find("main")
            if not root:
                return ""
            for node in root.select("script, style, nav, footer, aside, header"):
                node.decompose()
            paragraphs = [p.get_text(" ", strip=True) for p in root.find_all("p")]
            text = " ".join(p for p in paragraphs if len(p) >= 40)[:6000]
            return text if len(text) >= min_chars else ""
        finally:
            if conn is not None:
                conn.close()
    return ""
