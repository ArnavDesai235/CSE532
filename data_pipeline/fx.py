"""Currency -> USD. Rates come from fx_rates.json (Frankfurter/ECB format, base USD), downloaded once
by 00_download.sh on the login node. Currencies missing from that file stay NaN (not guessed)."""
import json, os

def load_usd_per_unit(path):
    """Return {currency: USD per 1 unit} or None if the rates file is missing."""
    if not os.path.exists(path): return None
    rates = json.load(open(path))["rates"]          # units of currency per 1 USD
    out = {c.upper(): 1.0 / v for c, v in rates.items() if v}
    out["USD"] = 1.0
    return out

# Country-code TLD -> currency, only for sites whose offers carry no priceCurrency. Generic TLDs (.com, .net,
# .org, ...) are deliberately absent: they are ambiguous, so those prices stay NaN.
_EUR = "de fr it es nl ie at be fi pt gr lu sk si ee lv lt hr mt cy eu".split()
TLD_CURRENCY = {**{t: "EUR" for t in _EUR},
    "uk": "GBP", "au": "AUD", "ca": "CAD", "in": "INR", "nz": "NZD", "sg": "SGD", "my": "MYR", "za": "ZAR",
    "hk": "HKD", "ch": "CHF", "se": "SEK", "no": "NOK", "dk": "DKK", "pl": "PLN", "cz": "CZK", "hu": "HUF",
    "ro": "RON", "jp": "JPY", "kr": "KRW", "cn": "CNY", "br": "BRL", "mx": "MXN", "il": "ILS", "th": "THB",
    "ph": "PHP", "id": "IDR", "tr": "TRY", "is": "ISK"}

def currency_from_domain(domain):
    """'shop.example.co.uk' -> 'GBP'; 'example.com' -> None."""
    if not isinstance(domain, str): return None
    return TLD_CURRENCY.get(domain.lower().rsplit(".", 1)[-1])
