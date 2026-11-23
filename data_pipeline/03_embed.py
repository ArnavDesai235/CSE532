"""Embed every product + write the final ANN dataset.
Usage: python 03_embed.py products_cat.parquet out_dir/
Outputs in out_dir/:
  vectors.npy    N x D float32, L2-normalized (D=768 for nomic-embed-text); row i <-> attrs.id == i
  attrs.parquet  id, cat_id, price_usd (converted from offer currency at fx_rates.json rates; NaN = missing/zero/unknown currency; price_inferred flags currencies guessed from the TLD), brand_id (-1 = none)
  meta.json      model, taxonomy (cat_id -> name), row count, creation time
Checkpoints every ~25k rows (progress.json); if the job dies, resubmitting resumes."""
import sys, os, json, time
import numpy as np, pandas as pd, ollama
from fx import load_usd_per_unit, currency_from_domain

MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
BATCH = 256
df = pd.read_parquet(sys.argv[1]); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
assert (df.id.values == np.arange(len(df))).all(), "ids must be 0..N-1 in row order"

# category / price / brand deliberately NOT embedded: keeps vectors independent of filter attributes
specs = df.specs.fillna("")
texts = ("search_document: " + df.name + ". " + specs.where(specs == "", specs + ". ")
         + df.description.fillna("").str[:400]).tolist()

def embed(batch, tries=5):
    for a in range(tries):
        try:
            e = np.asarray(ollama.embed(model=MODEL, input=batch).embeddings, dtype=np.float32)
            return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        except Exception as ex:
            print(f"embed retry {a + 1}: {ex}", flush=True); time.sleep(5 * (a + 1))
    raise RuntimeError("embedding failed repeatedly; check the ollama log")

vec_path, prog_path = f"{out}/vectors.npy", f"{out}/progress.json"
start = 0
if os.path.exists(vec_path) and os.path.exists(prog_path):
    p = json.load(open(prog_path))
    if p.get("n") == len(df) and p.get("model") == MODEL:
        start = p["done"]; vecs = np.load(vec_path, mmap_mode="r+")
        print(f"resuming at row {start:,}")
if start == 0:
    dim = embed(texts[:1]).shape[1]
    vecs = np.lib.format.open_memmap(vec_path, mode="w+", dtype=np.float32, shape=(len(df), dim))

t0 = time.time()
for i in range(start, len(texts), BATCH):
    e = embed(texts[i:i + BATCH])
    vecs[i:i + len(e)] = e
    done = i + len(e)
    if (done // BATCH) % 100 == 0 or done == len(texts):
        vecs.flush()
        json.dump({"n": len(df), "model": MODEL, "done": done}, open(prog_path, "w"))
        print(f"{done:,}/{len(texts):,}  {(done - start) / (time.time() - t0):.0f} rows/s", flush=True)
vecs.flush()

# filterable attributes: prices converted to USD with fx_rates.json (cwd = $WDC_DIR); unknown currency or price <= 0 -> NaN
rates = load_usd_per_unit("fx_rates.json")
if rates is None:
    print("WARNING: fx_rates.json missing; falling back to USD-only prices (run 00_download.sh)")
    rates = {"USD": 1.0}
fx_date = json.load(open("fx_rates.json")).get("date") if os.path.exists("fx_rates.json") else None
cur = df.currency.str.upper().str.strip()
if os.environ.get("INFER_CURRENCY", "1") == "1":   # no priceCurrency: guess from country-code TLD (flagged below)
    filled = cur.fillna(df.domain.map(currency_from_domain))
else:
    filled = cur
price_inferred = cur.isna() & filled.notna() & (df.price > 0) & filled.map(rates).notna()
price_usd = (df.price * filled.map(rates)).where(df.price > 0)
attrs = pd.DataFrame({
    "id": df.id,
    "cat_id": df.cat_id,
    "price_usd": price_usd.astype("float32"),
    "price_inferred": price_inferred,   # True = currency guessed from the site's country TLD
    "brand_id": df.brand.str.lower().str.strip().astype("category").cat.codes.astype("int32"),  # -1 = none
})
attrs.to_parquet(f"{out}/attrs.parquet")
tax = json.load(open("taxonomy.json")) if os.path.exists("taxonomy.json") else None
json.dump({"embed_model": MODEL, "rows": len(df), "dim": int(vecs.shape[1]),
           "taxonomy": tax, "fx_date": fx_date, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
          open(f"{out}/meta.json", "w"), indent=1)
print(attrs.describe())
print(f"price_usd coverage {attrs.price_usd.notna().mean():.1%} ({attrs.price_inferred.mean():.1%} via TLD-inferred currency), brand coverage {(attrs.brand_id >= 0).mean():.1%}")
