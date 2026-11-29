"""Generate a synthetic job-poster image dataset from EMSCAD for the CNN.

Why synthetic: no public labeled dataset of fake vs real job-poster images exists, and real
scam posters carry real people's phone numbers. Each poster renders the text of one real
EMSCAD posting (fraudulent or genuine).

Two rules keep the dataset honest:
* the poster inherits its posting's train/val/test split (data/processed/emscad/splits.csv),
  so no test posting is ever seen in training;
* the visual style (colours, fonts, layout) is drawn from a seed that ignores the label, so
  the only class signal is the job text - the CNN cannot learn "scam posters are yellow".

Output: data/images/{fraudulent,genuine}/{split}_{row_id}.jpg   (2 genuine per fraudulent)
Run:    .venv\\Scripts\\python scripts\\make_poster_dataset.py
"""
import argparse
import html
import random
import re
import shutil
import textwrap

import _bootstrap  # noqa: F401  (adds the project root to sys.path)
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import config

W, H = 480, 640
FONTS = [("arial.ttf", "arialbd.ttf"), ("calibri.ttf", "calibrib.ttf"), ("georgia.ttf", "georgiab.ttf"),
         ("verdana.ttf", "verdanab.ttf"), ("tahoma.ttf", "tahomabd.ttf"), ("segoeui.ttf", "segoeuib.ttf"),
         ("trebuc.ttf", "trebucbd.ttf"), ("comic.ttf", "comicbd.ttf")]
# (background, text, accent) - light, dark and loud palettes, shared by both classes
PALETTES = [("#FFFFFF", "#1B1B1B", "#1F5FAD"), ("#F7F3E8", "#2A2420", "#B5432F"), ("#FFD23F", "#141414", "#C0001A"),
            ("#0F2A44", "#F2F2F2", "#F5B700"), ("#E8F4EC", "#16301F", "#2E8B57"), ("#1B1B1B", "#FAFAFA", "#E4572E"),
            ("#FDE2E4", "#3A1F25", "#C9184A"), ("#DDEBFF", "#10223A", "#0B5ED7"), ("#FFF1D6", "#2B1E0F", "#E07A00"),
            ("#2D1B4E", "#F4EEFF", "#FFC857")]
CTA = ["Apply now", "Send your CV today", "Join our team", "We are hiring", "Interested? Contact us",
       "Walk-in / online applications open", "Apply through the link below", "Positions open now"]
TOKEN = re.compile(r"#(URL|EMAIL|PHONE)_[0-9a-f]+#", re.I)


def clean(text) -> str:
    text = html.unescape(str(text or ""))
    text = TOKEN.sub("", text)
    text = re.sub(r"([a-z0-9.,)])([A-Z])", r"\1. \2", text)  # EMSCAD glued list items together
    return re.sub(r"\s+", " ", text).strip()


def bullets(row, rng: random.Random, n: int) -> list[str]:
    parts = []
    for field in ("description", "requirements", "benefits"):
        parts += [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean(row[field])) if len(s.strip()) > 15]
    out = []
    for s in parts[: n * 2]:
        out.append(s if len(s) <= 110 else s[:107].rsplit(" ", 1)[0] + "...")
        if len(out) == n:
            break
    return out


def font(name: str, size: int):
    return ImageFont.truetype(name, size)


def render(row, seed: int) -> Image.Image:
    rng = random.Random(seed)  # style depends on the seed only, never on the label
    bg, fg, accent = rng.choice(PALETTES)
    regular, bold = rng.choice(FONTS)
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    centre = rng.random() < 0.5
    y = 28
    title_font = font(bold, rng.randint(28, 34))
    lines = textwrap.wrap(clean(row["title"]) or "Job opening", 22)
    if len(lines) > 2:
        lines = [lines[0], lines[1][:19].rstrip() + "..."]
    band_h = y + len(lines) * (title_font.size + 6) + 16  # the band grows with the title
    if rng.random() < 0.5:  # header band
        d.rectangle([0, 0, W, band_h], fill=accent)
        title_colour = bg if bg != accent else fg
    else:
        title_colour = accent
    if rng.random() < 0.4:
        d.rectangle([8, 8, W - 8, H - 8], outline=accent, width=4)
    for line in lines:
        w = d.textlength(line, font=title_font)
        d.text(((W - w) / 2 if centre else 28, y), line, fill=title_colour, font=title_font)
        y += title_font.size + 6
    y = band_h + 12
    meta = " | ".join(clean(row[k]) for k in ("location", "employment_type", "salary_range") if clean(row[k]))
    if meta:
        d.text((28, y), meta[:60], fill=accent if title_colour != accent else fg, font=font(bold, 16))
        y += 30
    body_font = font(regular, rng.randint(15, 18))
    for b in bullets(row, rng, rng.randint(4, 7)):
        for i, line in enumerate(textwrap.wrap(b, 46)[:3]):
            d.text((28, y), ("• " if i == 0 else "  ") + line, fill=fg, font=body_font)
            y += body_font.size + 5
            if y > H - 90:
                break
        y += 6
        if y > H - 90:
            break
    cta_font = font(bold, 20)
    cta = rng.choice(CTA)
    d.rectangle([0, H - 64, W, H], fill=accent)
    w = d.textlength(cta, font=cta_font)
    d.text(((W - w) / 2, H - 50), cta, fill=bg if bg != accent else fg, font=cta_font)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--genuine-per-fraud", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    store = config.PROCESSED_DIR / config.DEFAULT_DATASET_ID
    data = pd.read_parquet(store / "clean.parquet").merge(pd.read_csv(store / "splits.csv")[["row_id", "split"]],
                                                         on="row_id")
    picked = []
    for split, part in data.groupby("split"):
        fraud = part[part.label == 1]
        genuine = part[part.label == 0].sample(n=min(len(part[part.label == 0]), len(fraud) * args.genuine_per_fraud),
                                               random_state=args.seed)
        picked += [fraud, genuine]
    picked = pd.concat(picked)
    root = config.IMAGE_DATASET_DIR
    for cls in ("fraudulent", "genuine"):  # regenerate from scratch; this folder only holds generated posters
        shutil.rmtree(root / cls, ignore_errors=True)
        (root / cls).mkdir(parents=True)
    style_rng = random.Random(args.seed)
    for _, row in picked.iterrows():
        cls = "fraudulent" if row.label == 1 else "genuine"
        render(row, style_rng.randrange(1 << 30)).save(root / cls / f"{row.split}_{row.row_id}.jpg", quality=85)
    counts = picked.groupby(["split", "label"]).size().unstack(fill_value=0)
    counts.columns = ["genuine", "fraudulent"]
    print(f"Wrote {len(picked)} posters to {root}\n{counts}")


if __name__ == "__main__":
    main()
