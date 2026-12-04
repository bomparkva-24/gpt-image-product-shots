# GPT Image Product Shots

Generate catalog-style images from a CSV using GPT Image 2.6 through CometAPI. Each valid row produces one PNG with consistent composition and lighting instructions.

- **Sunburst** for detailed final images
- **Flare** for faster draft generation

> Description-only generation creates a visual interpretation, not a guaranteed representation of a real product. For customer-facing listings, compare every image with the actual item. Use approved product photographs and the edits endpoint when exact shape, packaging, color, labels, or materials matter.

## Features

- CSV input
- Sunburst final mode
- Flare draft mode
- Reusable catalog style
- Configurable quality, complexity, and dimensions
- Safe output filenames
- Per-row error handling
- CSV generation report

## Setup

Requires Python 3.9 or later:

```bash
python -m pip install --upgrade openai
export COMETAPI_KEY="your_api_key_here"
```

Never commit your API key.

## Input

Create `products.csv`:

```csv
sku,name,description,background
MUG-01,Stoneware Mug,matte sage-green 350 ml stoneware mug,warm-white studio sweep
BAG-02,Canvas Tote,natural canvas tote with brown leather handles,white studio sweep
CAN-03,Soy Candle,amber glass candle jar with an unprinted cream label,light-gray stone surface
```

Required columns:

- `sku`
- `name`
- `description`
- `background`

Be precise about material, color, shape, dimensions, and other visually important details. Avoid requesting trademarks or packaging you do not have permission to reproduce.

## Run

Generate final images with Sunburst:

```bash
python shots.py products.csv
```

Generate faster drafts with Flare:

```bash
python shots.py products.csv --draft
```

Customize the settings:

```bash
python shots.py products.csv \
  --quality high \
  --complexity low \
  --size 1024x1024 \
  --output shots
```

Outputs:

```text
shots/
results.csv
```

## Script

Create `shots.py`:

```python
import argparse
import base64
import csv
import os
import re
import time
from pathlib import Path

from openai import APIError, APITimeoutError, OpenAI, RateLimitError

REQUIRED_COLUMNS = {
    "sku",
    "name",
    "description",
    "background",
}

STYLE = """
Professional e-commerce catalog image. Show one product centered and fully
visible, occupying approximately 70% of the frame. Use a three-quarter front
view, soft diffused light from the upper left, a gentle contact shadow, neutral
color balance, and a clean uncluttered composition. Do not add people, hands,
decorations, text, logos, watermarks, packaging claims, or props that obscure
the product.
""".strip()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate catalog-style images from a product CSV."
    )
    parser.add_argument(
        "csv_file",
        type=Path,
        help="CSV containing sku, name, description, and background",
    )
    parser.add_argument(
        "--draft",
        action="store_true",
        help="Use Flare with low quality for draft images",
    )
    parser.add_argument(
        "--model",
        help="Override the default GPT Image model",
    )
    parser.add_argument(
        "--quality",
        choices=["low", "medium", "high", "xhigh", "max", "auto"],
        help="Override the default quality",
    )
    parser.add_argument(
        "--complexity",
        choices=["low", "medium", "high"],
        default="low",
    )
    parser.add_argument(
        "--size",
        default="1024x1024",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("shots"),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output images",
    )
    return parser.parse_args()


def safe_filename(value):
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    name = name.strip("._-")
    return name or "product"


def load_products(path):
    if not path.is_file():
        raise SystemExit(f"CSV file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise SystemExit("The CSV has no header row.")

        missing = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise SystemExit(
                "Missing required CSV columns: "
                + ", ".join(sorted(missing))
            )

        products = []
        for row_number, row in enumerate(reader, start=2):
            product = {
                key: (row.get(key) or "").strip()
                for key in REQUIRED_COLUMNS
            }

            empty = [
                key for key, value in product.items()
                if not value
            ]
            if empty:
                raise SystemExit(
                    f"Row {row_number} has empty fields: "
                    + ", ".join(sorted(empty))
                )

            product["row_number"] = row_number
            products.append(product)

    if not products:
        raise SystemExit("The CSV contains no products.")

    return products


def build_prompt(product):
    return f"""
{STYLE}

PRODUCT NAME:
{product["name"]}

PRODUCT DESCRIPTION:
{product["description"]}

BACKGROUND:
{product["background"]}

Render only the described product. Do not invent labels, writing, logos,
features, accessories, or claims that are not explicitly described. Preserve
realistic proportions and materials.
""".strip()


def main():
    args = parse_args()

    api_key = os.environ.get("COMETAPI_KEY")
    if not api_key:
        raise SystemExit("Set COMETAPI_KEY before running this script.")

    products = load_products(args.csv_file)
    args.output.mkdir(parents=True, exist_ok=True)

    default_model = (
        "gpt-image-2.6-flare"
        if args.draft
        else "gpt-image-2.6-sunburst"
    )
    model = args.model or default_model
    quality = args.quality or ("low" if args.draft else "high")

    client = OpenAI(
        base_url="https://api.cometapi.com/v1",
        api_key=api_key,
        timeout=240,
        max_retries=2,
    )

    rows = []
    used_filenames = set()

    for product in products:
        stem = safe_filename(product["sku"])

        if stem.casefold() in used_filenames:
            raise SystemExit(
                f"Duplicate output filename produced by SKU: "
                f"{product['sku']}"
            )

        used_filenames.add(stem.casefold())
        output_path = args.output / f"{stem}.png"

        if output_path.exists() and not args.overwrite:
            print(f"SKIP  {product['sku']}: {output_path} already exists")
            rows.append({
                "sku": product["sku"],
                "name": product["name"],
                "model": model,
                "quality": quality,
                "complexity": args.complexity,
                "size": args.size,
                "seconds": "",
                "status": "skipped",
                "file": str(output_path),
                "error": "File already exists",
            })
            continue

        started = time.perf_counter()

        try:
            result = client.images.generate(
                model=model,
                prompt=build_prompt(product),
                quality=quality,
                size=args.size,
                extra_body={
                    "complexity": args.complexity,
                },
            )

            elapsed = time.perf_counter() - started

            if not result.data:
                raise RuntimeError("The response contained no image.")

            encoded = result.data[0].b64_json
            if not encoded:
                raise RuntimeError(
                    "The response contained no base64 image data."
                )

            output_path.write_bytes(
                base64.b64decode(encoded, validate=True)
            )

            status = "ok"
            error = ""
            print(
                f"OK    {product['sku']}: "
                f"{elapsed:.1f}s -> {output_path}"
            )

        except (
            APITimeoutError,
            RateLimitError,
            APIError,
            RuntimeError,
            ValueError,
        ) as exc:
            elapsed = time.perf_counter() - started
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
            print(f"ERROR {product['sku']}: {error}")

        rows.append({
            "sku": product["sku"],
            "name": product["name"],
            "model": model,
            "quality": quality,
            "complexity": args.complexity,
            "size": args.size,
            "seconds": f"{elapsed:.3f}",
            "status": status,
            "file": str(output_path) if status == "ok" else "",
            "error": error,
        })

    report_path = Path("results.csv")
    fieldnames = [
        "sku",
        "name",
        "model",
        "quality",
        "complexity",
        "size",
        "seconds",
        "status",
        "file",
        "error",
    ]

    with report_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    failures = sum(row["status"] == "error" for row in rows)
    successes = sum(row["status"] == "ok" for row in rows)

    print(
        f"\nFinished: {successes} generated, "
        f"{failures} failed. Report: {report_path}"
    )

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
```

## Draft-to-final Workflow

A practical workflow is:

1. Run the CSV with `--draft`.
2. Review composition and product descriptions.
3. Correct unclear CSV fields.
4. Generate the approved rows with Sunburst.
5. Compare every result with the actual product.
6. Reject or edit inaccurate images before publication.

Flare and Sunburst can consume different numbers of tokens even when their token rates are the same. Measure actual usage rather than assuming that every image has the same cost.

## Product Accuracy

Images generated only from descriptions can change or invent:

- Product shape and proportions
- Colors and materials
- Labels and packaging
- Logos or text
- Stitching, buttons, handles, or other details
- Included accessories
- Product scale

Do not use a generated interpretation as the primary listing image if customers must see the exact item they will receive.

For exact products, begin with an approved photograph and use the image-editing endpoint to adjust only the background, lighting, or composition. Even then, inspect the result carefully and retain the original photograph.

## Review Checklist

Before publishing an image, verify:

- The product matches the real item
- Color and material are accurate
- Shape and proportions are accurate
- Packaging and labels are unchanged
- No unsupported feature was added
- No important feature was removed
- No accidental text, logo, or watermark appears
- The background and lighting match the catalog style
- The image complies with marketplace and advertising rules

## Privacy and Rights

Before sending product information or reference images to CometAPI:

- Confirm that you are authorized to share them.
- Review CometAPI’s privacy and retention terms.
- Do not upload confidential unreleased products without approval.
- Confirm that you have rights to all trademarks, images, and designs used.
- Do not generate misleading representations or unsupported product claims.

## Cost

This project does not hard-code a per-image estimate. Cost varies with the current CometAPI rates, model, quality, dimensions, token usage, failed attempts, and retries.

Check the current [GPT Image 2.6 listing on CometAPI](https://www.cometapi.com/models/openai/gpt-image-2-6/?utm_source=google&utm_medium=github&utm_campaign=bom) before budgeting a catalog run.

## Compatibility

Before use, confirm that CometAPI supports:

- `gpt-image-2.6-sunburst`
- `gpt-image-2.6-flare`
- The OpenAI-compatible Images API
- The selected quality, complexity, and size values
- Base64 image responses
- Current pricing and rate limits

The script passes `complexity` through `extra_body` for compatibility with SDK versions that do not yet expose it directly.

## Links

- [GPT Image 2.6 on CometAPI](https://www.cometapi.com/models/openai/gpt-image-2-6/?utm_source=google&utm_medium=github&utm_campaign=bom)
- [CometAPI documentation](https://apidoc.cometapi.com)
- [Official OpenAI image-generation documentation](https://developers.openai.com/api/docs/guides/image-generation)

## License

MIT. Add a `LICENSE` file containing the MIT License before publishing.

*Disclosure: I’m affiliated with CometAPI. The CometAPI model-page link contains campaign-tracking parameters.*
