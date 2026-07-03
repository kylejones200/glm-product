# Full Retailrocket corpus — not included in this repository.

This project ships a **small sample** in `sample/events.csv` for tests and quick runs.

## Point to your full data

Choose one:

1. **Path file (recommended)**  
   Copy `retailrocket.path.example` to `retailrocket.path` and set one line to the directory that contains `events.csv`, `category_tree.csv`, and `item_properties_part*.csv`.

2. **Environment variable**  
   `export GLM_DATA_PATH=/path/to/retailrocket`

3. **Symlink**  
   `ln -s /path/to/retailrocket data/retailrocket`

Then use `configs/archive_glm.yaml`, which expects `data/retailrocket/events.csv` (via symlink) or an absolute path in your local config override.

## Sample run (no full corpus)

```bash
glm-product run --config configs/sample_glm.yaml
```

## Data source

[Retailrocket e-commerce dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) — product views, add-to-cart, and transactions.
