# Raw data

The modeling file is **`sector_company_year.csv`**, a constructed company-day teaching set: 144 fictional companies, every calendar day of 2020–2024, 60 features. It is safe to commit. Rebuild it, and the column dictionary at `data/feature_dictionary.csv`, with:

```bash
python scripts/build_sector_dataset.py
```

Sector and industry are constant inside each company. Each company has one row for every calendar day in those years. Electricity, fuel, throughput, freight, and the other physical quantities are that day's amount; revenue and the management fields stay annual. Emissions intensity is not comparable across sectors: heavy manufacturing is an order of magnitude more carbon-intensive per dollar of revenue than retail. The generator checks that gap, checks that numeric features stay below a pairwise absolute correlation of 0.90, checks that every company-year is a complete calendar, and checks that a high-intensity retailer can still emit fewer tonnes than a typical mill.

`carbon_emission.csv` is the older Kaggle daily download. The pipeline does not read it. In that file every sector had the same average emissions, and the industry label changed inside each company. Leave the download here if you still have it; it stays gitignored.

`carbon_emission_sample.csv` is the old 20-row smoke file. It is not the schema the models use.
