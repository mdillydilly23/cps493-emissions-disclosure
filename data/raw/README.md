# Raw data

The modeling file is **`sector_company_year.csv.gz`**, a constructed company-day teaching set: 144 fictional companies, every calendar day of 2020–2024, 60 features. It is gzipped (about 14 MB; pandas reads it directly) and safe to commit. Rebuild it, and the column dictionary at `data/feature_dictionary.csv`, with:

```bash
python scripts/build_sector_dataset.py
```

The rebuild is deterministic: the same code and library versions produce identical bytes. Float output can differ in the last stored digit across CPUs, so the test suite compares a rebuild with the committed file at stored precision.

Sector and industry are constant inside each company. Each company has one row for every calendar day in those years. Electricity, fuel, throughput, freight, and the other physical quantities are that day's amount; revenue and the management fields stay annual. Operational tonnes are stored as scope 1 plus scope 2, and daily intensity as that day's tonnes scaled to a full year over annual revenue; both are rebuilt from the stored numbers, so each identity holds to one 4-significant-digit rounding.

The `signal` column of the dictionary records what the generator does with each feature: `driver` (in the emissions equation), `indirect` (sets the grid factor), `proxy` (shares dependencies with emission drivers), or `noise` (generated without using emissions or their drivers). The negative-control experiment generates its own 25 independent columns. See the README.

Emissions intensity is not comparable across sectors: heavy manufacturing is about two orders of magnitude more carbon-intensive per dollar of revenue than retail. The generator checks that gap, checks that numeric features stay below a pairwise absolute correlation of 0.90, checks that every company-year is a complete calendar, and checks that a high-intensity retailer can still emit fewer tonnes than a typical mill.

The older Kaggle daily download (`carbon_emission.csv`) is not used. In that file every sector had the same average emissions, and the industry label changed inside each company. Any CSV left in this folder stays gitignored.
