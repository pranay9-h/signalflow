# Astram Dataset - Results Report

- **Total events:** 8,173
- **Closed events with valid clearance time:** 2,469
- **Median clearance time:** 43 min
- **Closure base rate:** 8.3%
- **Unplanned / planned:** 7,706 / 467

## ML model - road-closure classifier (predicts closure need in advance)
- **ROC-AUC:** 0.769  (random = 0.500)
- **PR-AUC:** 0.367  (base rate 0.083 -> ~4.4x lift)
- HistGradientBoosting over event_type/cause/priority/corridor/veh_type/zone + hour/peak/weekend.

## Composite impact score (drives resource sizing)
`impact = 0.30*P(closure) + 0.25*cause_severity + 0.20*corridor_load + 0.15*priority + 0.10*peak` -> 0..100
- spread: min 12.0, median 34.5, max 89.9

## Optimization
- Junction proximity graph from real coords: 294 nodes, 725 edges.
- LP rationing: 40 events requested 536 officers; budget 321 -> granted 321.

## Top corridors by volume
- Non-corridor: 3,124
- Mysore Road: 743
- Bellary Road 1: 610
- Tumkur Road: 458
- Bellary Road 2: 379

## Top causes
- vehicle_breakdown: 4,896
- others: 638
- pot_holes: 537
- construction: 480
- water_logging: 458

## Sample deployment plans (top 12 by impact)

| id         | cause        | corridor               | priority   | closure   |   closure_prob |   impact |   officers |   barricades |   diversions |
|:-----------|:-------------|:-----------------------|:-----------|:----------|---------------:|---------:|-----------:|-------------:|-------------:|
| FKID006579 | construction | Bellary Road 1         | High       | True      |           0.98 |     89.9 |         24 |           31 |            1 |
| FKID004255 | construction | Old Airport Road       | High       | True      |           0.8  |     89.7 |         18 |           19 |            0 |
| FKID006066 | construction | ORR East 1             | High       | True      |           0.97 |     89.3 |         24 |           31 |            1 |
| FKID007744 | construction | Varthur Road           | High       | True      |           0.93 |     89.2 |         25 |           27 |            1 |
| FKID002225 | construction | Varthur Road           | High       | True      |           0.93 |     89.2 |         15 |           19 |            0 |
| FKID001211 | construction | Varthur Road           | High       | True      |           0.93 |     89.2 |         15 |           19 |            0 |
| FKID006037 | construction | Mysore Road            | High       | True      |           0.94 |     87.8 |         20 |           27 |            1 |
| FKID007731 | construction | ORR West 1             | High       | True      |           0.8  |     87.7 |         30 |           31 |            1 |
| FKID005849 | construction | ORR East 1             | High       | True      |           0.91 |     87.5 |         24 |           31 |            1 |
| FKID006065 | construction | ORR East 1             | High       | True      |           0.91 |     87.5 |         24 |           31 |            1 |
| FKID004947 | construction | Airport New South Road | High       | True      |           0.77 |     87.1 |         15 |           19 |            0 |
| FKID006620 | construction | Bannerghata Road       | High       | True      |           0.95 |     86.7 |         21 |           35 |            1 |