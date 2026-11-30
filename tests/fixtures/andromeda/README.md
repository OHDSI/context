# Andromeda compatibility fixtures

Each archive is the unmodified extensionless `covariates` file written by OHDSI's `savePlpData` for the same synthetic, seven-row `covariateRef` table. The SQLite fixture used PatientLevelPrediction 6.3.9 with Andromeda 0.6.7. The DuckDB fixture used PatientLevelPrediction 6.7.1 with Andromeda 1.2.1 and DuckDB 1.5.2. Both were saved with the writer's default storage settings. The remaining PLP components were empty. Python tests consume these archives directly.

| covariateId | conceptId | analysisId |
| ---: | ---: | ---: |
| 71001 | 77 | 101 |
| 71002 | 12 | 102 |
| 71003 | 77 | 102 |
| 71004 | 900 | 103 |
| 71005 | 0 | 101 |
| 71006 | null | 102 |
| 71007 | 12 | 102 |

The original helper on the live tables returned `12, 77, 900` for all analyses and `12, 77, 444` for analyses 101 and 102 with root 444. [Legacy PLP writer](https://github.com/OHDSI/PatientLevelPrediction/blob/1dfc46bb55265f6620049e1ebf9e5018b6a98cf3/R/SaveLoadPlp.R) · [DuckDB-era PLP writer](https://github.com/OHDSI/PatientLevelPrediction/blob/10743fb580db0a16cc19c3b27e37df729b75d501/R/SaveLoadPlp.R) · [SQLite serializer](https://github.com/OHDSI/Andromeda/blob/2dd0c3a031d78efc3cc7bb9c11e9f9d57add82ee/R/LoadingSaving.R) · [DuckDB serializer](https://github.com/OHDSI/Andromeda/blob/923b6c45a3a5546ba05666195331befe311695b8/R/LoadingSaving.R).
