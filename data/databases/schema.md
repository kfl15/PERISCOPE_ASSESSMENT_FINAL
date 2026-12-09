# loans.db — schema

SQLite database, one table. All data is fictional. Amounts are in BDT.

```sql
CREATE TABLE applications (
  app_id             INTEGER PRIMARY KEY,   -- 1001 to 1050
  applicant_name     TEXT,
  product            TEXT,      -- 'PERSONAL' or 'SME'
  age                INTEGER,   -- applicant / proprietor age on application date
  employment_years   REAL,      -- PERSONAL: years with current employer (0 for SME)
  business_years     REAL,      -- SME: years the business has operated (0 for PERSONAL)
  monthly_income     INTEGER,   -- net monthly income (SME: average net monthly business income)
  existing_emi       INTEGER,   -- existing monthly loan instalments
  credit_score       INTEGER,   -- credit bureau score
  requested_amount   INTEGER,
  tenure_months      INTEGER,
  collateral_value   INTEGER,   -- market value of offered collateral (0 = none)
  has_guarantor      INTEGER,   -- 1 = personal guarantor provided
  woman_entrepreneur INTEGER,   -- 1 = SME business majority-owned and managed by a woman
  branch             TEXT,
  application_date   TEXT       -- YYYY-MM-DD
);
```

Example: `SELECT * FROM applications WHERE app_id = 1007;`
