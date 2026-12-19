# Automated Data Analysis & Visualization Platform (`AutoData Studio`)

A dynamic, dataset-independent web application built with **Python, Streamlit, Pandas, NumPy, Scikit-Learn, Plotly, OpenPyXL, and ReportLab** that enables users to upload any **CSV** or **Excel** dataset and perform end-to-end data exploration, cleaning, statistical analysis (EDA), interactive visualization, machine learning preprocessing, and report/file exporting — **with zero modifications to the source code**.

---

## Key Highlights

- **100% Dataset-Independent:** Automatically adapts to any unseen CSV or multi-sheet Excel workbook without hardcoded column names or schema assumptions.
- **3-State Data Pipeline Isolation:** Strictly preserves `Original Dataset`, `Cleaned Dataset`, and `Preprocessed Dataset` in session state so raw data is never lost and human-readable cleaned data remains available for EDA and charts.
- **All 7 Official Sections:** Dashboard, Data Explorer, Data Cleaning, Exploratory Data Analysis, Visualization, Data Preprocessing, and Export & Download.
- **All 7 Required Dynamic Visualizations:** Histogram, Bar Chart, Pie Chart, Box Plot, Scatter Plot (with linear trendline & smart sampling), Line Chart, and Correlation Heatmap — plus a **1-Click Auto-Visual Suite**.
- **All 6 Bonus Features Implemented:**
  1. Automatic Data Quality Report & Live 0–100 Quality Score Gauge
  2. Formatted Landscape PDF Report Generation (ReportLab)
  3. Advanced Interactive Filtering (live numerical sliders & categorical filters)
  4. Modular Code Architecture (`modules/` separated cleanly from UI `app.py`)
  5. Automatic Data Type Detection (detects text-encoded numeric & datetime columns)
  6. Improved Error Handling & Edge-Case Protection (encoding fallbacks, high-cardinality OHE guard, <2 numeric correlation guard, XML/HTML escaping)

---

## Project Architecture

```text
data-analysis-platform/
├── app.py                              # Main Streamlit UI (7 sections + Executive Dashboard + Auto-Visual Suite)
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation & GitHub guide
├── .gitignore                          # Git exclusions
├── modules/                            # Modular, pure-Python backend logic (zero UI coupling)
│   ├── __init__.py
│   ├── loader.py                       # CSV/Excel loading, multi-sheet detection, Data Explorer, Auto Type Detection, Quality Report
│   ├── cleaner.py                      # Missing value detection & 8 strategies, hidden tokens, duplicates, types, text, IQR outliers
│   ├── eda.py                          # Mean/Median/Mode/Std/Min/Max, frequencies (with multi-select split), GroupBy, correlation, relationships
│   ├── visualizer.py                   # 7 dynamic Plotly chart builders + HTML/PNG export helpers
│   ├── preprocessor.py                 # SimpleImputer, Label Encoding (with mappings), One-Hot Encoding (with guard), StandardScaler & MinMaxScaler
│   └── exporter.py                     # CSV, styled Excel (with Summary sheet), HTML report, PDF report (ReportLab), Charts ZIP bundle
├── data/
│   ├── StackOverflow_Developer_Survey_2026_Dataset.xlsx   # Official project dataset (4 sheets)
│   └── test_unseen_ecommerce_sales.csv                    # Unseen generalization test dataset
├── tests/
│   └── test_pipeline.py                # Automated end-to-end & generalization verification suite
└── docs/
    ├── Project_Documentation.docx      # Full editable academic documentation
    └── Project_Documentation.pdf       # Ready-to-submit PDF documentation
```

---

## Functional Requirements Coverage

| Requirement Area | Capabilities Implemented |
|---|---|
| **1. Dataset Upload & Explorer** | CSV (UTF-8/CP1252/Latin-1 fallback) & Excel (`.xlsx`, `.xls`) with automatic main-sheet detection; displays dimensions, column names & types, `head()` & `tail()`, numerical vs. categorical split, descriptive statistics, and a Live Column Profiler. |
| **2. Data Cleaning** | Detects standard `NaN` and hidden missing text tokens (`unknown`, `N/A`, `missing`, `Not Specified`); 8 user-selectable missing strategies (`drop_rows`, `drop_columns`, `mean`, `median`, `mode`, `constant`, `ffill`, `bfill`); exact & subset duplicate detection/removal; column type conversion; text formatting standardization; **IQR Outlier Detection & Handling** (`cap`, `replace_nan`, `remove`) with live Box Plot inspection; 1-Click Smart Quick-Clean; audit log & reset. |
| **3. Exploratory Data Analysis (EDA)** | Full descriptive statistics (**Mean, Median, Mode, Std, Min, Max, Q1, Q3, IQR, Skewness**); categorical mode & cardinality summary; frequency distributions (with optional delimiter splitting e.g. `;`); dynamic multi-column GroupBy & Aggregation; Pearson/Spearman/Kendall correlation matrices & top pairs; automatic 2-column relationship analysis (Num-Num, Cat-Num, Cat-Cat) with matching visuals. |
| **4. Dynamic Visualization** | All 7 required interactive Plotly charts: **Histogram, Bar Chart, Pie Chart, Box Plot, Scatter Plot, Line Chart, Correlation Heatmap**. Users select chart types, columns, aggregations, and titles — or run the **1-Click Auto-Visual Suite**. |
| **5. Data Preprocessing** | Configurable `SimpleImputer`, `LabelEncoder` (with label-to-code mapping tables), One-Hot Encoding (`pd.get_dummies` with `drop_first` and high-cardinality safeguard), `StandardScaler`, and `MinMaxScaler` (with before/after statistics and histograms). |
| **6. Dynamic Web Application** | 7 official sections accessible from the sidebar: **Dashboard, Data Explorer, Data Cleaning, Exploratory Data Analysis, Visualization, Data Preprocessing, Export & Download**. |
| **7. Export & Download** | Export Original, Cleaned, or Preprocessed datasets as **CSV** or styled **Excel (.xlsx)**; generate executive **HTML** and **PDF** analysis reports; download individual charts (HTML/PNG) or bundle all saved charts into a single **ZIP** archive. |

---

## Quick Start

### 1. Clone or Open the Repository
```bash
git clone <your-github-repo-url>
cd data-analysis-platform
```

### 2. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 3. Run the Web Application
```bash
python -m streamlit run app.py
```
Open your browser at `http://localhost:8501`, upload any CSV or Excel file (or quick-load from the `data/` folder), and explore all 7 sections.

### 4. Run Automated & Generalization Tests
```bash
python tests/test_pipeline.py
```

---

## Generalization & Verification Results

The platform was tested end-to-end with zero source-code changes across multiple distinct datasets:

| Dataset | Format | Dimensions | Quality Score (Before -> After) | Charts Verified | Status |
|---|---|---|---|---|---|
| **Stack Overflow Developer Survey 2026** (Official) | Excel (4 sheets) | 10,080 × 24 | 38.6 -> Improved dynamically | 7 / 7 | PASS |
| **Unseen E-Commerce Sales** (Generalization Test) | CSV | 600 × 15 | 81.9 -> 99.2 | 7 / 7 | PASS |
| **Student Exam Performance & Success** (Stress Test) | CSV | 100,100 × 44 | 64.1 -> Improved dynamically | 7 / 7 | PASS |
| **Edge Cases & Error Handling** | Invalid/Empty/0-Num | Multiple | Safeguards verified | N/A | PASS |

---

## Tech Stack

- **Language:** Python 3.10+
- **Web Framework:** Streamlit
- **Data Manipulation:** Pandas, NumPy
- **Visualization:** Plotly Express & Graph Objects
- **Machine Learning Preprocessing:** Scikit-Learn
- **Export & Reporting:** OpenPyXL, ReportLab, Kaleido
