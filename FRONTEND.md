# Stage 1 - Scaffolding

| Foundation | Vite scaffold, Tailwind config, `api.js`, `SessionContext`, `useApi`, `Layout`, `Sidebar`, `Header`, `App.jsx`, `StageStatusBadge`, `LoadingSpinner` |
| ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |


# Stage 2 — Upload Page

Full dataset upload experience with drag-and-drop, client-side validation, file details card, scrollable column tags, preview table with dtypes, and session initialization.

## What it does

- Accepts .csv, .xlsx, .xls up to 50 MB
- Rejects wrong types and oversized files client-side before any network call
- Shows filename, size, row/column count, column name badges after upload
- Renders first 10 rows with column name + dtype headers
- Initializes `SessionContext` and sets `profile` stage to `in_progress`
- Navigates to `/profile` on “Proceed”

## Where used

`/upload` route — the entry point of the entire app.

## Files in this stage

1. `src/context/SessionContext.jsx` — stage statuses now `"pending"/"in_progress"/"completed"`, adds `updateStageStatus`
2. `src/components/StageStatusBadge.jsx` — updated to match new string statuses
3. `src/components/Sidebar.jsx` — Lucide icons, animated stage status indicators
4. `src/components/Header.jsx` — Lucide icons for AI status dot
5. `src/pages/Upload.jsx` — full upload page
6. `src/api/api.js` — single consolidated API file (delete `client.js` and `index.js` after adding this)


# Stage 3 — Profile Page

## What

Runs the backend profiling endpoint and displays a full dataset health report: quality score, missing values, outliers, duplicates, skewness, cardinality, potential targets, and AI insights. Each column opens a detail drawer.

## What it does

- Calls `POST /api/profile/{sid}/run` and shows a loading state
- Quality score ring (0–100) with colour coding
- Summary cards: rows, columns, missing, duplicates
- Per-column table with dtype, missing%, outlier count, skewness, cardinality
- Click any row → slide-in drawer with frequency bar chart and full stats
- AI insights panel (from the profile response)
- Marks stage `completed` and sets `clean` to `in_progress` on success

## Where used

`/profile` route.

## Files in this stage

1. `src/pages/Profile.jsx` — full page
2. `src/components/charts/FrequencyBarChart.jsx` — Recharts bar chart for column value counts
3. `src/components/ColumnDrawer.jsx` — slide-in detail panel


# Stage 4 — Clean Page

## What

Displays cleaning recommendations per issue type, lets the user pick a strategy, preview the change, apply it, and undo it. Shows operation history.

## What it does

- Tabs for each issue type: Missing Numerical, Missing Categorical, Outliers, Duplicates, Skewed, Low Variance, Negative Values, Type Inconsistency, Imbalanced
- Each tab fetches recommendations for that issue type and shows affected columns
- Select a column → select a strategy → Preview → Apply
- Undo last operation
- History panel showing all applied operations
- Marks stage `completed` on first apply

## Where used

`/clean` route.

## Files in this stage

1. `src/pages/Clean.jsx` — full page



# Stage 5 — Transform Page

## What

Applies mathematical and structural transformations to columns, including scaling, encoding, binning, log transformations, formula-based derived columns, and ML exclusion flags.

## What it does

- **Recommendations Panel:** AI-suggested transformations for individual columns.
- **Transform Selector:** Allows users to choose the transformation type, target column, and required options.
- **Preview:** Displays a preview of the transformation before applying it.
- **Undo:** Allows users to undo the last applied transformation.
- **History Panel:** Maintains a history of applied transformations.
- **Formula Input:** Supports formula-based derived columns with column name autocomplete.
- **Stage Tracking:** Marks the stage as `completed` upon the first successful transformation.

## Where it's used

`/transform` route.

## Files in this stage

1. `src/pages/Transform.jsx` — Full page implementation.




# Stage 6 — EDA Page

## What

Performs exploratory data analysis (EDA) on the live working dataset through five analysis modes:

- Univariate Analysis
- Bivariate Analysis
- Time Series Analysis
- Multivariate Analysis
- Ask a Question

The page also includes a shared filter bar, an auto-loading AI insights panel, and a history drawer, all integrated with the `/api/eda/*` backend endpoints.

## What it does

- **Column Detection:** Identifies numerical, categorical, and datetime columns from the dataset, using profiling results for more accurate detection when available.
- **Analysis Modes:** Allows users to select columns and perform different types of exploratory data analysis.
- **Automatic Fetching:** Supports automatic analysis requests with debouncing to reduce unnecessary API calls.
- **Race Condition Prevention:** Prevents outdated responses from overwriting results from newer requests.
- **Filter Bar:** Applies active filters to every analysis and question.
- **Visualization:** Displays statistical cards, charts, and tables for analysis results.
- **AI Insights Panel:** Automatically loads AI-generated insights about the dataset.
- **History Drawer:** Provides access to previous analysis results.
- **Stage Tracking:** Marks the stage as `completed` after the first successful analysis and unlocks the Statistics stage.

## Where it's used

`/eda` route, accessible from the sidebar once a dataset has been uploaded.

## Files in this stage

1. `src/utils/format.js`
2. `src/hooks/useColumns.js`
3. `src/components/charts/HistogramChart.jsx`
4. `src/components/charts/BoxPlotChart.jsx`
5. `src/components/charts/ScatterPlotChart.jsx`
6. `src/components/charts/CorrelationHeatmap.jsx`
7. `src/components/charts/EdaCharts.jsx`
8. `src/components/eda/shared.jsx`
9. `src/components/eda/FilterBar.jsx`
10. `src/components/eda/UnivariateTab.jsx`
11. `src/components/eda/BivariateTab.jsx`
12. `src/components/eda/TimeSeriesTab.jsx`
13. `src/components/eda/MultivariateTab.jsx`
14. `src/components/eda/QuestionTab.jsx`
15. `src/components/eda/InsightsPanel.jsx`
16. `src/components/eda/HistoryDrawer.jsx`
17. `src/pages/EDA.jsx`

## Existing Files — No Changes Required

- `App.jsx`
- `api/api.js`
- `SessionContext.jsx`

Stages 1 and 2 already provide the required API exports and stage-status structure:

- `profileAPI.getResult`
- `edaAPI.*`
- Stage statuses: `pending`, `in_progress`, and `completed`

The EDA page uses these existing interfaces without requiring additional changes.




# Stage 7 — Statistics Page

## What this stage is

The Statistics Page allows users to perform statistical hypothesis testing on the current working dataset. It provides research-question-based test recommendations, dynamic test configuration, assumption validation, statistical results, and interpretation.

## What it does

- Allows users to select a research question and multiple relevant columns.
- Recommends an appropriate statistical test with:
  - Test recommendation rationale
  - Assumption pre-checks
- Supports 21 valid statistical tests.
- Allows users to manually select any supported statistical test.
- Dynamically displays the exact required input fields based on the selected test.
- Executes the selected statistical test on the working dataset.
- Displays statistical results, including:
  - Test statistic
  - P-value
  - Effect size
  - Plain-English interpretation
  - Statistical assumption checks
- Maintains a history of previously executed statistical tests.

## Where it's used

- **Research Question Selection:** Helps users identify an appropriate statistical test based on their research objective.
- **Test Recommendation:** Suggests suitable tests with supporting rationale and assumption pre-checks.
- **Dynamic Test Configuration:** Generates test-specific input fields according to the selected statistical test.
- **Statistical Testing:** Executes hypothesis tests on the current working dataset.
- **Result Interpretation:** Presents statistical findings in an understandable format.
- **Test History:** Allows users to review previously executed statistical analyses.

## Files in this stage

1. `src/api/api.js` — `statsAPI` fix
2. `src/pages/Stats.jsx` — Full Statistics Page




# Stage 8 — NLP Page

## What this stage is

This stage introduces the NLP analysis page for exploring text-based columns in the uploaded dataset.

## What it does

- Automatically detects text columns.
- Provides a column selector.
- Offers a tabbed analysis picker covering all 20 analysis types.
- Displays the appropriate options for each analysis type.
- Includes a question box for semantic search.
- Displays an insights panel.
- Maintains analysis history.

## Files in this stage

1. `src/api/api.js` — `nlpAPI` fix
2. `src/pages/NLP.jsx` — Full NLP page
