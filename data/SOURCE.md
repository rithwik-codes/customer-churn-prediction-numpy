# IBM Telco Customer Churn

**Upstream** — [IBM-Labs repository at the selected revision](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/tree/d5371f5d83a446ad5673cbcca3b814b926491f8a). The [IBM code pattern](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/d5371f5d83a446ad5673cbcca3b814b926491f8a/README.md) identifies this CSV as the Telco customer churn sample.

- [Pinned raw CSV](https://raw.githubusercontent.com/IBM-Labs/telco-customer-churn-on-icp4d/d5371f5d83a446ad5673cbcca3b814b926491f8a/data/Telco-Customer-Churn.csv)
- Revision `d5371f5d83a446ad5673cbcca3b814b926491f8a`
- CSV Git blob `3de7a612d1609f25f21a455bda77948729369002`
- CSV SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`
- [Upstream license](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/d5371f5d83a446ad5673cbcca3b814b926491f8a/LICENSE) Git blob `261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64`

The earlier project copy was checked against the CSV and license Git blob identities returned for this commit. Both files are unmodified. The license is named LICENSE.txt locally. The upstream repository provides [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) and includes this sample in its documented workflow. The public portfolio does not redistribute the raw sample; fetch_data.py retrieves the exact pinned copy for local use. No separate data-specific grant or exception was identified. Keep this attribution and the complete license with any local copy of the data. Derived figures and tables are new analyses. IBM has not endorsed the findings.

One row represents one customer. The 21 columns include an ID, 19 inputs and the Yes/No Churn outcome. Tenure is in months. Charges are treated as numeric account amounts without inferring currency. The data have no dated scoring event or reliable forward window.

The notebook reads data/Telco-Customer-Churn.csv, then a file with the same name alongside the notebook, then the exact HTTPS resource above. A digest mismatch stops the run. To restore a lost CSV, download the raw link without opening and re-saving in Excel, or run fetch_data.py. Do not change line endings. Test scores contain row numbers for verification, so they can be linked back to this public sample.
