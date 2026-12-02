# Data Retention

Application logs are retained for 30 days in hot storage and then moved to cold storage, where they are kept for one year in total. Audit logs, which record administrative actions and access to customer data, are retained for 7 years.

Database backups run every 6 hours and are kept for 35 days. A full restore test is performed once a quarter by the infrastructure team, and the result is recorded in the reliability report. Backups are encrypted and stored in a different region from the primary database.

When a customer closes their account, their data remains recoverable for 30 days. After that grace period it is permanently deleted from production systems within 7 days and disappears from backups as they expire.

Deletion requests made by individuals under privacy law must be completed within 30 days of the request. The support team verifies the identity of the requester, and the data platform team executes the deletion and confirms it in the ticket.

Analytics data is stored in aggregated form and does not contain personal identifiers. Raw event data used to build the aggregates is deleted after 13 months. Employees may not export customer data to personal devices under any circumstances.
