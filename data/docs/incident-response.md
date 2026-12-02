# Incident Response

Tessera classifies incidents into four severity levels. SEV1 means a full outage or data loss affecting more than 25% of customers. SEV2 is a major feature degraded for a significant group of customers. SEV3 is a minor defect with a workaround, and SEV4 is a cosmetic issue or an internal tooling problem.

The on-call engineer must acknowledge a SEV1 page within 5 minutes and a SEV2 page within 15 minutes. SEV3 and SEV4 incidents are handled through the normal ticket queue and have no paging requirement. If a page is not acknowledged in time, it escalates automatically to the secondary on-call.

Every SEV1 and SEV2 incident gets an incident commander, who coordinates the response and is the only person allowed to declare the incident resolved. The incident commander must not be the same person who is debugging the problem. Customer-facing updates are posted to the status page every 30 minutes during a SEV1 and every 60 minutes during a SEV2.

A blameless postmortem is required for every SEV1 and SEV2. The draft is due within 3 business days of resolution and the review meeting must happen within 10 business days. Postmortems are stored in the Incident Library and are readable by the whole company. Action items from a postmortem are tracked with the label pm-action and reviewed in the monthly reliability meeting.

During an active SEV1, all non-emergency deployments are paused until the incident commander lifts the hold. Communication happens in a dedicated channel named after the incident number, for example inc-2041, and a video bridge is opened for incidents lasting longer than 20 minutes.
