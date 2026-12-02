# Deployments

Tessera ships through a release train that leaves every weekday at 14:00 UTC. A change must be merged to the main branch at least two hours before departure to be included. Hotfixes may bypass the train with approval from the on-call engineer and one additional reviewer.

Every release goes first to a canary that receives 5% of production traffic for 30 minutes. The rollout continues automatically only if the canary error rate stays below 0.5% and the 95th percentile latency does not increase by more than 10% compared with the previous release.

Rollbacks are performed with the command tessera release rollback and should complete in under 5 minutes. Anyone on the team may trigger a rollback without asking for approval. A rollback must be followed by a short written note in the release channel explaining what was observed.

There is a deployment freeze from December 20 to January 2 and during the last three business days of each quarter. During a freeze, only fixes for SEV1 and SEV2 incidents may be deployed, and they need approval from the director of engineering.

Database migrations must be backward compatible with the previous release and are deployed separately, at least one release before the code that depends on them. Migrations that lock a table for more than 2 seconds are not permitted during business hours.

Feature flags are the preferred way to release risky changes. A flag that has been fully enabled for more than 30 days must be removed from the code.
