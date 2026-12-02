# Security Policy

All employees must use multi-factor authentication with a hardware security key. SMS codes are not accepted as a second factor. Lost keys must be reported to the security team within 4 hours so that the key can be revoked.

Access to production systems is granted through just-in-time requests that expire after 8 hours. Standing production access is limited to the infrastructure team. Access rights are reviewed every quarter by each team's manager, and unused permissions are removed after 90 days of inactivity.

API keys and service credentials must be rotated every 90 days, and database passwords every 180 days. Secrets must be stored in the Vault service and never in source code, chat messages or tickets. A secret that is accidentally committed must be rotated immediately, even if the commit is reverted.

Company laptops must have full disk encryption enabled and lock automatically after 5 minutes of inactivity. Security patches for the operating system must be installed within 14 days of release, and critical patches within 72 hours.

Suspected security incidents are reported to security@tessera.example or through the #security-help channel. Employees who report their own mistakes promptly are never penalized. External researchers can report vulnerabilities through the bug bounty program, which pays between 200 and 10,000 euros depending on severity.
