# API Rate Limits

The Tessera API enforces rate limits per API key. The Free plan allows 60 requests per minute, the Team plan allows 600 requests per minute, and the Enterprise plan allows 6,000 requests per minute by default. Enterprise limits can be raised on request through the account manager.

Limits use a token bucket, so short bursts above the steady rate are allowed. The burst capacity is twice the per-minute limit. Each response includes the headers X-RateLimit-Limit, X-RateLimit-Remaining and X-RateLimit-Reset.

When a key exceeds its limit, the API responds with HTTP status 429 and a Retry-After header giving the number of seconds to wait. Clients should retry with exponential backoff and jitter. Keys that ignore Retry-After and keep sending requests may be suspended for 15 minutes.

Bulk endpoints have separate limits. The export endpoint allows 10 requests per hour on every plan, and the batch import endpoint accepts at most 1,000 records per request. Webhook deliveries do not count against rate limits.

Webhooks are retried up to 8 times over 24 hours with increasing delays. An endpoint that fails for 3 consecutive days is disabled automatically and the account owner is notified by email.
