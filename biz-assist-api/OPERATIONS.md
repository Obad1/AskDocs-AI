# Biz Assist inbound service

Run a single HTTPS service from this directory with access logging disabled. Keep verification queries out of logs. Render runs the following command.

    python -m uvicorn whatsapp:app --host 0.0.0.0 --port $PORT --no-access-log

## Configuration

Use Render's server environment settings. Never put credentials into the static frontend, a commit, a support request or a chat message.

- BIZ_DATABASE_URL uses the restricted biz_receiver login on the bizassist database in avamale-biz-assist. Use a TLS connection. The role can look up active bindings, insert events and remove expired inbox rows. It cannot add merchants or read message bodies.
- META_VERIFY_TOKEN must match the private value in Meta's Webhooks configuration.
- META_APP_SECRET must come from the WhatsApp application.

## Release checks

1. Check GET /healthz for process liveness. GET /readyz checks database access separately. Expect HTTP 503 until storage is configured. A configured state does not verify credentials with Meta.
2. Keep ingestion off until a trusted server flow verifies the business, phone number and merchant association. Provision bindings using a separate privileged process. Local browser profiles have no authority over server bindings.
3. Configure https://avamale-biz-assist-api.onrender.com/webhooks/whatsapp in Meta and subscribe the approved business account. Use synthetic test messages first. Verify routing and retry handling in an isolated test environment. Unbound events are intentionally discarded. Only text messages and delivery statuses are supported.
4. Before accepting customers, enforce scheduled deletion independent of traffic. The current cleanup runs on inbound deliveries only. Review backup retention separately. Keep outbound automation disabled until explicit merchant authorization and an authenticated inbox exist.

## Regression tests

Use a disposable local environment with requirements.txt, pytest and httpx installed. Leave RENDER and BIZ_DATABASE_URL unset. Run python -m pytest -q. The tests use synthetic fixtures and temporary SQLite files.
