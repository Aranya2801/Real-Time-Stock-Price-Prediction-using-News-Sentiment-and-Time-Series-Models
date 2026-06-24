# Security Policy

## Reporting a Vulnerability
Please email **security@aranyaghosh.org** rather than opening a public issue.

Include: type of issue, affected file(s), reproduction steps, and potential impact.
Response time: within 48 hours.

## Security Best Practices for Self-Hosting
1. Rotate `SECRET_KEY` — use `openssl rand -hex 32`
2. Never commit `.env`
3. Use strong database/Redis passwords
4. Enable TLS via reverse proxy in production
5. Rate limiting is enabled by default (100 req/min/IP)
6. Financial API keys should be scoped to read-only where possible
