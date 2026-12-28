# Security

## Reporting

Please report vulnerabilities privately rather than opening a public
issue: use the repository's private vulnerability reporting
(Security tab → Report a vulnerability) or email
[help@ncdlabs.com](mailto:help@ncdlabs.com). Include a reproduction
if you can.

## Deployment guidance

- **Loopback by default; auth required beyond it.** HTTP binds
  `127.0.0.1` unless `STATS_MCP_HOST` says otherwise, and a
  non-loopback bind refuses to start without `STATS_MCP_TOKEN` or
  `STATS_MCP_TOKENS_FILE` unless the operator explicitly sets
  `STATS_MCP_ALLOW_UNAUTHENTICATED=1` (trusted proxy/network only).
  Invalid configuration fails fast with a clear error.
- **No credentials in the server.** The compute core holds no
  secrets and makes no network calls. The one exception is opt-in:
  if the operator sets `BOARD_QUERY_BIN`, `board_stats` executes
  that exact binary (argv only, no shell, allowlisted board names,
  5s timeout). Point it only at a read-only query tool you trust.
- **Expression evaluation is allowlist-based** (AST walk, no `eval`),
  with size limits on inputs. Report any escape you find.
- Tokens are compared in constant time; keep the tokens file
  readable only by the server user, and never commit it (it is in
  `.gitignore`).
