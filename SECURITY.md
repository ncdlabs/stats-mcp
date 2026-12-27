# Security

## Reporting

Please report vulnerabilities privately to the maintainers (use the
repository's private vulnerability reporting if enabled) rather than
opening a public issue. Include a reproduction if you can.

## Deployment guidance

- **Unauthenticated by default.** With no `STATS_MCP_TOKENS_FILE`
  set, anyone who can reach the port can call every tool. Bind to
  localhost (`STATS_MCP_HOST=127.0.0.1`) or publish the Docker port
  on localhost only. Before remote exposure, configure per-client
  bearer tokens and put the service behind a trusted TLS proxy.
- **No credentials in the server.** The compute core holds no
  secrets and makes no network calls. The one exception is opt-in:
  if the operator sets `BOARD_QUERY_BIN`, `board_stats` executes
  that exact binary (argv only, no shell, allowlisted board names,
  5s timeout). Point it only at a read-only query tool you trust.
- **Expression evaluation is allowlist-based** (AST walk, no `eval`),
  with size limits on inputs. Report any escape you find.
- Each configured token comparison uses a constant-time primitive;
  keep the tokens file
  readable only by the server user, and never commit it (it is in
  `.gitignore`).
