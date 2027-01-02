# Authenticated Stats MCP release deployment (private Gitea)

The public demo and authenticated Stats MCP are separate workloads. The existing
push-to-main demo workflow is unchanged. The private Gitea
`Deploy authenticated Stats MCP release` workflow watches the public GitHub
repository's latest **published stable release** every ten minutes (or run it
manually). It does not act on drafts, prereleases, ordinary pushes, or version
aliases. This polling path also covers releases created automatically with a
GitHub workflow token. A 404 means there is no published release yet.

## Bootstrap (cluster administrator, once)

1. Configure a dedicated CI credential for the `stats-mcp` namespace. The
   kubeconfig must select context `stats-mcp-release`, namespace `stats-mcp`,
   and a TLS-verified server. Do not use an admin kubeconfig or the public demo
   credential. Use the organization's approved short-lived credential process.
   Minimum namespaced role rules:

   ```yaml
   rules:
     - apiGroups: [apps]
       resources: [deployments]
       resourceNames: [stats-mcp]
       verbs: [get, patch]
     - apiGroups: ['']
       resources: [pods]
       verbs: [get, list]
     - apiGroups: ['']
       resources: [pods/exec]
       verbs: [create]
   ```

   Bind only to a dedicated CI identity in this dedicated namespace. Pod exec
   permission is necessary for the authenticated in-pod smoke; never grant
   cluster-wide access, access to Secret objects, or unrelated namespaces.
2. Store the base64-encoded scoped kubeconfig as private Gitea repository
   Actions secret `KUBECONFIG_STATS_MCP`. Do not put a credential on GitHub.
   Verify the general private runner has Python 3.11+, Git, kubectl, access to
   the cluster API and outbound access to the GitHub API and public GHCR.
3. After review/CI, enable the private repo Actions variable
   `STATS_MCP_RELEASE_DEPLOY_ENABLED=true`. Until then the workflow is inert.
   V2 draft releases remain untouched; do not publish a draft just to test CI.

## Gate and rollout

- Resolve the GitHub release tag and require its exact commit to be in the
  checked-out private protected main history; its project version must match.
- Resolve `ghcr.io/ncdlabs/stats-mcp:sha-<short>` to the OCI index. Verify the
  index, both Linux architecture manifests/configs by SHA-256, and exact full
  source revision/version/source labels. Never deploy `latest` or a mutable tag.
- Read-only plan skips a healthy already-deployed exact release. Test the exact
  released tree (README generated table, full Python suite, stdio API smoke) in
  a separate job without cluster credentials. Reverify the release+digest in
  the deployment job to reject any change since qualification.
- Require at least two available replicas and zero-unavailable strategy. Migrate
  only the known legacy ConfigMap-backed deployment by removing its `/app` code
  mount and replacing the image with the pinned OCI digest. Keep the legacy
  ConfigMap untouched for rollback; preserve existing token-file secret mount,
  other environment variables, resources, probes, pod/container security,
  replica count, network policies, PDB, and service. Explicitly bind HTTP to
  `0.0.0.0` while requiring token authentication.
- Server dry-run + resourceVersion compare-and-swap avoids blind overwrites.
  Wait for all replicas to become updated/ready/available, verify actual image
  digests, then smoke **each** ready pod: exact version, health, unauthorized
  request rejected, canonical/legacy tool registry, authenticated calculation.
  The token is used inside the pod, not exposed in CI.
- On confirmed rollout/smoke failure, restore the saved prior pod template via
  compare-and-swap and wait for readiness. Refuse to overwrite a concurrent
  writer's changed template. Record the exact failed release in an annotation;
  recurring checks will not retry it automatically. An operator can explicitly
  run the workflow with `retry_failed=true` after investigating. The workflow
  will not deploy a lower version or accept a changed commit/digest for the same
  release tag.

The first production run is meaningful release evidence only after the private
runner and scoped credential are enabled and a stable release is published.
A successful PR or draft is not proof of a live rollout.
