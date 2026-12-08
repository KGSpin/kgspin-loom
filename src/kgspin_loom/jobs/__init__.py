"""Background jobs for the graph-of-graphs engine.

These run as scheduled/triggered LOCAL
jobs. When productionized they must be isolated from the API compute (a dedicated
worker/cron tier) so a long drift sweep or a retention pass cannot starve the
request path — noted here; that isolation is not implemented.

* :mod:`kgspin_loom.jobs.drift_checker` — async drift between pinned snapshots and
  the live lake.
* :mod:`kgspin_loom.jobs.cleanup` — retention/prune of abandoned/scratch graphs.
"""
