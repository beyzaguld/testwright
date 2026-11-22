# Recording the demo (about 1.5 minutes, optional inside the presentation)

Open a terminal in the repo with a large font. The first run loads the model; do one warm-up run before recording.

1. Bug fix with the differential check (shows routing + regression + sandbox):

   ```bash
   .venv/bin/python -m testwright.cli run TW-105
   ```

   Say: "The router picks bug_fix. The planner writes a regression case. The test must fail on the old build
   and pass on the fixed one; the trace shows both runs. The pull request waits in the approval queue."

2. A buggy build (shows the critic refusing to hide a bug):

   ```bash
   .venv/bin/python -m testwright.cli run TW-103 --bugs B3_ORDER_VISIBLE_TO_OTHERS
   ```

   Say: "Alice can read Bob's order on this build. The criterion says 403, the API returns 200, so the critic reports
   a product bug and files a bug ticket instead of changing the test."

3. Human in the loop:

   ```bash
   .venv/bin/python -m testwright.cli queue
   .venv/bin/python -m testwright.cli approve <id from the list>
   ```

4. MCP (optional): `.venv/bin/python -m testwright.cli run TW-102 --tools mcp`, then point at `mcp-stdio` in the trace.

Runs take 1-4 minutes on a laptop with the local 3B model. Cut the waiting time in the video.
