"""
Shared, process-wide minimum-interval rate limiter for Gemini API calls.

Discovered necessary in Phase 5: crewai.LLM (used by the four CrewAI
agents in agents/crew.py) and langchain_google_genai's ChatGoogleGenerativeAI
(used by chains/langchain_pipelines.py's RAG chain, called from inside
compliance_agent.py's tool) are two structurally different client objects
that both draw against the SAME Gemini API quota (same API key, same
model, same per-minute limit). A rate limiter scoped to only one of them
cannot see or account for calls made through the other -- two live end-to-
-end crew attempts hit exactly this gap: the Compliance Agent's tool makes
its own internal Gemini call in addition to CrewAI's own agent-loop calls,
and no amount of spacing between *tasks* helps when the overrun happens
*within* a single task's back-to-back calls across two different clients.

wait_for_rate_limit() is the single shared choke point both call sites
consult, so real spacing is guaranteed regardless of which client library
made the call or how many calls a given task turns out to need.

MIN_INTERVAL_SECONDS=13 gives a small safety margin over the strict
60s/5=12s boundary implied by gemini-2.5-flash's free-tier RPM limit (5
requests/minute) -- confirmed via the actual 429 error message during
Phase 5 testing ("limit: 5, model: gemini-2.5-flash").
"""

import threading
import time

MIN_INTERVAL_SECONDS = 13

_lock = threading.Lock()
_last_call_time = 0.0


def wait_for_rate_limit() -> None:
    """Blocks until at least MIN_INTERVAL_SECONDS have passed since the
    last call anywhere in this process (across both Gemini client
    libraries in use), then records this call's time."""
    global _last_call_time
    with _lock:
        now = time.time()
        elapsed = now - _last_call_time
        if elapsed < MIN_INTERVAL_SECONDS:
            wait_time = MIN_INTERVAL_SECONDS - elapsed
            print(f"[rate_limiter] Waiting {wait_time:.1f}s to respect the "
                  f"{MIN_INTERVAL_SECONDS}s minimum interval between Gemini calls...")
            time.sleep(wait_time)
        _last_call_time = time.time()
