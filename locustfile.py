"""Load test for the deployed gateway.

PowerShell:
  $env:LOAD_KEY="gw_..."
  locust -f locustfile.py --host https://YOUR-APP.onrender.com --users 5 --spawn-rate 1 --run-time 2m --headless
"""
import os
import random

from locust import HttpUser, between, task

KEY = os.environ["LOAD_KEY"]

# A small pool, so questions repeat (that is what gets cache hits). Some are rewordings of each other.
QUESTIONS = [
    "What is a load balancer?",
    "What's a load balancer?",
    "What is a hash map?",
    "What's a hash map?",
    "What is a REST API?",
    "What is a database index?",
    "What is a deadlock?",
    "What is a binary search tree?",
    "What is DNS?",
    "What is a message queue?",
]


class GatewayUser(HttpUser):
    wait_time = between(1, 3)  # seconds each user pauses between requests

    @task
    def chat(self):
        body = {"question": random.choice(QUESTIONS) + " Answer in one line."}
        with self.client.post("/chat", json=body, headers={"Authorization": f"Bearer {KEY}"},
                              name="/chat error", catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}: {r.text[:120]}")
                return
            data = r.json()
            # Report each kind of answer on its own row: groq, gemini, exact hit, semantic hit.
            r.request_meta["name"] = "/chat " + (data["cache_type"] or data["provider"])
            r.success()
