"""Load test that never calls Groq, so it can't burn the daily quota.

    locust --headless -u 20 -r 5 -t 1m --host http://127.0.0.1:8000
"""

from locust import HttpUser, between, task


class Visitor(HttpUser):
    wait_time = between(1, 3)

    @task(4)
    def search(self):
        self.client.post("/search", json={"question": "How do I add a custom domain?"})

    @task(1)
    def ask_off_topic(self):
        # Scores below the threshold, so /ask runs in full except for the LLM call.
        self.client.post("/ask", json={"question": "Who won the 2018 World Cup?"})
