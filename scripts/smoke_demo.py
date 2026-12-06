import json
import sys
from urllib.request import urlopen

base = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else \
    "http://127.0.0.1:8000"

def get(path):
    with urlopen(base + path, timeout=15) as response:
        assert response.status == 200
        return response.read()

health = json.loads(get("/health"))
assert health["status"] == "healthy"

patients = json.loads(get("/patients"))["patients"]

assert len(patients) == 18

for p in patients:
    assert p["clinical_notes"].startswith(
        "SYNTHETIC DEMONSTRATION CASE."
    )
    assert len(p["timeseries"]) == 24

for path in [
    "/",
    "/devops",
    "/model-info",
    "/openapi.json",
    "/static/css/mediguard.css",
    "/static/js/mediguard_app.js",
    "/static/js/chart.umd.min.js",
]:
    assert get(path)
    print("PASS:", path)

print("PASS: API health")
print("PASS: 18 synthetic patients")
print("PASS: 24-hour time series")
print("ALL DEPLOYMENT CHECKS PASSED")
