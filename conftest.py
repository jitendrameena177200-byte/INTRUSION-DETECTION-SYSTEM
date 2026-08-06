import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Test-only secrets/config -- never used outside the test process.
os.environ.setdefault("SENTINELAI_JWT_SECRET", "test-secret-do-not-use-in-production-" * 2)
os.environ.setdefault("SENTINELAI_ACCESS_TOKEN_MINUTES", "15")
os.environ.setdefault("SENTINELAI_REFRESH_TOKEN_DAYS", "7")
os.environ.setdefault("SENTINELAI_ADMIN_USER", "test_admin")
os.environ.setdefault("SENTINELAI_ADMIN_PASSWORD", "Str0ng-Test-Password!")
os.environ.setdefault("SENTINELAI_ANALYST_USER", "test_analyst")
os.environ.setdefault("SENTINELAI_ANALYST_PASSWORD", "Another-Str0ng-Pass!")
os.environ.setdefault("SENTINELAI_CORS_ORIGINS", "http://localhost:3000")
os.environ.setdefault("SENTINELAI_ENV", "test")
