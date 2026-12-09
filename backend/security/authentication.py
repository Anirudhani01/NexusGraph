"""Token authentication. The user's tenant and access level are looked up server-side from the token:
a request body can never raise its own access level."""
import json
from dataclasses import dataclass

from fastapi import Header, HTTPException

from backend.config import settings

LEVELS = ("public", "internal", "confidential")


@dataclass(frozen=True)
class User:
    user_id: str
    tenant_id: str
    access_level: str

    def as_dict(self) -> dict:
        return {"user_id": self.user_id, "tenant_id": self.tenant_id, "access_level": self.access_level}


def load_users() -> dict[str, User]:
    users = {}
    for token, u in json.loads(settings.api_users).items():
        if u["access_level"] not in LEVELS:
            raise ValueError(f"bad access level for {u['user_id']}")
        users[token] = User(u["user_id"], u["tenant_id"], u["access_level"])
    return users


def get_current_user(authorization: str | None = Header(default=None)) -> User:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    user = load_users().get(authorization[7:].strip())
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid token")
    return user
