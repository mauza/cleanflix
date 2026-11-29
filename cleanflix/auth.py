"""Plex owner-only PIN OAuth and hashed session helpers."""

from __future__ import annotations

import hashlib
import urllib.parse

import httpx

from cleanflix import __version__
from cleanflix.config import Settings


class PlexAuthError(Exception):
    """Raised when Plex authentication fails or the account is not the server owner."""


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class PlexAuthProvider:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.pin_headers = {
            "Accept": "application/json",
            "X-Plex-Product": "CleanFlix",
            "X-Plex-Version": __version__,
            "X-Plex-Client-Identifier": settings.plex_client_id,
            "X-Plex-Platform": "Web",
            "X-Plex-Device": "Browser",
        }

    def create_pin(self) -> dict:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                "https://plex.tv/api/v2/pins",
                data={"strong": "true"},
                headers=self.pin_headers,
            )
            resp.raise_for_status()
            return resp.json()

    def pin_url(self, code: str) -> str:
        return "https://app.plex.tv/auth#?" + urllib.parse.urlencode(
            {
                "clientID": self.settings.plex_client_id,
                "code": code,
                "context[device][product]": "CleanFlix",
                "forwardUrl": self.settings.app_origin.rstrip("/") + "/",
            }
        )

    def check_pin(self, pin_id: int, code: str) -> dict | None:
        if not self.settings.plex_owner_id:
            raise PlexAuthError("Server owner ID is not configured.")
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(
                f"https://plex.tv/api/v2/pins/{pin_id}",
                params={"code": code},
                headers=self.pin_headers,
            )
            resp.raise_for_status()
            auth_token = resp.json().get("authToken")
            if not auth_token:
                return None

            user_resp = client.get(
                "https://plex.tv/api/v2/user",
                headers={"X-Plex-Token": auth_token, **self.pin_headers},
            )
            user_resp.raise_for_status()
            account = user_resp.json()

        account_id = str(account.get("id", ""))
        if account_id != str(self.settings.plex_owner_id):
            raise PlexAuthError("Access denied. Only the Plex server owner's account can sign in.")
        return {
            "id": account_id,
            "name": account.get("title") or account.get("username") or "Owner",
            "avatar": account.get("thumb") or "",
        }
