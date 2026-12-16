"""Recognise a Google service account by the identity token it sends (Cloud Scheduler does).

The alternative is to store the API key in the scheduler job, where everyone who can view
the project can read it. An identity token is signed by Google, expires within an hour, and
here it opens exactly one endpoint.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def is_service_account(token: str, *, audience: str, email: str) -> bool:
    # Imported lazily: only needed on Google Cloud (the "gcp" extra).
    from google.auth.exceptions import GoogleAuthError
    from google.auth.transport.requests import Request
    from google.oauth2 import id_token

    try:
        # Checks the signature, the expiry, the issuer and the audience.
        claims = id_token.verify_oauth2_token(token, Request(), audience)
    except (ValueError, GoogleAuthError) as e:
        log.warning("identity token rejected", extra={"error": str(e)[:200]})
        return False
    return claims.get("email") == email and claims.get("email_verified") is True
