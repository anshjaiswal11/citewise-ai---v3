"""
Auth dependency: verifies Supabase JWT and returns user_id.
Supports both legacy HS256 and new ES256/RS256 asymmetric algorithms.
"""
from fastapi import HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import jwt
from jwt import PyJWKClient
from config import get_settings
import base64

settings = get_settings()
bearer_scheme = HTTPBearer()

# Initialize the JWKS client to securely fetch and cache Supabase's public keys
jwks_url = f"{settings.supabase_url.rstrip('/')}/auth/v1/.well-known/jwks.json"
jwks_client = PyJWKClient(jwks_url)


def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme)) -> str:
    """Decode Supabase JWT and return user_id (sub claim)."""
    token = credentials.credentials
    try:
        header = jwt.get_unverified_header(token)
        alg = header.get("alg")

        if alg == "HS256":
            # Some HS256 secrets are base64 encoded by Supabase
            try:
                secret = base64.b64decode(settings.supabase_jwt_secret)
                payload = jwt.decode(token, secret, algorithms=["HS256"], audience="authenticated")
            except Exception:
                # Fallback to plain string
                payload = jwt.decode(token, settings.supabase_jwt_secret, algorithms=["HS256"], audience="authenticated")
        else:
            # For modern Supabase projects using ES256 or RS256
            signing_key = jwks_client.get_signing_key_from_jwt(token)
            payload = jwt.decode(
                token,
                signing_key.key,
                algorithms=["ES256", "RS256"],
                audience="authenticated"
            )

        user_id: str = payload.get("sub")
        if not user_id:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")
        return user_id

    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired")
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=f"Invalid token: {e}")
