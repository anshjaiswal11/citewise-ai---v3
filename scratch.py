import jwt
import base64

anon_key = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImRtY21janJtcnlyZG90c3J6bG94Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzU5MDY4MzgsImV4cCI6MjA5MTQ4MjgzOH0.HjmUOCWGpOXK787BSnLe-FaSeRCTFNJwDBfTn5vYCp4"
secret = "8j7GeJRxALfM+iCp35ICJvbu3e5PE/bKkXYNaeuzMIzFsl6yQyhEMx24viWAK22Uux49u30LP9oNAViDZdecnA=="

print("Testing with plain string secret...")
try:
    decoded = jwt.decode(anon_key, secret, algorithms=["HS256"], options={"verify_aud": False})
    print("SUCCESS with plain string:", decoded)
except Exception as e:
    print("FAILED with plain string:", e)

print("Testing with base64 decoded secret...")
try:
    secret_bytes = base64.b64decode(secret)
    decoded = jwt.decode(anon_key, secret_bytes, algorithms=["HS256"], options={"verify_aud": False})
    print("SUCCESS with base64 decoded:", decoded)
except Exception as e:
    print("FAILED with base64 decoded:", e)
