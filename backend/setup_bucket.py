from config import get_settings
from supabase import create_client, Client

settings = get_settings()
supabase: Client = create_client(settings.supabase_url, settings.supabase_service_role_key)

bucket_name = "study-docs"
try:
    print(f"Creating bucket '{bucket_name}'...")
    res = supabase.storage.create_bucket(bucket_name, options={"public": True})
    print("Bucket created successfully:", res)
except Exception as e:
    print(f"Notes: {e}")
