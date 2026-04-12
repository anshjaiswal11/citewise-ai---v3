import os
from supabase import create_client, Client
from config import get_settings

settings = get_settings()

def get_supabase_client() -> Client:
    return create_client(settings.supabase_url, settings.supabase_anon_key)

def get_supabase_admin() -> Client:
    return create_client(settings.supabase_url, settings.supabase_service_role_key)
