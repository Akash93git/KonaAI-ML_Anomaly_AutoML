# # Copyright (C) KonaAI - All Rights Reserved
"""Register all API routers"""
from intelligence_base.butler.api_setup import app  # Import app after it's created

from auth.api import auth_router
from automl.api import automl_router
from features.api import feature_router
from tasks.api import butler_router


# Configure main router after all components are initialized

app.include_router(auth_router, prefix="/api/auth")

app.include_router(automl_router, prefix="/api/automl")


app.include_router(feature_router, prefix="/api/features")


app.include_router(butler_router, prefix="/api")