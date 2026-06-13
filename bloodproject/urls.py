from django.urls import path
from my_app.views import predict_api,symptom_predict_api,thyroid_predict_api

urlpatterns = [
     path('', predict_api),   # optional homepage
     path('predict/', predict_api),
     path('symptom-predict/', symptom_predict_api),
     path('thyroid-predict/', thyroid_predict_api),
]