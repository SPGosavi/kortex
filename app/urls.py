
from django.contrib import admin
from django.urls import path
from app import views

urlpatterns = [
    path('',views.index, name='index'),
    path('register',views.register, name='register'),
    path('log_in',views.log_in, name='log_in'),
    path('dashboard',views.dashboard, name='dashboard'),
    path('projects',views.projects, name='projects'),
    # path('cards/<str:model_name>',views.cards, name='cards'),
    # path('videocards/<str:model_name>',views.videocards, name='videocards'),
    # path('posecards/<str:model_name>',views.posecards, name='posecards'),
    path('csv_train',views.csv_train, name='csv_train'),
    path('csv_test',views.csv_test, name='csv_test'),
    path('csv_test/<int:id>/',views.csv_test, name='csv_test_id'),
    path('log_out',views.log_out, name='log_out'),
    # path('train_model/', views.train_model, name='train_model'),
    path('upload_csv/', views.upload_csv, name='upload_csv'),
    path('process/', views.process_csv, name='process_csv'),
    path('result/<int:file_id>/', views.view_result, name='view_result'),
    path('train/<int:file_id>/', views.train_model, name='train_model'),
    path('test/', views.test_model_view, name='test_model'),
    path('download-model/<int:file_id>/', views.download_model, name='download_model'),
    path('download_model_package/<int:file_id>/', views.download_model_package, name='download_model_package'),
    path('confirm_model/<int:file_id>/', views.confirm_model, name='confirm_model'),
    path('visualize/', views.visualize_data, name='visualize_data'),
    path('visualize/<int:file_id>/', views.visualize_data, name='visualize_data_id'),
    path('visualize/preproc/<int:preproc_id>/', views.visualize_data_preproc, name='visualize_preproc')

]
# Trigger reload
