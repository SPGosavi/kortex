from django.db import models
import json

class CSV_Preprocessing(models.Model):
    csv_file = models.FileField(upload_to='csv_files/')  # Store CSV files in `media/csv_files/`
    data_frame = models.TextField(blank=True, null=True)
    column_names = models.CharField(max_length=500, blank=True, null=True)
    null_values = models.TextField(blank=True, null=True)  # Store null value counts as JSON
    fillna = models.CharField(max_length=500, blank=True, null=True)  # Columns where missing values are filled
    dropna = models.CharField(max_length=500, blank=True, null=True)  # Columns where rows with NaN are dropped
    drop_columns = models.CharField(max_length=500, blank=True, null=True)  # Columns dropped entirely
    encode_columns = models.CharField(max_length=500, blank=True, null=True)  # Columns for encoding (e.g., label/one-hot encoding)
    scale_columns = models.CharField(max_length=500, blank=True, null=True)  # Columns for feature scaling
    normalize_columns = models.CharField(max_length=500, blank=True, null=True)  # Columns for normalization
    outlier_columns = models.CharField(max_length=500, blank=True, null=True)  # Columns where outliers are handled
    feature_engineering = models.CharField(max_length=500, blank=True, null=True)  # Columns used for new feature creation
    
    def save(self, *args, **kwargs):
        # Convert list/dict to JSON strings before saving
        if isinstance(self.column_names, list):
            self.column_names = json.dumps(self.column_names)
        if isinstance(self.null_values, dict):
            self.null_values = json.dumps(self.null_values)
        super().save(*args, **kwargs)

    def get_column_names(self):
        return json.loads(self.column_names) if self.column_names else []

    def get_null_values(self):
        return json.loads(self.null_values) if self.null_values else {}

    def __str__(self):
        return f"Preprocessing for {self.csv_file.name}"
    
class UploadedFile(models.Model):
    original_file = models.FileField(upload_to='uploads/')
    processed_file = models.FileField(upload_to='processed/', null=True, blank=True)
    report_file = models.FileField(upload_to='reports/', null=True, blank=True)
    uploaded_at = models.DateTimeField(auto_now_add=True)