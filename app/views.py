from django.shortcuts import render,redirect,reverse
from django.contrib.auth.models import User
from django.contrib.auth import authenticate,login,logout
from app.auth import authentication
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.views.decorators.cache import cache_control
from .csv_process import *
from DynamicML.automl_engine import AutoMLEngine
from .models import *
from django.http import JsonResponse
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from django.http import HttpResponse, FileResponse
import mimetypes
import zipfile
import json
import io
import ast
import csv
import joblib
import pandas as pd
from django.conf import settings
from django.core.files.storage import FileSystemStorage
from .models import UploadedFile
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
# Create your views here.

def index(request):
    return render(request, 'index.html')

def register(request):
    if request.method == "POST":
        first_name = request.POST['fname']
        last_name = request.POST['lname']
        username = request.POST['email']
        password = request.POST['password']
        repassword = request.POST['repassword']
        # print(first_name, contact_no, ussername)
        verify = authentication(first_name, last_name, password, repassword )
        if verify == "success":
            user = User.objects.create_user(username = username, password = password)          #create_user
            user.email = username
            user.first_name = first_name
            user.last_name = last_name
            user.save()
            messages.success(request, "Your Account has been Created.")
            return redirect("log_in")
            
        else:
            messages.error(request, verify)
            return redirect("register")
            # return HttpResponse("This is Home page")
    return render(request, "register.html")

def log_in(request):
    if request.method == "POST":
        # return HttpResponse("This is Home page")  
        u_name = request.POST['username']
        password = request.POST['password']

        user = authenticate(username = u_name, password = password)
        if user is not None:
            login(request, user)
            messages.success(request, "Log In Successful...!")
            return redirect("projects")
        else:
            messages.error(request, "Invalid User...!")
            return redirect("log_in")
    return render(request, "log_in.html")


login_required(login_url="log_in")
@cache_control(no_cache = True, must_revalidate = True, no_store = True)
def dashboard(request):
    context = {
        'fname' : request.user.first_name
    }
    return render(request, 'dashboard.html', context)



@login_required(login_url="log_in")
@cache_control(no_cache = True, must_revalidate = True, no_store = True)
def log_out(request):
    logout(request)
    messages.success(request, "Log out Successfuly...!")
    return redirect("/")


@login_required(login_url="log_in")
@cache_control(no_cache = True, must_revalidate = True, no_store = True)
def projects(request):
    context = {
        'fname': request.user.first_name
    }
    return render(request, 'projects.html', context)


@login_required(login_url="log_in")
@cache_control(no_cache = True, must_revalidate = True, no_store = True)
def csv_train(request):
    context = {
        'fname': request.user.first_name
    }

    if 'clean' in request.POST and 'uploaded_file' in request.FILES:
        uploaded_file = request.FILES['uploaded_file']
        
        try:
            # Read the CSV file directly from the uploaded file
            df = pd.read_csv(uploaded_file)
            
            # Save the file to disk for later use (visualize/train)
            fs = FileSystemStorage(location=os.path.join(settings.MEDIA_ROOT, 'uploads'))
            filename = fs.save(uploaded_file.name, uploaded_file)
            
            # Create UploadedFile record so we can track it reliably
            file_obj = UploadedFile.objects.create(
                original_file=f"uploads/{filename}"
            )
            request.session['file_id'] = file_obj.id
            
            dict_df = df.to_dict()

            # Extract column names
            column_names = list(df.columns)

            # Get null value count per column
            null_values = df.isnull().sum().to_dict()

            # Save to database
            save_data = CSV_Preprocessing.objects.create(
                csv_file=uploaded_file, # This might duplicate file arg but keeps old logic working
                column_names=column_names, 
                data_frame=df.to_json(),  # Save as JSON string
                null_values=null_values
            )
            save_data.save()
            
            # Clear old session data to prevent stale references
            request.session.pop('preproc_id', None)
            request.session.pop('file_id', None)
            
            # Delete ALL old preprocessing records for this user to prevent confusion
            # (In production, you'd want per-user records, but for now we reset everything)
            CSV_Preprocessing.objects.exclude(id=save_data.id).delete()

            # Pass column names & null values to the template
            context['columns'] = column_names  
            context['null_values'] = null_values  

            messages.success(request, "CSV Uploaded Successfully! Columns and Null Values extracted.")
            # Redirect to the specific test page for this data ID
            return redirect("csv_test_id", id=save_data.id)

        except Exception as e:
            messages.error(request, f"Error processing file: {str(e)}")
            return redirect("csv_train")

    return render(request, 'csv_train.html', context)

@login_required(login_url="log_in")
@cache_control(no_cache = True, must_revalidate = True, no_store = True)
def csv_test(request, id=None):
    if id:
        try:
            get_data = CSV_Preprocessing.objects.get(id=id)
        except CSV_Preprocessing.DoesNotExist:
            messages.error(request, "Data not found.")
            return redirect('csv_train')
    else:
        # Fallback only if no ID given (legacy support or direct link click)
        get_data = CSV_Preprocessing.objects.last()
    
    if not get_data:
        messages.error(request, "Please upload a CSV file first.")
        return redirect('csv_train')
        
    # Store the ID in session to help other views link back to this specific preproc record
    request.session['preproc_id'] = get_data.id
        
    columns = eval(get_data.column_names)
    null_values = eval(get_data.null_values)
    # Consistent loading logic
    data_str = get_data.data_frame
    if isinstance(data_str, str):
        try:
            # Try loading as JSON first (New Format)
            from io import StringIO
            df = pd.read_json(StringIO(data_str))
        except ValueError:
            # Fallback to Old Format
            try:
                data_dict = eval(data_str.replace("nan", "np.nan"))
                df = pd.DataFrame.from_dict(data_dict)
            except:
                 messages.error(request, "Failed to load data format.")
                 return redirect('csv_train')
    else:
        df = pd.DataFrame(data_str)

    if request.method == "POST":
        if 'dropna' in request.POST:
            selected_columns = request.POST.getlist("drop_columns")
            print(selected_columns)
            df = df.dropna(subset=selected_columns)

            # Update null values as a **list** instead of JSON
            null_values = df.isnull().sum().to_dict()  # Convert null counts to a list

            # Store data as JSON instead of dict string
            get_data.data_frame = df.to_json()
            get_data.null_values = null_values  # Store null values as a list
            get_data.column_names = columns
            get_data.save()

            messages.success(request,"Null values drop from the Perticular Columns!!")
        
        elif 'fillna' in request.POST:
            selected_columns = request.POST.getlist("fill_columns")  # Columns to fill NaN
            print(f"Filling NaNs in {selected_columns}")

            for col in selected_columns:
                if df[col].dtype in [np.float64, np.int64]:  
                    # Fill numeric columns with mean
                    df[col].fillna(df[col].mean(), inplace=True)
                else:
                    # Fill categorical columns with most frequent value
                    most_frequent = df[col].mode().iloc[0] if not df[col].mode().empty else "Unknown"
                    df[col].fillna(most_frequent, inplace=True)

            # Update null values
            null_values = df.isnull().sum().to_dict()

            # Store updated data
            get_data.data_frame = df.to_json()  
            get_data.null_values = null_values  # Store null values as a dictionary
            get_data.column_names = columns
            get_data.save()

            messages.success(request, "NaN values have been filled!")
        
        elif 'drop_column' in request.POST:  # New logic for dropping entire columns
            selected_columns = request.POST.getlist("delete_columns")
            print(f"Dropping columns: {selected_columns}")

            # Drop the columns from the DataFrame
            df.drop(columns=selected_columns, inplace=True, errors='ignore')

            # Update column list
            columns = list(df.columns)

            # Save updated data
            get_data.data_frame = df.to_json()
            get_data.column_names = columns
            get_data.drop_columns = str(selected_columns)  # Store dropped columns in the database
            get_data.save()

            messages.success(request, "Selected columns have been removed!")
    
    # Convert DataFrame to HTML table
    table_html = df.to_html(classes='table table-striped table-bordered', index=False)
    context = {
        'fname': request.user.first_name,
        'csv_data': get_data,
        'columns': columns,
        'null_values': null_values,
        'table_html': table_html,
        'preproc_id': get_data.id  # Pass the ID to template for explicit URL building
    }

    # if request.method == 'POST':
    #     if 'test' in request.POST :
    #         # Access input values from the form
    #         feature_values = {}
    #         for feature, value in request.POST.items():
    #             if feature != 'csrfmiddlewaretoken' and value:  # Exclude CSRF token and check if value is not empty
    #                 feature_values[feature] = float(value)
            
    #         pred = test_model(train_model.trained_model_name, feature_values, train_model.label_encoder_model_name)
    #         context['pred'] = pred[0]
    #         messages.success(request, f"Prediction : {pred[0]}")
        
    #     elif 'download_model' in request.POST:
    #         # Paths to the files
    #         model_file_path = os.path.join(os.getcwd(), 'models/', base_model_name)
    #         label_encoder_file_path = os.path.join(os.getcwd(), 'models/', 'label_encoder_' + base_model_name)
    #         code_file_path = os.path.join(os.getcwd(), 'codes/', 'csv_classification' + '.py')
    #         json_file_path = os.path.join(os.getcwd(),'models/', base_model_name + '_1.txt')

    #         # Prepare the response
    #         response = HttpResponse(content_type='application/zip')
    #         response['Content-Disposition'] = 'attachment; filename="{0}.zip"'.format(train_model.trained_model_name)

    #         # Create a zip file
    #         with zipfile.ZipFile(response, 'w') as zip_file:
    #             # Add the model file
    #             zip_file.write(model_file_path, arcname=os.path.basename(model_file_path))
    #             # Add the model file
    #             zip_file.write(label_encoder_file_path, arcname=os.path.basename(label_encoder_file_path))
    #             # Add the JSON file
    #             zip_file.write(json_file_path, arcname=os.path.basename(json_file_path))
    #             # Add the code file
    #             zip_file.write(code_file_path, arcname=os.path.basename(code_file_path))

    #         return response

    return render(request, 'csv_test.html', context)




def analyze_csv_dataset(file_path, output_txt_path):
    try:
        df = pd.read_csv(file_path)
        with open(output_txt_path, 'w', encoding='utf-8') as f:
            f.write("====== DATASET SUMMARY REPORT ======\n\n")
            f.write(f">> Dataset Shape:\nRows: {df.shape[0]}, Columns: {df.shape[1]}\n\n")
            f.write(">> Column Names and Data Types:\n")
            f.write(str(df.dtypes) + "\n\n")
            f.write(">> Null Values per Column:\n")
            f.write(str(df.isnull().sum()) + "\n\n")
            f.write(f">> Number of Duplicate Rows: {df.duplicated().sum()}\n\n")
            f.write(">> Unique Values per Column:\n")
            f.write(str(df.nunique()) + "\n\n")
            f.write(">> Descriptive Statistics (Numeric Columns):\n")
            f.write(str(df.describe()) + "\n\n")
            f.write(">> Descriptive Statistics (Including Non-Numeric Columns):\n")
            f.write(str(df.describe(include='all')) + "\n\n")
            f.write(">> Top 5 Frequent Values in Each Column:\n")
            for col in df.columns:
                f.write(f"\nColumn: {col}\n{df[col].value_counts().head(5)}\n")
        return df, output_txt_path
    except Exception as e:
        return None, str(e)
    

@login_required(login_url="log_in")
@cache_control(no_cache = True, must_revalidate = True, no_store = True)
def upload_csv(request):
    if request.method == 'POST' and request.FILES.get('csv_file'):
        uploaded_file = request.FILES['csv_file']
        fs = FileSystemStorage(location=os.path.join(settings.MEDIA_ROOT, 'uploads'))
        filename = fs.save(uploaded_file.name, uploaded_file)
        uploaded_path = fs.path(filename)

        base_filename = os.path.splitext(filename)[0]
        analysis_report_path = os.path.join(settings.MEDIA_ROOT, 'reports', base_filename + "_details.txt")
        os.makedirs(os.path.dirname(analysis_report_path), exist_ok=True)

        df, report_status = analyze_csv_dataset(uploaded_path, analysis_report_path)
        if df is None:
            return render(request, 'error.html', {'error': report_status})

        preview_data = df.head(10).to_dict(orient='records')

        file_obj = UploadedFile.objects.create(
            original_file=f"uploads/{filename}",
            report_file=f"reports/{base_filename}_details.txt"
        )

        request.session['original_csv_path'] = uploaded_path
        request.session['filename'] = filename
        request.session['file_id'] = file_obj.id

        return render(request, 'preview.html', {
            'file': file_obj,
            'preview_data': preview_data,
            'report_text': open(analysis_report_path, 'r', encoding='utf-8').read()
        })

    return render(request, 'upload.html')



def process_csv(request):
    file_id = request.session.get('file_id')
    filename = request.session.get('filename')
    original_path = request.session.get('original_csv_path')

    df = pd.read_csv(original_path)
    log = ["📂 File loaded successfully."]
    log.append("\n========== 📋 ORIGINAL DATA ==========")
    describe_dataset(df, log)

    df = df.drop_duplicates()

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    if numeric_cols:
        df[numeric_cols] = SimpleImputer(strategy="mean").fit_transform(df[numeric_cols])
    if categorical_cols:
        df[categorical_cols] = SimpleImputer(strategy="most_frequent").fit_transform(df[categorical_cols])

    for col in categorical_cols:
        if df[col].nunique() <= 10:
            df = pd.get_dummies(df, columns=[col], drop_first=True)
        else:
            df[col] = LabelEncoder().fit_transform(df[col])

    if numeric_cols:
        df[numeric_cols] = StandardScaler().fit_transform(df[numeric_cols])

    log.append("\n========== ✅ PROCESSED DATA ==========")
    describe_dataset(df, log)

    base_filename = os.path.splitext(filename)[0]
    processed_csv_path = os.path.join(settings.MEDIA_ROOT, 'processed', base_filename + "_processed.csv")
    report_txt_path = os.path.join(settings.MEDIA_ROOT, 'reports', base_filename + "_report.txt")
    os.makedirs(os.path.dirname(processed_csv_path), exist_ok=True)

    df.to_csv(processed_csv_path, index=False)
    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log))

    file_obj = UploadedFile.objects.get(id=file_id)
    file_obj.processed_file = f"processed/{base_filename}_processed.csv"
    file_obj.report_file = f"reports/{base_filename}_report.txt"
    file_obj.save()

    return redirect('view_result', file_id=file_id)


def describe_dataset(df, log):
    log.append(f"\n📊 Dataset Shape: {df.shape}")
    log.append("\n📌 Column Data Types:\n" + str(df.dtypes))
    nulls = df.isnull().sum()
    log.append("\n🧪 Null Values:\n" + str(nulls[nulls > 0] if nulls.sum() > 0 else "None"))
    log.append(f"\n🔁 Duplicate Rows: {df.duplicated().sum()}")
    log.append("\n🔄 Unique Values per Column (first 10):")
    for col in df.columns[:10]:
        log.append(f"→ {col}: {df[col].nunique()} unique values")


# === Result View (already exists, just enhanced with Train button) ===
@login_required(login_url="log_in")
@cache_control(no_cache = True, must_revalidate = True, no_store = True)
def view_result(request, file_id):
    file_obj = UploadedFile.objects.get(id=file_id)

    processed_path = os.path.join(settings.MEDIA_ROOT, str(file_obj.processed_file))
    with open(processed_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        processed_data = list(reader)

    report_path = os.path.join(settings.MEDIA_ROOT, str(file_obj.report_file))
    with open(report_path, "r", encoding="utf-8") as f:
        report_text = f.read()

    return render(request, 'result.html', {
        'file': file_obj,
        'processed_data': processed_data,
        'report_text': report_text,
    })


from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
import numpy as np

from django.contrib import messages  # Make sure this is imported at the top

@login_required(login_url="log_in")
@cache_control(no_cache=True, must_revalidate=True, no_store=True)
def train_model(request, file_id):
    file_obj = UploadedFile.objects.get(id=file_id)
    uploaded_path = os.path.join(settings.MEDIA_ROOT, str(file_obj.original_file))
    df = pd.read_csv(uploaded_path).dropna()

    # Automatically select the last column as the target
    target_column = df.columns[-1]
    
    # Initialize and train AutoML Engine
    engine = AutoMLEngine(target_column=target_column)
    engine.train(df) # Just train, don't get best yet
    
    # Save ALL models temporarily
    temp_dir = os.path.join(settings.MEDIA_ROOT, 'temp_models', f"session_{file_id}")
    metadata = engine.save_temporary_models(temp_dir)

    # Render selection page
    return render(request, 'select_model.html', {
        'file_obj': file_obj,
        'models_metadata': metadata['models']
    })

@login_required(login_url="log_in")
@cache_control(no_cache=True, must_revalidate=True, no_store=True)
def confirm_model(request, file_id):
    if request.method != "POST":
        return redirect('index')
        
    selected_model_name = request.POST.get('model_name')
    file_obj = UploadedFile.objects.get(id=file_id)
    
    temp_dir = os.path.join(settings.MEDIA_ROOT, 'temp_models', f"session_{file_id}")
    model_dir = os.path.join(settings.MEDIA_ROOT, 'models')
    os.makedirs(model_dir, exist_ok=True)
    
    # Load temp metadata
    metadata = joblib.load(os.path.join(temp_dir, "metadata.pkl"))
    
    # Find selected model metadata
    selected_model_meta = next((m for m in metadata['models'] if m['name'] == selected_model_name), None)
    if not selected_model_meta:
        messages.error(request, "Selected model not found.")
        return redirect('train_model', file_id=file_id)

    # Move/Finalize artifacts
    # 1. Model File
    src_model = os.path.join(temp_dir, selected_model_meta['filename'])
    dst_model = os.path.join(model_dir, f"automl_{file_id}_model.pkl")
    
    # We load and dump again to be safe, or just rename if on same filesystem. 
    # Let's load/dump to ensure consistency with how we expect "automl_X_model.pkl"
    model = joblib.load(src_model)
    joblib.dump(model, dst_model)
    
    # 2. Metadata File
    final_metadata = {
        "model_name": selected_model_name,
        "score": selected_model_meta['score'],
        "problem_type": metadata['problem_type'],
        "leaderboard": {m['name']: m['score'] for m in metadata['models']},
        "target_column": metadata['target_column'],
        "feature_names": metadata['feature_names']
    }
    joblib.dump(final_metadata, os.path.join(model_dir, f"automl_{file_id}_metadata.pkl"))
    
    # 3. Target Encoder (if exists)
    if os.path.exists(os.path.join(temp_dir, "target_encoder.pkl")):
        encoder = joblib.load(os.path.join(temp_dir, "target_encoder.pkl"))
        joblib.dump(encoder, os.path.join(model_dir, f"automl_{file_id}_target_encoder.pkl"))

    # Cleanup temp dir (optional, but good practice)
    import shutil
    try:
        shutil.rmtree(temp_dir)
    except:
        pass

    # Update session
    request.session['model_path'] = f"models/automl_{file_id}_model.pkl"
    request.session['metadata_path'] = f"models/automl_{file_id}_metadata.pkl"
    request.session['file_id'] = file_id

    messages.success(request, f"Selected Model: {selected_model_name} (Score: {selected_model_meta['score']:.4f})")
    return redirect('view_result', file_id=file_id)

import plotly.express as px
import plotly.utils
import json

@login_required(login_url="log_in")
@cache_control(no_cache=True, must_revalidate=True, no_store=True)
def visualize_data(request, file_id=None):
    df = None
    
    try:
        # Priority 1: Explicit file_id (e.g. from Result page) should take precedence if valid
        if file_id:
            try:
                file_obj = UploadedFile.objects.get(id=file_id)
                try:
                    file_path = file_obj.original_file.path
                except:
                    file_path = os.path.join(settings.MEDIA_ROOT, str(file_obj.original_file))

                if os.path.exists(file_path):
                        df = pd.read_csv(file_path)
            except Exception as e:
                print(f"Error loading file_id {file_id}: {e}")
                pass

        # Priority 2: Check session for preproc_id (The one we were just cleaning/editing)
        if df is None:
            preproc_id = request.session.get('preproc_id')
            print(f"DEBUG: Session preproc_id: {preproc_id}")
            
            if preproc_id:
                try:
                    get_data = CSV_Preprocessing.objects.get(id=preproc_id)
                    data_str = get_data.data_frame
                    if isinstance(data_str, str):
                        try:
                            # Try loading as JSON first (New Format)
                            # Using StringIO because read_json expects a path or file-like object
                            from io import StringIO
                            df = pd.read_json(StringIO(data_str))
                        except ValueError:
                            # Fallback to Old Format (eval dict string)
                            try:
                                data_dict = eval(data_str.replace("nan", "np.nan"))
                                df = pd.DataFrame.from_dict(data_dict)
                            except:
                                messages.error(request, "Failed to load data format.")
                                return redirect('csv_upload')
                    else:
                        # Should not happen ideally if TextField is used
                        df = pd.DataFrame(data_str)
                except Exception as e:
                    print(f"Error loading preproc_id {preproc_id}: {e}")
                    pass

        # Priority 3: Fallback to session file_id
        if df is None:
            target_id = request.session.get('file_id')
            if target_id and target_id != file_id:
                try:
                    file_obj = UploadedFile.objects.get(id=target_id)
                    try:
                        file_path = file_obj.original_file.path
                    except:
                        file_path = os.path.join(settings.MEDIA_ROOT, str(file_obj.original_file))

                    if os.path.exists(file_path):
                        df = pd.read_csv(file_path)
                except:
                    pass

        if df is None:
            messages.error(request, "Failed to load data. Please upload again.")
            return render(request, 'visualize.html', {})
        
        # AGGRESSIVE convert to numeric where possible
        for col in df.columns:
            # 1. Try simple conversion first
            simple_numeric = pd.to_numeric(df[col], errors='coerce')
            simple_valid_count = simple_numeric.notna().sum()
            
            # 2. Try cleaning strings (remove currency, commas, units)
            clean_numeric = None
            clean_valid_count = 0
            
            if df[col].dtype == 'object':
                try:
                    # Keep only digits, dots, and minus sign.
                    cleaned_col = df[col].astype(str).str.replace(r'[^\d.-]', '', regex=True)
                    cleaned_col = cleaned_col.replace('', np.nan)
                    clean_numeric = pd.to_numeric(cleaned_col, errors='coerce')
                    clean_valid_count = clean_numeric.notna().sum()
                except Exception as e:
                    pass

            # 3. Choose the better one
            best_numeric = None
            valid_count = 0
            
            if clean_valid_count > simple_valid_count:
                best_numeric = clean_numeric
                valid_count = clean_valid_count
            else:
                best_numeric = simple_numeric
                valid_count = simple_valid_count
            
            # 4. Success Threshold Check
            # Only convert if a reasonable portion of the data (e.g. > 40%) is valid numbers.
            # This prevents categorical columns like "Processor" (which might extract to "5", "7") 
            # from being forced into meaningless numeric histograms.
            non_null_original = df[col].notna().sum()
            
            if non_null_original > 0:
                success_ratio = valid_count / non_null_original
                if success_ratio > 0.4:
                    df[col] = best_numeric

        # DEBUG: Log the dataframe state to help diagnose "Blank Graphs"
        try:
            debug_path = os.path.join(settings.MEDIA_ROOT, 'debug_viz.txt')
            with open(debug_path, 'w', encoding='utf-8') as f:
                f.write(f"DF Shape: {df.shape}\n")
                f.write(f"DF Dtypes:\n{df.dtypes}\n\n")
                f.write("First 10 rows (Numeric Only):\n")
                f.write(str(df.select_dtypes(include=[np.number]).head(10)) + "\n\n")
                f.write("First 10 rows (All):\n")
                f.write(str(df.head(10)) + "\n")
        except: pass

        import plotly.graph_objects as go

        # 1. Correlation Heatmap (Numeric)
        numeric_df = df.select_dtypes(include=[np.number])

        # Debug correlation
        try:
             with open(os.path.join(settings.MEDIA_ROOT, 'debug_corr.txt'), 'w') as f:
                 f.write(f"Numeric Shape: {numeric_df.shape}\n")
                 f.write(f"Columns: {numeric_df.columns.tolist()}\n")
                 if not numeric_df.empty:
                     f.write(f"Corr Matrix:\n{numeric_df.corr()}\n")
        except: pass

        if not numeric_df.empty and numeric_df.shape[1] > 1:
            try:
                corr = numeric_df.corr()
                # Use Graph Objects for explicit control
                fig_corr = go.Figure(data=go.Heatmap(
                    z=corr.values.tolist(), # Convert to list
                    x=corr.columns.tolist(), # Convert to list
                    y=corr.columns.tolist(), # Convert to list
                    colorscale='Viridis',
                    text=np.round(corr.values, 2),
                    texttemplate="%{text}",
                    showscale=True
                ))
                fig_corr.update_layout(title="Correlation Heatmap", height=500, margin=dict(l=50, r=50, t=50, b=50))
                graph_corr = json.dumps(fig_corr, cls=plotly.utils.PlotlyJSONEncoder)
            except Exception as e:
                 print(f"Corr Plot Error: {e}")
                 graph_corr = None
        else:
            graph_corr = None

        # 2. Distributions (Top 5 numeric)
        graphs_dist = []
        for col in numeric_df.columns[:5]:
            try:
                # Explicitly pass the DATA array. This avoids any column name mapping issues.
                # dropna() removes explicit NaNs so Plotly doesn't choke
                # tolist() ensures it's a standard Python list, not a Series/Index
                clean_data = df[col].dropna().tolist()
                
                if len(clean_data) > 0:
                    fig = go.Figure(data=[go.Histogram(x=clean_data, name=str(col))])
                    fig.update_layout(
                        title=f"Distribution of {col}", 
                        xaxis_title=str(col), 
                        yaxis_title="Count", 
                        bargap=0.1,
                        height=400,
                        margin=dict(l=20, r=20, t=40, b=20)
                    )
                    graphs_dist.append(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))
            except Exception as e:
                # Log error to debug file
                 try:
                     with open(os.path.join(settings.MEDIA_ROOT, 'debug_dist_error.txt'), 'a') as f:
                        f.write(f"Dist Plot Error {col}: {e}\n")
                 except: pass

        # 3. Categorical Counts (Top 5 categorical)
        cat_df = df.select_dtypes(include=['object', 'category'])
        graphs_cat = []
        for col in cat_df.columns[:5]:
            try:
                if df[col].nunique() < 50: 
                    counts = df[col].value_counts()
                    # Explicit list conversion to ensure Plotly serializes all categories correctly
                    fig = go.Figure(data=[go.Bar(
                        x=counts.index.tolist(), 
                        y=counts.values.tolist(),
                        text=counts.values.tolist(),
                        textposition='auto'
                    )])
                    fig.update_layout(
                        title=f"Count of {col}",
                        xaxis_title=str(col),
                        yaxis_title="Count",
                        height=400,
                        margin=dict(l=20, r=20, t=40, b=20)
                    )
                    graphs_cat.append(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))
            except: pass

        return render(request, 'visualize.html', {
            'graph_corr': graph_corr,
            'graphs_dist': graphs_dist,
            'graphs_cat': graphs_cat,
            'file_id': file_id if file_id else request.session.get('file_id') 
        })

    except Exception as e:
        print(f"Visualizer Global Error: {e}")
        messages.error(request, f"Visualization failed: {str(e)}")
        # PROCEED to render page anyway so user sees the message
        return render(request, 'visualize.html', {})


@login_required(login_url="log_in")
@cache_control(no_cache=True, must_revalidate=True, no_store=True)
def visualize_data_preproc(request, preproc_id):
    """Visualize data directly from a CSV_Preprocessing record (current cleaning state)."""
    try:
        get_data = CSV_Preprocessing.objects.get(id=preproc_id)
        data_str = get_data.data_frame
        
        # Consistent loading logic with csv_test
        if isinstance(data_str, str):
            try:
                # Try loading as JSON first (New Format)
                from io import StringIO
                df = pd.read_json(StringIO(data_str))
            except ValueError:
                # Fallback to Old Format
                data_dict = eval(data_str.replace("nan", "np.nan"))
                df = pd.DataFrame.from_dict(data_dict)
        else:
            df = pd.DataFrame(data_str)

    except CSV_Preprocessing.DoesNotExist:
        messages.error(request, f"Preprocessing record {preproc_id} not found.")
        return redirect('csv_train')
    except Exception as e:
        messages.error(request, f"Error loading data: {e}")
        return redirect('csv_train')

    try:
        # AGGRESSIVE convert to numeric where possible
        for col in df.columns:
            # 1. Try simple conversion first
            simple_numeric = pd.to_numeric(df[col], errors='coerce')
            simple_valid_count = simple_numeric.notna().sum()
            
            # 2. Try cleaning strings (remove currency, commas, units)
            clean_numeric = None
            clean_valid_count = 0
            
            if df[col].dtype == 'object':
                try:
                    cleaned_col = df[col].astype(str).str.replace(r'[^\d.-]', '', regex=True)
                    cleaned_col = cleaned_col.replace('', np.nan)
                    clean_numeric = pd.to_numeric(cleaned_col, errors='coerce')
                    clean_valid_count = clean_numeric.notna().sum()
                except Exception as e:
                    pass

            # 3. Choose the better one
            best_numeric = None
            valid_count = 0
            
            if clean_valid_count > simple_valid_count:
                best_numeric = clean_numeric
                valid_count = clean_valid_count
            else:
                best_numeric = simple_numeric
                valid_count = simple_valid_count
            
            # 4. Success Threshold Check
            non_null_original = df[col].notna().sum()
            
            if non_null_original > 0:
                success_ratio = valid_count / non_null_original
                if success_ratio > 0.4:
                    df[col] = best_numeric
        
        import plotly.graph_objects as go

        # 1. Correlation Heatmap (Numeric)
        numeric_df = df.select_dtypes(include=[np.number])

        if not numeric_df.empty and numeric_df.shape[1] > 1:
            try:
                corr = numeric_df.corr()
                fig_corr = go.Figure(data=go.Heatmap(
                    z=corr.values.tolist(),
                    x=corr.columns.tolist(),
                    y=corr.columns.tolist(),
                    colorscale='Viridis',
                    text=np.round(corr.values, 2),
                    texttemplate="%{text}",
                    showscale=True
                ))
                fig_corr.update_layout(title="Correlation Heatmap", height=500, margin=dict(l=50, r=50, t=50, b=50))
                graph_corr = json.dumps(fig_corr, cls=plotly.utils.PlotlyJSONEncoder)
            except: graph_corr = None
        else:
            graph_corr = None

        # 2. Distributions (Top 5 numeric)
        graphs_dist = []
        for col in numeric_df.columns[:5]:
            try:
                clean_data = df[col].dropna().tolist()
                if len(clean_data) > 0:
                    fig = go.Figure(data=[go.Histogram(x=clean_data, name=str(col))])
                    fig.update_layout(
                        title=f"Distribution of {col}", 
                        xaxis_title=str(col), 
                        yaxis_title="Count", 
                        bargap=0.1,
                        height=400,
                        margin=dict(l=20, r=20, t=40, b=20)
                    )
                    graphs_dist.append(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))
            except: pass

        # 3. Categorical Counts (Top 5 categorical)
        cat_df = df.select_dtypes(include=['object', 'category'])
        graphs_cat = []
        for col in cat_df.columns[:5]:
            try:
                if df[col].nunique() < 50:
                    counts = df[col].value_counts()
                    fig = go.Figure(data=[go.Bar(
                        x=counts.index.tolist(), 
                        y=counts.values.tolist(),
                        text=counts.values.tolist(),
                        textposition='auto'
                    )])
                    fig.update_layout(
                        title=f"Count of {col}",
                        xaxis_title=str(col),
                        yaxis_title="Count",
                        height=400,
                        margin=dict(l=20, r=20, t=40, b=20)
                    )
                    graphs_cat.append(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))
            except: pass

        return render(request, 'visualize.html', {
            'graph_corr': graph_corr,
            'graphs_dist': graphs_dist,
            'graphs_cat': graphs_cat,
            'preproc_id': preproc_id
        })

    except Exception as e:
        messages.error(request, f"Visualization failed from preproc: {str(e)}")
        return redirect('csv_train')


@cache_control(no_cache=True, must_revalidate=True, no_store=True)
def test_model_view(request):
    model_path = os.path.join(settings.MEDIA_ROOT, request.session.get('model_path'))
    metadata_path = os.path.join(settings.MEDIA_ROOT, request.session.get('metadata_path'))
    file_id = request.session.get('file_id')

    model = joblib.load(model_path)
    metadata = joblib.load(metadata_path)
    
    # Recover feature names from the pipeline's ColumnTransformer or metadata if we stored it
    # But usually, providing a dict to DataFrame with correct keys is enough for Pipeline if we know the schema.
    # We didn't explicitly save feature names in metadata, but we can infer them or we should have saved them.
    # Let's check AutoMLEngine.save_model again. I added 'leaderboard', 'model_name', etc.
    # I should add feature_names to metadata in AutoMLEngine to make this UI part easier.
    # For now, let's look at the pipeline's input features? 
    # Or, we can just look at the uploaded file again? No, that's slow.
    # Best practice: Update AutoMLEngine to save feature_names.
    # Assuming I will do that in a follow-up step or right now I'll fix it in the next tool call.
    # Let's assume metadata has 'feature_names' for now and I will fix AutoMLEngine immediately after this.
    
    # Wait, I can't rely on future fixes. The previous code dropped target and saved X.columns.
    # I'll rely on reading the original file for columns if needed, OR I'll assume I'll fix AutoMLEngine.
    # I will fix AutoMLEngine. 
    
    feature_names = metadata.get('feature_names', []) # Fallback empty
    target_encoder = None
    if os.path.exists(os.path.join(settings.MEDIA_ROOT, 'models', f"automl_{file_id}_target_encoder.pkl")):
         target_encoder = joblib.load(os.path.join(settings.MEDIA_ROOT, 'models', f"automl_{file_id}_target_encoder.pkl"))

    result = None

    if request.method == 'POST':
        input_data = {}
        for feature in feature_names:
            val = request.POST.get(feature)
            input_data[feature] = val # Keep as string/raw, let pipeline handle casting if possible? 
            # Actually pipeline's SimpleImputer/StandardScaler expects numbers for numeric cols.
            # We need to try to cast to float if it looks numeric.
            try:
                input_data[feature] = float(val)
            except:
                pass # Keep as string
        
        input_df = pd.DataFrame([input_data])
        
        prediction = model.predict(input_df)[0]
        
        if metadata['problem_type'] == 'classification' and target_encoder:
            prediction = target_encoder.inverse_transform([prediction])[0]
            
        result = prediction

    return render(request, 'test_model.html', {
        'feature_names': feature_names,
        'result': result,
        'file_id': file_id,
        'leaderboard': metadata.get('leaderboard', {})
    })



# === Download model file ===
@login_required(login_url="log_in")
@cache_control(no_cache = True, must_revalidate = True, no_store = True)
def download_model(request, file_id):
    model_path = os.path.join(settings.MEDIA_ROOT, 'models', f"model_{file_id}.pkl")
    if os.path.exists(model_path):
        return FileResponse(open(model_path, 'rb'), as_attachment=True, filename=f"model_{file_id}.pkl")
    return HttpResponse("Model not found.", status=404)

import os
import joblib
import tempfile
import zipfile
from django.http import HttpResponse
from django.contrib.auth.decorators import login_required
from django.views.decorators.cache import cache_control

@login_required(login_url="log_in")
@cache_control(no_cache=True, must_revalidate=True, no_store=True)
def download_model_package(request, file_id):
    model_dir = os.path.join(settings.MEDIA_ROOT, 'models')
    
    # Load metadata
    try:
        metadata = joblib.load(os.path.join(model_dir, f"automl_{file_id}_metadata.pkl"))
        features = metadata.get('feature_names', [])
        problem_type = metadata.get('problem_type', 'unknown')
    except Exception as e:
        return HttpResponse(f"Error loading model metadata: {str(e)}", status=500)

    # Convert features to string for template injecting
    features_repr = str(features)

    # Dynamically generate the test_model_code.py content
    code_template = f'''
import joblib
import pandas as pd
import numpy as np

# Load artifacts
model = joblib.load('automl_{file_id}_model.pkl')
try:
    target_encoder = joblib.load('automl_{file_id}_target_encoder.pkl')
except:
    target_encoder = None

features = {features_repr}

def main():
    print("Enter the following feature values:")
    input_data = {{}}
    for feat in features:
        val = input(f"{{feat}}: ")
        # Basic type inference
        try:
            val = float(val)
        except:
            pass # Keep as string
        input_data[feat] = val

    df = pd.DataFrame([input_data])
    
    # Predict
    try:
        prediction = model.predict(df)[0]
        
        if target_encoder:
            prediction = target_encoder.inverse_transform([prediction])[0]
            
        print("\\nPrediction Result:", prediction)
    except Exception as e:
        print(f"Prediction failed: {{e}}")

if __name__ == "__main__":
    main()
'''

    # Create temp file for the python test code with explicit UTF-8 encoding
    with tempfile.NamedTemporaryFile('w', suffix='.py', encoding='utf-8', delete=False) as temp_code_file:
        temp_code_file.write(code_template)
        temp_code_filepath = temp_code_file.name

    # Create a temp file for zip archive
    with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as temp_zip_file:
        zip_path = temp_zip_file.name

    try:
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            # Add model files to zip
            # We need to find all files starting with automl_{file_id}
            for filename in os.listdir(model_dir):
                if filename.startswith(f"automl_{file_id}"):
                    file_path = os.path.join(model_dir, filename)
                    zipf.write(file_path, arcname=filename)

            # Add the generated test_model_code.py
            zipf.write(temp_code_filepath, arcname=f'test_model_code.py')

        # Send the zip file as response
        with open(zip_path, 'rb') as f:
            response = HttpResponse(f.read(), content_type='application/zip')
            response['Content-Disposition'] = f'attachment; filename="automl_package_{file_id}.zip"'
            return response
    finally:
        # Clean up temp files
        if os.path.exists(temp_code_filepath):
            os.remove(temp_code_filepath)
        if os.path.exists(zip_path):
            os.remove(zip_path)
