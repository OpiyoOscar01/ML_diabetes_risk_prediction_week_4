# Cell 1: Install required libraries
!pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib xgboost lightgbm plotly python-datatable\n# Import libraries and setup data sourcing
import os
import logging
from datetime import datetime
import hashlib

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('diabetes_pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class DataSourcing:
    """Class to handle data sourcing operations"""
    
    def __init__(self, file_path):
        self.file_path = file_path
        self.data_source_info = {}
        
    def verify_file_exists(self):
        """Check if the file exists and is accessible"""
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"File not found: {self.file_path}")
        logger.info(f"File found: {self.file_path}")
        return True
    
    def get_file_metadata(self):
        """Get file metadata including size, modification time, etc."""
        file_stats = os.stat(self.file_path)
        metadata = {
            'file_size_mb': file_stats.st_size / (1024 * 1024),
            'last_modified': datetime.fromtimestamp(file_stats.st_mtime),
            'file_name': os.path.basename(self.file_path)
        }
        logger.info(f"File metadata: {metadata}")
        return metadata
    
    def calculate_file_hash(self):
        """Calculate MD5 hash for data versioning"""
        hash_md5 = hashlib.md5()
        with open(self.file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        file_hash = hash_md5.hexdigest()
        logger.info(f"File hash: {file_hash}")
        return file_hash
    
    def document_data_source(self):
        """Document all data source information"""
        self.data_source_info = {
            'source_type': 'CSV File',
            'file_path': self.file_path,
            'metadata': self.get_file_metadata(),
            'file_hash': self.calculate_file_hash(),
            'ingestion_timestamp': datetime.now(),
            'data_freshness': 'Static dataset (one-time collection)',
            'data_lineage': 'Patient medical records - diabetes screening data'
        }
        return self.data_source_info

# Execute data sourcing
try:
    # Initialize data sourcing
    data_source = DataSourcing('diabetes_data_upload.csv')
    
    # Verify file exists
    data_source.verify_file_exists()
    
    # Document data source
    source_info = data_source.document_data_source()
    
    # Display source information
    print("\n" + "="*80)
    print("DATA SOURCE DOCUMENTATION")
    print("="*80)
    for key, value in source_info.items():
        if key != 'metadata':
            print(f"{key}: {value}")
    print(f"metadata:")
    for k, v in source_info['metadata'].items():
        print(f"  {k}: {v}")
    print("="*80 + "\n")
    
except Exception as e:
    logger.error(f"Error in data sourcing: {str(e)}")
    raise\n# Data Ingestion and Versioning
import pandas as pd
import json

class DataIngestion:
    """Class to handle data ingestion with versioning and validation"""
    
    def __init__(self, file_path, chunk_size=10000):
        self.file_path = file_path
        self.chunk_size = chunk_size
        self.data = None
        self.ingestion_metadata = {}
        self.data_version = None
        
    def load_data(self):
        """Load CSV data with error handling"""
        try:
            # First, peek at the data to understand structure
            self.data = pd.read_csv(self.file_path)
            logger.info(f"Data loaded successfully. Shape: {self.data.shape}")
            return self.data
        except pd.errors.EmptyDataError:
            logger.error("The file is empty")
            raise
        except pd.errors.ParserError as e:
            logger.error(f"Error parsing CSV: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error loading data: {str(e)}")
            raise
    
    def load_data_chunked(self):
        """Load large datasets in chunks"""
        chunks = []
        try:
            for chunk in pd.read_csv(self.file_path, chunksize=self.chunk_size):
                chunks.append(chunk)
                logger.info(f"Loaded chunk of size {len(chunk)}")
            self.data = pd.concat(chunks, ignore_index=True)
            logger.info(f"All chunks loaded. Total shape: {self.data.shape}")
            return self.data
        except Exception as e:
            logger.error(f"Error in chunked loading: {str(e)}")
            raise
    
    def validate_data_structure(self):
        """Validate that the data has expected structure"""
        validation_results = {
            'has_data': self.data is not None and len(self.data) > 0,
            'column_count': len(self.data.columns),
            'row_count': len(self.data),
            'columns': list(self.data.columns),
            'data_types': self.data.dtypes.to_dict(),
            'missing_values': self.data.isnull().sum().to_dict()
        }
        
        # Check for minimum required columns
        if 'class' not in self.data.columns:
            logger.warning("Target column 'class' not found in data")
            validation_results['target_column_present'] = False
        else:
            validation_results['target_column_present'] = True
            
        logger.info(f"Data validation results: {validation_results}")
        return validation_results
    
    def create_data_version(self):
        """Create a version identifier for the dataset"""
        version_string = f"v_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.data_version = {
            'version_id': version_string,
            'timestamp': datetime.now(),
            'data_shape': self.data.shape,
            'columns': list(self.data.columns)
        }
        return self.data_version
    
    def save_ingestion_metadata(self):
        """Save ingestion metadata for reproducibility"""
        self.ingestion_metadata = {
            'source_file': self.file_path,
            'ingestion_timestamp': datetime.now(),
            'data_version': self.data_version,
            'validation_results': self.validate_data_structure(),
            'data_sample': self.data.head(5).to_dict() if self.data is not None else None
        }
        
        # Save metadata to file
        with open('ingestion_metadata.json', 'w') as f:
            json.dump(self.ingestion_metadata, f, indent=2, default=str)
        
        logger.info("Ingestion metadata saved")
        return self.ingestion_metadata
    
    def get_data_quality_report(self):
        """Generate a comprehensive data quality report"""
        if self.data is None:
            raise ValueError("No data loaded. Please load data first.")
        
        quality_report = {
            'total_rows': len(self.data),
            'total_columns': len(self.data.columns),
            'memory_usage_mb': self.data.memory_usage(deep=True).sum() / (1024 * 1024),
            'missing_cells': self.data.isnull().sum().sum(),
            'missing_percentage': (self.data.isnull().sum().sum() / (self.data.shape[0] * self.data.shape[1])) * 100,
            'duplicate_rows': self.data.duplicated().sum(),
            'data_types': self.data.dtypes.astype(str).to_dict(),
            'unique_values': {col: self.data[col].nunique() for col in self.data.columns}
        }
        
        return quality_report

# Execute data ingestion
try:
    # Initialize ingestion
    ingestion = DataIngestion('diabetes_data_upload.csv')
    
    # Load data
    df = ingestion.load_data()
    
    # Create data version
    data_version = ingestion.create_data_version()
    
    # Validate data structure
    validation = ingestion.validate_data_structure()
    
    # Get quality report
    quality_report = ingestion.get_data_quality_report()
    
    # Save metadata
    metadata = ingestion.save_ingestion_metadata()
    
    # Display results
    print("\n" + "="*80)
    print("DATA INGESTION RESULTS")
    print("="*80)
    print(f"\nData Version: {data_version['version_id']}")
    print(f"Data Shape: {df.shape}")
    print(f"Memory Usage: {quality_report['memory_usage_mb']:.2f} MB")
    print(f"Missing Cells: {quality_report['missing_cells']}")
    print(f"Duplicate Rows: {quality_report['duplicate_rows']}")
    print("\nFirst 5 rows of data:")
    print(df.head())
    print("="*80 + "\n")
    
except Exception as e:
    logger.error(f"Error in data ingestion: {str(e)}")
    raise\n# Data Preprocessing
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """Class to handle all data preprocessing tasks"""
    
    def __init__(self, df):
        self.df = df.copy()
        self.preprocessing_log = []
        self.outliers_info = {}
        self.label_encoders = {}
        
    def log_transformation(self, message):
        """Log each transformation for documentation"""
        self.preprocessing_log.append({
            'timestamp': datetime.now(),
            'transformation': message
        })
        logger.info(message)
    
    def check_missing_values(self):
        """Check and report missing values"""
        missing = self.df.isnull().sum()
        missing_percentage = (missing / len(self.df)) * 100
        
        missing_df = pd.DataFrame({
            'Column': missing.index,
            'Missing_Count': missing.values,
            'Missing_Percentage': missing_percentage.values
        })
        missing_df = missing_df[missing_df['Missing_Count'] > 0]
        
        if len(missing_df) > 0:
            self.log_transformation(f"Found missing values in columns: {missing_df['Column'].tolist()}")
        else:
            self.log_transformation("No missing values found in dataset")
            
        return missing_df
    
    def handle_missing_values(self, strategy='drop'):
        """Handle missing values based on strategy"""
        missing_df = self.check_missing_values()
        
        if len(missing_df) == 0:
            return self.df
        
        if strategy == 'drop':
            original_shape = self.df.shape
            self.df = self.df.dropna()
            self.log_transformation(f"Dropped rows with missing values. Shape changed from {original_shape} to {self.df.shape}")
            
        elif strategy == 'mode':
            for col in missing_df['Column']:
                mode_val = self.df[col].mode()[0]
                self.df[col].fillna(mode_val, inplace=True)
                self.log_transformation(f"Filled missing values in {col} with mode: {mode_val}")
                
        elif strategy == 'median_numeric':
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if col in missing_df['Column'].values:
                    median_val = self.df[col].median()
                    self.df[col].fillna(median_val, inplace=True)
                    self.log_transformation(f"Filled missing values in numeric column {col} with median: {median_val}")
        
        return self.df
    
    def detect_outliers_iqr(self, column):
        """Detect outliers using IQR method"""
        Q1 = self.df[column].quantile(0.25)
        Q3 = self.df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = self.df[(self.df[column] < lower_bound) | (self.df[column] > upper_bound)]
        return outliers, lower_bound, upper_bound
    
    def detect_outliers_zscore(self, column, threshold=3):
        """Detect outliers using Z-score method"""
        z_scores = np.abs((self.df[column] - self.df[column].mean()) / self.df[column].std())
        outliers = self.df[z_scores > threshold]
        return outliers
    
    def handle_outliers(self, method='cap', columns=None):
        """Handle outliers in numeric columns"""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        if columns:
            numeric_cols = [col for col in columns if col in numeric_cols]
        
        for col in numeric_cols:
            outliers, lower, upper = self.detect_outliers_iqr(col)
            if len(outliers) > 0:
                self.outliers_info[col] = {
                    'count': len(outliers),
                    'percentage': (len(outliers) / len(self.df)) * 100,
                    'lower_bound': lower,
                    'upper_bound': upper
                }
                
                if method == 'cap':
                    self.df[col] = self.df[col].clip(lower, upper)
                    self.log_transformation(f"Capped outliers in {col} to [{lower:.2f}, {upper:.2f}]")
                    
                elif method == 'remove':
                    self.df = self.df[(self.df[col] >= lower) & (self.df[col] <= upper)]
                    self.log_transformation(f"Removed rows with outliers in {col}")
        
        return self.df
    
    def fix_data_types(self):
                """Fix data types for all columns"""

    # Age should be integer
    if 'Age' in self.df.columns:
        self.df['Age'] = pd.to_numeric(self.df['Age'], errors='coerce').astype('Int64')
        self.log_transformation("Converted Age to integer type")
    
    # Gender should be categorical
    if 'Gender' in self.df.columns:
        self.df['Gender'] = self.df['Gender'].astype('category')
        self.log_transformation("Converted Gender to categorical")
    
    # All symptom columns should be categorical (Yes/No)
    symptom_cols = [col for col in self.df.columns if col not in ['Age', 'Gender', 'class']]
    for col in symptom_cols:
        self.df[col] = self.df[col].astype('category')
    self.log_transformation(f"Converted {len(symptom_cols)} symptom columns to categorical")
    
    return self.df
    
    def remove_duplicates(self):
    """Remove duplicate rows"""
        initial_shape = self.df.shape
        self.df = self.df.drop_duplicates()
        final_shape = self.df.shape
        
        if initial_shape[0] > final_shape[0]:
            self.log_transformation(f"Removed {initial_shape[0] - final_shape[0]} duplicate rows")
        
        return self.df
    
    def standardize_categorical(self):
        """Standardize categorical values (e.g., Yes/No to consistent format)"""
        categorical_cols = self.df.select_dtypes(include=['category', 'object']).columns
        
        for col in categorical_cols:
            if col == 'Age':
                continue
            
            # Convert to string first
            self.df[col] = self.df[col].astype(str)
            
            # Standardize Yes/No values
            if self.df[col].isin(['Yes', 'No', 'yes', 'no', 'YES', 'NO']).any():
                self.df[col] = self.df[col].str.capitalize()
                self.df[col] = self.df[col].replace({'Yes': 'Yes', 'No': 'No'})
                self.log_transformation(f"Standardized Yes/No values in {col}")
            
            # Convert back to category
            self.df[col] = self.df[col].astype('category')
        
        return self.df
    
    def get_preprocessing_report(self):
        """Generate comprehensive preprocessing report"""
        report = {
            'final_shape': self.df.shape,
            'data_types': self.df.dtypes.astype(str).to_dict(),
            'missing_values_final': self.df.isnull().sum().to_dict(),
            'outliers_detected': self.outliers_info,
            'transformations': self.preprocessing_log,
            'unique_values': {col: self.df[col].nunique() for col in self.df.columns}
        }
        
        return report
    
    def preprocess_pipeline(self):
        """Run the complete preprocessing pipeline"""
        self.log_transformation("Starting preprocessing pipeline")
        
        # Step 1: Remove duplicates
        self.remove_duplicates()
        
        # Step 2: Fix data types
        self.fix_data_types()
        
        # Step 3: Standardize categorical values
        self.standardize_categorical()
        
        # Step 4: Handle missing values (if any)
        self.handle_missing_values(strategy='mode')
        
        # Step 5: Handle outliers in Age
        if 'Age' in self.df.columns:
            self.handle_outliers(method='cap', columns=['Age'])
        
        self.log_transformation("Preprocessing pipeline completed")
        return self.df

# Execute preprocessing
try:
    # Initialize preprocessor
    preprocessor = DataPreprocessor(df)
    
    # Run preprocessing pipeline
    df_processed = preprocessor.preprocess_pipeline()
    
    # Get preprocessing report
    preprocess_report = preprocessor.get_preprocessing_report()
    
    # Display results
    print("\n" + "="*80)
    print("DATA PREPROCESSING RESULTS")
    print("="*80)
    print(f"\nOriginal Shape: {df.shape}")
    print(f"Processed Shape: {df_processed.shape}")
    print(f"\nData Types:")
    for col, dtype in preprocess_report['data_types'].items():
        print(f"  {col}: {dtype}")
    
    print(f"\nOutliers Detected:")
    for col, info in preprocess_report['outliers_detected'].items():
        print(f"  {col}: {info['count']} outliers ({info['percentage']:.2f}%)")
    
    print(f"\nTransformations Applied:")
    for i, trans in enumerate(preprocess_report['transformations'][-5:], 1):  # Last 5 transformations
        print(f"  {i}. {trans['transformation']}")
    
    print("\nFirst 5 rows of processed data:")
    print(df_processed.head())
    print("="*80 + "\n")
    
except Exception as e:
    logger.error(f"Error in preprocessing: {str(e)}")
    raise