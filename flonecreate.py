import pandas as pd
import numpy as np
import re
from sklearn.model_selection import KFold
import os

# --- 1. Domain Knowledge Constants for Unit Conversion ---
UNIT_CONVERSION_FACTORS = {
    'ounce': 1.0,
    'oz': 1.0,
    'fl oz': 1.04,
    'pound': 16.0,
    'lb': 16.0,
    'count': 1.0,
    'ct': 1.0,
    'grams': 0.035274,
    'g': 0.035274
}

# --- 2. Safe Target Encoding Class (Cross-Validation) ---

class CrossValTargetEncoder:
    """
    Performs K-Fold Cross-Validation Target Encoding to prevent data leakage.
    Encodes categorical features based on the mean of the target variable (Y).
    """
    def __init__(self, categories, n_splits=5, smoothing=1.0):
        self.categories = categories
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.mapping = {}
        self.global_mean = None

    def fit_transform(self, X, y):
        """Fits the encoder and transforms the training data."""
        X_encoded = X.copy()
        
        self.global_mean = y.mean()

        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=42)
        
        for feature in self.categories:
            X_encoded[feature + '_BTE'] = self.global_mean
            
            for train_idx, val_idx in kf.split(X, y):
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train = y.iloc[train_idx]
                
                stats = y_train.groupby(X_train[feature]).agg(['mean', 'count'])
                
                encoded_map = {}
                for cat, row in stats.iterrows():
                    smoothed_mean = (row['count'] * row['mean'] + self.smoothing * self.global_mean) / (row['count'] + self.smoothing)
                    encoded_map[cat] = smoothed_mean
                
                X_encoded.loc[val_idx, feature + '_BTE'] = X_val[feature].map(encoded_map)
                
            full_stats = y.groupby(X[feature]).agg(['mean', 'count'])
            full_map = {}
            for cat, row in full_stats.iterrows():
                 smoothed_mean = (row['count'] * row['mean'] + self.smoothing * self.global_mean) / (row['count'] + self.smoothing)
                 full_map[cat] = smoothed_mean
            self.mapping[feature] = full_map
            
        return X_encoded.drop(columns=self.categories)

    def transform(self, X):
        """Applies the stored mapping to the test data."""
        X_encoded = X.copy()
        for feature in self.categories:
            mapping = self.mapping[feature]
            X_encoded[feature + '_BTE'] = X[feature].map(mapping).fillna(self.global_mean) 
        return X_encoded.drop(columns=self.categories)

# --- 3. Feature Extraction Functions (Regex) ---

def extract_structural_features(df):
    """Extracts Value, Unit, Brand, and Pack Quantity using Regex."""
    df_copy = df.copy()

    # FIX: Extract returns DataFrame, so access [0] then use .str
    df_copy['Value'] = df_copy['catalog_content'].str.extract(r'Value:\s*(\d+\.?\d*)', flags=re.IGNORECASE)[0].astype(float)
    
    # FIX: Access the first column [0] before applying .str.lower()
    df_copy['Unit_Raw'] = df_copy['catalog_content'].str.extract(r'Unit:\s*(\w+)', flags=re.IGNORECASE)[0].str.lower()
    
    df_copy['Value'] = df_copy['Value'].fillna(1.0)
    df_copy['Unit_Raw'] = df_copy['Unit_Raw'].fillna('unit')
    
    def normalize_unit(row):
        unit = row['Unit_Raw']
        conversion_factor = UNIT_CONVERSION_FACTORS.get(unit, 1.0) 
        return row['Value'] * conversion_factor
    
    df_copy['Normalized_Value'] = df_copy.apply(normalize_unit, axis=1)
    
    # FIX: Access [0] for brand extraction
    brand_match = df_copy['catalog_content'].str.extract(r'Item Name:\s*([A-Z][a-zA-Z\s\&\.\-]+)', flags=re.IGNORECASE)[0]
    df_copy['Brand'] = brand_match.str.strip().str.split(' ').str[0:2].str.join(' ').fillna('Unknown')
    
    pack_match = df_copy['catalog_content'].str.extract(r'(?:Pack of|PK-|PK)\s*(\d+)|(\d+)\s*Count', flags=re.IGNORECASE)
    df_copy['Pack_Quantity'] = pack_match.iloc[:, 0].fillna(pack_match.iloc[:, 1]).fillna(1).astype(int)
    
    return df_copy

def engineer_level1_features(df, target=None, encoder=None, mode='train'):
    """
    Full pipeline to engineer all Level 1 structural features.
    
    Parameters:
        df (pd.DataFrame): Input dataframe (train or test).
        target (pd.Series): Target variable (log price) for training. Required if mode='train'.
        encoder (CrossValTargetEncoder): Pre-fitted encoder object. Required if mode='test'.
        mode (str): 'train' to fit and transform, 'test' to only transform.
        
    Returns:
        pd.DataFrame: Dataframe with engineered features.
        CrossValTargetEncoder: The fitted encoder (only in 'train' mode).
    """
    print(f"Starting Level 1 Feature Engineering in {mode} mode...")
    
    df_features = extract_structural_features(df)
    
    if mode == 'train':
        log_price = np.log1p(df_features['price']) 
        df_features['Log_PPU_Ratio'] = log_price / df_features['Normalized_Value'].replace(0, 1e-6)
        df_features['target_log_price'] = log_price
        
        bte_encoder = CrossValTargetEncoder(categories=['Brand'], n_splits=5, smoothing=50)
        df_features = bte_encoder.fit_transform(df_features, df_features['target_log_price'])
    
    elif mode == 'test':
        if encoder is None:
            raise ValueError("Encoder must be provided in 'test' mode.")
        df_features = encoder.transform(df_features)
        
    df_features['Pack_Quantity_Log'] = np.log1p(df_features['Pack_Quantity'])

    if mode == 'train':
        top_units = df_features['Unit_Raw'].value_counts().index[0:10]
        if 'bte_encoder' in locals():
             bte_encoder.top_units = top_units
        else:
             bte_encoder = CrossValTargetEncoder(categories=['Brand'], n_splits=5, smoothing=50)
             bte_encoder.top_units = top_units
             
    elif mode == 'test':
        top_units = encoder.top_units if hasattr(encoder, 'top_units') else df_features['Unit_Raw'].value_counts().index[0:10]

    df_features['Unit_Category_OHE'] = df_features['Unit_Raw'].apply(lambda x: x if x in top_units else 'other')
    
    unit_ohe = pd.get_dummies(df_features['Unit_Category_OHE'], prefix='Unit')
    df_features = pd.concat([df_features, unit_ohe], axis=1)

    final_cols = [
        'sample_id',
        'Normalized_Value',
        'Pack_Quantity_Log',
        'Brand_BTE',
    ] + [col for col in df_features.columns if col.startswith('Unit_')]
    
    if 'Log_PPU_Ratio' in df_features.columns:
        final_cols.append('Log_PPU_Ratio')
    
    if mode == 'train':
        final_cols.append('target_log_price')
        return df_features[final_cols], bte_encoder
    else:
        training_ohe_cols = [f'Unit_{u}' for u in top_units] + ['Unit_other']
        
        for col in training_ohe_cols:
            if col not in df_features.columns:
                df_features[col] = 0
                
        final_cols_test = [col for col in final_cols if col in df_features.columns]
        
        return df_features[final_cols_test]


# --- Example Usage ---

if __name__ == '__main__':
    DATASET_FOLDER = 'dataset'
    
    # Try different separators automatically
    df_train = None
    for sep in [',', ';', '\t']:  # Try comma FIRST
        try:
            df_train = pd.read_csv(os.path.join(DATASET_FOLDER, 'test.csv'), sep=sep)
            # Verify it loaded correctly (should have at least 3 columns)
            if df_train.shape[1] >= 3:
                print(f"✓ Successfully loaded train.csv with separator: '{sep}'")
                print(f"✓ Train data shape: {df_train.shape}")
                print(f"✓ Columns: {df_train.columns.tolist()}")
                break
            else:
                df_train = None
        except Exception as e:
            continue
    
    if df_train is None:
        print(f"ERROR: Could not load train.csv with any standard separator.")
        print(f"ERROR: Make sure the file exists at: {os.path.join(DATASET_FOLDER, 'train.csv')}")
        print(f"Using dummy data for testing functions.")
        dummy_data = {
            'sample_id': [33127, 198967, 7259, 292686, 55858, 88520, 21740, 150292],
            'catalog_content': [
                'Item Name: La Victoria Green Taco Sauce Mild, 12 Ounce (Pack of 6)\nValue: 72.0\nUnit: Fl Oz',
                'Item Name: Bear Creek Hearty Soup Bowl, Creamy Chicken with Rice, 1.9 Ounce (Pack of 6)\nValue: 11.4\nUnit: Ounce',
                'Item Name: Member\'s Mark Member\'s Mark, Basil, 6.25 oz\nValue: 6.25\nUnit: Ounce',
                'Item Name: kedem Sherry Cooking Wine, 12.7 Ounce - 12 per case.\nValue: 12.0\nUnit: Count',
                'Item Name: JudeeÄÊ Blue Cheese Powder 11.25 oz -Gluten-Free and Nut-Free - Use in Seasonings and Salad Dressings - Made in USA\nValue: 12.0\nUnit: Ounce',
                'Item Name: Himalaya Pink Salt Fine Jar 10.0 OZ(Pack of 6)\nValue: 10.0\nUnit: Ounce',
                'Item Name: Albanese Assorted Gummi Bears, Sugar Free, 5-Pound Bags (Pack of 2)\nValue: 160.0\nUnit: Ounce',
                'Item Name: Smuckers Natural Peanut Butter Chunky, 16 Oz (Pack of 12)\nValue: 192.0\nUnit: Fl Oz'
            ],
            'image_link': ['url1', 'url2', 'url3', 'url4', 'url5', 'url6', 'url7', 'url8'],
            'price': [4.89, 13.12, 18.5, 66.49, 30.34, 56.72, 33.5, 4.255]
        }
        df_train = pd.DataFrame(dummy_data)
    
    # Load test data with the same logic
    df_test = None
    for sep in [';', ',', '\t']:
        try:
            df_test = pd.read_csv(os.path.join(DATASET_FOLDER, 'test.csv'), sep=sep)
            print(f" Successfully loaded test.csv with separator: '{sep}'")
            print(f" Test data shape: {df_test.shape}")
            break
        except Exception as e:
            continue
            
    if df_test is None:
        print(f"ERROR: Could not load test.csv. Using a small subset of train data for test demonstration.")
        df_test = df_train.sample(min(4, len(df_train)), random_state=1).drop(columns=['price'], errors='ignore')

    print(f"\n{'='*60}")
    print(f"--- PROCESSING TRAINING DATA ({len(df_train):,} rows) ---")
    print(f"{'='*60}")
    train_features, bte_encoder = engineer_level1_features(df_train, mode='train')
    
    print("\n--- TRAIN FEATURES SAMPLE (First 5 rows) ---")
    print(train_features.head())
    print(f"\n Generated {len(train_features.columns)} features")
    print(f" Feature names: {train_features.columns.tolist()}")
    
    train_features_output_path = os.path.join(DATASET_FOLDER, 'test_structural_features.csv')
    train_features.to_csv(train_features_output_path, index=False)
    print(f"\n SUCCESS! Saved Training Features to: {train_features_output_path}")
    print(f" File contains {len(train_features):,} rows and {len(train_features.columns)} columns")

    print(f"\n{'='*60}")
    print(f"--- PROCESSING TEST DATA ({len(df_test):,} rows) ---")
    print(f"{'='*60}")
    test_features = engineer_level1_features(df_test, encoder=bte_encoder, mode='test')

    print("\n--- TEST FEATURES SAMPLE (First 5 rows) ---")
    print(test_features.head())
    
    test_features_output_path = os.path.join(DATASET_FOLDER, 'test_structural_features.csv')
    test_features.to_csv(test_features_output_path, index=False)
    print(f"\n SUCCESS! Saved Test Features to: {test_features_output_path}")
    print(f" File contains {len(test_features):,} rows and {len(test_features.columns)} columns")
    
    print(f"\n{'='*60}")
    print(" Feature Engineering Complete for Level 1 Structural Features!")
    print(f"{'='*60}")