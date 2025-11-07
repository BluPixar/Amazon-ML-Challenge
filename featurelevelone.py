import pandas as pd
import numpy as np
import re
from sklearn.model_selection import KFold
import os

# --- 1. Domain Knowledge Constants for Unit Conversion ---

UNIT_CONVERSION_FACTORS = {
    'ounce': 1.0,   # Base unit
    'oz': 1.0,      # Common abbreviation
    'fl oz': 1.04,  # Fluid Ounce equivalent (approximation for consistency)
    'pound': 16.0,  # 1 Pound = 16 Ounces
    'lb': 16.0,
    'count': 1.0,   # We treat 'count' as its own separate category later, but need a value for PPU calc.
    'ct': 1.0,
    'grams': 0.035274, # 1 gram = 0.035 oz
    'g': 0.035274
}

# --- 2. Safe Target Encoding Class (Cross-Validation) ---

class CrossValTargetEncoder:
    """
    Performs K-Fold Cross-Validation Target Encoding to prevent data leakage.
    Encodes categorical features based on the mean of the target variable (Y).
    """
    def __init__(self, categories, n_splits=5, smoothing=1.0):
        self.categories = categories # List of feature names to encode
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.mapping = {}
        self.global_mean = None

    def fit_transform(self, X, y):
        """Fits the encoder and transforms the training data."""
        X_encoded = X.copy()
        
        # Calculate Global Mean of the target (log price)
        self.global_mean = y.mean()

        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=42)
        
        for feature in self.categories:
            # Initialize the feature with the global mean
            X_encoded[feature + '_BTE'] = self.global_mean
            
            # 1. Create OOF predictions for the training set (no leakage)
            for train_idx, val_idx in kf.split(X, y):
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train = y.iloc[train_idx]
                
                # Calculate mean target (log price) for each category in the training fold
                stats = y_train.groupby(X_train[feature]).agg(['mean', 'count'])
                
                # Smoothed encoding for this fold
                encoded_map = {}
                for cat, row in stats.iterrows():
                    # Smoothed formula: (count * category_mean + smoothing * global_mean) / (count + smoothing)
                    smoothed_mean = (row['count'] * row['mean'] + self.smoothing * self.global_mean) / (row['count'] + self.smoothing)
                    encoded_map[cat] = smoothed_mean
                
                # Apply the smoothed mean to the validation (OOF) fold
                X_encoded.loc[val_idx, feature + '_BTE'] = X_val[feature].map(encoded_map)
                
            # 2. Store the full, smoothed mapping for the test set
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
            # Use fillna(self.global_mean) to safely handle new brands seen only in the test set
            X_encoded[feature + '_BTE'] = X[feature].map(mapping).fillna(self.global_mean) 
        return X_encoded.drop(columns=self.categories)

# --- 3. Feature Extraction Functions (Regex) ---

def extract_structural_features(df):
    """Extracts Value, Unit, Brand, and Pack Quantity using Regex."""
    df_copy = df.copy()

    # CRUCIAL FIX: Ensure 'catalog_content' is a string Series and not a DataFrame column header mixup.
    # We cast to string type before using the .str accessor to resolve the AttributeError.
    catalog_series = df_copy['catalog_content'].astype(str)

    # 1. Extract Value and Unit (The structural basis)
    # This pattern relies on the consistent 'Value: X' and 'Unit: Y' format
    df_copy['Value'] = catalog_series.str.extract(r'Value:\s*(\d+\.?\d*)', flags=re.IGNORECASE).astype(float)
    df_copy['Unit_Raw'] = catalog_series.str.extract(r'Unit:\s*(\w+)', flags=re.IGNORECASE).str.lower()
    
    # Fill missing values: Crucial step - impute based on observed features
    # If Value/Unit is missing, these rows likely have different formatting, but we'll 
    # impute with a common fallback for now.
    df_copy['Value'] = df_copy['Value'].fillna(1.0)
    df_copy['Unit_Raw'] = df_copy['Unit_Raw'].fillna('unit') # Use 'unit' as a fallback category
    
    # 2. Normalize Unit into a Standardized Value
    def normalize_unit(row):
        unit = row['Unit_Raw']
        # Use .get() with a default value of 1.0 (no conversion) for unknown/fallback units
        conversion_factor = UNIT_CONVERSION_FACTORS.get(unit, 1.0) 
        return row['Value'] * conversion_factor
    
    df_copy['Normalized_Value'] = df_copy.apply(normalize_unit, axis=1)
    
    # 3. Extract Brand Name
    # Extract the first capitalized sequence after 'Item Name:' and before the next comma
    brand_match = catalog_series.str.extract(r'Item Name:\s*([A-Z][a-zA-Z\s\&\.\-]+)', flags=re.IGNORECASE)
    # Clean the brand by stripping trailing spaces and special characters/apostrophes if any
    df_copy['Brand'] = brand_match[0].str.strip().str.split(' ').str[0:2].str.join(' ').fillna('Unknown') 
    
    # 4. Extract Pack Quantity (X in 'Pack of X' or 'X Count')
    pack_match = catalog_series.str.extract(r'(?:Pack of|PK-|PK)\s*(\d+)|(\d+)\s*Count', flags=re.IGNORECASE)
    # Combine the two extracted groups and take the max (which should be the valid match)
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
    
    # --- Step 1: Initial Structural Extraction ---
    df_features = extract_structural_features(df)
    
    # --- Step 2: Core Feature Calculations ---
    
    # A. Price_Per_Normalized_Unit (PPU)
    if mode == 'train':
        # Apply the necessary log transformation to the price
        # Target variable used for BTE calculation and model training
        log_price = np.log1p(df_features['price']) 
        
        # Calculate Log PPU Ratio feature for model
        # Log(1+Price) / Normalized_Value
        df_features['Log_PPU_Ratio'] = log_price / df_features['Normalized_Value'].replace(0, 1e-6)
        
        # The true target we will use for model training
        df_features['target_log_price'] = log_price
        
        # Initialize and fit the BTE encoder
        bte_encoder = CrossValTargetEncoder(categories=['Brand'], n_splits=5, smoothing=50)
        df_features = bte_encoder.fit_transform(df_features, df_features['target_log_price'])
    
    elif mode == 'test':
        if encoder is None:
            raise ValueError("Encoder must be provided in 'test' mode.")
        
        # We need the Log_PPU_Ratio in the test set, but since we don't have 'price', 
        # we cannot calculate it directly. For this set of structural features, 
        # we will rely on the other engineered features. If we need a proxy, 
        # it would be created later using VLM/Text features.
        # However, for now, we drop the price column if it exists and rely on the BTE feature.
        
        # Apply the fitted BTE encoder to the test data
        df_features = encoder.transform(df_features)
        
    # B. Pack_Quantity_Log
    df_features['Pack_Quantity_Log'] = np.log1p(df_features['Pack_Quantity'])

    # C. Price_Unit_Category (One-Hot Encode)
    # Determine top categories for OHE (based on training data when in test mode)
    if mode == 'train':
        top_units = df_features['Unit_Raw'].value_counts().index[0:10]
        # Store top units in the encoder for consistency
        if 'bte_encoder' in locals():
             bte_encoder.top_units = top_units
        else: # Handle case where encoder isn't fully defined yet (for the sake of the OHE logic)
             bte_encoder = CrossValTargetEncoder(categories=['Brand'], n_splits=5, smoothing=50) # Re-initialize if necessary 
             bte_encoder.top_units = top_units
             
    elif mode == 'test':
        # Use the top units determined during training
        top_units = encoder.top_units if hasattr(encoder, 'top_units') else df_features['Unit_Raw'].value_counts().index[0:10]

    df_features['Unit_Category_OHE'] = df_features['Unit_Raw'].apply(lambda x: x if x in top_units else 'other')
    
    # Perform One-Hot Encoding and concatenate
    unit_ohe = pd.get_dummies(df_features['Unit_Category_OHE'], prefix='Unit')
    df_features = pd.concat([df_features, unit_ohe], axis=1)

    # --- Step 3: Final Feature Selection ---
    
    final_cols = [
        'sample_id',
        'Normalized_Value',       # Base value/size
        'Pack_Quantity_Log',      # Bulk discount factor
        'Brand_BTE',              # Brand reputation score (Target Encoded)
        # One-Hot Encoded Unit Categories
    ] + [col for col in df_features.columns if col.startswith('Unit_')]
    
    if 'Log_PPU_Ratio' in df_features.columns:
        final_cols.append('Log_PPU_Ratio') # Include only if calculated (train mode)
    
    if mode == 'train':
        final_cols.append('target_log_price')
        return df_features[final_cols], bte_encoder
    else:
        # Ensure that the OHE columns in the test set match the columns in the training set
        # This is a critical step for consistent feature sets between train/test.
        
        # Get all OHE column names that were created during training (stored in encoder if needed)
        training_ohe_cols = [f'Unit_{u}' for u in top_units] + ['Unit_other']
        
        # Add missing OHE columns to test features and fill with 0
        for col in training_ohe_cols:
            if col not in df_features.columns:
                df_features[col] = 0
                
        # Filter final columns to ensure consistent order and set for the model
        final_cols_test = [col for col in final_cols if col in df_features.columns]
        
        return df_features[final_cols_test]


# --- Example Usage (Production Data Setup) ---

if __name__ == '__main__':
    # ATTENTION: The DUMMY DATA SETUP IS REMOVED. 
    # YOU MUST NOW REPLACE THE PLACEHOLDERS BELOW WITH YOUR ACTUAL FILE PATHS.
    
    DATASET_FOLDER = 'dataset/'
    
    # Load Training Data
    try:
        # Load data assuming semicolon separator based on user's previous input
        df_train = pd.read_csv(os.path.join(DATASET_FOLDER, 'train.csv'), sep=';')
    except Exception as e:
        print(f"ERROR: Could not load train.csv. Check file path and separator. Using dummy data for testing functions. Error details: {e}")
        # Fallback to dummy data structure for demonstration/debugging 
        # (Remove this fallback in final competition submission)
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
        
    # Load Test Data
    try:
        # Load data assuming semicolon separator
        df_test = pd.read_csv(os.path.join(DATASET_FOLDER, 'test.csv'), sep=';')
    except Exception as e:
        print(f"ERROR: Could not load test.csv. Using a small subset of train data for test demonstration. Error details: {e}")
        df_test = df_train.sample(4, random_state=1).drop(columns=['price'], errors='ignore')


    # --- STEP 1: TRAIN MODE (Fit Encoder on Training Data) ---
    print(f"\n--- PROCESSING TRAINING DATA ({len(df_train)} rows) ---")
    train_features, bte_encoder = engineer_level1_features(df_train, mode='train')
    
    print("\n--- TRAIN FEATURES SAMPLE ---")
    print(train_features.head())
    
    # 💾 ADDED STEP: Save the Training Features to a new CSV file
    train_features_output_path = os.path.join(DATASET_FOLDER, 'train_structural_features.csv')
    train_features.to_csv(train_features_output_path, index=False)
    print(f"\n✅ Saved Training Features to: {train_features_output_path}")


    # --- STEP 2: TEST MODE (Transform Test Data) ---
    print(f"\n--- PROCESSING TEST DATA ({len(df_test)} rows) ---")
    # Note: Target is not passed here! We only pass the fitted encoder.
    test_features = engineer_level1_features(df_test, encoder=bte_encoder, mode='test')

    print("\n--- TEST FEATURES SAMPLE ---")
    print(test_features.head())
    
    # 💾 ADDED STEP: Save the Test Features to a new CSV file
    test_features_output_path = os.path.join(DATASET_FOLDER, 'test_structural_features.csv')
    test_features.to_csv(test_features_output_path, index=False)
    print(f"\n✅ Saved Test Features to: {test_features_output_path}")
    
    print("\nFeature Engineering Complete for Level 1 Structural Features.")
