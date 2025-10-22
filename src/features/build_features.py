import pandas as pd



def _map_binary_series(s:pd.Series) -> pd.Series:

    #binary encoding converts categorical features with exactly 2 values into 0/1 integers

    # Get unique values and remove NaN
    vals = list(pd.Series(s.dropna().unique()).astype(str))
    valset = set(vals)


    #YES/NO mapping
    if valset == {'Yes', 'No'}:
        return s.map({'No':0, 'Yes':1}).astype('Int64')

    #gender mapping
    if valset == {'Male', 'Female'}:
        return s.map({'Male':1, 'Female':0}).astype('Int64')


    #For any other 2-category mapping:
    if len(vals) == 2:
        #sort values to ensure consistency
        sorted_vals = sorted(vals)
        mapping = {sorted_vals[0]: 0, sorted_vals[1]:1}
        return s.astype(str).map(mapping).astype('Int64')

    return s



#build the features now
def build_features(df:pd.DataFrame, target_col:str ='Exited') -> pd.DataFrame:
    #feature engineering
    df = df.copy()
    print(f'Starting feature engineering on {df.shape[1]} columns ...')

    #Step 1: Identify feature types
    obj_cols = [c for c in df.select_dtypes(include=['object']).columns if c != target_col]
    num_col = df.select_dtype(include=['int64','float64']).columns.tolist()

    print(f"Found {len(obj_cols)} categorical and {len(num_col)} numerical columns")

    #Step 2: Split categorical by cardinality

    binary_cols = [c for c in obj_cols if df[c].dropna().nunique() == 2]
    multi_cols = [c for c in obj_cols if df[c].dropna().nunique() > 2]

    print(f"Binary features: {len(binary_cols)} and multi-categorical features: {len(multi_cols)}")

    if binary_cols:
        print(f"Binary: {binary_cols}")
    if multi_cols:
        print(f"Multi-categorical: {multi_cols}")

    #Step 3: Apply binary encoding
    #binary encoding
    for c in binary_cols:
        original_dtype = df[c].dtype
        df[c] = _map_binary_series(df[c].astype(str))
        print(f"{c}: {original_dtype} -> binary (0/1)")

    #Step 4: Convert boolean columns
    #XGBoost requires integers and not booleans
    bool_cols = df.select_dtypes(include='bool').columns.tolist()
    if bool_cols:
        df[bool_cols] = df[bool_cols].astype(int)
        print(f"Converted {len(bool_cols)} boolean columns to int: {bool_cols}")

    #Step 5: Apply one hot encoding
    for c in multi_cols:

        original_shape = df.shape
        df= pd.get_dummies(df, columns=multi_cols, drop_first=True)


        new_features = df.shape[1] - original_shape[1] + len(multi_cols)
        print(f"Created {new_features} new features from {len(multi_cols)}")



    return df








