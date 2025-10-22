import pandas as pd

#This is the data that we'll be using -> so make sure you have preprocessed everything

def preprocess_data(df:pd.DataFrame, target_col: str = 'Exited') -> pd.DataFrame:
    #This is just a basic clean of the data

    #tidy up the headers / columns names
    df.columns = df.columns.str.strip()

    #drop customer id, surname
    for col in ['CustomerID', 'customerID', 'Surname','surname']:
        if col in df.columns:
            df = df.drop(columns=col)


    #now deal with empty entries  -> for other types of data, encoders will handle those (get_dummies ignores NaN safely)
    num_cols = df.select_dtypes(include='numbers').columns
    df[num_cols] = df[num_cols].fillna(0)

    return df

