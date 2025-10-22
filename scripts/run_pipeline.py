import argparse
import os.path
import sys
import time
import mlflow
import mlflow.sklearn
from optuna import artifacts
from posthog import project_root

from sklearn.metrics import (classification_report, precision_score, recall_score, f1_score,roc_auc_score)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier



#Allow imports from src/directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

#local modules
from src.data.load_data import load_data
from src.data.preprocess import preprocess_data
from src.features.build_features import build_features
from src.utils.validate_data import validate_data


def main(args):

    #This is the main training pipeline
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    mlruns_path = args.mlflow_uri or f"file://{project_root}/mlruns"  #local based-tracking
    mlflow.set_tracking_uri(mlruns_path)
    mlflow.set_experiment(args.experiment) #creates experiment if doen't exist


    #Start MLFlow run
    with mlflow.start_run():
        mlflow.log_param("model","xgboost")
        mlflow.log_param("threshold", args.threshold)
        mlflow.log_param("test_size", args.test_size)

        print("Loading data")
        df = load_data(args.input)  #load raw csv data with error handing
        print(f"Data loaded successfully with {df.shape[0]} rows, {df.shape[1]} columns")


        # Data quality validation
        print("Validating data quality with great expectations")
        is_valid, failed = validate_data(df)
        mlflow.log_metric("data_quality_pass", int(is_valid))

        if not is_valid:
            #Log validation failures for debugging
            import json
            mlflow.log_text(json.dumps(failed, indent=2), artifact_file="failed_expectations.json")
            raise ValueError(f"Data quality check failed. Issues: {failed}")

        else:
            print("Data validation done and passed. Logged to MLflow")


    #DATA PROCESSING
    print("Preprocessing data...")
    df = preprocess_data(df)
    processed_path = os.path.join(project_root, "data","processed","bank_customer_churn.csv")
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_csv(processed_path, index=False)
    print(f"Processed dataset saved to {processed_path} | Shape {df.shape}")

    #Feature engineering
    print("Building features...")
    target = args.target
    if target not in df.columns:
        raise ValueError(f"Target columns {target} not found in data")

    #Apply feature engineering transformation
    df_enc = build_features(df, target_col=target) #binary + one-hot encoding

    #convert boolean values to int
    for c in df_enc.select_dtypes('bool').columns:
        df_enc[c] = df_enc[c].astype(int)
    print(f"Feature engineering completed: {df_enc.shape[1]} features")


    #SAVE FEATURE METADATA FOR SERVING CONSISTENCY
    #This ensures serving pipeline uses exact same features in exact same order
    import json, joblib
    artifacts_dir = os.path.join(project_root, "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)

    #get feature columns
    feature_cols = list(df_enc.drop(columns=target).columns)

    #save locally for development serving
    with open(os.path.join(artifacts_dir, "feature_columns.json"), "w") as f:
        json.dumps(feature_cols, f)

    #log to mlflow for production serving
    mlflow.log_text("\n".join(feature_cols), artifacts_file= "feature_columns.txt")

    #Save preprocessing artifacts for serving pipelines
    #These artifacts ensure training and serving use identical transformation
    preprocessing_artifacts = {
        "feature_colums": feature_cols,
        "target":target
    }

    joblib.dump(preprocessing_artifacts, os.path.join(artifacts_dir,"preprocessing.pkl"))
    mlflow.log_artifact(os.path.join(artifacts_dir, "preprocessing.pkl"))
    print(f"Saved {len(feature_cols)} feature columns for serving consistency")


    #TRAIN TEST SPLIT DATA
    print("Splitting data")
    X = df_enc.drop(columns=target)
    y = df_enc[target]

    X_train, y_train, X_test, y_test = train_test_split(
        X,y, test_size=args.test_size, stratify=y, random_state=42
    )
    print(f"Train {X_train.shape[0]} samples | Test {X_test.shape[0]} samples")


    #calculate scale_pos_weight to handle imbalanced dataset
    scale_pos_weight = (y_train ==0).sum() / (y_test ==1).sum()
    print(f"Class imbalance ratio: {scale_pos_weight:.2f} (applied to positive class)")

    #MODEL TRAINING
    print("Taining XGBoost model ...")

    #these are tuned values
    model = XGBClassifier(
    n_estimators=493,
    learning_rate=0.13410524103691074,
    max_depth=10,
    subsample=0.6775364500539116,
    colsample_bytree=0.9523607026273028,
    random_state=42,
    n_jobs=1,
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss'

    )

    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    mlflow.log_metric("train_time", train_time)
    print(f"Model trained in {train_time:.2f} seconds")


    #MODEL EVALUATION
    print("Evaluating model")

    t1 = time.time()
    prob = model.predict_proba(X_test)[:,1]

    #Apply classification threshold
    #Lower threshold = more sensitive to churn(higher recall, lower precision)

    y_pred = (prob >= args.threshold).astype(int)
    pred_time = time.time() - t1
    mlflow.log_metric("pred_time", pred_time)

    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred)

    #log all the above metrics
    mlflow.log_metric("precision",precision)
    mlflow.log_metric("recall",recall)
    mlflow.log_metric("f1",f1)
    mlflow.log_metric("roc_auc",roc_auc)




    #MODEL SERIALIZATION
    print("Saving model to MLflow ...")
    mlflow.sklearn.log_model(
        model,
        artifact_path="model"
    )
    print("Model saved to MLflow for serving pipeline")


    print(f"Model perfomance Summary:")
    print(f"Training model time {train_time:.4f}")
    print(f"Inference time: {pred_time:.4f}")
    print(f"Samples per second: {len(X_test)/ pred_time:.0f}")

    print(f"\n Detailed Classification Report:")
    print(classification_report(y_test, y_pred, digits=3))



if __name__ == '__main__':
    p=argparse.ArgumentParser(description="Run churn pipeline with XGBoost + MLflow")
    p.add_argument("--input", type=str,required=True, help="data/raw/Customer-Churn-Records.csv")
    p.add_argument("--target", type=str, default="Exited")
    p.add_argument("--threshold", type=float, default=0.35)
    p.add_argument("--test_size", type=str, default=0.3)
    p.add_argument("--experiment", type=str, default='Bank Customer Churn')
    p.add_argument("--mlflow_uri", type=str, default=None, help="override MLflow tracking URI, esle uses project_root/mlruns")
    print("Hello world")

    args = p.parse_args()
    main(args)